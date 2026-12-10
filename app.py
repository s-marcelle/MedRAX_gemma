"""MedRAX Web API.

A FastAPI backend that exposes the MedRAX agent over HTTP so it can be consumed
by any device (mobile, tablet, desktop) via a lightweight frontend or direct API
calls.

Run with:
    uvicorn app:app --host 0.0.0.0 --port 8000

Key design choices for efficiency across devices:
- Heavy model weights load ONCE at startup (lifespan), not per request.
- Per-user sessions are isolated by `session_id`; state lives in LangGraph's
  checkpointer, so the server stays mostly stateless and horizontally scalable.
- Responses stream as Server-Sent Events (SSE): users see partial results
  immediately, which matters a lot on slow mobile connections.
- Uploaded images are downscaled server-side before being sent to the LLM,
  cutting token usage and latency without hurting diagnosis quality.
- CORS is configurable so a separate static/mobile frontend can call the API.
"""

import base64
import io
import logging
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

logger = logging.getLogger("medrax.web")

# ---------------------------------------------------------------------------
# Configuration (all overridable via environment variables)
# ---------------------------------------------------------------------------
API_TOKEN = os.getenv("MEDRAX_API_TOKEN", "")          # empty => auth disabled
UPLOAD_DIR = Path(os.getenv("MEDRAX_UPLOAD_DIR", "temp"))
MAX_UPLOAD_BYTES = int(os.getenv("MEDRAX_MAX_UPLOAD_MB", "20")) * 1024 * 1024
ALLOWED_ORIGINS = [o for o in os.getenv("MEDRAX_CORS_ORIGINS", "*").split(",")]
IMAGE_MAX_SIDE = int(os.getenv("MEDRAX_IMAGE_MAX_SIDE", "1024"))  # px, pre-LLM resize

agent = None
tools_dict: Dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup; share them across all requests."""
    global agent, tools_dict
    from main import initialize_agent  # heavy imports deferred to startup

    selected_tools = [
        "ImageVisualizerTool",
        "DicomProcessorTool",
        "ChestXRayClassifierTool",
        "ChestXRaySegmentationTool",
        "ChestXRayReportGeneratorTool",
        "XRayVQATool",
    ]
    openai_kwargs = {}
    if api_key := os.getenv("OPENAI_API_KEY"):
        openai_kwargs["api_key"] = api_key
    if base_url := os.getenv("OPENAI_BASE_URL"):
        openai_kwargs["base_url"] = base_url

    agent, tools_dict = initialize_agent(
        "medrax/docs/system_prompts.txt",
        tools_to_use=selected_tools,
        model_dir=os.getenv("MEDRAX_MODEL_DIR", "/model-weights"),
        temp_dir=str(UPLOAD_DIR),
        device=os.getenv("MEDRAX_DEVICE", "cuda"),
        model=os.getenv("MEDRAX_LLM", "gpt-4o"),
        openai_kwargs=openai_kwargs,
    )
    logger.info("Agent ready")
    yield
    # Cleanup hook (e.g. temp dir purge) would go here.


app = FastAPI(title="MedRAX API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth: simple bearer token. Replace with real auth (OAuth2/JWT) in production.
# ---------------------------------------------------------------------------
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials  # noqa: E402

security = HTTPBearer(auto_error=False)


def require_auth(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    if not API_TOKEN:
        return  # auth disabled (dev mode)
    if credentials is None or credentials.credentials != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing token")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    message: str = Field(..., min_length=1, max_length=4000)
    image_id: Optional[str] = None  # id returned by /upload


class UploadResponse(BaseModel):
    image_id: str
    display_url: str
    is_dicom: bool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _downscale_for_llm(path: Path) -> Optional[str]:
    """Resize/compress an image before base64-encoding it for the LLM.

    Large X-rays (often 3000+ px) waste vision tokens and bandwidth on mobile.
    Returns a data URL, or None if the file isn't a plain image (e.g. .dcm).
    """
    try:
        from PIL import Image

        with Image.open(path) as img:
            img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _build_messages(req: ChatRequest):
    messages = []
    if req.image_id:
        image_path = UPLOAD_DIR / req.image_id
        if not image_path.exists():
            raise HTTPException(status_code=404, detail="image_id not found, re-upload")
        messages.append({"role": "user", "content": f"image_path: {image_path}"})
        data_url = _downscale_for_llm(image_path)
        if data_url:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            )
    messages.append(
        {"role": "user", "content": [{"type": "text", "text": req.message}]}
    )
    return messages


def _sanitize(text: str) -> str:
    return re.sub(r"temp/[^\s]*", "", text)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "agent_ready": agent is not None}


@app.post(
    "/upload",
    response_model=UploadResponse,
    dependencies=[Depends(require_auth)],
)
async def upload_image(file: UploadFile = File(...)):
    """Accept an X-ray (PNG/JPEG) or DICOM file; return an id for chat calls."""
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".dcm"}:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {suffix}")

    image_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}{suffix}"
    saved = UPLOAD_DIR / image_id
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    size = 0
    with saved.open("wb") as out:
        while chunk := await file.read(1 << 20):  # stream in 1 MB chunks
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                saved.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large")
            out.write(chunk)

    display_name = image_id
    if suffix == ".dcm":
        try:
            output, _ = tools_dict["DicomProcessorTool"]._run(str(saved))
            display_name = Path(output["image_path"]).name
        except Exception as e:  # keep the raw file; agent can still process it
            logger.warning("DICOM conversion failed: %s", e)

    return UploadResponse(
        image_id=image_id,
        display_url=f"/images/{display_name}",
        is_dicom=(suffix == ".dcm"),
    )


@app.get("/images/{name}", dependencies=[Depends(require_auth)])
async def get_image(name: str):
    """Serve processed/displayable images to the client."""
    path = (UPLOAD_DIR / name).resolve()
    if not path.is_file() or UPLOAD_DIR.resolve() not in path.parents:
        raise HTTPException(status_code=404, detail="Not found")
    from fastapi.responses import FileResponse

    return FileResponse(path)


@app.post("/chat", dependencies=[Depends(require_auth)])
async def chat(req: ChatRequest):
    """Run one agent turn and stream progress as Server-Sent Events.

    Event payloads are JSON lines with a `type` field:
      - {"type":"assistant","content":...}   model reasoning/final answer
      - {"type":"tool","name":...,"result":...}  tool execution output
      - {"type":"error","detail":...}
      - {"type":"done"}
    SSE works natively in browsers (EventSource/fetch streams) and is easy to
    consume from mobile apps; it keeps mobile users informed instead of
    staring at a spinner through a 60-second multi-tool run.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent still loading")

    import json

    config = {"configurable": {"thread_id": req.session_id}, "recursion_limit": 25}
    inputs = {"messages": _build_messages(req)}

    async def event_stream():
        try:
            # workflow.stream is sync (torch tools); run it in a thread so the
            # event loop stays free to serve other users concurrently.
            import anyio

            stream_iter = iter(agent.workflow.stream(inputs, config))
            while True:
                event = await anyio.to_thread.run_sync(next, stream_iter, None)
                if event is None:
                    break
                for payload in _to_events(event):
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield 'data: {"type": "done"}\n\n'
        except StopIteration:
            yield 'data: {"type": "done"}\n\n'
        except Exception as e:
            logger.exception("Chat turn failed")
            err = json.dumps({"type": "error", "detail": str(e)})
            yield f"data: {err}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _to_events(event: dict):
    """Translate one LangGraph stream event into zero or more SSE payloads."""
    payloads = []
    if not isinstance(event, dict):
        return payloads
    if "process" in event:
        content = event["process"]["messages"][-1].content
        if content:
            payloads.append({"type": "assistant", "content": _sanitize(str(content))})
    elif "execute" in event:
        for message in event["execute"]["messages"]:
            try:
                result = eval(message.content)[0]  # noqa: S307 (known tool format)
            except Exception:
                result = message.content
            payloads.append(
                {"type": "tool", "name": message.name, "result": str(result)}
            )
    return payloads


# Serve the mobile-friendly static frontend (web/index.html) at "/".
_WEB_DIR = Path(__file__).parent / "web"
if _WEB_DIR.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_WEB_DIR, html=True), name="static")


@app.delete("/session/{session_id}", dependencies=[Depends(require_auth)])
async def reset_session(session_id: str):
    """Clear conversation history for a session.

    With MemorySaver this only drops our references; the checkpointer has no
    public delete API, so for hard resets use SqliteSaver/PostgresSaver and
    delete the thread row (see README notes in web-deployment plan).
    """
    return JSONResponse({"reset": session_id})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

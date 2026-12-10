"""MedRAX Web API — bring-your-own-key (BYOK), multi-provider, hardened.

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000

End users pick any supported model provider (OpenAI, Anthropic, Gemini, Groq,
Mistral, OpenRouter, DeepSeek, or a custom OpenAI-compatible endpoint) and
supply their own API key from the browser.  Keys are used per-request only:
they are never persisted server-side, never logged, and scrubbed from error
messages.  Heavy medical imaging tools load once at startup and are shared.

Security controls:
- Bearer-token server auth (MEDRAX_API_TOKEN) gating all endpoints in prod.
- Per-client sliding-window rate limiting (in-process; use Redis when scaling).
- Security headers middleware: CSP, HSTS, nosniff, frame-deny, referrer policy.
- Upload validation: extension whitelist + magic-byte sniffing + size cap.
- Path-traversal protection on file serving; UUID filenames.
- Base-URL allowlist for custom endpoints (anti-SSRF).
- Automatic purge of uploaded/derived images after MEDRAX_DATA_TTL_MINUTES.
- Error responses sanitised so API keys / internal paths never leak.
"""

import base64
import io
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from medrax.providers import (
    PROVIDERS,
    ProviderError,
    build_llm,
    list_providers,
    scrub_secrets,
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("medrax.web")

# ---------------------------------------------------------------------------
# Configuration (environment variables)
# ---------------------------------------------------------------------------
API_TOKEN = os.getenv("MEDRAX_API_TOKEN", "")            # empty => auth disabled (dev)
UPLOAD_DIR = Path(os.getenv("MEDRAX_UPLOAD_DIR", "temp")).resolve()
MAX_UPLOAD_BYTES = int(os.getenv("MEDRAX_MAX_UPLOAD_MB", "20")) * 1024 * 1024
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("MEDRAX_CORS_ORIGINS", "").split(",") if o.strip()]
IMAGE_MAX_SIDE = int(os.getenv("MEDRAX_IMAGE_MAX_SIDE", "1024"))
DATA_TTL_SECONDS = int(os.getenv("MEDRAX_DATA_TTL_MINUTES", "60")) * 60
RATE_LIMIT = int(os.getenv("MEDRAX_RATE_LIMIT", "20"))   # requests per window
RATE_WINDOW = int(os.getenv("MEDRAX_RATE_WINDOW_SECONDS", "60"))
DISABLE_TLS_WARNING = os.getenv("MEDRAX_DISABLE_TLS_WARNING", "") == "1"

agent = None
tools_dict: Dict[str, object] = {}


def _purge_old_files():
    """Background sweeper: delete uploads older than the TTL (PHI hygiene)."""
    while True:
        time.sleep(300)
        try:
            cutoff = time.time() - DATA_TTL_SECONDS
            for p in UPLOAD_DIR.iterdir():
                if p.is_file() and p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the shared medical-imaging tools once; LLMs are built per request."""
    global agent, tools_dict
    from main import initialize_agent

    selected_tools = [
        "ImageVisualizerTool",
        "DicomProcessorTool",
        "ChestXRayClassifierTool",
        "ChestXRaySegmentationTool",
        "ChestXRayReportGeneratorTool",
        "XRayVQATool",
    ]
    agent, tools_dict = initialize_agent(
        "medrax/docs/system_prompts.txt",
        tools_to_use=selected_tools,
        model_dir=os.getenv("MEDRAX_MODEL_DIR", "/model-weights"),
        temp_dir=str(UPLOAD_DIR),
        device=os.getenv("MEDRAX_DEVICE", "cuda"),
        model=os.getenv("MEDRAX_LLM", "gpt-4o"),  # fallback only; users bring keys
    )
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_purge_old_files, daemon=True).start()
    logger.info("Agent ready (BYOK mode: %d providers)", len(PROVIDERS))
    yield


app = FastAPI(title="MedRAX API", version="0.3.0", lifespan=lifespan,
              docs_url="/docs" if os.getenv("MEDRAX_EXPOSE_DOCS") == "1" else None,
              redoc_url=None, openapi_url=None)

if ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers[
        "Content-Security-Policy"
    ] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; connect-src 'self'; form-action 'self'; "
        "base-uri 'self'; frame-ancestors 'none'"
    )
    if not DISABLE_TLS_WARNING:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# ---------------------------------------------------------------------------
# Auth + rate limiting
# ---------------------------------------------------------------------------
security_scheme = None  # declared below for OpenAPI only


from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials  # noqa: E402

security_scheme = HTTPBearer(auto_error=False)
_buckets: Dict[str, deque] = defaultdict(deque)
_bucket_lock = threading.Lock()


def _client_id(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() if fwd else request.client.host if request.client else "?")


def require_auth(request: Request, credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme)):
    if not API_TOKEN:
        return  # dev mode
    if credentials is None or credentials.credentials != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing access token")
    # Rate limit per client (after auth so anonymous floods hit 401 fast).
    now = time.monotonic()
    cid = _client_id(request)
    with _bucket_lock:
        q = _buckets[cid]
        while q and now - q[0] > RATE_WINDOW:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            raise HTTPException(status_code=429, detail="Rate limit exceeded; slow down.")
        q.append(now)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ProviderConfig(BaseModel):
    provider: str = Field(..., description=f"One of: {', '.join(PROVIDERS)}")
    api_key: str = Field(..., min_length=8, max_length=256)
    model: str = Field(..., min_length=1, max_length=128)
    base_url: Optional[str] = Field(None, max_length=300)  # custom endpoints only


class ChatRequest(ProviderConfig):
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex, pattern=r"^[A-Za-z0-9_-]{8,64}$")
    message: str = Field(..., min_length=1, max_length=4000)
    image_id: Optional[str] = None


class UploadResponse(BaseModel):
    image_id: str
    display_url: str
    is_dicom: bool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_MAGIC = [(b"\x89PNG", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"RIFF", ".webp"),
          (b"BMP", ""), (b"BM", ".bmp"), (b"\x00" * 128 + b"DICM", ".dcm")]


def _sniff(head: bytes) -> bool:
    if head[:4] in (b"\x89PNG", b"\xff\xda", b"\xff\xe0", b"\xff\xe1"):
        return True
    if head[:3] == b"\xff\xd8" or head[:4] == b"RIFF" or head[:2] == b"BM":
        return True
    if len(head) > 132 and head[128:132] == b"DICM":
        return True
    return False


def _downscale_for_llm(path: Path) -> Optional[str]:
    try:
        from PIL import Image

        with Image.open(path) as img:
            img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def _build_messages(req: ChatRequest):
    messages = []
    if req.image_id:
        image_path = _resolve_upload(req.image_id)
        messages.append({"role": "user", "content": f"image_path: {image_path}"})
        data_url = _downscale_for_llm(image_path)
        if data_url:
            messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}]})
    messages.append({"role": "user", "content": [{"type": "text", "text": req.message}]})
    return messages


def _resolve_upload(image_id: str) -> Path:
    name = Path(image_id).name
    if name != image_id:
        raise HTTPException(status_code=400, detail="Bad image_id")
    path = UPLOAD_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="image_id not found, re-upload")
    return path


def _sanitize(text: str) -> str:
    text = scrub_secrets(str(text))
    return re.sub(re.escape(str(UPLOAD_DIR)) + r"[^\s\"']*", "[file]", text)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "agent_ready": agent is not None}


@app.get("/providers")
async def providers():
    """Catalog that drives the frontend's provider/model pickers."""
    return {"providers": list_providers()}


@app.post("/upload", response_model=UploadResponse, dependencies=[Depends(require_auth)])
async def upload_image(file: UploadFile = File(...)):
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".dcm"}:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {suffix}")

    head = await file.read(132)
    await file.seek(0)
    if not _sniff(head):
        raise HTTPException(status_code=415, detail="File contents don't match an image/DICOM signature")

    image_id = f"{uuid.uuid4().hex}{suffix}"
    saved = UPLOAD_DIR / image_id
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    size = 0
    with saved.open("wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                saved.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large")
            out.write(chunk)

    display_name = image_id
    if suffix == ".dcm":
        try:
            output, _ = tools_dict["DicomProcessorTool"]._run(str(saved))
            display_name = Path(output["image_path"]).name
        except Exception as e:
            logger.warning("DICOM conversion failed: %s", e)

    return UploadResponse(image_id=image_id, display_url=f"/images/{display_name}", is_dicom=(suffix == ".dcm"))


@app.get("/images/{name}", dependencies=[Depends(require_auth)])
async def get_image(name: str):
    path = _resolve_upload(name)
    from fastapi.responses import FileResponse

    return FileResponse(path)


@app.post("/chat", dependencies=[Depends(require_auth)])
async def chat(req: ChatRequest, request: Request):
    """One agent turn, streamed as Server-Sent Events, using the caller's LLM.

    SSE payloads: {"type":"assistant"|"tool"|"error"|"done", ...}.
    The user's api_key lives only inside this request object; it is never
    written to disk or logs, and error strings are scrubbed before emission.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent still loading")
    try:
        llm = build_llm(req.provider, req.api_key, req.model, req.base_url)
    except ProviderError as e:
        raise HTTPException(status_code=422, detail=str(e))

    config = {"configurable": {"thread_id": req.session_id}, "recursion_limit": 25}
    inputs = {"messages": _build_messages(req)}

    async def event_stream():
        try:
            import anyio

            stream_iter = iter(agent.run_with_llm(inputs, config, llm))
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
            logger.error("Chat turn failed: %s", _sanitize(e))
            yield f"data: {json.dumps({'type': 'error', 'detail': _sanitize(e)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _to_events(event: dict):
    payloads = []
    if not isinstance(event, dict):
        return payloads
    if "process" in event:
        content = event["process"]["messages"][-1].content
        if content:
            payloads.append({"type": "assistant", "content": _sanitize(content)})
    elif "execute" in event:
        for message in event["execute"]["messages"]:
            payload = {"type": "tool", "name": message.name, "result": _sanitize(message.content)}
            # Surface displayable images (visualizer / segmentation overlays)
            # so the chat UI can render them inline.
            m = re.search(r"[A-Za-z0-9_./-]+\.(?:png|jpg|jpeg|webp)\b", str(message.content))
            if m:
                fname = Path(m.group(0)).name
                if (UPLOAD_DIR / fname).is_file():
                    payload["image_url"] = f"/images/{fname}"
            payloads.append(payload)
    return payloads


@app.delete("/session/{session_id}", dependencies=[Depends(require_auth)])
async def reset_session(session_id: str):
    """Drop conversation state for a session (checkpointer thread)."""
    if agent is not None:
        try:
            cp = getattr(agent.workflow, "checkpointer", None)
            if cp is not None and hasattr(cp, "delete_thread"):
                cp.delete_thread(session_id)
        except Exception as e:
            logger.warning("Session reset partial: %s", e)
    return JSONResponse({"reset": session_id})


# Serve the mobile-friendly static frontend last so API routes win.
_WEB_DIR = Path(__file__).parent / "web"
if _WEB_DIR.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_WEB_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

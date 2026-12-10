# MedRAX Web App — User Guide & Operator Instructions

A responsive, mobile-first web app: upload chest X-rays (PNG/JPEG/WebP/BMP/DICOM),
chat with the MedRAX agent, and **bring your own API key** for any supported model.

## End-user instructions

1. **Open the app** in any browser (phone, tablet, desktop). No install needed.
2. **Configure a model** — tap ⚙️ Settings:
   | Provider | Where to get an API key | Example models (vision 👁) |
   |---|---|---|
   | OpenAI | platform.openai.com/api-keys | gpt-4o 👁, gpt-4o-mini 👁, gpt-4.1 👁, o4-mini 👁 |
   | Anthropic | console.anthropic.com | claude-sonnet-4 👁, claude-3-7-sonnet 👁 |
   | Google Gemini | aistudio.google.com/apikey | gemini-2.5-pro 👁, gemini-2.5-flash 👁 |
   | Groq | console.groq.com/keys | llama-4-scout 👁, llama-4-maverick 👁 |
   | Mistral | console.mistral.ai | pixtral-12b 👁 |
   | OpenRouter | openrouter.ai/keys | routes to any of the above |
   | DeepSeek | platform.deepseek.com | deepseek-chat (text only) |
   | Custom | your Azure/Ollama/vLLM/LM Studio | must be allowlisted by operator |
3. **Upload an image** 📎 — DICOM files are converted automatically. Ask things like
   *"generate a radiology report"*, *"segment the lungs"*, *"is there pneumothorax?"*.
4. Results stream live; tool outputs (classification probabilities, segmentation
   overlays, VQA answers) appear inline as they finish.

### Your privacy — how keys and data are handled
- Your API key is held **only in this browser tab** (sessionStorage) and sent per
  request over TLS. The server never writes it to disk or logs; closing the tab erases it.
- Uploaded images are deleted automatically after `MEDRAX_DATA_TTL_MINUTES` (default 60).
- **Never upload scans containing patient identifiers** (name, MRN, DOB). De-identify first.
- Use "Forget keys" (⚙️) on shared devices; prefer your own device for real cases.
- ⚠️ This is a research prototype, **not a medical device**; outputs require clinician review.

## Operator instructions

```bash
export MEDRAX_API_TOKEN="$(openssl rand -hex 24)"     # REQUIRED in production
export MEDRAX_CORS_ORIGINS="https://yourdomain.com"    # lock down CORS
export MEDRAX_DEVICE=cuda                              # or cpu
uvicorn app:app --host 0.0.0.0 --port 8000             # put behind TLS (nginx/caddy)
```

Docker: `docker build -t medrax . && docker run -e MEDRAX_API_TOKEN=... -p 8000:8000 medrax`

### Environment variables
| Variable | Default | Purpose |
|---|---|---|
| `MEDRAX_API_TOKEN` | *(empty = dev mode)* | Bearer token gating all endpoints |
| `MEDRAX_CORS_ORIGINS` | none | Comma-separated allowed origins |
| `MEDRAX_ALLOWED_BASE_URLS` | none | Extra custom LLM endpoints (anti-SSRF allowlist) |
| `MEDRAX_MAX_UPLOAD_MB` | 20 | Upload size cap |
| `MEDRAX_DATA_TTL_MINUTES` | 60 | Auto-purge of uploaded/derived images |
| `MEDRAX_RATE_LIMIT` / `MEDRAX_RATE_WINDOW_SECONDS` | 20 / 60 | Sliding-window rate limit per client |
| `MEDRAX_IMAGE_MAX_SIDE` | 1024 | Pre-LLM downscale (tokens/bandwidth) |
| `MEDRAX_EXPOSE_DOCS` | off | Set `1` to enable /docs |

### Security controls built in
- **Transport**: deploy behind TLS-only reverse proxy; HSTS header emitted.
- **Auth**: bearer token (`Authorization: Bearer …`) on every non-public route.
- **Rate limiting**: per-client sliding window; tune via env vars (use Redis when running multiple replicas).
- **Headers**: CSP (no external scripts), `X-Frame-Options: DENY`, `nosniff`,
  `Referrer-Policy: no-referrer`, COOP, restrictive Permissions-Policy.
- **Uploads**: extension whitelist + magic-byte sniffing + streamed size cap + UUID filenames.
- **Path traversal**: file serving resolves inside the upload dir only; IDs pattern-checked.
- **Anti-SSRF**: custom base URLs restricted to the catalog + operator allowlist.
- **Secret hygiene**: API keys scrubbed from all error/log output (`scrub_secrets`); internal paths replaced with `[file]`.
- **Data minimisation**: TTL purge sweeper for PHI-bearing temp files.

### Production hardening checklist (recommended next steps)
- [ ] Real user auth (OAuth2/OIDC) instead of a shared token; per-user quotas.
- [ ] Swap `MemorySaver` → Postgres/SQLite checkpointer for durable sessions across replicas.
- [ ] Redis-backed rate limiting if you scale beyond one process.
- [ ] Encrypted-at-rest temp storage + audit logging if handling regulated PHI (HIPAA/GDPR).
- [ ] Content scanning/DLP on uploads; virus scan for stored files.
- [ ] Automated tests around `/providers`, upload validation, and the SSE event contract.

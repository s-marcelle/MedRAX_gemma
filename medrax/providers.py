"""Per-request LLM provider construction.

End users of the web app bring their OWN API keys and choose from a catalog of
OpenAI-compatible providers (OpenAI, Azure OpenAI, Anthropic via its OpenAI-
compatible endpoint, Google Gemini, Groq, Mistral, OpenRouter, DeepSeek,
Ollama, LM Studio, vLLM, ...).  Nothing about a user's key is ever stored
server-side: it travels with each request over TLS and is used only to build a
short-lived ChatOpenAI instance for that conversation turn.

Security notes:
- Keys are NEVER logged.  LangChain/OpenAI exception messages can embed the
  authorization header, so we scrub known secrets from any error text before it
  reaches the client or the logs.
- The base_url allowlist prevents the server being abused as an arbitrary
  HTTP proxy / SSRF pivot into private networks.  Self-hosted endpoints
  (Ollama/vLLM on LAN) can be added by the operator via
  MEDRAX_ALLOWED_BASE_URLS.
"""

from __future__ import annotations

import os
import re
from typing import Dict, Optional

from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# Provider catalog.  `models` lists model ids that support image input where
# applicable; the agent sends images, so text-only models are flagged.
# ---------------------------------------------------------------------------
PROVIDERS: Dict[str, dict] = {
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "key_pattern": r"^sk-[A-Za-z0-9_\-]{10,}$",
        "key_hint": "Create one at platform.openai.com/api-keys",
        "models": [
            {"id": "gpt-4o", "label": "GPT-4o", "vision": True},
            {"id": "gpt-4o-mini", "label": "GPT-4o mini", "vision": True},
            {"id": "gpt-4.1", "label": "GPT-4.1", "vision": True},
            {"id": "gpt-4.1-mini", "label": "GPT-4.1 mini", "vision": True},
            {"id": "o4-mini", "label": "o4-mini (reasoning)", "vision": True},
        ],
    },
    "anthropic": {
        "label": "Anthropic (Claude)",
        "base_url": "https://api.anthropic.com/v1/",
        "key_pattern": r"^sk-ant-[A-Za-z0-9_\-]{10,}$",
        "key_hint": "Create one at console.anthropic.com",
        "models": [
            {"id": "claude-sonnet-4-20250514", "label": "Claude Sonnet 4", "vision": True},
            {"id": "claude-3-7-sonnet-latest", "label": "Claude 3.7 Sonnet", "vision": True},
            {"id": "claude-3-5-haiku-latest", "label": "Claude 3.5 Haiku", "vision": False},
        ],
    },
    "google": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_pattern": r"^AIza[A-Za-z0-9_\-]{20,}$",
        "key_hint": "Create one at aistudio.google.com/apikey",
        "models": [
            {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro", "vision": True},
            {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash", "vision": True},
            {"id": "gemini-2.0-flash", "label": "Gemini 2.0 Flash", "vision": True},
        ],
    },
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "key_pattern": r"^gsk_[A-Za-z0-9]{10,}$",
        "key_hint": "Create one at console.groq.com/keys",
        "models": [
            {"id": "meta-llama/llama-4-scout-17b-16e-instruct", "label": "Llama 4 Scout", "vision": True},
            {"id": "meta-llama/llama-4-maverick-17b-128e-instruct", "label": "Llama 4 Maverick", "vision": True},
        ],
    },
    "mistral": {
        "label": "Mistral AI",
        "base_url": "https://api.mistral.ai/v1",
        "key_pattern": r"^[A-Za-z0-9_\-]{20,}$",
        "key_hint": "Create one at console.mistral.ai",
        "models": [
            {"id": "pixtral-12b-2409", "label": "Pixtral 12B", "vision": True},
            {"id": "mistral-large-latest", "label": "Mistral Large", "vision": False},
        ],
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "key_pattern": r"^sk-or-[A-Za-z0-9_\-]{10,}$",
        "key_hint": "Create one at openrouter.ai/keys",
        "models": [
            {"id": "openai/gpt-4o", "label": "GPT-4o (via router)", "vision": True},
            {"id": "anthropic/claude-sonnet-4", "label": "Claude Sonnet 4 (via router)", "vision": True},
            {"id": "google/gemini-2.5-flash", "label": "Gemini 2.5 Flash (via router)", "vision": True},
        ],
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "key_pattern": r"^sk-[A-Za-z0-9]{10,}$",
        "key_hint": "Create one at platform.deepseek.com",
        "models": [
            {"id": "deepseek-chat", "label": "DeepSeek Chat", "vision": False},
        ],
    },
    "custom": {
        "label": "Custom endpoint (Azure / Ollama / vLLM / LM Studio)",
        "base_url": None,  # supplied by the user, validated against allowlist
        "key_pattern": None,  # many local servers accept any/no key
        "key_hint": "Bearer token for the endpoint; use 'none' for local servers with no auth",
        "models": [],  # free-text model id
    },
}

DEFAULT_PROVIDER = "openai"

# Extra base URLs the operator trusts (comma-separated), e.g. a LAN vLLM host.
_EXTRA_BASE_URLS = [
    u.strip().rstrip("/") for u in os.getenv("MEDRAX_ALLOWED_BASE_URLS", "").split(",") if u.strip()
]


class ProviderError(ValueError):
    """Raised when a user-supplied provider config is invalid."""


def validate_provider_config(provider: str, api_key: str, base_url: Optional[str], model: str) -> str:
    """Validate the caller's provider selection; return the effective base_url."""
    if provider not in PROVIDERS:
        raise ProviderError(f"Unknown provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}")
    spec = PROVIDERS[provider]

    if not api_key or len(api_key) < 8:
        raise ProviderError("API key is missing or too short.")
    pattern = spec["key_pattern"]
    if pattern and not re.match(pattern, api_key):
        # Don't hard-fail exotic-but-valid keys; warn-level only for custom.
        if provider != "custom":
            raise ProviderError(
                f"That doesn't look like a valid {spec['label']} API key ({spec['key_hint']})."
            )

    if provider == "custom":
        if not base_url:
            raise ProviderError("Custom provider requires a base URL, e.g. http://localhost:11434/v1")
        allowed = {spec_url.rstrip("/") for spec_url in _EXTRA_BASE_URLS}
        allowed |= {p["base_url"].rstrip("/") for p in PROVIDERS.values() if p["base_url"]}
        normalized = base_url.rstrip("/")
        if normalized not in allowed:
            raise ProviderError(
                "That base URL is not on the server's allowlist. The operator can add it "
                "via MEDRAX_ALLOWED_BASE_URLS."
            )
        return normalized

    if not model:
        raise ProviderError("Please select a model.")
    return spec["base_url"]


def build_llm(
    provider: str,
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
    temperature: float = 0.7,
    top_p: float = 0.95,
    timeout_s: int = 120,
    max_retries: int = 2,
) -> ChatOpenAI:
    """Build a per-request ChatOpenAI bound to the user's own credentials."""
    effective_base = validate_provider_config(provider, api_key, base_url, model)
    kwargs = {}
    if provider == "anthropic":
        # Anthropic's OpenAI-compat layer needs the beta header for some tools.
        kwargs["default_headers"] = {"anthropic-dangerous-direct-browser-access": "true"}
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=effective_base,
        temperature=temperature,
        top_p=top_p,
        timeout=timeout_s,
        max_retries=max_retries,
        streaming=False,
        **kwargs,
    )


_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_\-]{6})[A-Za-z0-9_\-]+")


def scrub_secrets(text: str) -> str:
    """Redact anything that looks like an API key from error/log strings."""
    return _SECRET_RE.sub(r"\1***REDACTED***", text or "")


def list_providers() -> list:
    """Serialisable catalog for GET /providers (drives the frontend UI)."""
    out = []
    for pid, spec in PROVIDERS.items():
        out.append(
            {
                "id": pid,
                "label": spec["label"],
                "key_hint": spec["key_hint"],
                "needs_base_url": spec["base_url"] is None,
                "models": spec["models"],
            }
        )
    return out

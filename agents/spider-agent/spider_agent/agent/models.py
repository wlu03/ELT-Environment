"""Text-only ELT transports. Keep the solver's messages and budgets intact."""

import os
import time
from urllib.parse import urlsplit

import requests

# Select a destination by the existing model names. Credentials are read only
# for the selected provider. Never forward a key or workspace via a relay.
_CHAT = {
    "gpt": ("OPENAI_API_KEY", "https://api.openai.com/v1"),
    "o1": ("OPENAI_API_KEY", "https://api.openai.com/v1"),
    "mixtral": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com"),
    "accounts/fireworks/": ("FIREWORKS_API_KEY", "https://api.fireworks.ai/inference/v1"),
    "codellama/": ("TOGETHER_API_KEY", "https://api.together.ai/v1"),
    "mistralai/": ("TOGETHER_API_KEY", "https://api.together.ai/v1"),
    "gemini-": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai"),
}


def _key(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} before starting a live run")
    return value


def model_endpoint(model):
    if model.startswith("claude"):
        return "https://api.anthropic.com/v1/messages", {
            "x-api-key": _key("ANTHROPIC_API_KEY"),
            "anthropic-version": "2023-06-01",
        }
    if model.startswith("azure/") and model.split("/")[-1]:
        base = _key("AZURE_ENDPOINT").rstrip("/")
        url = urlsplit(base)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.path not in ("", "/openai/v1")
            or url.query
            or url.fragment
        ):
            raise ValueError("Set AZURE_ENDPOINT to the HTTPS resource endpoint")
        if not url.path:
            base += "/openai/v1"
        return base + "/chat/completions", {"api-key": _key("AZURE_API_KEY")}
    for prefix, (key, base) in _CHAT.items():
        if model.startswith(prefix):
            return base + "/chat/completions", {"Authorization": "Bearer " + _key(key)}
    raise ValueError("Unknown Spider model provider. See the Snowflake launcher README.")


def _body(payload):
    """Translate the transport envelope without editing the caller's history."""
    model = payload["model"]
    messages = []
    for message in payload["messages"]:
        parts = message["content"]
        if not isinstance(parts, str):
            if any(part["type"] != "text" for part in parts):
                raise ValueError("The ELT client accepts text observations only")
            parts = "".join(part["text"] for part in parts)
        messages.append({"role": message["role"], "content": parts})
    body = {**payload, "messages": messages}
    if model.startswith("claude"):
        if messages[0]["role"] == "system":
            body["system"] = messages.pop(0)["content"]
    elif model.startswith("azure/"):
        body["model"] = model.split("/")[-1]
    elif model.startswith("o1"):
        body["max_completion_tokens"] = body.pop("max_tokens")
        body.pop("temperature", None)
        body.pop("top_p", None)
    return body


# Preserve the legacy logger's estimates where available. They do not affect
# budgets, retries or results. Missing usage data cannot invalidate an answer.
_RATES = {
    # historical USD per million input, output, cached input, cache write tokens
    "gpt-4o": (2.5, 10, 1.25, 0),
    "gpt-4": (30, 60, 30, 0),
    "o1": (15, 60, 7.5, 0),
    "claude-3-5-sonnet-20241022": (3, 15, 0.3, 3.75),
    "claude-3-7-sonnet-20250219": (3, 15, 0.3, 3.75),
    "llama-v3p3-70b-instruct": (0.1, 0.1, 0, 0),
    "deepseek-r1": (3, 8, 0, 0),
    "llama-v3p1-405b-instruct": (3, 3, 0, 0),
    "qwen2p5-coder-32b-instruct": (0.9, 0.9, 0, 0),
}


def _estimate(model, usage):
    rates = _RATES.get(model.split("/")[-1])
    if not rates or not isinstance(usage, dict):
        return 0.0
    try:
        if model.startswith("claude"):
            counts = [
                usage.get(k, 0)
                for k in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                )
            ]
        else:
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            counts = [
                max(0, usage["prompt_tokens"] - cached),
                usage["completion_tokens"],
                cached,
                0,
            ]
        return sum(rate * count for rate, count in zip(rates, counts)) / 1_000_000
    except (KeyError, TypeError, AttributeError):
        return 0.0


def _answer(model, data):
    if model.startswith("claude"):
        if data.get("stop_reason") == "refusal":
            return False, "content_filter", 0.0
        text = "".join(item["text"] for item in data["content"] if item["type"] == "text")
    else:
        choice = data["choices"][0]
        if choice.get("finish_reason") == "content_filter" or choice["message"].get("refusal"):
            return False, "content_filter", 0.0
        text = choice["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        return False, "empty_response", 0.0
    return True, text, _estimate(model, data.get("usage"))


def call_llm(payload):
    """Retry transient failures only. Do not reword instructions on refusal."""
    model = payload["model"]
    url, headers = model_endpoint(model)
    body = _body(payload)
    for attempt in range(3):
        try:
            response = requests.post(
                url, headers=headers, json=body, timeout=(10, 180), allow_redirects=False
            )
        except (requests.ConnectionError, requests.Timeout):
            error = "transport_error"
        else:
            try:
                data = response.json()
            except ValueError:
                data = None
            if response.status_code == 200:
                try:
                    return _answer(model, data)
                except (AttributeError, KeyError, IndexError, TypeError):
                    return False, "invalid_response", 0.0
            # Keep error messages, request contents and credentials out of logs.
            detail = data.get("error") if isinstance(data, dict) else None
            code = detail.get("code") if isinstance(detail, dict) else None
            if code in ("content_filter", "context_length_exceeded"):
                return False, code, 0.0
            error = f"http_{response.status_code}"
            if response.status_code not in (408, 429, 500, 502, 503, 504, 529):
                break
        if attempt < 2:
            time.sleep(2**attempt)
    return False, error, 0.0

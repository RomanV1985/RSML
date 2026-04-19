import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from model import get_model
from ttl_response_cache import TtlResponseCache
from schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)

app = FastAPI(title="Mini ChatGPT API", version="1.0.0")

_STATIC_DIR = Path(__file__).resolve().parent / "static"

_cache_ttl = float(os.environ.get("CACHE_TTL_SECONDS", "120"))
_cache_max = int(os.environ.get("CACHE_MAX_KEYS", "50"))
_response_cache = TtlResponseCache(ttl_sec=_cache_ttl, max_keys=_cache_max)


def _resolved_model_name(requested: str) -> str:
    return os.environ.get("LOCAL_MODEL_NAME") or requested


def _cache_key(parts: dict) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def chat_ui() -> HTMLResponse:
    path = _STATIC_DIR / "chat_ui.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Не найден static/chat_ui.html")
    return HTMLResponse(path.read_text(encoding="utf-8"))


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
def create_chat_completion(
    request: ChatCompletionRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> ChatCompletionResponse:
    expected_api_key = os.environ.get("API_KEY")
    if not expected_api_key:
        raise HTTPException(
            status_code=500,
            detail="Переменная среды API_KEY не задана",
        )
    if not x_api_key or x_api_key != expected_api_key:
        raise HTTPException(status_code=401, detail="Некорректное значение переменной API_KEY")

    if request.stream:
        raise HTTPException(status_code=400, detail="stream=true пока не поддерживается")

    model = get_model(request.model)
    messages = [m.model_dump() for m in request.messages]
    resolved = _resolved_model_name(request.model)

    use_cache = request.temperature == 0.0 and _cache_ttl > 0
    if use_cache:
        ck = _cache_key(
            {
                "model": resolved,
                "messages": messages,
                "temperature": request.temperature,
                "top_p": request.top_p,
                "max_tokens": request.max_tokens,
                "stream": request.stream,
            }
        )
        cached_body = _response_cache.get(ck)
        if cached_body is not None:
            hit = ChatCompletionResponse.model_validate(cached_body)
            return hit.model_copy(
                update={
                    "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                    "created": int(time.time()),
                }
            )

    answer, usage_stats = model.generate(
        messages=messages,
        temperature=request.temperature,
        top_p=request.top_p,
        max_new_tokens=request.max_tokens,
    )

    assistant_message = ChatMessage(role="assistant", content=answer)
    resp = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        created=int(time.time()),
        model=model.model_name,
        choices=[ChatCompletionChoice(index=0, message=assistant_message, finish_reason="stop")],
        usage=Usage(
            prompt_tokens=usage_stats["prompt_tokens"],
            completion_tokens=usage_stats["completion_tokens"],
            total_tokens=usage_stats["total_tokens"],
        ),
    )
    if use_cache:
        _response_cache.set(ck, resp.model_dump())
    return resp

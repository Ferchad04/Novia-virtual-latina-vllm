"""Backend de Neto: sesiones, estado emocional y streaming SSE hacia vLLM.

Flujo de /api/chat:
  1. El motor de emociones (common/emotion.py) calcula el nuevo estado y se envía
     al navegador de inmediato (evento `state`), antes del primer token.
  2. Se arma el prompt con el estado PREVIO (igual que en entrenamiento) y se
     hace streaming contra vLLM (/v1/chat/completions).
  3. Se elimina la etiqueta [[estado:X]] del flujo visible y se mide si el
     modelo coincidió con el motor (métrica `tag_agreement` en /health).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.emotion import EmotionState, step  # noqa: E402
from common.persona import (  # noqa: E402
    STATE_TAG_PREFIX,
    build_system_prompt,
    format_tag,
    parse_leading_tag,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
LOG = logging.getLogger("neto.backend")
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = "neto"
    api_key: str = ""
    origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    history_char_budget: int = 5000   # ~1500 tokens de historial; el modelo se entrenó con 1024
    max_tokens: int = 320
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    session_ttl_s: int = 2 * 3600
    max_sessions: int = 200

    @classmethod
    def from_env(cls) -> "Settings":
        origins = os.environ.get("NETO_ORIGINS")
        return cls(
            vllm_base_url=os.environ.get("VLLM_BASE_URL", cls.vllm_base_url).rstrip("/"),
            model_name=os.environ.get("VLLM_MODEL", cls.model_name),
            api_key=os.environ.get("VLLM_API_KEY", ""),
            origins=tuple(o.strip() for o in origins.split(",") if o.strip()) if origins else cls.origins,
            temperature=float(os.environ.get("NETO_TEMPERATURE", cls.temperature)),
            max_tokens=int(os.environ.get("NETO_MAX_TOKENS", cls.max_tokens)),
        )


# --------------------------------------------------------------------------
# Sesiones
# --------------------------------------------------------------------------


@dataclass
class Session:
    id: str
    state: EmotionState = field(default_factory=EmotionState)
    messages: list[dict[str, str]] = field(default_factory=list)  # historial crudo, con etiquetas
    touched: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    def __init__(self, ttl_s: int, max_sessions: int) -> None:
        self._items: dict[str, Session] = {}
        self._ttl = ttl_s
        self._max = max_sessions

    def create(self) -> Session:
        self._purge()
        session = Session(id=secrets.token_urlsafe(18))
        self._items[session.id] = session
        return session

    def get(self, session_id: str) -> Session:
        if not SESSION_ID_RE.match(session_id):
            raise HTTPException(status_code=400, detail="session_id inválido")
        session = self._items.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Sesión no encontrada o expirada")
        session.touched = time.time()
        return session

    def _purge(self) -> None:
        now = time.time()
        for sid in [k for k, s in self._items.items() if now - s.touched > self._ttl and not s.lock.locked()]:
            del self._items[sid]
        while len(self._items) >= self._max:
            oldest = min(self._items.values(), key=lambda s: s.touched)
            del self._items[oldest.id]


# --------------------------------------------------------------------------
# Utilidades de streaming
# --------------------------------------------------------------------------


class TagStripper:
    """Quita la etiqueta inicial [[estado:X]] de un flujo de fragmentos de texto."""

    _MAX_TAG_LEN = 48

    def __init__(self) -> None:
        self._buffer = ""
        self._resolved = False
        self.tag: str | None = None

    def feed(self, chunk: str) -> str:
        if self._resolved:
            return chunk
        self._buffer += chunk
        probe = self._buffer.lstrip()
        if not probe:
            return ""
        if STATE_TAG_PREFIX.startswith(probe):
            return ""  # todavía podría ser el inicio de la etiqueta
        if probe.startswith(STATE_TAG_PREFIX):
            end = probe.find("]]")
            if end == -1:
                return self._release() if len(probe) > self._MAX_TAG_LEN else ""
            tag, rest = parse_leading_tag(probe)
            self.tag = tag
            self._resolved = True
            self._buffer = ""
            return rest if tag is not None else probe[end + 2:].lstrip()
        return self._release()

    def flush(self) -> str:
        return "" if self._resolved else self._release()

    def _release(self) -> str:
        self._resolved = True
        out, self._buffer = self._buffer, ""
        return out


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def parse_stream_line(line: str) -> tuple[str | None, bool]:
    """Devuelve (fragmento_de_texto | None, es_fin) para una línea SSE de vLLM."""
    if not line.startswith("data:"):
        return None, False
    payload = line[5:].strip()
    if payload == "[DONE]":
        return None, True
    try:
        choice = json.loads(payload)["choices"][0]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        return None, False
    text = (choice.get("delta") or {}).get("content")
    return (text if isinstance(text, str) and text else None), False


def trim_history(history: list[dict[str, str]], budget_chars: int) -> list[dict[str, str]]:
    """Descarta turnos antiguos (de a pares) conservando siempre el último mensaje del usuario."""
    kept = list(history)
    while len(kept) > 1 and sum(len(m["content"]) for m in kept) > budget_chars:
        del kept[: 2 if len(kept) > 2 else 1]
    return kept


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    session_id: str = Field(min_length=16, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings.from_env()
    app.state.settings = settings
    app.state.sessions = SessionStore(settings.session_ttl_s, settings.max_sessions)
    app.state.metrics = {"turns": 0, "tag_agree": 0, "tag_missing": 0}
    headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
    timeout = httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        app.state.http = client
        LOG.info("vLLM en %s, modelo=%s", settings.vllm_base_url, settings.model_name)
        yield


app = FastAPI(title="Neto backend", version="1.0.0", lifespan=lifespan)
_early = Settings.from_env()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_early.origins),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def _state_payload(state: EmotionState) -> dict[str, Any]:
    return {"emotion": state.emotion, "anger": state.anger}


def _display_messages(session: Session) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for message in session.messages:
        if message["role"] == "assistant":
            tag, text = parse_leading_tag(message["content"])
            out.append({"role": "assistant", "content": text, "emotion": tag or "neutral"})
        else:
            out.append({"role": "user", "content": message["content"], "emotion": ""})
    return out


@app.get("/health")
async def health() -> dict[str, Any]:
    settings: Settings = app.state.settings
    metrics: dict[str, int] = app.state.metrics
    vllm_ok = False
    detail = ""
    try:
        response = await app.state.http.get(f"{settings.vllm_base_url}/models", timeout=3.0)
        vllm_ok = response.status_code == 200
        detail = "" if vllm_ok else f"HTTP {response.status_code}"
    except httpx.HTTPError as exc:
        detail = type(exc).__name__
    turns = metrics["turns"]
    return {
        "backend": "ok",
        "vllm": "ok" if vllm_ok else "down",
        "detail": detail,
        "model": settings.model_name,
        "turns": turns,
        "tag_agreement": round(metrics["tag_agree"] / turns, 3) if turns else None,
        "tag_missing": metrics["tag_missing"],
    }


@app.post("/api/session")
async def create_session() -> dict[str, Any]:
    session = app.state.sessions.create()
    return {"session_id": session.id, "state": _state_payload(session.state)}


@app.get("/api/session/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    session: Session = app.state.sessions.get(session_id)
    return {
        "session_id": session.id,
        "state": _state_payload(session.state),
        "messages": _display_messages(session),
    }


@app.post("/api/session/{session_id}/reset")
async def reset_session(session_id: str) -> dict[str, Any]:
    session: Session = app.state.sessions.get(session_id)
    if session.lock.locked():
        raise HTTPException(status_code=409, detail="Hay una respuesta en curso")
    session.messages.clear()
    session.state = EmotionState()
    return {"session_id": session.id, "state": _state_payload(session.state)}


def _build_request_body(settings: Settings, previous: EmotionState, history: list[dict[str, str]]) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": build_system_prompt(previous.emotion)},
        *trim_history(history, settings.history_char_budget),
    ]
    return {
        "model": settings.model_name,
        "messages": messages,
        "stream": True,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "max_tokens": settings.max_tokens,
        "repetition_penalty": settings.repetition_penalty,
    }


async def _chat_events(session: Session, user_text: str) -> AsyncIterator[str]:
    settings: Settings = app.state.settings
    client: httpx.AsyncClient = app.state.http
    metrics: dict[str, int] = app.state.metrics

    async with session.lock:
        previous = session.state
        new_state = step(previous, user_text)
        yield sse("state", _state_payload(new_state))

        body = _build_request_body(
            settings, previous, [*session.messages, {"role": "user", "content": user_text}]
        )
        stripper = TagStripper()
        visible: list[str] = []
        finished = False
        try:
            async with client.stream("POST", f"{settings.vllm_base_url}/chat/completions", json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode("utf-8", errors="replace")[:400]
                    LOG.error("vLLM respondió %s: %s", response.status_code, detail)
                    yield sse("error", {"message": f"vLLM devolvió HTTP {response.status_code}. {detail}"})
                    return
                async for line in response.aiter_lines():
                    chunk, done = parse_stream_line(line)
                    if done:
                        break
                    if chunk is None:
                        continue
                    text = stripper.feed(chunk)
                    if text:
                        visible.append(text)
                        yield sse("token", {"text": text})
            tail = stripper.flush()
            if tail:
                visible.append(tail)
                yield sse("token", {"text": tail})
            finished = True
        except httpx.ConnectError:
            yield sse("error", {"message": f"No hay conexión con vLLM en {settings.vllm_base_url}. ¿Está corriendo serve/start_vllm.sh?"})
            return
        except httpx.TimeoutException:
            yield sse("error", {"message": "vLLM tardó demasiado en responder."})
            return
        except httpx.HTTPError as exc:
            LOG.exception("Error de red con vLLM")
            yield sse("error", {"message": f"Error de red con vLLM: {type(exc).__name__}"})
            return
        finally:
            answer = "".join(visible).strip()
            if answer:
                # Se guarda con la etiqueta del motor (no la del modelo) para que el historial
                # tenga siempre el mismo formato que vio el modelo en entrenamiento.
                session.messages.append({"role": "user", "content": user_text})
                session.messages.append({"role": "assistant", "content": f"{format_tag(new_state.emotion)} {answer}"})
                session.state = new_state
                metrics["turns"] += 1
                if stripper.tag is None:
                    metrics["tag_missing"] += 1
                elif stripper.tag == new_state.emotion:
                    metrics["tag_agree"] += 1

        agreed = stripper.tag == new_state.emotion
        yield sse("done", {
            "state": _state_payload(new_state),
            "model_tag": stripper.tag,
            "tag_agrees": agreed,
            "complete": finished,
        })


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    session: Session = app.state.sessions.get(request.session_id)
    if session.lock.locked():
        raise HTTPException(status_code=409, detail="Ya hay una respuesta en curso para esta sesión")
    return StreamingResponse(
        _chat_events(session, request.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


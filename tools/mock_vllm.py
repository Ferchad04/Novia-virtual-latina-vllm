#!/usr/bin/env python3
"""vLLM simulado: expone /v1/models y /v1/chat/completions (streaming) sin GPU.

Sirve para desarrollar y probar backend + frontend antes de tener el modelo
entrenado. Imita el contrato del modelo real: lee el estado previo del prompt de
sistema, aplica el motor de emociones y responde con la etiqueta [[estado:X]]
partida en varios fragmentos (para ejercitar el parser de streaming).

    uvicorn tools.mock_vllm:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.emotion import EmotionState, step  # noqa: E402
from common.persona import format_tag  # noqa: E402

app = FastAPI(title="mock-vllm")

REPLIES = {
    "enojado": "¡NO MANCHES! Esa palabra no. Me da un coraje que no te imaginas, mejor cambiemos de tema.",
    "molesto": "Todavía ando medio picado, pero va. Cuéntame, ¿qué andas jugando?",
    "calmado": "Ya respiré y estoy tranquilo. Todo en paz otra vez, ¿seguimos con lo nuestro?",
    "emocionado": "¡Uy, me prendiste! Ese tema es de mis favoritos, ¿cuál es tu parte preferida?",
    "neutral": "Pues mira, la neta me late la idea. ¿Y tú qué opinas?",
}
_PREV_RE = re.compile(r"Estado emocional previo: ([a-z]+)\.")


def _decide(messages: list[dict[str, Any]]) -> tuple[str, str]:
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    match = _PREV_RE.search(system)
    previous_emotion = match.group(1) if match else "neutral"
    # El mock no conoce el nivel de enojo previo: lo reconstruye con valores típicos.
    anger = {"enojado": 60, "molesto": 40}.get(previous_emotion, 0)
    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    state = step(EmotionState(previous_emotion, anger), last_user)  # type: ignore[arg-type]
    return state.emotion, REPLIES[state.emotion]


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": "neto", "object": "model"}]}


async def _stream(emotion: str, reply: str) -> AsyncIterator[str]:
    pieces = ["[[es", "tado:", emotion, "]] "] + [w + " " for w in reply.split()]
    for piece in pieces:
        chunk = {
            "id": "mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": "neto",
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        await asyncio.sleep(0.04)
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions", response_model=None)
async def completions(body: dict[str, Any]) -> StreamingResponse | JSONResponse:
    emotion, reply = _decide(body.get("messages", []))
    if body.get("stream"):
        return StreamingResponse(_stream(emotion, reply), media_type="text/event-stream")
    text = f"{format_tag(emotion)} {reply}"
    return JSONResponse({"choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]})

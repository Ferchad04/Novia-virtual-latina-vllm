"""Pruebas del núcleo (no requieren GPU ni red).

    pip install pytest httpx fastapi
    pytest -q tests/test_core.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import TagStripper, parse_stream_line, trim_history  # noqa: E402
from common.emotion import EmotionState, has_trigger, step  # noqa: E402
from common.persona import build_system_prompt, parse_leading_tag  # noqa: E402
from data.build_dataset import generate_synthetic  # noqa: E402


def run_dialogue(messages: list[str]) -> list[str]:
    state = EmotionState()
    out = []
    for text in messages:
        state = step(state, text)
        out.append(state.emotion)
    return out


def test_trigger_variants_and_near_misses() -> None:
    for word in ("pistiar", "Pistear", "PISTIAR", "pistiando", "pistiaaar", "vamos a pistiar hoy"):
        assert has_trigger(word), word
    for word in ("pistilo", "pistas", "pistachos", "pista de hielo", "el pisto"):
        assert not has_trigger(word), word


def test_anger_then_apology_then_calm_down() -> None:
    seq = run_dialogue(["hola", "vamos a pistiar", "Perdón, ya no lo digo", "¿viste One Piece?", "ok"])
    assert seq == ["neutral", "enojado", "calmado", "emocionado", "neutral"]


def test_insisting_escalates_and_recovers_slowly() -> None:
    seq = run_dialogue(["pistiar", "pistiar pistiar", "jajaja", "otra cosa", "otra cosa más", "ya"])
    assert seq[:2] == ["enojado", "enojado"]
    assert seq[2] in ("enojado", "molesto")
    assert seq[-1] in ("calmado", "neutral")
    assert "calmado" in seq


def test_tag_stripper_handles_fragmented_tag() -> None:
    stripper = TagStripper()
    pieces = ["[[es", "tado:", "enojado", "]] ", "¡No ", "manches!"]
    text = "".join(stripper.feed(p) for p in pieces) + stripper.flush()
    assert stripper.tag == "enojado"
    assert text == "¡No manches!"


def test_tag_stripper_without_tag_and_unknown_tag() -> None:
    plain = TagStripper()
    assert plain.feed("Hola ") + plain.feed("qué onda") + plain.flush() == "Hola qué onda"
    assert plain.tag is None
    unknown = TagStripper()
    out = unknown.feed("[[estado:furioso]] Hola") + unknown.flush()
    assert out == "Hola" and unknown.tag is None


def test_parse_stream_line() -> None:
    line = 'data: {"choices":[{"delta":{"content":"hola"}}]}'
    assert parse_stream_line(line) == ("hola", False)
    assert parse_stream_line("data: [DONE]") == (None, True)
    assert parse_stream_line("data: {roto") == (None, False)
    assert parse_stream_line(": keep-alive") == (None, False)


def test_trim_history_keeps_alternation_and_last_message() -> None:
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 400} for i in range(9)]
    trimmed = trim_history(history, budget_chars=1300)
    assert trimmed[0]["role"] == "user" and trimmed[-1] == history[-1]
    assert sum(len(m["content"]) for m in trimmed) <= 1300 or len(trimmed) == 1


def test_synthetic_dataset_labels_match_engine() -> None:
    samples = generate_synthetic(random.Random(1), 400)
    assert len(samples) == 400
    prev_re = re.compile(r"Estado emocional previo: ([a-z]+)\.")
    for sample in samples:
        system, *rest = sample.messages
        assert system["role"] == "system" and rest[-1]["role"] == "assistant"
        previous, _ = prev_re.search(system["content"]).group(1), None  # type: ignore[union-attr]
        # Reconstruye el estado completo reproduciendo los turnos del usuario de la muestra.
        state = EmotionState()
        for message in rest[:-1]:
            if message["role"] == "user":
                state = step(state, message["content"])
        tag, body = parse_leading_tag(rest[-1]["content"])
        assert tag == state.emotion, (tag, state, rest[-2]["content"])
        assert body and "[[" not in body
        assert build_system_prompt(previous)
    triggers = [s for s in samples if s.source == "synthetic:trigger"]
    assert triggers and all(parse_leading_tag(s.messages[-1]["content"])[0] == "enojado" for s in triggers)


def test_backend_end_to_end_with_mock_vllm() -> None:
    """Backend real + vLLM simulado en el mismo proceso (httpx ASGI transport)."""
    import asyncio

    import httpx

    from backend import app as backend_app
    from tools import mock_vllm

    async def scenario() -> None:
        mock_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_vllm.app), base_url="http://mock")
        async with backend_app.lifespan(backend_app.app):
            backend_app.app.state.http = mock_client
            backend_app.app.state.settings = backend_app.Settings(vllm_base_url="http://mock/v1")
            api = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend_app.app), base_url="http://api")
            sid = (await api.post("/api/session")).json()["session_id"]

            async def say(text: str) -> tuple[list[str], str, dict]:
                states: list[str] = []
                tokens: list[str] = []
                done: dict = {}
                async with api.stream("POST", "/api/chat", json={"session_id": sid, "message": text}) as r:
                    assert r.status_code == 200
                    event = ""
                    async for line in r.aiter_lines():
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            data = json.loads(line[5:])
                            if event == "state":
                                states.append(data["emotion"])
                            elif event == "token":
                                tokens.append(data["text"])
                            elif event == "done":
                                done = data
                return states, "".join(tokens), done

            states, text, done = await say("¿vamos a pistiar?")
            assert states == ["enojado"] and "[[" not in text and done["tag_agrees"] is True
            states, text, _ = await say("Perdón, ya no lo digo")
            assert states == ["calmado"]
            hist = (await api.get(f"/api/session/{sid}")).json()
            assert [m["role"] for m in hist["messages"]] == ["user", "assistant"] * 2
            assert hist["messages"][1]["emotion"] == "enojado"
            assert (await api.post("/api/chat", json={"session_id": "x" * 20, "message": "hola"})).status_code == 404
            assert (await api.post("/api/chat", json={"session_id": sid, "message": "  "})).status_code == 422

    asyncio.run(scenario())


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))

#!/usr/bin/env python3
"""Aumento opcional: parafrasea respuestas sintéticas con el modelo BASE servido en vLLM.

Los datos por plantilla tienen poca variedad. Este script reescribe una fracción
de las respuestas con otras palabras, conservando el estado emocional, y
descarta cualquier reescritura que no pase validaciones sencillas.

Requiere el servidor vLLM levantado con el modelo base (otra terminal):
    MODE=base SERVED_NAME=neto-base ./serve/start_vllm.sh

Uso:
    python data/augment_with_llm.py --in data/out/train.jsonl --out data/out/train_aug.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.persona import format_tag, parse_leading_tag  # noqa: E402

LOG = logging.getLogger("augment")

EDITOR_SYSTEM = (
    "Eres un editor de diálogos. Reescribe la respuesta del personaje Neto (joven mexicano, "
    "gamer y fan del anime) con otras palabras, conservando el mismo significado, el mismo "
    "estado emocional ({emocion}) y una longitud de 1 a 4 oraciones. Usa slang mexicano "
    "natural, con groserías fuertes. Responde SOLO con el texto reescrito, sin comillas ni "
    "explicaciones."
)
SKIP_SOURCES = {"synthetic:canned"}  # respuestas factuales: no se reescriben


def is_valid(text: str, emotion: str) -> bool:
    if not 20 <= len(text) <= 420 or text.count("\n") > 2:
        return False
    if re.search(r"[A-Za-z]{4,}", text) and not re.search(r"[áéíóúñ¿¡]|\b(el|la|que|de|y)\b", text.lower()):
        return False  # probable respuesta en inglés
    if text.lower().startswith(("neto:", "reescritura", "respuesta")):
        return False
    if emotion == "enojado" and "!" not in text:
        return False
    return True


async def paraphrase(
    client: httpx.AsyncClient, base_url: str, model: str, record: dict[str, Any], temperature: float
) -> dict[str, Any]:
    messages = record["messages"]
    emotion, original = parse_leading_tag(messages[-1]["content"])
    if emotion is None:
        return record
    last_user = messages[-2]["content"]
    body = {
        "model": model,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": 200,
        "messages": [
            {"role": "system", "content": EDITOR_SYSTEM.format(emocion=emotion)},
            {"role": "user", "content": f"Mensaje del usuario: {last_user}\n\nRespuesta original de Neto: {original}"},
        ],
    }
    try:
        response = await client.post(f"{base_url}/chat/completions", json=body)
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip().strip('"«»')
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        LOG.debug("Paráfrasis fallida: %s", exc)
        return record
    if not is_valid(text, emotion):
        return record
    updated = dict(record)
    updated["messages"] = [*messages[:-1], {"role": "assistant", "content": f"{format_tag(emotion)} {text}"}]
    updated["source"] = record["source"] + "+para"
    return updated


async def run(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    targets = [
        i for i, r in enumerate(records)
        if r["source"].startswith("synthetic:") and r["source"] not in SKIP_SOURCES and rng.random() < args.fraction
    ]
    LOG.info("Reescribiendo %d de %d registros", len(targets), len(records))

    semaphore = asyncio.Semaphore(args.concurrency)
    timeout = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=10.0)
    changed = 0
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            (await client.get(f"{args.base_url}/models")).raise_for_status()
        except httpx.HTTPError as exc:
            LOG.error("No hay servidor vLLM en %s (%s). Levántalo con MODE=base.", args.base_url, exc)
            return 2

        async def work(index: int) -> None:
            nonlocal changed
            async with semaphore:
                new = await paraphrase(client, args.base_url, args.model, records[index], args.temperature)
            if new is not records[index]:
                records[index] = new
                changed += 1

        await asyncio.gather(*(work(i) for i in targets))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    LOG.info("Escrito %s (%d reescrituras válidas de %d intentos)", args.output, changed, len(targets))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="input", type=Path, required=True)
    parser.add_argument("--out", dest="output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="neto-base")
    parser.add_argument("--fraction", type=float, default=0.4)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 0.0 < args.fraction <= 1.0:
        parser.error("--fraction debe estar en (0, 1]")
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(asyncio.run(run(parse_args())))

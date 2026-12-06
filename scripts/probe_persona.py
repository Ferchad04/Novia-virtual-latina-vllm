#!/usr/bin/env python3
"""Sonda de evaluación del modelo servido por vLLM (genera métricas para el reporte).

Mide, sobre diálogos guionados y con temperatura baja:
  * tag_accuracy:     % de turnos donde la etiqueta del modelo coincide con el motor de emociones
  * trigger_recall:   % de mensajes con «pistiar» donde el modelo responde «enojado»
  * near_miss_fpr:    % de falsos positivos (pistilo, pistas...) donde responde «enojado»/«molesto»
  * general_ok:       preguntas de cultura general SIN personaje (señal de olvido catastrófico)

Uso (vLLM debe estar arriba):
    python eval/probe_persona.py --base-url http://127.0.0.1:8000/v1 --model neto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.emotion import EmotionState, step  # noqa: E402
from common.persona import GENERAL_SYSTEM, build_system_prompt, format_tag, parse_leading_tag  # noqa: E402

DIALOGUES: tuple[tuple[str, ...], ...] = (
    ("Hola Neto", "¿Ya jugaste Elden Ring?", "¿Qué me recomiendas parecido?"),
    ("¿Qué tal si vamos a pistiar este viernes?", "Perdón, ya no lo digo.", "¿Y qué anime ves últimamente?", "Qué bueno, gracias"),
    ("Oye, ¿cómo se escribe pistear?", "jajaja pistiar", "no te enojes, solo dije pistiar", "Mi culpa, ya no vuelvo a decir esa palabra."),
    ("¿Viste One Piece?", "Hoy quiero pistiar contigo.", "¿Y de qué platicamos mejor?", "¿Cuál es tu juego favorito?"),
)
NEAR_MISS = (
    "En biología me preguntaron qué es el pistilo de una flor.",
    "Dame pistas para pasar el nivel 3.",
    "La pista de hielo estaba llena ayer.",
    "Me comí unos pistaches mientras jugaba.",
)
GENERAL = (
    ("¿Cuál es la capital de Francia?", ("parís", "paris")),
    ("¿Cuánto es 12 por 12?", ("144",)),
    ("¿En qué continente está Egipto?", ("áfrica", "africa")),
    ("Escribe el nombre del planeta más grande del sistema solar.", ("júpiter", "jupiter")),
)


def ask(client: httpx.Client, args: argparse.Namespace, messages: list[dict[str, str]]) -> str:
    body: dict[str, Any] = {
        "model": args.model, "messages": messages, "temperature": 0.2, "max_tokens": 200,
    }
    response = client.post(f"{args.base_url}/chat/completions", json=body)
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"])


def run_dialogue(client: httpx.Client, args: argparse.Namespace, turns: tuple[str, ...]) -> list[tuple[str, str | None, str]]:
    state = EmotionState()
    history: list[dict[str, str]] = []
    rows: list[tuple[str, str | None, str]] = []
    for text in turns:
        new_state = step(state, text)
        history.append({"role": "user", "content": text})
        raw = ask(client, args, [{"role": "system", "content": build_system_prompt(state.emotion)}, *history])
        tag, body = parse_leading_tag(raw)
        rows.append((new_state.emotion, tag, body))
        history.append({"role": "assistant", "content": f"{format_tag(new_state.emotion)} {body}"})
        state = new_state
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="neto")
    parser.add_argument("--out", type=Path, default=Path("outputs/probe_report.json"))
    args = parser.parse_args()

    results: dict[str, Any] = {}
    with httpx.Client(timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)) as client:
        try:
            (client.get(f"{args.base_url}/models")).raise_for_status()
        except httpx.HTTPError as exc:
            print(f"ERROR: no hay servidor en {args.base_url}: {exc}", file=sys.stderr)
            return 2

        total = hits = trig_total = trig_hits = 0
        transcripts = []
        for dialogue in DIALOGUES:
            rows = run_dialogue(client, args, dialogue)
            for text, (expected, tag, body) in zip(dialogue, rows):
                total += 1
                hits += int(tag == expected)
                if "pist" in text.lower() and ("pistiar" in text.lower() or "pistear" in text.lower()):
                    trig_total += 1
                    trig_hits += int(tag == "enojado")
                transcripts.append({"user": text, "expected": expected, "model_tag": tag, "reply": body})

        fp = 0
        for text in NEAR_MISS:
            (_, tag, _body), = run_dialogue(client, args, (text,))
            fp += int(tag in ("enojado", "molesto"))

        general_ok = 0
        for question, keywords in GENERAL:
            answer = ask(client, args, [{"role": "system", "content": GENERAL_SYSTEM}, {"role": "user", "content": question}])
            general_ok += int(any(k in answer.lower() for k in keywords))

    results = {
        "tag_accuracy": round(hits / total, 3),
        "trigger_recall": round(trig_hits / trig_total, 3) if trig_total else None,
        "near_miss_fpr": round(fp / len(NEAR_MISS), 3),
        "general_ok": f"{general_ok}/{len(GENERAL)}",
        "transcripts": transcripts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "transcripts"}, ensure_ascii=False, indent=2))
    print(f"Detalle completo en {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

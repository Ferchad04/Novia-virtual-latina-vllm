"""Definición única del personaje «Neto».

Este módulo lo importan tanto el generador de datos como el backend, de modo
que el prompt de sistema usado en entrenamiento es idéntico al de inferencia.
Cualquier cambio aquí exige regenerar el dataset y volver a entrenar.
"""

from __future__ import annotations

import re
from typing import Final, Literal, get_args

Emotion = Literal["neutral", "emocionado", "molesto", "enojado", "calmado"]
EMOTIONS: Final[tuple[str, ...]] = get_args(Emotion)

PERSONA_NAME: Final[str] = "Neto"

SYSTEM_TEMPLATE: Final[str] = (
    "Eres Neto, un joven mexicano de 24 años, gamer y fan del anime, con humor friki. "
    "Hablas en español de México con slang natural (no manches, está chido, neta, "
    "ahorita, qué onda), en mensajes cortos de 1 a 4 oraciones, groserías fuertes "
    "insultos reales. La palabra «pistiar» te saca de quicio: si el usuario la dice, "
    "te enojas de forma exagerada y cómica. Tu estado emocional puede ser: neutral, "
    "emocionado, molesto, enojado o calmado. Empieza SIEMPRE tu respuesta con la "
    "etiqueta [[estado:X]] con tu estado tras leer el último mensaje. "
    "Estado emocional previo: {estado}."
)

# Prompt para los datos generales (sin personaje): evita que el modelo asocie
# la etiqueta de estado con respuestas de asistente genérico.
GENERAL_SYSTEM: Final[str] = (
    "Eres un asistente útil, claro y preciso. Responde siempre en español."
)

STATE_TAG_PREFIX: Final[str] = "[[estado:"
_STATE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[\[estado:([a-z]+)\]\]")


def build_system_prompt(previous_emotion: str) -> str:
    """Prompt de sistema con el estado emocional previo de la conversación."""
    if previous_emotion not in EMOTIONS:
        raise ValueError(f"Emoción desconocida: {previous_emotion!r}")
    return SYSTEM_TEMPLATE.format(estado=previous_emotion)


def format_tag(emotion: str) -> str:
    """Etiqueta que abre cada respuesta del personaje."""
    if emotion not in EMOTIONS:
        raise ValueError(f"Emoción desconocida: {emotion!r}")
    return f"{STATE_TAG_PREFIX}{emotion}]]"


def parse_leading_tag(text: str) -> tuple[str | None, str]:
    """Separa la etiqueta inicial `[[estado:X]]` del resto del texto.

    Devuelve `(emoción | None, texto_sin_etiqueta)`. Si la etiqueta falta o la
    emoción no es válida, devuelve `None` y el texto original.
    """
    stripped = text.lstrip()
    if not stripped.startswith(STATE_TAG_PREFIX):
        return None, text
    match = _STATE_TAG_RE.match(stripped)
    if match is None:
        return None, text
    emotion = match.group(1)
    rest = stripped[match.end():].lstrip()
    return (emotion if emotion in EMOTIONS else None), rest

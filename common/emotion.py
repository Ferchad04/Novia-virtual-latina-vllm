"""Motor determinista de estados emocionales.

Es la fuente de verdad de las transiciones:
  * el generador de datos lo usa para etiquetar cada respuesta sintética;
  * el backend lo usa para decidir el estado antes de llamar al modelo.
Así el modelo aprende exactamente la dinámica que el backend hace cumplir.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Final

from .persona import Emotion

ENRAGED: Final[int] = 60        # anger >= 60  -> enojado
ANNOYED: Final[int] = 25        # 25 <= anger < 60 -> molesto
TRIGGER_JUMP: Final[int] = 60   # primer disparador: sube directo a «enojado»
REPEAT_JUMP: Final[int] = 25    # disparador repetido mientras ya está enojado
APOLOGY_RELIEF: Final[int] = 45
NATURAL_DECAY: Final[int] = 20

# «pistiar» y sus variantes (pistear, pistiando, pisteo...). No coincide con
# «pistilo», «pistas» ni «pistacho».
_TRIGGER_RE: Final[re.Pattern[str]] = re.compile(
    r"\bpist[ie](?:a+r+|ando|ado|ada|as?|an|amos|emos|iemos|es?|en|o)\b"
)

_APOLOGY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:perdon|perdona|perdoname|perdonen|disculpa|disculpame|disculpen|"
    r"lo siento|sorry|mi culpa|ya no (?:lo )?(?:digo|vuelvo|hago|repito)|"
    r"no volvera a pasar|no lo vuelvo a decir)\b"
)

_HYPE_TERMS: Final[tuple[str, ...]] = (
    "zelda", "elden ring", "minecraft", "valorant", "genshin", "mario kart",
    "pokemon", "hollow knight", "dark souls", "smash", "league of legends",
    "one piece", "naruto", "dragon ball", "goku", "jujutsu", "gojo",
    "evangelion", "attack on titan", "chainsaw man", "frieren", "death note",
    "fullmetal", "caballeros del zodiaco", "lucha libre", "anime", "manga",
    "videojuego", "videojuegos", "gamer", "torneo", "jefe final", "speedrun",
    "luffy", "jugar", "maraton",
)
_HYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in _HYPE_TERMS) + r")\b"
)


def normalize(text: str) -> str:
    """Minúsculas y sin acentos, para comparar de forma robusta."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def has_trigger(text: str) -> bool:
    return _TRIGGER_RE.search(normalize(text)) is not None


@dataclass(frozen=True)
class EmotionState:
    emotion: Emotion = "neutral"
    anger: int = 0  # 0..100


def step(state: EmotionState, user_text: str) -> EmotionState:
    """Calcula el estado tras leer `user_text` partiendo de `state`."""
    text = normalize(user_text)

    if _TRIGGER_RE.search(text):
        jump = TRIGGER_JUMP if state.anger < ENRAGED else REPEAT_JUMP
        anger = min(100, state.anger + jump)
    else:
        relief = APOLOGY_RELIEF if _APOLOGY_RE.search(text) else NATURAL_DECAY
        anger = max(0, state.anger - relief)

    emotion: Emotion
    if anger >= ENRAGED:
        emotion = "enojado"
    elif anger >= ANNOYED:
        emotion = "molesto"
    elif state.emotion in ("enojado", "molesto"):
        emotion = "calmado"  # un turno de transición antes de volver a la normalidad
    else:
        emotion = "emocionado" if _HYPE_RE.search(text) else "neutral"

    return EmotionState(emotion=emotion, anger=anger)

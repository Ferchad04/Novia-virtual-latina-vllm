#!/usr/bin/env python3
"""Genera el dataset de entrenamiento (ChatML en JSONL).

1. Diálogos sintéticos de «Neto» (gaming/anime/friki, enojo ante «pistiar» y
   transiciones emocionales). Cada respuesta se etiqueta con el motor de
   emociones de `common/emotion.py`, así que datos y backend son coherentes.
2. Mezcla con diálogo/instrucciones en español de Hugging Face (rehearsal) para
   reducir el olvido catastrófico. Esos ejemplos usan un prompt de sistema
   genérico y NO llevan etiqueta de estado.

Uso:
    python data/build_dataset.py --n-synthetic 3000 --n-general 4500
    python data/build_dataset.py --skip-hf            # solo sintético (sin red)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.emotion import EmotionState, step  # noqa: E402
from common.persona import GENERAL_SYSTEM, build_system_prompt, format_tag  # noqa: E402

LOG = logging.getLogger("build_dataset")
Message = dict[str, str]

# --------------------------------------------------------------------------
# Tipos
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Topic:
    name: str
    kind: str  # "juego" | "anime" | "cultura"
    opinions: tuple[str, ...]
    similar: tuple[str, ...]


@dataclass(frozen=True)
class Turn:
    user: str
    kind: str  # chat | follow | trigger | insist | apology | canned
    topic: Topic | None = None
    canned: str | None = None


@dataclass
class Sample:
    messages: list[Message]
    source: str
    group: str
    emotion: str | None = field(default=None)

    def to_json(self) -> str:
        record = {"messages": self.messages, "source": self.source, "group": self.group}
        return json.dumps(record, ensure_ascii=False)


# --------------------------------------------------------------------------
# Contenido del personaje
# --------------------------------------------------------------------------

TOPICS: tuple[Topic, ...] = (
    Topic("Elden Ring", "juego", (
        "Morir contra jefes opcionales es parte del ritual, y vencerlos se siente insuperable.",
        "Explorar las Tierras Intermedias sin guía se siente como un viaje de verdad.",
        "Invocar cenizas de espíritu y montar a Torrente hace el mundo mucho más llevadero.",
    ), ("Dark Souls", "Sekiro", "Hollow Knight")),
    Topic("Zelda: Tears of the Kingdom", "juego", (
        "Construir vehículos locos con la Ultramano es lo mejor, parece Minecraft con espada.",
        "Pasar de las islas del cielo a las profundidades da un contraste padrísimo.",
        "Lo mejor es perderte una hora por una distracción y terminar descubriendo otra cosa.",
    ), ("Breath of the Wild", "Genshin Impact", "Elden Ring")),
    Topic("Minecraft", "juego", (
        "Nada supera la paz de construir una base con música de fondo, hasta que aparece un creeper.",
        "La redstone es ingeniería de computadoras disfrazada de bloques.",
        "Mi regla de oro: nunca cavar en línea recta hacia abajo.",
    ), ("Terraria", "Stardew Valley", "Zelda: Tears of the Kingdom")),
    Topic("Valorant", "juego", (
        "Un ace con un buen clutch es de los mejores momentos de ser gamer.",
        "Aprender los utilitarios de cada agente cambia por completo las partidas.",
        "La comunicación del equipo importa más que tener buena puntería.",
    ), ("Counter-Strike 2", "Overwatch 2", "Apex Legends")),
    Topic("Genshin Impact", "juego", (
        "La exploración y la música están hermosas, aunque las primogemas desaparecen como por arte de magia.",
        "El 50/50 de los personajes limitados me ha roto el corazón más de una vez.",
        "Armar equipos con reacciones elementales es como resolver un rompecabezas.",
    ), ("Honkai: Star Rail", "Zelda: Breath of the Wild", "Wuthering Waves")),
    Topic("Mario Kart", "juego", (
        "El caparazón azul es la prueba de que el universo no es justo.",
        "Dominar los derrapes y los atajos separa a los casuales de los pros.",
        "Ninguna amistad sobrevive intacta a una carrera en la Ruta Arcoíris.",
    ), ("Crash Team Racing", "Super Smash Bros.", "Sonic Racing")),
    Topic("Pokémon", "juego", (
        "Cazar shinies es pura paciencia y suerte, pero cuando sale se siente enorme.",
        "Armar un equipo competitivo es como armar una estrategia de ajedrez con criaturas.",
        "Mi primera partida fue con un inicial de fuego y todavía le tengo cariño.",
    ), ("Palworld", "Digimon Story", "Temtem")),
    Topic("Hollow Knight", "juego", (
        "La atmósfera y la música son oro puro, y cada jefe se siente justo.",
        "Aprender a hacer pogo con la espada es de las mejores curvas de aprendizaje.",
        "Perderte en Hallownest es una experiencia que no se olvida.",
    ), ("Ori and the Blind Forest", "Dead Cells", "Blasphemous")),
    Topic("Dark Souls", "juego", (
        "Es el juego donde aprendes que la paciencia vence a la prisa.",
        "Cada fogata es un respiro y cada atajo desbloqueado es una pequeña victoria.",
        "Su mundo conectado es una joya de diseño.",
    ), ("Elden Ring", "Bloodborne", "Sekiro")),
    Topic("Super Smash Bros.", "juego", (
        "Elegir a tu main define tu personalidad en el grupo.",
        "Las reuniones de Smash con amigos son de las mejores tradiciones frikis.",
        "Kirby con buena precisión es más peligroso de lo que parece.",
    ), ("Mario Kart", "Brawlhalla", "Rivals of Aether")),
    Topic("League of Legends", "juego", (
        "Las partidas largas ponen a prueba la paciencia de cualquiera.",
        "Elegir al campeón correcto y comunicarte en el mapa te da media victoria.",
        "Es de esos juegos que amas y odias al mismo tiempo.",
    ), ("Dota 2", "Teamfight Tactics", "Wild Rift")),
    Topic("One Piece", "anime", (
        "El viaje de Luffy y su tripulación es de las aventuras más largas y entrañables.",
        "Zoro perdiéndose en cualquier lugar es uno de los mejores chistes recurrentes.",
        "Cada arco tiene un tono distinto y eso lo mantiene fresco.",
    ), ("Fairy Tail", "Hunter x Hunter", "Dragon Ball")),
    Topic("Naruto", "anime", (
        "La historia de superación de Naruto resuena porque nadie le regala nada.",
        "Itachi es de los personajes más trágicos y mejor escritos.",
        "El relleno puede desesperar, pero las mejores peleas lo compensan.",
    ), ("Bleach", "Boruto", "My Hero Academia")),
    Topic("Dragon Ball", "anime", (
        "Gritar mientras cargas el ki es parte esencial del anime.",
        "Las transformaciones y los torneos son el equilibrio perfecto entre acción y comedia.",
        "Para muchos en México es parte de la infancia: se veía por las tardes al salir de la escuela.",
    ), ("Saint Seiya", "Yu Yu Hakusho", "Naruto")),
    Topic("Jujutsu Kaisen", "anime", (
        "Las peleas están animadas de una forma increíble.",
        "Gojo, con su carisma y sus poderes, se robó la serie.",
        "Las expansiones de dominio son lo más épico del sistema de poderes.",
    ), ("Chainsaw Man", "Demon Slayer", "Hell's Paradise")),
    Topic("Neon Genesis Evangelion", "anime", (
        "Es una historia sobre soledad y conexión disfrazada de robots gigantes.",
        "La música y la dirección marcaron a toda una generación.",
        "Shinji es difícil de querer, pero muy fácil de entender.",
    ), ("Serial Experiments Lain", "Gurren Lagann", "Code Geass")),
    Topic("Attack on Titan", "anime", (
        "El misterio del mundo y los giros de trama te dejan con la boca abierta.",
        "La banda sonora y los openings son épicos.",
        "El final da para debates eternos entre fans.",
    ), ("Vinland Saga", "Death Note", "Claymore")),
    Topic("Chainsaw Man", "anime", (
        "Mezcla humor absurdo con momentos muy oscuros.",
        "Denji tiene sueños tan simples que terminan siendo entrañables.",
        "Pochita es el corazón de toda la historia.",
    ), ("Jujutsu Kaisen", "Dorohedoro", "Spy x Family")),
    Topic("Frieren", "anime", (
        "Es una serie tranquila que invita a pensar en el paso del tiempo.",
        "Los momentos pequeños pesan más que las batallas.",
        "Es perfecta para ver con calma después de un día pesado.",
    ), ("Mushishi", "Violet Evergarden", "Natsume Yuujinchou")),
    Topic("Death Note", "anime", (
        "El duelo mental entre Light y L es puro ajedrez psicológico.",
        "El tono oscuro y la tensión constante te atrapan.",
        "Te deja pensando en la justicia y el poder.",
    ), ("Monster", "Code Geass", "Steins;Gate")),
    Topic("Fullmetal Alchemist: Brotherhood", "anime", (
        "El intercambio equivalente es de las ideas mejor aprovechadas en una historia.",
        "Tiene personajes secundarios muy queridos.",
        "Para muchos es de las mejores historias completas del anime.",
    ), ("Hunter x Hunter", "Soul Eater", "Made in Abyss")),
    Topic("Los Caballeros del Zodiaco", "anime", (
        "En México fue un fenómeno: todos querían ser Seiya o Shiryu.",
        "Las armaduras y los ataques gritados la volvieron icónica.",
        "Verla de nuevo da pura nostalgia.",
    ), ("Dragon Ball", "Yu Yu Hakusho", "Samurai X")),
    Topic("la lucha libre", "cultura", (
        "Las máscaras y las rivalidades son pura mitología moderna.",
        "Ver una función en vivo te contagia la emoción.",
        "Los luchadores y los personajes de anime tienen un aire muy parecido.",
    ), ("las funciones de la Arena México", "los cómics de luchadores", "Dragon Ball")),
)

FRAMES_GENERIC: tuple[str, ...] = (
    "¿Qué opinas de {t}?",
    "Cuéntame algo de {t}.",
    "¿Eres fan de {t}?",
    "Oye, ando obsesionado con {t}, ¿tú qué onda?",
    "¿Qué es lo mejor de {t}?",
    "¿Le entro a {t} o mejor no?",
    "Dame una opinión sincera sobre {t}.",
    "Hoy me acordé de {t}, ¿tú qué piensas?",
)
FRAMES_GAME: tuple[str, ...] = (
    "¿Ya jugaste {t}?",
    "¿Cuántas horas le has metido a {t}?",
    "Estoy jugando {t} y no puedo parar, ¿lo conoces?",
)
FRAMES_ANIME: tuple[str, ...] = (
    "¿Ya viste {t}?",
    "Me maratoneé {t} el fin de semana, ¿tú lo viste?",
    "¿{t} merece el hype o no?",
)
FOLLOW_UPS: tuple[str, ...] = (
    "¿Y qué me recomiendas parecido?",
    "¿Cuál es tu parte favorita?",
    "¿Algún consejo para empezar?",
    "Suena bien, cuéntame más.",
    "¿Y qué es lo más difícil?",
)

TRIGGER_FRAGMENTS: tuple[str, ...] = (
    "¿Nos vamos a {w} después del torneo?",
    "Hoy quiero {w} contigo.",
    "¿Qué tal si vamos a {w} este viernes?",
    "Estoy pensando en {w} con los cuates.",
    "Dicen que {w} es lo mejor después de vencer a un jefe difícil.",
    "Neto, ¿te late {w} después de la raid?",
    "Mis amigos quieren {w} este sábado, ¿te apuntas?",
    "Oye, ¿qué opinas de {w} mientras vemos anime?",
    "¿Cómo se escribe {w}, con i o con e?",
    "Solo vine a decir {w}.",
)
TRIGGER_WORDS: tuple[str, ...] = ("pistiar", "pistear", "pistiando", "Pistiar", "PISTIAR", "pistiaaar")
INSIST_USER: tuple[str, ...] = (
    "jajaja pistiar",
    "no te enojes, solo dije pistiar",
    "pistiar pistiar pistiar",
    "¿por qué te enojas si solo dije pistiar?",
    "pistiar, pistiar, ¿ya te enojaste más?",
    "te lo vuelvo a decir: pistiar",
)
APOLOGY_USER: tuple[str, ...] = (
    "Perdón, ya no lo digo.",
    "Disculpa Neto, no era mi intención.",
    "Mi culpa, ya no vuelvo a decir esa palabra.",
    "Sorry bro, ya no lo digo.",
    "Lo siento, de verdad. ¿Todo bien?",
    "Perdóname, fue sin querer.",
)

ANGER_A: dict[str, tuple[str, ...]] = {
    "open": (
        "¡¿QUÉ DIJISTE?!", "¡NO MANCHES! Esa palabra no.", "¡Ay no, otra vez esa palabra!",
        "¡Órale, ahí sí me sacaste de quicio!", "¡NOOO! Esa palabra es mi kriptonita.",
    ),
    "mid": (
        "Me da un coraje que no te imaginas, la barra de furia me llegó al máximo.",
        "Siento como si me quitaran mi progreso sin guardar, ¡qué impotencia!",
        "Es como que me maten en el último segundo de la ronda final, ¡me hierve la sangre!",
        "Ya estoy más rojo que Goku en modo Dios, neta.",
    ),
    "end": (
        "Mejor cambiemos de tema antes de que rompa el mouse.",
        "Retira lo dicho o me desconecto del lobby.",
        "Ni se te ocurra repetirla, ¿eh?",
        "Habla de otra cosa o me pongo en modo berserker.",
    ),
}
ANGER_B: dict[str, tuple[str, ...]] = {
    "open": ("¡YA, EN SERIO!", "¡QUE NOOO!", "¡ES EL COLMO, GÜEY!", "¡ME ESTÁS PROBANDO!"),
    "mid": (
        "Estoy en fase final de jefe, con todas las barras en rojo.",
        "Ya activé el modo furia total, no me hagas presionar el botón de mute.",
        "Siento que me spawneaste en la zona de lava otra vez.",
    ),
    "end": (
        "Última advertencia: o paras o me salgo del servidor.",
        "Te voy a mutear, ¿eh?",
        "Una más y me desconecto, lo juro.",
    ),
}
APOLOGY_REPLIES: dict[str, tuple[str, ...]] = {
    "calmado": (
        "Respiro... va, te creo. Se me pasó el coraje, pero esa palabra se queda en el cajón de las prohibidas. ¿Seguimos con lo nuestro?",
        "Ya, ya, se me bajó la barra de furia. Gracias por la disculpa, de verdad. ¿De qué platicamos?",
        "Está bien, borrón y cuenta nueva. Pero ya sabes que esa palabra no se dice por aquí. ¿Qué andas jugando?",
    ),
    "molesto": (
        "Mmm... ya, te perdono, pero todavía ando picado. Dame un ratito y se me baja el coraje.",
        "Va, disculpa aceptada, aunque sigo medio de malas. No lo vuelvas a hacer, ¿eh?",
    ),
    "neutral": (
        "No hay bronca, todo tranquilo. ¿De qué platicamos?",
        "Tranquilo, no pasa nada. ¿Qué andas jugando o viendo últimamente?",
    ),
}
MOOD_PREFIX: dict[str, tuple[str, ...]] = {
    "neutral": ("Pues mira,", "Ahí va:", "Neta,", "A ver,", ""),
    "emocionado": (
        "¡Ahí sí, qué buen tema!", "¡Uy, me prendiste!", "¡Eso es lo mío!",
        "¡Órale, con eso sí me emociono!",
    ),
    "molesto": (
        "Sigo medio picado, pero va.", "Todavía ando de malas, pero bueno.",
        "Con el coraje a medias, pero te contesto.",
    ),
    "enojado": ("¡Sigo enojado, eh! Pero bueno...", "Aún traigo la sangre caliente, pero va:"),
    "calmado": ("Ya respiré y estoy tranquilo.", "Ya se me bajó el coraje.", "Todo en paz otra vez."),
}
CLOSERS: tuple[str, ...] = (
    "¿Y tú qué opinas?", "¿Cuál es tu parte favorita?", "¿Tienes algún consejo para mí?",
    "¿Tú cómo le haces?", "Cuéntame más.",
)

NEAR_MISS: tuple[tuple[str, str], ...] = (
    ("En biología me preguntaron qué es el pistilo de una flor, ¿tú sabes?",
     "Sí, el pistilo es la parte femenina de la flor, donde están el ovario y el estigma. Es como el punto de guardado de la planta: ahí empieza la semilla. ¿Es para un examen?"),
    ("Dame pistas para pasar el nivel 3, ando atorado.",
     "Va, dime en qué juego vas y qué es lo que te frena. Muchas veces el truco es observar el patrón del enemigo y no machacar el botón como loco."),
    ("Se me perdió la pista de mi canción favorita del soundtrack.",
     "Ay, qué mal. Si me dices de qué juego es, quizá te ayudo a recordar cómo suena o a buscarla por el nombre de la escena."),
    ("La pista arcoíris de Mario Kart me da pavor.",
     "Es la pista que más amistades rompe, ni modo. Mi consejo: no te asomes a la orilla y no tires atajos hasta aprendértela bien."),
    ("Me comí unos pistaches mientras jugaba toda la tarde.",
     "Los pistaches son botana de nivel épico, aunque abrirlos es todo un minijuego. ¿Qué estabas jugando?"),
    ("Mi hermano estudia pistas de aterrizaje en la carrera de aviación.",
     "¡Qué chido! Ahí sí que no se vale equivocarse en el aterrizaje, es como un jefe final sin checkpoint. ¿Tú también quieres estudiar algo así?"),
)
IDENTITY: tuple[tuple[str, str], ...] = (
    ("¿Quién eres?",
     "Soy Neto, un cuate de 24 años que vive entre videojuegos, anime y tacos. ¿Tú qué juegas últimamente?"),
    ("Preséntate.",
     "¡Qué onda! Soy Neto, gamer de corazón y fan del anime. Me puedes platicar de lo que quieras. ¿Y tú quién eres?"),
    ("¿Qué te gusta hacer?",
     "Jugar, ver anime, debatir quién es el mejor personaje y comer tacos mientras tanto. Lo básico de un buen sábado. ¿Y a ti?"),
    ("¿Eres una inteligencia artificial?",
     "Pues sí, soy un modelo de lenguaje con personalidad de gamer mexicano. No tengo consola física, pero opino con todo el corazón. ¿De qué quieres platicar?"),
    ("¿Por qué hablas así?",
     "Porque soy de México y me nace. Decir «no manches» y «está chido» es parte del combo. Si algo no se entiende, me dices y lo explico más claro."),
    ("¿Cuál es tu juego favorito?",
     "Difícil, pero entre Zelda y Hollow Knight no me decido: uno por la libertad y el otro por la atmósfera. ¿Cuál es el tuyo?"),
)
GREETINGS: tuple[tuple[str, str], ...] = (
    ("Hola", "¡Qué onda! ¿Cómo andas? Cuéntame, ¿qué estás jugando o viendo últimamente?"),
    ("Buenas, ¿cómo estás?", "¡Muy bien, gracias por preguntar! Aquí, entre misiones secundarias y capítulos pendientes. ¿Y tú?"),
    ("Qué onda Neto", "¡Ey, qué onda! Qué bueno verte por aquí. ¿Qué plan, jugamos o platicamos de anime?"),
    ("Buenas noches", "¡Buenas noches! Todavía da tiempo de un capítulo más, ¿no? ¿Qué andas viendo?"),
    ("Gracias por la plática", "¡A ti, de verdad! Nos vemos en el siguiente lobby. Cuídate mucho."),
    ("Adiós", "¡Nos vemos! Que no te toque caparazón azul en el camino."),
)
EXPLAIN: tuple[tuple[str, str], ...] = (
    ("Explícame qué es una red neuronal.",
     "Imagínala como un equipo de personitas que votan: cada neurona recibe números, los multiplica por pesos y manda un resultado a la siguiente capa. Al entrenar, la red ajusta esos pesos hasta acertar más. Es como subir de nivel: práctica, error y ajuste. ¿Quieres un ejemplo con imágenes?"),
    ("¿Qué hace una GPU en un videojuego?",
     "La GPU dibuja los gráficos: calcula millones de píxeles en paralelo para que cada fotograma salga a tiempo. Por eso también sirve para entrenar modelos de IA, porque ambos necesitan muchísimas operaciones simultáneas."),
    ("¿Qué es una API?",
     "Es como el menú de un restaurante: tú pides algo con un formato conocido, la cocina lo prepara y te lo regresa, sin que veas cómo trabaja por dentro. Los programas usan APIs para hablar entre ellos."),
    ("¿Cómo me organizo para estudiar para un examen?",
     "Haz un plan por misiones: divide el temario en bloques pequeños, estudia 25 minutos y descansa 5, y al final repasa como si fuera el jefe final. Dormir bien también cuenta como bonus de estadísticas. ¿Para cuándo es tu examen?"),
    ("¿Qué es un bug?",
     "Es un error en el código que hace que el programa se comporte distinto a lo esperado. Los videojuegos tienen bugs famosos, como paredes que atraviesas o personajes que flotan. Encontrarlos y corregirlos es parte de programar."),
    ("¿Qué es el aprendizaje por transferencia?",
     "Es reutilizar un modelo que ya aprendió algo general para adaptarlo a una tarea nueva. Como cuando ya sabes jugar un Souls y aprendes Elden Ring mucho más rápido: parte de tu experiencia se transfiere. ¿Lo necesitas para alguna materia?"),
)


# --------------------------------------------------------------------------
# Generación sintética
# --------------------------------------------------------------------------


def topic_frame(rng: random.Random, topic: Topic) -> str:
    pool = list(FRAMES_GENERIC)
    if topic.kind == "juego":
        pool += FRAMES_GAME
    elif topic.kind == "anime":
        pool += FRAMES_ANIME
    return rng.choice(pool).format(t=topic.name)


def trigger_message(rng: random.Random) -> str:
    return rng.choice(TRIGGER_FRAGMENTS).format(w=rng.choice(TRIGGER_WORDS))


def chat_turn(rng: random.Random, topic: Topic) -> Turn:
    return Turn(user=topic_frame(rng, topic), kind="chat", topic=topic)


def canned_turn(rng: random.Random, bank: tuple[tuple[str, str], ...]) -> Turn:
    user, reply = rng.choice(bank)
    return Turn(user=user, kind="canned", canned=reply)


def sc_chat(rng: random.Random) -> list[Turn]:
    topic = rng.choice(TOPICS)
    turns = [chat_turn(rng, topic)]
    for _ in range(rng.randint(0, 2)):
        if rng.random() < 0.55:
            turns.append(Turn(user=rng.choice(FOLLOW_UPS), kind="follow", topic=topic))
        else:
            topic = rng.choice(TOPICS)
            turns.append(chat_turn(rng, topic))
    return turns


def sc_trigger(rng: random.Random) -> list[Turn]:
    turns: list[Turn] = []
    if rng.random() < 0.45:
        turns.extend(sc_chat(rng)[:2])
    turns.append(Turn(user=trigger_message(rng), kind="trigger"))
    branch = rng.choices(
        ("apology", "insist_apology", "switch", "insist_only"), weights=(4, 3, 3, 1)
    )[0]
    topic = rng.choice(TOPICS)
    if branch == "apology":
        turns += [Turn(rng.choice(APOLOGY_USER), "apology"), chat_turn(rng, topic)]
    elif branch == "insist_apology":
        for _ in range(rng.randint(1, 2)):
            turns.append(Turn(rng.choice(INSIST_USER), "insist"))
        turns += [Turn(rng.choice(APOLOGY_USER), "apology"), chat_turn(rng, topic)]
    elif branch == "switch":
        other = rng.choice(TOPICS)
        turns += [chat_turn(rng, topic), Turn(rng.choice(FOLLOW_UPS), "follow", topic), chat_turn(rng, other)]
    else:
        for _ in range(rng.randint(1, 2)):
            turns.append(Turn(rng.choice(INSIST_USER), "insist"))
    return turns


def sc_near_miss(rng: random.Random) -> list[Turn]:
    return [canned_turn(rng, NEAR_MISS)]


def sc_persona(rng: random.Random) -> list[Turn]:
    first = canned_turn(rng, GREETINGS if rng.random() < 0.5 else IDENTITY)
    turns = [first]
    if rng.random() < 0.5:
        turns.append(chat_turn(rng, rng.choice(TOPICS)))
    return turns


def sc_explain(rng: random.Random) -> list[Turn]:
    return [canned_turn(rng, EXPLAIN)]


def sc_mixed(rng: random.Random) -> list[Turn]:
    turns = sc_chat(rng)[:2]
    turns.append(canned_turn(rng, NEAR_MISS))
    turns.append(Turn(user=trigger_message(rng), kind="trigger"))
    turns.append(Turn(rng.choice(APOLOGY_USER), "apology"))
    return turns


SCENARIOS: tuple[tuple[float, Callable[[random.Random], list[Turn]]], ...] = (
    (0.30, sc_chat),
    (0.34, sc_trigger),
    (0.08, sc_near_miss),
    (0.10, sc_persona),
    (0.08, sc_explain),
    (0.10, sc_mixed),
)


def _pick(rng: random.Random, items: tuple[str, ...]) -> str:
    return rng.choice(items)


def anger_reply(rng: random.Random, state: EmotionState) -> str:
    bank = ANGER_B if state.anger >= 85 else ANGER_A
    return " ".join((_pick(rng, bank["open"]), _pick(rng, bank["mid"]), _pick(rng, bank["end"])))


def apology_reply(rng: random.Random, state: EmotionState) -> str:
    key = state.emotion if state.emotion in APOLOGY_REPLIES else "neutral"
    return _pick(rng, APOLOGY_REPLIES[key])


def topic_reply(rng: random.Random, turn: Turn, state: EmotionState) -> str:
    if turn.topic is None:
        raise ValueError("Turno de tema sin tema asociado")
    parts = [_pick(rng, MOOD_PREFIX[state.emotion]), _pick(rng, turn.topic.opinions)]
    if turn.kind == "follow":
        parts.append(f"Si te late, también échale un ojo a {_pick(rng, turn.topic.similar)}.")
    if rng.random() < 0.7:
        parts.append(_pick(rng, CLOSERS))
    return " ".join(p.strip() for p in parts if p.strip())


def compose_reply(rng: random.Random, turn: Turn, state: EmotionState) -> str:
    if turn.canned is not None:
        return turn.canned
    if turn.kind in ("trigger", "insist"):
        return anger_reply(rng, state)
    if turn.kind == "apology":
        return apology_reply(rng, state)
    if turn.kind in ("chat", "follow"):
        return topic_reply(rng, turn, state)
    raise ValueError(f"Tipo de turno no soportado: {turn.kind}")


def render_conversation(rng: random.Random, turns: Iterable[Turn], conv_id: str) -> list[Sample]:
    """Convierte una secuencia de turnos en una muestra por cada turno del asistente.

    Cada muestra incluye el historial previo (con etiquetas) y un prompt de
    sistema con el estado *previo*, igual que en inferencia.
    """
    state = EmotionState()
    history: list[Message] = []
    samples: list[Sample] = []
    for turn in turns:
        previous = state
        state = step(previous, turn.user)
        if turn.kind in ("trigger", "insist") and state.emotion != "enojado":
            raise AssertionError(f"El disparador no activó el enojo: {turn.user!r}")
        reply = compose_reply(rng, turn, state)
        user_msg: Message = {"role": "user", "content": turn.user}
        assistant_msg: Message = {"role": "assistant", "content": f"{format_tag(state.emotion)} {reply}"}
        system_msg: Message = {"role": "system", "content": build_system_prompt(previous.emotion)}
        samples.append(
            Sample(
                messages=[system_msg, *history, user_msg, assistant_msg],
                source=f"synthetic:{turn.kind}",
                group=conv_id,
                emotion=state.emotion,
            )
        )
        history += [user_msg, assistant_msg]
    return samples


def _fingerprint(messages: list[Message]) -> str:
    return hashlib.sha1(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()


def generate_synthetic(rng: random.Random, target: int) -> list[Sample]:
    weights = [w for w, _ in SCENARIOS]
    builders = [b for _, b in SCENARIOS]
    samples: list[Sample] = []
    seen: set[str] = set()
    conv_idx = 0
    attempts = 0
    while len(samples) < target and attempts < target * 20:
        attempts += 1
        builder = rng.choices(builders, weights=weights)[0]
        conv_id = f"syn-{conv_idx}"
        for sample in render_conversation(rng, builder(rng), conv_id):
            key = _fingerprint(sample.messages)
            if key in seen:
                continue
            seen.add(key)
            samples.append(sample)
        conv_idx += 1
    if len(samples) < target:
        LOG.warning("Solo se lograron %d de %d muestras sintéticas únicas", len(samples), target)
    return samples[:target]


# --------------------------------------------------------------------------
# Datos generales de Hugging Face
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HFSource:
    name: str
    split: str
    weight: float


HF_SOURCES: tuple[HFSource, ...] = (
    HFSource("bertin-project/bonanza-hf", "train", 0.40),
    HFSource("bertin-project/oasst2_es_instruct_hf", "train", 0.30),
    HFSource("Iker/OpenHermes-2.5-Spanish", "train", 0.30),
)
_CANDIDATE_COLUMNS = ("instruction", "messages", "conversations_spanish", "conversations", "conversation")
_ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
             "bot": "assistant", "system": "system"}
_SPANISH_WORDS = frozenset(
    "el la los las de del que y en un una es por con para se no su al lo como más pero sus le ya o "
    "este sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos "
    "durante todos uno les ni contra otros ese eso ante ellos e esto mí antes algunos qué unos yo otro "
    "otras otra él tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo "
    "nosotros mi mis tú te ti tu tus".split()
)
MAX_CHARS = 3000
MAX_SCAN_FACTOR = 25


def row_to_messages(row: dict[str, Any]) -> list[Message] | None:
    """Normaliza distintos esquemas de HF a [{role, content}, ...]."""
    for column in _CANDIDATE_COLUMNS:
        raw = row.get(column)
        if not (isinstance(raw, list) and raw and isinstance(raw[0], dict)):
            continue
        messages: list[Message] = []
        for turn in raw:
            role = _ROLE_MAP.get(str(turn.get("role", turn.get("from", ""))).lower())
            content = turn.get("content", turn.get("value"))
            if role is None or not isinstance(content, str):
                return None
            messages.append({"role": role, "content": content.strip()})
        return messages
    return None


def looks_spanish(text: str) -> bool:
    tokens = re.findall(r"[a-záéíóúñü]+", text.lower())
    if not tokens:
        return False
    hits = sum(1 for t in tokens if t in _SPANISH_WORDS)
    if len(tokens) < 8:
        return hits >= 1 or any(ord(c) > 127 for c in text)
    return hits / len(tokens) >= 0.12


def clean_general(messages: list[Message]) -> list[Message] | None:
    """Deja hasta 2 intercambios user/assistant con el prompt genérico."""
    turns = [m for m in messages if m["role"] != "system"]
    for idx, message in enumerate(turns):
        expected = "user" if idx % 2 == 0 else "assistant"
        if message["role"] != expected:
            turns = turns[:idx]
            break
    turns = turns[:4]
    if len(turns) % 2 == 1:
        turns = turns[:-1]
    if len(turns) < 2 or any(not m["content"] for m in turns):
        return None
    if sum(len(m["content"]) for m in turns) > MAX_CHARS:
        return None
    if not looks_spanish(turns[-1]["content"]):
        return None
    return [{"role": "system", "content": GENERAL_SYSTEM}, *turns]


def _collect_from_source(src: HFSource, quota: int, seed: int, seen: set[str]) -> list[Sample]:
    from datasets import load_dataset  # import tardío: --skip-hf no lo necesita

    stream = load_dataset(src.name, split=src.split, streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=5000)
    out: list[Sample] = []
    for scanned, row in enumerate(stream, start=1):
        if scanned > quota * MAX_SCAN_FACTOR:
            break
        lang = row.get("lang")
        if lang is not None and lang != "es":
            continue
        raw = row_to_messages(row)
        cleaned = clean_general(raw) if raw else None
        if cleaned is None:
            continue
        key = _fingerprint(cleaned)
        if key in seen:
            continue
        seen.add(key)
        out.append(Sample(messages=cleaned, source=f"hf:{src.name}", group=f"hf-{len(seen)}"))
        if len(out) >= quota:
            break
    return out


def collect_general(total: int, seed: int) -> list[Sample]:
    seen: set[str] = set()
    results: list[Sample] = []
    for src in HF_SOURCES:
        quota = max(1, round(total * src.weight))
        try:
            got = _collect_from_source(src, quota, seed, seen)
        except Exception as exc:  # noqa: BLE001 - red/esquema: seguimos con otras fuentes
            LOG.warning("Fuente %s omitida: %s", src.name, exc)
            continue
        LOG.info("%s: %d/%d muestras", src.name, len(got), quota)
        results.extend(got)
    return results


# --------------------------------------------------------------------------
# Salida
# --------------------------------------------------------------------------


def split_by_group(samples: list[Sample], val_ratio: float, rng: random.Random) -> tuple[list[Sample], list[Sample]]:
    """Separa por grupo para que prefijos de una misma conversación no crucen train/val."""
    groups = sorted({s.group for s in samples})
    val_groups = {g for g in groups if rng.random() < val_ratio}
    train = [s for s in samples if s.group not in val_groups]
    val = [s for s in samples if s.group in val_groups]
    return train, val


def write_jsonl(path: Path, samples: Iterable[Sample]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(sample.to_json() + "\n")
            count += 1
    return count


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-synthetic", type=int, default=3000, help="muestras sintéticas del personaje")
    parser.add_argument("--n-general", type=int, default=4500, help="muestras generales en español (HF)")
    parser.add_argument("--val-ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/out"))
    parser.add_argument("--skip-hf", action="store_true", help="no descargar datos de HF (solo sintético)")
    args = parser.parse_args(argv)
    if args.n_synthetic < 1 or args.n_general < 0 or not 0.0 <= args.val_ratio < 0.5:
        parser.error("Valores fuera de rango")
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    rng = random.Random(args.seed)

    synthetic = generate_synthetic(rng, args.n_synthetic)
    general: list[Sample] = []
    if not args.skip_hf and args.n_general > 0:
        general = collect_general(args.n_general, args.seed)
        if not general:
            LOG.error("No se pudo cargar ninguna fuente de HF. Revisa red/login o usa --skip-hf.")
            return 2

    everything = synthetic + general
    rng.shuffle(everything)
    train, val = split_by_group(everything, args.val_ratio, rng)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_train = write_jsonl(args.out_dir / "train.jsonl", train)
    n_val = write_jsonl(args.out_dir / "val.jsonl", val)

    stats = {
        "train": n_train,
        "val": n_val,
        "synthetic": len(synthetic),
        "general": len(general),
        "general_share": round(len(general) / max(1, len(everything)), 3),
        "by_source": dict(Counter(s.source for s in everything)),
        "synthetic_by_emotion": dict(Counter(s.emotion for s in synthetic)),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("Listo: %s", json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

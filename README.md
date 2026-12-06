# Neto — Agente Conversacional con Máquina de Estados Emocionales

Agente conversacional basado en **Qwen2** ajustado mediante **QLoRA**, servido localmente con **vLLM** (`0.23.0`), orquestado mediante **FastAPI** con streaming **Server-Sent Events (SSE)** y conectado a una interfaz web estática en JavaScript vanilla.

## Arquitectura

1. **Motor de inferencia (`vLLM`, puerto `8000`)**: Sirve el modelo fusionado `outputs/neto-merged` bajo el identificador `neto` con cuantización `bitsandbytes` y *prefix caching*.
2. **Backend (`FastAPI`, puerto `8001`)**: Gestiona sesiones (`/api/session`), reinicio de estado (`/api/session/{session_id}/reset`), salud (`/health`) y generación por streaming (`POST /api/chat` con eventos `state`, `token` y `done`).
3. **Lógica de dominio (`common/`)**: Define el *system prompt* (`persona.py`), la etiqueta inicial de estado (`STATE_TAG_PREFIX`) y las transiciones emocionales (`emotion.py`: `neutral`, `emocionado`, `molesto`, `enojado`, `calmado`).
4. **Frontend (`frontend/`, puerto `3000`)**: Cliente ligero (`index.html`, `app.js`, `styles.css`) que consume SSE mediante `fetch` + `ReadableStream`.

## Estructura del repositorio

```text
├── backend/app.py          # API FastAPI y streaming SSE
├── common/
│   ├── emotion.py          # Máquina de estados emocionales y contador de enojo
│   └── persona.py          # Identidad del personaje y parseo de etiquetas
├── data/
│   ├── build_dataset.py    # Generación de splits sintéticos y mezcla con HF
│   └── augment_with_llm.py # Paráfrasis opcional de respuestas con LLM base
├── frontend/               # Interfaz web estática (HTML/CSS/JS)
├── scripts/
│   ├── train_qlora.py      # Entrenamiento del adaptador QLoRA
│   ├── merge_lora.py       # Fusión de pesos LoRA con modelo base
│   ├── start_vllm.sh       # Arranque del servidor vLLM
│   └── probe_persona.py    # Pruebas rápidas de inferencia
├── tests/test_core.py      # Pruebas unitarias con pytest
└── tools/mock_vllm.py      # Servidor simulado de vLLM para pruebas sin GPU
#!/usr/bin/env bash
# Arranca vLLM (API compatible con OpenAI) en 127.0.0.1:8000 para una RTX 4070 de 8 GB.
#
# Modos (variable MODE):
#   merged  modelo fusionado (por defecto) con cuantización 4-bit en caliente
#   lora    modelo base 4-bit + adaptador LoRA cargado por vLLM (más flexible, más experimental)
#   base    solo el modelo base (para data/augment_with_llm.py)
#
# Ejemplos:
#   ./serve/start_vllm.sh
#   MODE=lora ./serve/start_vllm.sh
#   MODE=base SERVED_NAME=neto-base ./serve/start_vllm.sh
#   QUANT=none MODEL_DIR=outputs/neto-merged-1p5b ./serve/start_vllm.sh   # 1.5B en bf16 (~3.1 GB)
set -euo pipefail

MODE="${MODE:-merged}"
MODEL_DIR="${MODEL_DIR:-outputs/neto-merged}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
ADAPTER_DIR="${ADAPTER_DIR:-outputs/neto-lora}"
LORA_RANK="${LORA_RANK:-16}"            # debe ser >= --lora-r usado al entrenar
SERVED_NAME="${SERVED_NAME:-neto}"
HOST="${HOST_ADDR:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-4096}"              # KV de un 3B ~36 KiB/token: 4096 tokens ~ 150 MiB por secuencia
GPU_UTIL="${GPU_UTIL:-0.80}"            # fracción de VRAM TOTAL que vLLM puede reservar
MAX_SEQS="${MAX_SEQS:-4}"
QUANT="${QUANT:-bnb}"                   # bnb | none
EAGER="${EAGER:-1}"                     # 1 = sin CUDA graphs (menos VRAM y más compatible con bnb)
LOAD_FORMAT_BNB="${LOAD_FORMAT_BNB:-0}" # pon 1 solo si tu vLLM es antiguo y exige --load-format bitsandbytes

command -v vllm >/dev/null 2>&1 || { echo "ERROR: 'vllm' no está en el PATH. Activa el entorno de servicio (requirements-serve.txt)." >&2; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "ERROR: 'nvidia-smi' no encontrado; revisa el driver NVIDIA." >&2; exit 1; }

IFS=',' read -r total_mib free_mib < <(nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader,nounits | head -n1)
need_mib="$(awk -v t="${total_mib// /}" -v u="$GPU_UTIL" 'BEGIN { printf "%d", t * u }')"
echo ">> GPU: total=${total_mib// /} MiB, libre=${free_mib// /} MiB, vLLM pedirá ~${need_mib} MiB (GPU_UTIL=${GPU_UTIL})"
if [ "${free_mib// /}" -lt "$need_mib" ]; then
  echo "ERROR: no hay VRAM libre suficiente. Cierra procesos de GPU (entrenamiento, otro vLLM) o baja GPU_UTIL (p. ej. GPU_UTIL=0.70)." >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2 || true
  exit 1
fi

args=(serve)
case "$MODE" in
  merged)
    [ -f "$MODEL_DIR/config.json" ] || { echo "ERROR: $MODEL_DIR no contiene un modelo. Ejecuta train/merge_lora.py." >&2; exit 1; }
    args+=("$MODEL_DIR" --served-model-name "$SERVED_NAME")
    ;;
  base)
    args+=("$BASE_MODEL" --served-model-name "$SERVED_NAME")
    ;;
  lora)
    [ -f "$ADAPTER_DIR/adapter_config.json" ] || { echo "ERROR: $ADAPTER_DIR no contiene un adaptador LoRA." >&2; exit 1; }
    # En este modo el cliente debe pedir model="$SERVED_NAME" (nombre del módulo LoRA).
    args+=("$BASE_MODEL" --enable-lora --lora-modules "${SERVED_NAME}=${ADAPTER_DIR}" --max-lora-rank "$LORA_RANK" --max-loras 1)
    ;;
  *)
    echo "ERROR: MODE debe ser merged, lora o base (recibido: $MODE)" >&2
    exit 1
    ;;
esac

args+=(
  --host "$HOST" --port "$PORT"
  --dtype bfloat16
  --max-model-len "$MAX_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens 2048
  --enable-prefix-caching
)
if [ "$QUANT" = "bnb" ]; then
  args+=(--quantization bitsandbytes)
  [ "$LOAD_FORMAT_BNB" = "1" ] && args+=(--load-format bitsandbytes)
fi
[ "$EAGER" = "1" ] && args+=(--enforce-eager)

echo ">> vllm ${args[*]}"
exec vllm "${args[@]}"

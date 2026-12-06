#!/usr/bin/env python3
"""Fusiona el adaptador LoRA en el modelo base y guarda un checkpoint bf16 para vLLM.

La fusión se hace en CPU (no compite por la VRAM) sobre el modelo base en bf16,
no sobre la versión cuantizada. vLLM volverá a cuantizar a 4 bits al cargar
(`--quantization bitsandbytes`), que es la misma cuantización NF4 con la que se
entrenó, así que el comportamiento es muy cercano al visto en entrenamiento.

Uso:
    python train/merge_lora.py --base Qwen/Qwen2.5-3B-Instruct \
        --adapter outputs/neto-lora --out outputs/neto-merged
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

LOG = logging.getLogger("merge_lora")


def load_base(model_id: str) -> Any:
    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True, "device_map": "cpu"}
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=Path, default=Path("outputs/neto-lora"))
    parser.add_argument("--out", type=Path, default=Path("outputs/neto-merged"))
    args = parser.parse_args()

    if not (args.adapter / "adapter_config.json").is_file():
        LOG.error("No hay adaptador en %s. Ejecuta primero train/train_qlora.py", args.adapter)
        return 2

    LOG.info("Cargando base %s en CPU (bf16)...", args.base)
    base = load_base(args.base)
    LOG.info("Aplicando adaptador %s...", args.adapter)
    peft_model = PeftModel.from_pretrained(base, str(args.adapter))
    merged = peft_model.merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True, max_shard_size="2GB")

    tok_source = args.adapter if (args.adapter / "tokenizer_config.json").is_file() else args.base
    AutoTokenizer.from_pretrained(str(tok_source)).save_pretrained(args.out)

    del merged, peft_model, base
    gc.collect()
    LOG.info("Modelo fusionado guardado en %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Fine-tuning QLoRA (4-bit NF4 + LoRA) de un SLM de 1.5B-3B en una GPU de 8 GB.

Transfer learning: se parte de un modelo instruct ya entrenado y solo se
entrenan las matrices LoRA (~1 % de parámetros). La pérdida se calcula solo
sobre la respuesta final del asistente (formato prompt/completion), de modo que
el historial de la conversación actúa como contexto y no como objetivo.

Uso:
    python train/train_qlora.py --train data/out/train.jsonl --val data/out/val.jsonl
    python train/train_qlora.py --smoke      # 20 pasos para validar el entorno
"""

from __future__ import annotations

import os

# Debe fijarse antes de importar torch: reduce la fragmentación de VRAM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset, load_dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

LOG = logging.getLogger("train_qlora")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="modelo base en HF (1.5B-3B)")
    p.add_argument("--train", type=Path, default=Path("data/out/train.jsonl"))
    p.add_argument("--val", type=Path, default=Path("data/out/val.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--max-len", type=int, default=1024, help="longitud máxima de secuencia (tokens)")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=1, help="por dispositivo; súbelo a 2 si el pico < 7 GB")
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="reanudar desde el último checkpoint")
    p.add_argument("--smoke", action="store_true", help="solo 20 pasos, sin evaluación ni checkpoints")
    return p.parse_args()


def check_gpu() -> float:
    if not torch.cuda.is_available():
        raise SystemExit("No se detectó CUDA. Revisa `nvidia-smi` y que torch sea la build con CUDA.")
    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / 1024**3
    LOG.info("GPU: %s (%.1f GiB)", props.name, total_gib)
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("Esta GPU no soporta bf16; cambia bf16=True por fp16=True en el script.")
    free_gib = torch.cuda.mem_get_info()[0] / 1024**3
    if free_gib < 6.5:
        LOG.warning("Solo hay %.1f GiB libres; cierra apps que usen la GPU (vLLM, navegadores).", free_gib)
    return total_gib


def load_tokenizer(model_id: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_quantized_model(model_id: str) -> Any:
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    kwargs: dict[str, Any] = {"quantization_config": bnb, "device_map": {"": 0}}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    except TypeError:  # transformers antiguo: el argumento se llamaba torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs)
    model.config.use_cache = False
    return model


def load_split(path: Path) -> Dataset:
    """Convierte `messages` (ChatML) a prompt/completion con loss solo en la última respuesta."""
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero data/build_dataset.py")
    raw = load_dataset("json", data_files=str(path), split="train")

    def convert(example: dict[str, Any]) -> dict[str, Any]:
        messages = example["messages"]
        if len(messages) < 3 or messages[-1]["role"] != "assistant":
            raise ValueError(f"Muestra inválida (debe terminar en assistant): {messages[-1]['role']}")
        return {"prompt": messages[:-1], "completion": [messages[-1]]}

    return raw.map(convert, remove_columns=raw.column_names)


def build_config(args: argparse.Namespace, has_val: bool) -> SFTConfig:
    adapter_dir = args.out_dir / "checkpoints"
    kwargs: dict[str, Any] = dict(
        output_dir=str(adapter_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_len,
        packing=False,
        completion_only_loss=True,
        logging_steps=10,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )
    if args.smoke:
        kwargs.update(max_steps=20, eval_strategy="no", save_strategy="no", logging_steps=2)
    elif has_val:
        kwargs.update(
            eval_strategy="steps", eval_steps=150, save_strategy="steps", save_steps=150,
            save_total_limit=2, load_best_model_at_end=True,
            metric_for_best_model="eval_loss", greater_is_better=False,
        )
    else:
        kwargs.update(eval_strategy="no", save_strategy="steps", save_steps=150, save_total_limit=2)
    return SFTConfig(**kwargs)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)
    check_gpu()

    tokenizer = load_tokenizer(args.model)
    model = load_quantized_model(args.model)
    train_ds = load_split(args.train)
    val_ds = load_split(args.val) if args.val.is_file() and not args.smoke else None
    LOG.info("train=%d val=%s", len(train_ds), len(val_ds) if val_ds else 0)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )
    trainer = SFTTrainer(
        model=model,
        args=build_config(args, has_val=val_ds is not None),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()

    torch.cuda.reset_peak_memory_stats()
    try:
        result = trainer.train(resume_from_checkpoint=args.resume or None)
    except torch.cuda.OutOfMemoryError:
        LOG.error(
            "OOM de CUDA. Opciones, en orden: --max-len 768, --batch-size 1 --grad-accum 16, "
            "--lora-r 8, o un modelo de 1.5B (--model Qwen/Qwen2.5-1.5B-Instruct)."
        )
        return 3

    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    LOG.info("Pico de VRAM asignada por PyTorch: %.2f GiB", peak_gib)

    adapter_dir = args.out_dir / "neto-lora"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "base_model": args.model,
        "metrics": result.metrics,
        "peak_vram_gib": round(peak_gib, 2),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    (args.out_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOG.info("Adaptador guardado en %s", adapter_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

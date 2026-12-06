"""Supervised fine-tuning for synthetic key/value retrieval (NIAH)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import time

import torch
import torch.nn.functional as F

from src.data.niah import (NIAHExample, collate_examples, make_examples, make_keys,
                           parse_four_digit_answer)
from src.environment import environment_info, seed_everything
from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import ByteLevelBPE


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return torch.autocast("cpu", enabled=False)
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast("cuda", dtype=dtype)


@torch.inference_mode()
def _validation_loss(model: GPT, examples: list[NIAHExample], *, pad_id: int,
                     device: torch.device, precision: str, batch_size: int) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        x, labels, supervised = collate_examples(batch, pad_id=pad_id, device=device)
        with _autocast(device, precision):
            logits = model(x)
        loss_sum = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                   labels.reshape(-1), ignore_index=-100, reduction="sum")
        total_loss += loss_sum.item()
        total_tokens += supervised
    return total_loss / max(total_tokens, 1)


@torch.inference_mode()
def _validation_generation(model: GPT, examples: list[NIAHExample], *,
                          tokenizer: ByteLevelBPE, device: torch.device,
                          precision: str, sample_count: int = 64) -> dict:
    """Measure free-generation exact match, in addition to teacher-forced loss."""
    model.eval()
    selected = examples[:min(sample_count, len(examples))]
    correct = 0
    groups: dict[str, dict[str, int]] = {}
    for example in selected:
        prompt = torch.tensor([example.prompt_ids], dtype=torch.long, device=device)
        with _autocast(device, precision):
            generated = model.generate(prompt, max_new_tokens=12, temperature=1.0,
                                       top_k=1, eos_id=tokenizer.eos_id, use_cache=True)
        answer_text = tokenizer.decode(generated[0, len(example.prompt_ids):].tolist(),
                                       skip_special_tokens=True)
        predicted = parse_four_digit_answer(answer_text)
        hit = predicted == example.answer
        correct += int(hit)
        for label in (f"context_{example.context_length}",
                      f"position_{example.position:.1f}"):
            stats = groups.setdefault(label, {"correct": 0, "total": 0})
            stats["correct"] += int(hit)
            stats["total"] += 1
    model.train()
    return {"correct": correct, "total": len(selected),
            "accuracy": correct / max(len(selected), 1), "groups": groups}


def _save_checkpoint(path: Path, *, model: GPT, step: int, best_val: float,
                     run_config: dict, base_checkpoint: str) -> None:
    payload = {"format_version": 1, "model_config": model.config.__dict__,
               "model_state": model.state_dict(), "step": step,
               "best_val_loss": best_val,
               "run_config": {**run_config, "initial_checkpoint": base_checkpoint}}
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train(checkpoint_path: str, tokenizer_path: str, output_dir: str, *,
          steps: int = 1000, train_count: int = 4096, validation_count: int = 256,
          contexts: list[int] | None = None, positions: list[float] | None = None,
          batch_size: int = 1, gradient_accumulation_steps: int = 2,
          learning_rate: float = 1e-5, eval_interval: int = 100,
          generation_eval_count: int = 64,
          seed: int = 7301, device_name: str = "auto",
          precision: str = "fp16") -> dict:
    """Fine-tune all Dense weights; split-specific random keys prevent overlap."""
    contexts = contexts or [512, 1024, 2040]
    positions = positions or [0.1, 0.5, 0.9]
    if min(steps, train_count, validation_count, batch_size,
           gradient_accumulation_steps, eval_interval, generation_eval_count) <= 0:
        raise ValueError("steps, sample counts, batch sizes and eval interval must be positive")
    if learning_rate <= 0 or precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("learning_rate must be positive and precision fp32/fp16/bf16")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    precision = precision if device.type == "cuda" else "fp32"
    seed_everything(seed)
    tokenizer = ByteLevelBPE.load(tokenizer_path)
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = GPTConfig(**raw["model_config"])
    if config.model_type != "dense":
        raise ValueError("NIAH SFT currently expects a Dense checkpoint")
    if config.block_size * config.rope_scaling_factor < 2048:
        raise ValueError("initialize from the M5 checkpoint configured for context 2048")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match checkpoint")

    # Keep generated answer tokens inside the 2048-token training window.
    max_context = int(config.block_size * config.rope_scaling_factor)
    train_examples = make_examples(tokenizer, count=train_count, contexts=contexts,
                                   positions=positions, seed=seed, split="TRAIN",
                                   max_context=max_context)
    validation_examples = make_examples(tokenizer, count=validation_count, contexts=contexts,
                                        positions=positions, seed=seed + 1, split="VALID",
                                        max_context=max_context)
    train_keys = {item.key for item in train_examples}
    validation_keys = {item.key for item in validation_examples}
    if train_keys & validation_keys:
        raise AssertionError("train/validation synthetic keys overlap")
    benchmark_keys = set(make_keys(4096, seed=99173))
    if (train_keys | validation_keys) & benchmark_keys:
        raise AssertionError("training/validation keys overlap with benchmark keys")
    if any(len(key) != 12 or not key.startswith("KEY-") or
           any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" for char in key[4:])
           for key in train_keys | validation_keys):
        raise AssertionError("all splits must use the common KEY-XXXXXXXX format")

    model = GPT(config).to(device)
    model.load_state_dict(raw["model_state"])
    del raw
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    warmup = min(50, max(1, steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup) *
        (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(step, steps) / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))
    pad_id = tokenizer.special_tokens["<|pad|>"]
    rng = random.Random(seed + 2)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics_path = destination / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    best_val = float("inf")
    best_generation_accuracy = -1.0
    best_selection_loss = float("inf")
    best_step = 0
    seen_tokens = 0
    start_time = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_values, supervised = [], 0
        for _ in range(gradient_accumulation_steps):
            indices = [rng.randrange(len(train_examples)) for _ in range(batch_size)]
            batch = [train_examples[index] for index in indices]
            x, labels, target_tokens = collate_examples(batch, pad_id=pad_id, device=device)
            with _autocast(device, precision):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                       labels.reshape(-1), ignore_index=-100)
            scaler.scale(loss / gradient_accumulation_steps).backward()
            loss_values.append(loss.detach().item())
            supervised += target_tokens
            seen_tokens += x.numel()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()

        if step % eval_interval == 0 or step == steps or step == 1:
            val_loss = _validation_loss(model, validation_examples, pad_id=pad_id,
                                        device=device, precision=precision,
                                        batch_size=batch_size)
            val_generation = _validation_generation(
                model, validation_examples, tokenizer=tokenizer, device=device,
                precision=precision, sample_count=generation_eval_count)
            elapsed = max(time.perf_counter() - start_time, 1e-9)
            record = {"step": step, "train_loss": sum(loss_values) / len(loss_values),
                      "validation_answer_loss": val_loss,
                      "validation_answer_perplexity": math.exp(val_loss),
                      "validation_generation_exact_match": val_generation["accuracy"],
                      "validation_generation_correct": val_generation["correct"],
                      "validation_generation_total": val_generation["total"],
                      "validation_generation_groups": val_generation["groups"],
                      "learning_rate": scheduler.get_last_lr()[0],
                      "tokens_seen": seen_tokens, "supervised_answer_tokens": supervised,
                      "training_seconds": elapsed,
                      "parameters_total": model.parameter_count(),
                      "device": str(device), "precision": precision}
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            _save_checkpoint(destination / "last.pt", model=model, step=step,
                             best_val=min(best_val, val_loss), run_config={
                                 "task": "synthetic key/value retrieval SFT",
                                 "training": {"sequence_length": max_context,
                                              "max_steps": steps,
                                              "batch_size": batch_size,
                                              "gradient_accumulation_steps": gradient_accumulation_steps,
                                              "learning_rate": learning_rate,
                                              "precision": precision,
                                              "contexts": contexts,
                                              "positions": positions,
                                              "train_examples": train_count,
                                              "validation_examples": validation_count,
                                              "generation_eval_count": generation_eval_count,
                                              "key_format": "KEY-[A-Z0-9]{8}"},
                                 "seed": seed, "environment": environment_info(seed)},
                             base_checkpoint=checkpoint_path)
            best_val = min(best_val, val_loss)
            if (val_generation["accuracy"] > best_generation_accuracy or
                    (val_generation["accuracy"] == best_generation_accuracy and
                     val_loss < best_selection_loss)):
                best_generation_accuracy = val_generation["accuracy"]
                best_selection_loss = val_loss
                best_step = step
                shutil.copy2(destination / "last.pt", destination / "best.pt")
            model.train()

    return {"output_dir": str(destination), "steps": steps, "best_step": best_step,
            "best_validation_answer_loss": best_val,
            "best_checkpoint_validation_answer_loss": best_selection_loss,
            "best_validation_generation_exact_match": best_generation_accuracy,
            "train_examples": train_count, "validation_examples": validation_count,
            "key_format": "KEY-[A-Z0-9]{8}",
            "train_validation_keys_disjoint": True,
            "device": str(device), "precision": precision}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output", default="runs/niah_ft")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--train-examples", type=int, default=4096)
    parser.add_argument("--validation-examples", type=int, default=256)
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 1024, 2040])
    parser.add_argument("--positions", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--generation-eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    args = parser.parse_args()
    result = train(args.checkpoint, args.tokenizer, args.output, steps=args.steps,
                   train_count=args.train_examples, validation_count=args.validation_examples,
                   contexts=args.contexts, positions=args.positions, batch_size=args.batch_size,
                   gradient_accumulation_steps=args.gradient_accumulation_steps,
                   learning_rate=args.learning_rate, eval_interval=args.eval_interval,
                   generation_eval_count=args.generation_eval_count,
                   seed=args.seed, device_name=args.device, precision=args.precision)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

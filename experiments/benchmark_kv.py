"""Compare Dense GPT decode latency with and without per-layer KV caching."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch

from src.inference.kv_cache import KVCache
from src.environment import environment_info
from src.models.gpt import GPT, GPTConfig


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def _run(model: GPT, prompt: torch.Tensor, new_tokens: int, use_cache: bool,
         device: torch.device, cache_dtype: torch.dtype | None = None,
         backend: str = "sdpa") -> dict:
    for block in model.blocks:
        block.attention.backend = backend
    max_context = int(model.config.block_size * model.config.rope_scaling_factor)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cache = KVCache(model.config.n_layers, max_length=max_context) if use_cache else None
    if cache is not None:
        cache.preallocate(prompt.shape[0], model.config.n_heads,
                          model.config.d_model // model.config.n_heads,
                          device=device,
                          dtype=(cache_dtype if cache_dtype is not None
                                 else next(model.parameters()).dtype))
    prompt_length = prompt.shape[1]
    # Avoid repeatedly copying the growing output sequence with torch.cat.
    output = torch.empty((prompt.shape[0], prompt_length + new_tokens),
                         dtype=prompt.dtype, device=prompt.device)
    output[:, :prompt_length].copy_(prompt)
    _sync(device)
    started = time.perf_counter()
    logits = model(prompt, cache=cache) if use_cache else model(prompt)
    _sync(device)
    first_token_seconds = time.perf_counter() - started
    output[:, prompt_length:prompt_length + 1].copy_(logits[:, -1].argmax(-1, keepdim=True))

    _sync(device)
    started = time.perf_counter()
    for step in range(max(0, new_tokens - 1)):
        prefix_length = prompt_length + step + 1
        if use_cache:
            if len(cache) >= max_context:
                # Match model.generate's sliding-window behavior once context is full.
                cache.clear()
                logits = model(output[:, prefix_length - max_context:prefix_length], cache=cache)
            else:
                logits = model(output[:, prefix_length - 1:prefix_length], cache=cache)
        else:
            logits = model(output[:, max(0, prefix_length - max_context):prefix_length])
        output[:, prefix_length:prefix_length + 1].copy_(logits[:, -1].argmax(-1, keepdim=True))
    _sync(device)
    decode_seconds = time.perf_counter() - started
    return {
        "first_token_latency_ms": first_token_seconds * 1000,
        "next_token_latency_ms": (decode_seconds / max(1, new_tokens - 1)) * 1000,
        "tokens_per_second": max(0, new_tokens - 1) / max(decode_seconds, 1e-12),
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "generated_tokens": new_tokens,
    }


def benchmark(model: GPT, *, contexts: list[int], new_tokens: int = 16,
              warmup: int = 1, repeats: int = 3, seed: int = 42,
              precision: str = "fp32", device: torch.device | None = None,
              max_rope_scaling_factor: float = 2.0,
              backends: list[str] | None = None) -> list[dict]:
    """Compare attention backends and cache modes with a paired 2x2 design."""
    device = device or next(model.parameters()).device
    if new_tokens < 1 or warmup < 0 or repeats < 1:
        raise ValueError("new_tokens/repeats must be positive and warmup nonnegative")
    original_config = model.config
    if max_rope_scaling_factor < original_config.rope_scaling_factor:
        raise ValueError("max_rope_scaling_factor cannot be below the checkpoint's configured factor")
    if not float(max_rope_scaling_factor).is_integer():
        raise ValueError("max_rope_scaling_factor must be an integer multiple")
    backends = backends or ["manual", "sdpa"]
    if not backends or any(name not in {"manual", "sdpa"} for name in backends):
        raise ValueError("backends must contain 'manual' and/or 'sdpa'")
    max_context = int(model.config.block_size * max_rope_scaling_factor)
    supported = [length for length in contexts if 1 <= length <= max_context]
    skipped = [length for length in contexts if length not in supported]
    generator = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    original_backends = [block.attention.backend for block in model.blocks]
    results = []
    autocast_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    try:
        for length in supported:
            # Keep the checkpoint's original RoPE behavior within its trained
            # window. For longer prompts, use linear position interpolation and
            # record the factor so the extrapolated measurement is explicit.
            factor = max(original_config.rope_scaling_factor,
                         float(math.ceil(length / original_config.block_size)))
            model.config = replace(original_config, rope_scaling_factor=factor)
            for block in model.blocks:
                block.attention.rope_scaling_factor = factor
            prompt = torch.randint(model.config.vocab_size, (1, length), generator=generator,
                                   device=device, dtype=torch.long)
            row = {"context_length": length, "rope_scaling_factor": factor,
                   "precision": precision, "device": str(device),
                   "skipped_contexts": skipped}
            for backend in backends:
                paired = {}
                for mode, use_cache in (("cache", True), ("no_cache", False)):
                    for _ in range(warmup):
                        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                            _run(model, prompt, new_tokens, use_cache, device,
                                 cache_dtype=(autocast_dtype if autocast_dtype is not None
                                              else next(model.parameters()).dtype),
                                 backend=backend)
                    measurements = []
                    for _ in range(repeats):
                        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                            measurements.append(_run(
                                model, prompt, new_tokens, use_cache, device,
                                cache_dtype=(autocast_dtype if autocast_dtype is not None
                                             else next(model.parameters()).dtype),
                                backend=backend))
                    paired[mode] = {
                        key: statistics.median(item[key] for item in measurements)
                        for key in measurements[0]
                    }
                paired["speedup_tokens_per_second"] = (
                    paired["cache"]["tokens_per_second"] /
                    max(paired["no_cache"]["tokens_per_second"], 1e-12))
                row[backend] = paired
            # Retain the original top-level SDPA fields for existing report readers.
            if "sdpa" in row:
                row["cache"] = row["sdpa"]["cache"]
                row["no_cache"] = row["sdpa"]["no_cache"]
                row["speedup_tokens_per_second"] = row["sdpa"]["speedup_tokens_per_second"]
            row["backend_speedups"] = {
                backend: row[backend]["speedup_tokens_per_second"] for backend in backends
            }
            results.append(row)
    finally:
        model.config = original_config
        for block, backend in zip(model.blocks, original_backends):
            block.attention.rope_scaling_factor = original_config.rope_scaling_factor
            block.attention.backend = backend
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--contexts", nargs="+", type=int, default=[128, 512, 1024, 2048])
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rope-scaling-factor", type=float, default=2.0,
                        help="maximum linear RoPE scaling for prompts beyond checkpoint block_size")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--backends", nargs="+", choices=("manual", "sdpa"),
                        default=["manual", "sdpa"])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", default="reports/benchmark_kv.json")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    results = benchmark(model, contexts=args.contexts, new_tokens=args.new_tokens,
                        warmup=args.warmup, repeats=args.repeats, seed=args.seed,
                        precision=args.precision, device=device,
                        max_rope_scaling_factor=args.max_rope_scaling_factor,
                        backends=args.backends)
    report = {"checkpoint": args.checkpoint, "model_config": model.config.__dict__,
              "rope_scaling_policy": "checkpoint factor within block_size; linear interpolation beyond it, up to max_rope_scaling_factor",
              "max_rope_scaling_factor": args.max_rope_scaling_factor,
              "seed": args.seed, "warmup": args.warmup, "repeats": args.repeats,
              "first_token_latency_definition": "prompt prefill plus first next-token prediction",
              "next_token_latency_definition": "decode-loop duration per subsequent generated token, excluding prefill and first token",
              "environment": environment_info(args.seed),
              "attention_backends": args.backends,
              "results": results}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["context_length", "rope_scaling_factor", "precision", "device", "backend", "mode", "first_token_latency_ms",
                  "next_token_latency_ms", "tokens_per_second", "peak_vram_bytes",
                  "generated_tokens", "speedup_tokens_per_second"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            for backend in args.backends:
                for mode in ("cache", "no_cache"):
                    writer.writerow({"context_length": row["context_length"],
                                     "rope_scaling_factor": row["rope_scaling_factor"],
                                     "precision": row["precision"], "device": row["device"],
                                     "backend": backend, "mode": mode,
                                     **row[backend][mode],
                                     "speedup_tokens_per_second": row[backend]["speedup_tokens_per_second"]})
    _write_svg(results, output.with_suffix(".svg"))
    print(json.dumps(report, indent=2))


def _write_svg(results: list[dict], path: Path) -> None:
    """Write a dependency-free throughput chart for cache/no-cache runs."""
    width, height = 760, 460
    left, right, top, bottom = 80, 30, 35, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    backends = [name for name in ("manual", "sdpa") if results and name in results[0]]
    series = [(backend, mode) for backend in backends for mode in ("cache", "no_cache")]
    values = [row[backend][mode]["tokens_per_second"]
              for row in results for backend, mode in series]
    ymax = max(values, default=1.0) * 1.1 or 1.0
    contexts = [row["context_length"] for row in results]
    x_positions = [left + plot_w * (index + 0.5) / max(1, len(contexts)) for index in range(len(contexts))]
    bar_w = min(38, plot_w / max(1, len(contexts)) / (len(series) + 1))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="380" y="24" text-anchor="middle" font-family="sans-serif" font-size="18">Decode throughput: attention backend × KV cache</text>']
    for tick in range(6):
        y_value = ymax * tick / 5
        y = top + plot_h - plot_h * tick / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{y_value:.1f}</text>')
    for index, row in enumerate(results):
        center = x_positions[index]
        for series_index, (backend, mode) in enumerate(series):
            palette = {("manual", "cache"): "#2474b5", ("manual", "no_cache"): "#7da7d9",
                       ("sdpa", "cache"): "#e07a2d", ("sdpa", "no_cache"): "#f2b27e"}
            offset = (series_index - (len(series) - 1) / 2) * bar_w
            color = palette[(backend, mode)]
            value = row[backend][mode]["tokens_per_second"]
            bar_h = plot_h * value / ymax
            x, y = center + offset - bar_w/2, top + plot_h - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{center:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{row["context_length"]}</text>')
    palette = {("manual", "cache"): "#2474b5", ("manual", "no_cache"): "#7da7d9",
               ("sdpa", "cache"): "#e07a2d", ("sdpa", "no_cache"): "#f2b27e"}
    legend = [(f"{backend} / {mode.replace('_', ' ')}", palette[(backend, mode)])
              for backend, mode in series]
    for index, (label, color) in enumerate(legend):
        x = 90 + index * (570 / max(1, len(legend)))
        parts.append(f'<rect x="{x}" y="42" width="12" height="12" fill="{color}"/><text x="{x+18}" y="53" font-family="sans-serif" font-size="12">{label}</text>')
    parts += [f'<text x="{width/2}" y="{height-22}" text-anchor="middle" font-family="sans-serif" font-size="13">Prompt context length (tokens)</text>',
              f'<text transform="translate(20 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Generated tokens / second</text>',
              '</svg>']
    path.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()

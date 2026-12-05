"""Per-output-channel INT8 weight-only PTQ size/quality benchmark.

Weights are quantized and stored as INT8, then dequantized to FP32 for the
quality measurement. This script does not claim native INT8 compute speedup.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.environment import environment_info
from src.models.gpt import GPT, GPTConfig
from src.training.trainer import _batch, _ppl, load_tokens


def quantize_state(state: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """Symmetric per-row INT8 quantization for matrices; retain vectors in FP32."""
    packed = {}
    for name, value in state.items():
        tensor = value.detach().cpu().float().contiguous()
        if tensor.ndim < 2:
            packed[name] = {"value": tensor}
            continue
        rows = tensor.reshape(tensor.shape[0], -1)
        scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        qweight = torch.round(rows / scale).clamp(-127, 127).to(torch.int8)
        packed[name] = {"qweight": qweight.reshape(tensor.shape),
                        "scale": scale.reshape(tensor.shape[0], *([1] * (tensor.ndim - 1)))}
    return packed


def dequantize_state(packed: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Restore a quantized state dict as FP32 tensors for reference evaluation."""
    restored = {}
    for name, item in packed.items():
        if "value" in item:
            restored[name] = item["value"].float()
        else:
            restored[name] = item["qweight"].float() * item["scale"].float()
    return restored


@torch.inference_mode()
def _evaluate(model: GPT, tokens: torch.Tensor, *, device: torch.device,
              batch_size: int, block_size: int, batches: int, repeats: int) -> dict:
    model.eval()
    losses, timings = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for repeat in range(repeats):
        generator = torch.Generator(device="cpu").manual_seed(20261205 + repeat)
        batch_losses = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(batches):
            x, y = _batch(tokens, batch_size, block_size, device, generator)
            logits = model(x)
            batch_losses.append(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)).item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - started)
        losses.append(sum(batch_losses) / len(batch_losses))
    loss = sum(losses) / len(losses)
    median_seconds = statistics.median(timings)
    return {"validation_loss": loss, "validation_perplexity": _ppl(loss),
            "validation_tokens_per_second": batches * batch_size * block_size / median_seconds,
            "measurement_seconds_median": median_seconds,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}


def run(checkpoint_path: str, validation_path: str, output_path: str,
        *, device_name: str = "auto", batch_size: int = 1,
        batches: int = 20, repeats: int = 3) -> dict:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available()
                          else "cpu" if device_name == "auto" else device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = GPTConfig(**checkpoint["model_config"])
    model = GPT(config).to(device)
    original = {key: value.detach().cpu().float() for key, value in checkpoint["model_state"].items()}
    model.load_state_dict(original)
    tokens = load_tokens(validation_path, config.vocab_size)
    baseline = _evaluate(model, tokens, device=device, batch_size=batch_size,
                         block_size=config.block_size, batches=batches, repeats=repeats)
    packed = quantize_state(original)
    quant_path = Path(output_path).with_suffix(".int8.pt")
    quant_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "mini-gpt-int8-weight-only-v1", "model_config": config.__dict__,
                "quantization": "symmetric per-output-row, scale=max(abs(weight))/127",
                "state": packed}, quant_path)
    quantized_state = dequantize_state(packed)
    model.load_state_dict(quantized_state)
    quantized = _evaluate(model, tokens, device=device, batch_size=batch_size,
                          block_size=config.block_size, batches=batches, repeats=repeats)
    source_bytes = sum(value.numel() * value.element_size() for value in original.values())
    packed_bytes = sum(t.numel() * t.element_size() for item in packed.values() for t in item.values())
    report = {
        "source_checkpoint": str(checkpoint_path), "quantized_checkpoint": str(quant_path),
        "method": "symmetric per-output-row INT8 weight-only PTQ",
        "evaluation_note": "Quantized weights are dequantized to FP32 before evaluation; throughput is not native INT8 performance.",
        "parameters": model.parameter_count(), "device": str(device),
        "environment": environment_info(20261205),
        "validation": {"batch_size": batch_size, "context_length": config.block_size,
                       "batches_per_repeat": batches, "repeats": repeats},
        "storage": {"fp32_model_state_bytes": source_bytes, "int8_payload_and_scales_bytes": packed_bytes,
                    "compression_ratio": source_bytes / max(packed_bytes, 1),
                    "source_training_checkpoint_file_bytes_not_directly_comparable": Path(checkpoint_path).stat().st_size,
                    "int8_checkpoint_file_bytes": quant_path.stat().st_size},
        "fp32": baseline, "int8_dequantized": quantized,
        "ppl_relative_change_percent": 100 * (quantized["validation_perplexity"] - baseline["validation_perplexity"]) / max(baseline["validation_perplexity"], 1e-12),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation-tokens", default="artifacts/validation_tokens.pt")
    parser.add_argument("--output", default="reports/benchmark_int8.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.batches, args.repeats) <= 0:
        parser.error("batch-size, batches, and repeats must be positive")
    run(args.checkpoint, args.validation_tokens, args.output, device_name=args.device,
        batch_size=args.batch_size, batches=args.batches, repeats=args.repeats)


if __name__ == "__main__":
    main()

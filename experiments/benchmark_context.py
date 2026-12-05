"""Zero-shot RoPE interpolation and synthetic needle retrieval benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import ByteLevelBPE


def make_prompt(tokenizer: ByteLevelBPE, total_tokens: int, needle: str,
                position: float) -> tuple[torch.Tensor, str]:
    """Create a fixed-token-length prompt with a key/value needle at relative position."""
    if total_tokens < 8 or not 0.0 <= position <= 1.0:
        raise ValueError("total_tokens must be >= 8 and position in [0, 1]")
    filler = "The meadow was quiet and the little animals wandered through the forest. "
    prefix_ids = tokenizer.encode(filler)
    needle_ids = tokenizer.encode(needle)
    if len(needle_ids) >= total_tokens:
        raise ValueError("needle is too long for requested context")
    ids = []
    while len(ids) < total_tokens - len(needle_ids):
        ids.extend(prefix_ids)
    ids = ids[:total_tokens - len(needle_ids)]
    start = min(int(len(ids) * position), len(ids))
    ids[start:start] = needle_ids
    return torch.tensor([ids], dtype=torch.long), tokenizer.decode(ids)


@torch.inference_mode()
def evaluate(checkpoint: str, tokenizer_path: str, output: str, contexts: list[int],
             factors: list[float], positions: list[float], repeats: int,
             device_name: str) -> dict:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if not contexts or any(context <= 0 for context in contexts):
        raise ValueError("contexts must contain positive lengths")
    if not positions or any(not 0.0 <= p <= 1.0 for p in positions):
        raise ValueError("positions must be nonempty and within [0, 1]")
    device = torch.device(device_name if device_name != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    base_config = dict(raw["model_config"])
    tokenizer = ByteLevelBPE.load(tokenizer_path)
    if tokenizer.vocab_size != base_config["vocab_size"]:
        raise ValueError("tokenizer vocabulary size does not match checkpoint")
    results = []
    for context in contexts:
        if context < base_config["block_size"]:
            factor = 1.0
        else:
            factor = context / base_config["block_size"]
        if factor not in factors or (context < base_config["block_size"] and factor != 1.0):
            continue
        config = GPTConfig(**{**base_config, "rope_scaling_factor": factor})
        model = GPT(config).to(device)
        model.load_state_dict(raw["model_state"])
        model.eval()
        for position in positions:
            correct = 0
            samples = []
            for sample_idx in range(repeats):
                answer = f"{(sample_idx * 7919 + 1237) % 10000:04d}"
                key = f"KEY{sample_idx:02d}"
                # ByteLevelBPE is reversible, but require the token sequence to
                # round-trip before using decoded continuation for exact match.
                needle = f"Remember: {key} has secret code {answer}. Answer:"
                prompt, _ = make_prompt(tokenizer, context, needle, position)
                prompt = prompt.to(device)
                # Greedy continuation; exact string match means strict retrieval.
                generated = model.generate(prompt, max_new_tokens=16, temperature=1.0,
                                           top_k=1, use_cache=True)
                text = tokenizer.decode(generated[0, context:].tolist(), skip_special_tokens=True)
                hit = answer in text
                correct += int(hit)
                samples.append({"key": key, "expected": answer, "generated": text,
                                "correct": hit})
            results.append({"context_length": context, "scaling_factor": factor,
                            "needle_position": position, "correct": correct,
                            "total": repeats, "accuracy": correct / repeats,
                            "samples": samples})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report = {
        "checkpoint": str(Path(checkpoint)), "method": "linear RoPE position interpolation",
        "checkpoint_configured_context": int(base_config["block_size"] * base_config.get("rope_scaling_factor", 1.0)),
        "zero_shot": bool(raw.get("run_config", {}).get("training", {}).get("sequence_length", base_config["block_size"]) < max(contexts, default=0)),
        "warning": "Synthetic NIAH is diagnostic, not evidence of general retrieval ability; report exact training context and sample counts.",
        "environment": {"device": str(device), "torch": torch.__version__,
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "results": results,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--factors", nargs="+", type=float, default=[1.0, 2.0, 4.0])
    parser.add_argument("--positions", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default="reports/benchmark_context.json")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.tokenizer, args.output, args.contexts,
             args.factors, args.positions, args.repeats, args.device)


if __name__ == "__main__":
    main()

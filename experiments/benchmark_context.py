"""Zero-shot RoPE interpolation and synthetic needle retrieval benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data.niah import make_keys, make_prompt, parse_four_digit_answer
from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import ByteLevelBPE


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
    benchmark_keys = make_keys(repeats, seed=99173)
    for context in contexts:
        trained_factor = float(base_config.get("rope_scaling_factor", 1.0))
        factor = max(trained_factor, context / base_config["block_size"])
        if factor not in factors:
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
                key = benchmark_keys[sample_idx]
                # ByteLevelBPE is reversible, but require the token sequence to
                # round-trip before using decoded continuation for exact match.
                needle = f"Remember: {key} has secret code {answer}."
                query = (f"\nQuestion: What is the secret code for {key}? "
                         "Reply with exactly the four-digit code.\nAnswer:")
                prompt, prompt_text = make_prompt(tokenizer, context, needle, query, position)
                prompt = prompt.to(device)
                # Greedy continuation; only a standalone four-digit answer is a hit.
                generated = model.generate(prompt, max_new_tokens=12, temperature=1.0,
                                           top_k=1, eos_id=tokenizer.eos_id, use_cache=True)
                text = tokenizer.decode(generated[0, context:].tolist(), skip_special_tokens=True)
                predicted = parse_four_digit_answer(text)
                hit = predicted == answer
                correct += int(hit)
                samples.append({"key": key, "expected": answer, "generated": text,
                                "predicted_answer": predicted, "correct": hit,
                                "prompt_ends_with_query": prompt_text.endswith(query)})
            results.append({"context_length": context, "scaling_factor": factor,
                            "needle_position": position, "correct": correct,
                            "total": repeats, "accuracy": correct / repeats,
                            "samples": samples})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report = {
        "checkpoint": str(Path(checkpoint)), "method": "linear RoPE position interpolation",
        "key_format": "KEY-[A-Z0-9]{8}",
        "answer_match_policy": "generated continuation must contain exactly four digits, then EOS or whitespace only",
        "checkpoint_configured_context": int(base_config["block_size"] * base_config.get("rope_scaling_factor", 1.0)),
        "checkpoint_rope_scaling_factor": float(base_config.get("rope_scaling_factor", 1.0)),
        "evaluation_rope_policy": "preserve checkpoint factor for shorter prompts; increase only when context exceeds checkpoint block_size",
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
    parser.add_argument("--contexts", nargs="+", type=int, default=[128, 512, 1024, 2048])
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

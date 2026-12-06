"""Zero-shot RoPE interpolation and synthetic needle retrieval benchmark."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import ByteLevelBPE


def make_prompt(tokenizer: ByteLevelBPE, total_tokens: int, needle: str,
                query: str, position: float) -> tuple[torch.Tensor, str]:
    """Place a fact in the context and append its query at the prompt's end."""
    if total_tokens < 8 or not 0.0 <= position <= 1.0:
        raise ValueError("total_tokens must be >= 8 and position in [0, 1]")
    filler = "The meadow was quiet and the little animals wandered through the forest. "
    prefix_ids = tokenizer.encode(filler)
    needle_ids = tokenizer.encode(needle)
    query_ids = tokenizer.encode(query)
    if tokenizer.decode(needle_ids) != needle or tokenizer.decode(query_ids) != query:
        raise ValueError("needle and query must round-trip through the tokenizer")
    filler_budget = total_tokens - len(needle_ids) - len(query_ids)
    if filler_budget < 0:
        raise ValueError("needle and final query are too long for requested context")
    body_ids = []
    while len(body_ids) < filler_budget:
        body_ids.extend(prefix_ids)
    body_ids = body_ids[:filler_budget]
    start = min(int(len(body_ids) * position), len(body_ids))
    ids = body_ids[:start] + needle_ids + body_ids[start:] + query_ids
    if len(ids) != total_tokens:
        raise AssertionError("constructed prompt does not match requested token length")
    decoded = tokenizer.decode(ids)
    if not decoded.endswith(query) or decoded.count(needle) != 1:
        raise AssertionError("prompt must contain one needle and end with its query")
    return torch.tensor([ids], dtype=torch.long), decoded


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
                key = f"KEY{sample_idx:02d}"
                # ByteLevelBPE is reversible, but require the token sequence to
                # round-trip before using decoded continuation for exact match.
                needle = f"Remember: {key} has secret code {answer}."
                query = (f"\nQuestion: What is the secret code for {key}? "
                         "Reply with exactly the four-digit code.\nAnswer:")
                prompt, prompt_text = make_prompt(tokenizer, context, needle, query, position)
                prompt = prompt.to(device)
                # Greedy continuation; only a standalone four-digit answer is a hit.
                generated = model.generate(prompt, max_new_tokens=16, temperature=1.0,
                                           top_k=1, use_cache=True)
                text = tokenizer.decode(generated[0, context:].tolist(), skip_special_tokens=True)
                match = re.search(r"(?<!\d)(\d{4})(?!\d)", text)
                predicted = match.group(1) if match else None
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

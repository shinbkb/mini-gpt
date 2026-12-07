"""Synthetic Needle-in-a-Haystack prompt and supervised-example utilities."""
from __future__ import annotations

from dataclasses import dataclass
import random
import re
import string

import torch

from src.tokenizer.bpe import ByteLevelBPE


# Benchmark and default training haystack. Keep this string unchanged so
# `experiments.benchmark_context` stays comparable with previous reports.
DEFAULT_FILLER = (
    "The meadow was quiet and the little animals wandered through the forest. "
)

# Training-only haystack: several TinyStories-like sentences, none of which
# contain the needle phrasing, so attention is not trained on one repeated loop.
CURRICULUM_FILLERS = (
    DEFAULT_FILLER,
    "Once upon a time a small bird sang near the river until the sun went down. ",
    "The children played in the garden and then they went inside for supper. ",
    "A friendly dog waited by the wooden gate and wagged its tail happily. ",
    "The old lantern glowed softly while the wind moved through the tall grass. ",
)


@dataclass(frozen=True)
class NIAHExample:
    key: str
    answer: str
    context_length: int
    position: float
    prompt_ids: list[int]
    target_ids: list[int]


def make_keys(count: int, *, seed: int) -> list[str]:
    """Return unique keys in the shared public format used by all splits."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    alphabet = string.ascii_uppercase + string.digits
    keys: list[str] = []
    used: set[str] = set()
    while len(keys) < count:
        suffix = "".join(rng.choice(alphabet) for _ in range(8))
        key = f"KEY-{suffix}"
        if key not in used:
            keys.append(key)
            used.add(key)
    return keys


def parse_four_digit_answer(text: str) -> str | None:
    """Accept only a complete four-digit response (optional surrounding space)."""
    match = re.fullmatch(r"\s*(\d{4})\s*", text)
    return match.group(1) if match else None


def make_needle(key: str, answer: str, *, mark: bool = False) -> str:
    """Build the fact sentence; optional markers are training-only scaffolding."""
    fact = f"Remember: {key} has secret code {answer}."
    return f">>> {fact} <<<" if mark else fact


def make_query(key: str) -> str:
    return (f"\nQuestion: What is the secret code for {key}? "
            "Reply with exactly the four-digit code.\nAnswer:")


def make_prompt(tokenizer: ByteLevelBPE, total_tokens: int, needle: str,
                query: str, position: float,
                fillers: list[str] | tuple[str, ...] | None = None,
                filler_offset: int = 0) -> tuple[torch.Tensor, str]:
    """Create an exact-length context with one fact and its query at the end."""
    if total_tokens < 8 or not 0.0 <= position <= 1.0:
        raise ValueError("total_tokens must be >= 8 and position in [0, 1]")
    filler_texts = list(fillers) if fillers else [DEFAULT_FILLER]
    if any(not text for text in filler_texts):
        raise ValueError("fillers must be nonempty strings")
    needle_ids = tokenizer.encode(needle)
    query_ids = tokenizer.encode(query)
    if tokenizer.decode(needle_ids) != needle or tokenizer.decode(query_ids) != query:
        raise ValueError("needle and query must round-trip through the tokenizer")
    filler_budget = total_tokens - len(needle_ids) - len(query_ids)
    if filler_budget < 0:
        raise ValueError("needle and final query are too long for requested context")
    body_ids: list[int] = []
    # Rotate the filler order so training prompts do not all begin with the
    # same sentence. The default benchmark path still uses its original filler.
    index = filler_offset % len(filler_texts)
    while len(body_ids) < filler_budget:
        piece = tokenizer.encode(filler_texts[index % len(filler_texts)])
        if not piece:
            raise ValueError("filler encoded to an empty token sequence")
        body_ids.extend(piece)
        index += 1
    body_ids = body_ids[:filler_budget]
    start = min(int(len(body_ids) * position), len(body_ids))
    ids = body_ids[:start] + needle_ids + body_ids[start:] + query_ids
    if len(ids) != total_tokens:
        raise AssertionError("constructed prompt does not match requested token length")
    decoded = tokenizer.decode(ids)
    if not decoded.endswith(query) or decoded.count(needle) != 1:
        raise AssertionError("prompt must contain one needle and end with its query")
    return torch.tensor([ids], dtype=torch.long), decoded


def make_examples(tokenizer: ByteLevelBPE, *, count: int, contexts: list[int],
                  positions: list[float], seed: int, split: str,
                  max_context: int = 2040,
                  fillers: list[str] | tuple[str, ...] | None = None,
                  mark_needle: bool = False) -> list[NIAHExample]:
    """Generate deterministic SFT samples with a shared key format.

    ``split`` is metadata for the caller only; it is deliberately absent from
    the visible key so train, validation, and benchmark prompts have the same
    key distribution. Independent seeds provide disjoint key sets.
    """
    if count <= 0 or not contexts or any(c < 32 or c > max_context for c in contexts):
        raise ValueError("count and contexts must be positive and within max_context")
    if not positions or any(not 0.0 <= p <= 1.0 for p in positions):
        raise ValueError("positions must be nonempty and within [0, 1]")
    rng = random.Random(seed)
    settings = [(context, position) for context in contexts for position in positions]
    rng.shuffle(settings)
    examples = []
    keys = make_keys(count, seed=seed)
    for index, key in enumerate(keys):
        answer = f"{rng.randrange(10000):04d}"
        context, position = settings[index % len(settings)]
        needle = make_needle(key, answer, mark=mark_needle)
        query = make_query(key)
        prompt_ids, _ = make_prompt(tokenizer, context, needle, query, position,
                                    fillers=fillers,
                                    filler_offset=(rng.randrange(len(fillers))
                                                   if fillers else 0))
        target_ids = tokenizer.encode(f" {answer}", add_eos=True)
        if context + len(target_ids) > max_context:
            raise ValueError("context plus target answer exceeds model context")
        examples.append(NIAHExample(key, answer, context, position,
                                   prompt_ids[0].tolist(), target_ids))
    return examples


def collate_examples(examples: list[NIAHExample], *, pad_id: int,
                     device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad right; train loss only on answer and EOS tokens, never on the prompt."""
    if not examples:
        raise ValueError("cannot collate an empty batch")
    full = [item.prompt_ids + item.target_ids for item in examples]
    max_len = max(map(len, full))
    if max_len < 2:
        raise ValueError("examples must contain at least two tokens")
    padded = [seq + [pad_id] * (max_len - len(seq)) for seq in full]
    input_ids = torch.tensor(padded, dtype=torch.long, device=device)[:, :-1]
    labels = torch.full_like(input_ids, -100)
    supervised_tokens = 0
    for row, item in enumerate(examples):
        start = len(item.prompt_ids) - 1
        stop = start + len(item.target_ids)
        labels[row, start:stop] = torch.tensor(item.target_ids, dtype=torch.long, device=device)
        supervised_tokens += len(item.target_ids)
    return input_ids, labels, supervised_tokens

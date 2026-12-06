import pytest
import torch

from experiments.benchmark_context import evaluate, make_prompt
from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import ByteLevelBPE


@pytest.fixture
def tokenizer():
    return ByteLevelBPE().train(
        ["The meadow was quiet and the little animals wandered through the forest. "
         "Remember: KEY00 has secret code 1237. Question: What is the secret code? "
         "Reply with exactly the four-digit code. Answer:"] * 20,
        vocab_size=400,
    )


@pytest.mark.parametrize("position", [0.1, 0.5, 0.9])
def test_prompt_puts_query_after_single_needle_at_exact_context(tokenizer, position):
    needle = "Remember: KEY00 has secret code 1237."
    query = "\nQuestion: What is the secret code for KEY00? Reply with exactly the four-digit code.\nAnswer:"

    input_ids, prompt = make_prompt(tokenizer, 128, needle, query, position)

    assert input_ids.shape == (1, 128)
    assert prompt.endswith(query)
    assert prompt.count(needle) == 1
    assert tokenizer.decode(input_ids[0].tolist()) == prompt


def test_prompt_rejects_fact_and_query_larger_than_context(tokenizer):
    with pytest.raises(ValueError, match="too long"):
        make_prompt(tokenizer, 8, "a" * 20, "b" * 20, 0.5)


def test_evaluation_preserves_checkpoint_rope_factor_for_shorter_contexts(tmp_path, tokenizer):
    config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=128,
                       rope_scaling_factor=2.0, n_layers=1, d_model=8,
                       n_heads=2, d_ff=16, dropout=0.0)
    checkpoint = tmp_path / "best.pt"
    torch.save({"model_config": config.__dict__,
                "model_state": GPT(config).state_dict(),
                "run_config": {"training": {"sequence_length": 256}}}, checkpoint)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    report = evaluate(str(checkpoint), str(tokenizer_path), str(tmp_path / "report.json"),
                      contexts=[128, 256], factors=[2.0], positions=[0.5],
                      repeats=1, device_name="cpu")

    assert [row["scaling_factor"] for row in report["results"]] == [2.0, 2.0]
    assert all(row["samples"][0]["prompt_ends_with_query"] for row in report["results"])

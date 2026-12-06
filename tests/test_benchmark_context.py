import pytest
import torch

from src.data.niah import collate_examples, make_examples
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


def test_finetuning_data_uses_disjoint_keys_and_masks_prompt_loss(tokenizer):
    train = make_examples(tokenizer, count=3, contexts=[128], positions=[0.5],
                          seed=10, split="train", max_context=256)
    valid = make_examples(tokenizer, count=2, contexts=[128], positions=[0.5],
                          seed=11, split="valid", max_context=256)
    assert {item.key for item in train}.isdisjoint({item.key for item in valid})
    assert all(item.key.startswith("TRAIN-") for item in train)
    assert all(item.key.startswith("VALID-") for item in valid)

    x, labels, supervised = collate_examples(train[:2], pad_id=256, device=torch.device("cpu"))
    assert x.shape == labels.shape
    assert supervised == sum(len(item.target_ids) for item in train[:2])
    for row, item in enumerate(train[:2]):
        start = len(item.prompt_ids) - 1
        stop = start + len(item.target_ids)
        assert torch.all(labels[row, :start] == -100)
        assert labels[row, start:stop].tolist() == item.target_ids
        assert torch.all(labels[row, stop:] == -100)


def test_finetuning_long_prompt_leaves_room_for_answer(tokenizer):
    examples = make_examples(tokenizer, count=1, contexts=[2040], positions=[0.5],
                             seed=12, split="train", max_context=2048)
    assert len(examples[0].prompt_ids) + len(examples[0].target_ids) <= 2048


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

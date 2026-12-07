import pytest
import torch

from src.data.niah import (CURRICULUM_FILLERS, DEFAULT_FILLER, collate_examples,
                           make_examples, make_keys, make_needle, make_query,
                           parse_four_digit_answer)
from experiments.finetune_niah import _validation_generation, set_dropout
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


@pytest.mark.parametrize("text,expected", [
    (" 0427 ", "0427"), ("0427Once", None), ("code 0427", None), ("427", None),
])
def test_parse_answer_requires_exact_four_digit_response(text, expected):
    assert parse_four_digit_answer(text) == expected


def test_make_keys_is_reproducible_and_uses_shared_format():
    first = make_keys(50, seed=99173)
    second = make_keys(50, seed=99173)
    assert first == second
    assert len(set(first)) == len(first)
    assert all(len(key) == 12 and key.startswith("KEY-") for key in first)


def test_finetuning_data_uses_disjoint_keys_and_masks_prompt_loss(tokenizer):
    train = make_examples(tokenizer, count=3, contexts=[128], positions=[0.5],
                          seed=10, split="train", max_context=256)
    valid = make_examples(tokenizer, count=2, contexts=[128], positions=[0.5],
                          seed=11, split="valid", max_context=256)
    assert {item.key for item in train}.isdisjoint({item.key for item in valid})
    benchmark_keys = set(make_keys(20, seed=99173))
    assert ({item.key for item in train} | {item.key for item in valid}).isdisjoint(benchmark_keys)
    assert all(len(item.key) == 12 and item.key.startswith("KEY-") for item in train + valid)

    x, labels, supervised = collate_examples(train[:2], pad_id=256, device=torch.device("cpu"))
    assert x.shape == labels.shape
    assert supervised == sum(len(item.target_ids) for item in train[:2])
    for row, item in enumerate(train[:2]):
        start = len(item.prompt_ids) - 1
        stop = start + len(item.target_ids)
        assert torch.all(labels[row, :start] == -100)
        assert labels[row, start:stop].tolist() == item.target_ids
        assert torch.all(labels[row, stop:] == -100)


def test_make_examples_balances_context_and_position_settings(tokenizer):
    examples = make_examples(tokenizer, count=18, contexts=[128, 160],
                             positions=[0.1, 0.5, 0.9], seed=23,
                             split="train", max_context=256)
    assert {(item.context_length, item.position) for item in examples} == {
        (context, position) for context in [128, 160] for position in [0.1, 0.5, 0.9]
    }
    assert all(sum(item.context_length == context for item in examples) == 9
               for context in [128, 160])

def test_finetuning_long_prompt_leaves_room_for_answer(tokenizer):
    examples = make_examples(tokenizer, count=1, contexts=[2040], positions=[0.5],
                             seed=12, split="train", max_context=2048)
    assert len(examples[0].prompt_ids) + len(examples[0].target_ids) <= 2048


def test_validation_generation_uses_stopping_token_and_reports_group_accuracy(tokenizer):
    example = make_examples(tokenizer, count=1, contexts=[128], positions=[0.5],
                            seed=32, split="valid", max_context=256)[0]

    class PerfectGenerator:
        training = True

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def generate(self, prompt, *, max_new_tokens, temperature, top_k, eos_id, use_cache):
            assert eos_id == tokenizer.eos_id
            target = torch.tensor([example.target_ids], dtype=torch.long, device=prompt.device)
            return torch.cat((prompt, target), dim=1)

    model = PerfectGenerator()
    result = _validation_generation(model, [example], tokenizer=tokenizer,
                                    device=torch.device("cpu"), precision="fp32")
    assert result["accuracy"] == 1.0
    assert result["format_accuracy"] == 1.0
    assert result["digit_accuracy"] == 1.0
    assert result["groups"]["context_128"] == {"correct": 1, "total": 1}
    assert result["groups"]["position_0.5"] == {"correct": 1, "total": 1}
    assert model.training


def test_validation_generation_reports_format_without_exact_digit_copy(tokenizer):
    example = make_examples(tokenizer, count=1, contexts=[128], positions=[0.5],
                            seed=32, split="valid", max_context=256)[0]
    wrong = tokenizer.encode(" 7777", add_eos=True)

    class FormatOnlyGenerator:
        training = True

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def generate(self, prompt, *, max_new_tokens, temperature, top_k, eos_id, use_cache):
            return torch.cat((prompt, torch.tensor([wrong], device=prompt.device)), dim=1)

    result = _validation_generation(FormatOnlyGenerator(), [example], tokenizer=tokenizer,
                                    device=torch.device("cpu"), precision="fp32")
    assert example.answer != "7777"
    assert result["accuracy"] == 0.0
    assert result["format_accuracy"] == 1.0
    assert 0.0 <= result["digit_accuracy"] < 1.0


def test_curriculum_prompts_mark_needle_and_rotate_fillers(tokenizer):
    needle = make_needle("KEY-ABCDEFGH", "1237", mark=True)
    query = make_query("KEY-ABCDEFGH")
    ids, prompt = make_prompt(tokenizer, 160, needle, query, 1.0,
                              fillers=CURRICULUM_FILLERS)
    assert ids.shape == (1, 160)
    assert prompt.endswith(query)
    assert ">>> Remember: KEY-ABCDEFGH has secret code 1237. <<<" in prompt
    assert prompt.count(needle) == 1
    assert any(filler.strip() and filler.strip() in prompt
               for filler in CURRICULUM_FILLERS if filler != DEFAULT_FILLER)


def test_make_examples_can_use_training_scaffolding(tokenizer):
    examples = make_examples(tokenizer, count=3, contexts=[128], positions=[1.0],
                             seed=41, split="train", max_context=256,
                             fillers=CURRICULUM_FILLERS, mark_needle=True)
    decoded = tokenizer.decode(examples[0].prompt_ids)
    assert decoded.endswith(make_query(examples[0].key))
    assert make_needle(examples[0].key, examples[0].answer, mark=True) in decoded


def test_set_dropout_clears_attention_and_ffn_rates():
    config = GPTConfig(vocab_size=32, block_size=16, n_layers=1, d_model=8,
                       n_heads=2, d_ff=16, dropout=0.1)
    model = GPT(config)
    set_dropout(model, 0.0)
    assert model.embedding_dropout.p == 0.0
    assert model.blocks[0].attention.dropout == 0.0
    dropouts = [module.p for module in model.modules() if isinstance(module, torch.nn.Dropout)]
    assert dropouts and all(rate == 0.0 for rate in dropouts)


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

import json

import pytest

from experiments.benchmark_niah_ft import compare


def _report(checkpoint, key="KEY-ABCDEFGH"):
    return {"checkpoint": checkpoint, "results": [{
        "context_length": 128, "needle_position": 0.5,
        "correct": 1, "total": 1, "accuracy": 1.0,
        "samples": [{"key": key, "expected": "1234"}],
    }]}


def test_compare_writes_outputs_for_identical_test_pairs(tmp_path):
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    before.write_text(json.dumps(_report("base")))
    after.write_text(json.dumps(_report("tuned")))

    result = compare(str(before), str(after), str(tmp_path / "comparison.json"))

    assert result["baseline_accuracy"] == result["finetuned_accuracy"] == 1.0
    assert (tmp_path / "comparison.csv").is_file()
    assert (tmp_path / "comparison.svg").is_file()


def test_compare_rejects_different_key_answer_pairs(tmp_path):
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    before.write_text(json.dumps(_report("base")))
    after.write_text(json.dumps(_report("tuned", key="KEY-XYZABCDE")))

    with pytest.raises(ValueError, match="identical key/answer pairs"):
        compare(str(before), str(after), str(tmp_path / "comparison.json"))

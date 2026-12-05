import torch

from experiments.benchmark_int8 import dequantize_state, quantize_state


def test_weight_only_int8_round_trip_is_bounded_and_compresses_matrices():
    torch.manual_seed(11)
    state = {"linear.weight": torch.randn(16, 32),
             "embedding.weight": torch.randn(20, 8),
             "norm.weight": torch.randn(16)}
    packed = quantize_state(state)
    restored = dequantize_state(packed)
    assert packed["linear.weight"]["qweight"].dtype == torch.int8
    assert packed["norm.weight"]["value"].dtype == torch.float32
    for key, original in state.items():
        assert restored[key].shape == original.shape
        assert torch.isfinite(restored[key]).all()
    torch.testing.assert_close(restored["linear.weight"], state["linear.weight"], rtol=0.02, atol=0.02)
    matrix_payload = sum(x.numel() * x.element_size() for item in packed.values() for x in item.values())
    original_bytes = sum(x.numel() * x.element_size() for x in state.values())
    assert matrix_payload < original_bytes

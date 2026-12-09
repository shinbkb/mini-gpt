"""CUDA INT8 GEMM Linear layers used by the M6 native hybrid inference path."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class NativeInt8Linear(nn.Module):
    """Dynamic per-row activation quantization and per-output-channel INT8 weights."""

    def __init__(self, source: nn.Linear):
        super().__init__()
        weight = source.weight.detach().float().contiguous()
        scale = weight.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        quantized = torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8)
        # Save K x N contiguously so decode does not transpose the weights per token.
        self.register_buffer("weight_q_t", quantized.t().contiguous())
        self.register_buffer("weight_scale", scale.contiguous())
        self.register_buffer(
            "bias", None if source.bias is None else source.bias.detach().float().contiguous()
        )
        self.in_features = source.in_features
        self.out_features = source.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cuda":
            raise RuntimeError("Native INT8 Linear inference requires a CUDA GPU with torch._int_mm.")
        if not hasattr(torch, "_int_mm"):
            raise RuntimeError("This PyTorch build does not provide torch._int_mm for CUDA INT8 GEMM.")
        original_shape = x.shape
        flat = x.reshape(-1, self.in_features).float().contiguous()
        x_scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        x_q = torch.round(flat / x_scale).clamp(-127, 127).to(torch.int8).contiguous()
        rows = x_q.shape[0]
        padded_rows = max(32, ((rows + 31) // 32) * 32)
        if padded_rows != rows:
            x_q = F.pad(x_q, (0, 0, 0, padded_rows - rows))
        accum = torch._int_mm(x_q, self.weight_q_t)
        out = accum[:rows].float() * x_scale * self.weight_scale.unsqueeze(0)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*original_shape[:-1], self.out_features).to(dtype=x.dtype)


def replace_linear_layers(module: nn.Module) -> int:
    """Replace every Linear child recursively, returning the number converted."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, NativeInt8Linear(child))
            replaced += 1
        else:
            replaced += replace_linear_layers(child)
    return replaced

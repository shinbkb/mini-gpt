"""Per-layer key/value cache for autoregressive decoding."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LayerKV:
    """K/V tensors shaped ``(batch, heads, sequence, head_dim)``."""
    key: torch.Tensor
    value: torch.Tensor


class KVCache:
    """Mutable per-layer K/V cache, optionally backed by fixed-size buffers.

    Supplying ``max_length`` allocates each layer's storage on first use and
    writes new keys/values into the next free positions. The default retains
    the original dynamically concatenated behavior for compatibility.
    """
    def __init__(self, n_layers: int, max_length: int | None = None) -> None:
        if n_layers <= 0:
            raise ValueError("n_layers must be positive")
        if max_length is not None and max_length <= 0:
            raise ValueError("max_length must be positive")
        self.layers: list[LayerKV | None] = [None] * n_layers
        self.max_length = max_length
        self._buffers: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers
        self._lengths = [0] * n_layers

    def preallocate(self, batch_size: int, n_heads: int, head_dim: int, *,
                    device: torch.device, dtype: torch.dtype) -> None:
        """Allocate fixed cache storage before a timed prefill/decode run."""
        if self.max_length is None:
            raise ValueError("preallocation requires max_length")
        if min(batch_size, n_heads, head_dim) <= 0:
            raise ValueError("cache dimensions must be positive")
        shape = (batch_size, n_heads, self.max_length, head_dim)
        for index, buffers in enumerate(self._buffers):
            if buffers is None:
                key_buffer = torch.empty(shape, device=device, dtype=dtype)
                value_buffer = torch.empty_like(key_buffer)
                self._buffers[index] = (key_buffer, value_buffer)
            elif (buffers[0].shape != shape or buffers[0].device != device
                  or buffers[0].dtype != dtype):
                raise ValueError("requested preallocation differs from existing cache storage")

    def __len__(self) -> int:
        lengths = {entry.key.shape[-2] for entry in self.layers if entry is not None}
        if len(lengths) > 1:
            raise RuntimeError("KV cache layers have inconsistent sequence lengths")
        return lengths.pop() if lengths else 0

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> LayerKV:
        if not 0 <= layer_idx < len(self.layers):
            raise IndexError("layer_idx outside cache")
        if key.ndim != 4 or value.shape != key.shape:
            raise ValueError("key and value must have matching (batch, heads, sequence, head_dim) shapes")
        previous = self.layers[layer_idx]
        if self.max_length is not None:
            start = self._lengths[layer_idx]
            end = start + key.shape[-2]
            if end > self.max_length:
                raise ValueError("new K/V tensors exceed preallocated cache capacity")
            buffers = self._buffers[layer_idx]
            if buffers is None:
                key_buffer = key.new_empty((*key.shape[:2], self.max_length, key.shape[-1]))
                value_buffer = value.new_empty((*value.shape[:2], self.max_length, value.shape[-1]))
                self._buffers[layer_idx] = (key_buffer, value_buffer)
            else:
                key_buffer, value_buffer = buffers
                if (key_buffer.shape[:2] != key.shape[:2] or key_buffer.shape[-1] != key.shape[-1]
                        or key_buffer.device != key.device or key_buffer.dtype != key.dtype):
                    raise ValueError("new K/V tensors are incompatible with preallocated cache")
            key_buffer, value_buffer = self._buffers[layer_idx]
            key_buffer[:, :, start:end].copy_(key)
            value_buffer[:, :, start:end].copy_(value)
            self._lengths[layer_idx] = end
            entry = LayerKV(key_buffer[:, :, :end], value_buffer[:, :, :end])
            self.layers[layer_idx] = entry
            return entry
        if previous is not None:
            if previous.key.shape[:2] != key.shape[:2] or previous.key.shape[-1] != key.shape[-1]:
                raise ValueError("new K/V tensors are incompatible with cached batch/head dimensions")
            if previous.key.device != key.device or previous.key.dtype != key.dtype:
                raise ValueError("new K/V tensors must match cached device and dtype")
            key = torch.cat((previous.key, key), dim=-2)
            value = torch.cat((previous.value, value), dim=-2)
        entry = LayerKV(key, value)
        self.layers[layer_idx] = entry
        return entry

    def clear(self) -> None:
        self.layers = [None] * len(self.layers)
        self._lengths = [0] * len(self.layers)

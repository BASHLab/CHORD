"""Finite scalar quantization with mixed-radix integer indices."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch
from torch import nn


@dataclass
class QuantizedTensor:
    reconstructed: torch.Tensor
    scalar_codes: torch.Tensor
    indices: torch.Tensor


class FiniteScalarQuantizer(nn.Module):
    """Finite scalar quantization with mixed-radix integer indices."""

    def __init__(self, levels: tuple[int, ...] | list[int], eps: float = 1e-3):
        super().__init__()
        if not levels or min(levels) < 2:
            raise ValueError("Every FSQ dimension must have at least two levels")
        self.levels = tuple(int(level) for level in levels)
        self.eps = float(eps)
        self.register_buffer("_levels", torch.tensor(self.levels, dtype=torch.float32))
        basis = [1]
        for level in self.levels[:-1]:
            basis.append(basis[-1] * level)
        self.register_buffer("_basis", torch.tensor(basis, dtype=torch.long))

    @property
    def vocabulary_size(self) -> int:
        return prod(self.levels)

    def bound(self, values: torch.Tensor) -> torch.Tensor:
        # Bound each scalar before mapping it to a discrete level.
        half_level = (self._levels - 1) * (1 - self.eps) / 2
        offset = torch.where(self._levels.remainder(2).eq(1), 0.0, 0.5)
        shift = torch.tan(offset / half_level)
        return torch.tanh(values + shift) * half_level - offset

    def _codes_to_indices(self, rounded: torch.Tensor) -> torch.Tensor:
        half_width = torch.div(self._levels.long(), 2, rounding_mode="floor")
        digits = rounded.long() + half_width
        max_digits = self._levels.long() - 1
        digits = torch.minimum(torch.maximum(digits, torch.zeros_like(digits)), max_digits)
        return torch.sum(digits * self._basis, dim=-1)

    def _indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        digits = torch.stack(
            [
                torch.div(indices.long(), int(basis), rounding_mode="floor").remainder(level)
                for basis, level in zip(self._basis.tolist(), self.levels)
            ],
            dim=-1,
        )
        half_width = torch.div(self._levels.long(), 2, rounding_mode="floor")
        rounded = digits - half_width
        return rounded.to(self._levels.dtype) / half_width.to(self._levels.dtype)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``(batch, fsq_dim, time)`` and return values plus indices."""

        time_major = values.permute(0, 2, 1).contiguous()
        bounded = self.bound(time_major)
        rounded = torch.round(bounded)
        straight_through = bounded + (rounded - bounded).detach()
        half_width = torch.div(self._levels.long(), 2, rounding_mode="floor")
        scalar_codes = straight_through / half_width
        indices = self._codes_to_indices(rounded)
        return scalar_codes.permute(0, 2, 1).contiguous(), indices

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        return self._indices_to_codes(indices).permute(0, 2, 1).contiguous()


class FSQBottleneck(nn.Module):
    """Learned projection into and out of the fixed FSQ scalar grid."""

    def __init__(self, in_channels: int, levels: tuple[int, ...] | list[int]):
        super().__init__()
        self.project_in = nn.Conv1d(in_channels, len(levels), kernel_size=1)
        self.fsq = FiniteScalarQuantizer(levels)
        self.project_out = nn.Conv1d(len(levels), in_channels, kernel_size=1)

    @property
    def vocabulary_size(self) -> int:
        return self.fsq.vocabulary_size

    def forward(self, values: torch.Tensor) -> QuantizedTensor:
        scalar_codes, indices = self.fsq(self.project_in(values))
        return QuantizedTensor(
            reconstructed=self.project_out(scalar_codes),
            scalar_codes=scalar_codes,
            indices=indices,
        )

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self.project_out(self.fsq.indices_to_codes(indices))


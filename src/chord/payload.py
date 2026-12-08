"""Encoded-payload bit accounting.

Checkpoint parameters are not part of the per-window payload.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from math import prod
from typing import Any, Mapping

from .config import ExperimentConfig


@dataclass(frozen=True)
class PayloadSummary:
    raw_bits: int
    fsq_bits: int
    normalization_bits: int
    raw_bits_per_value: int = 32

    @property
    def payload_bits(self) -> int:
        return self.fsq_bits + self.normalization_bits

    @property
    def compression_ratio(self) -> float:
        return self.raw_bits / self.payload_bits

    @property
    def bits_per_scalar(self) -> float:
        raw_scalars = self.raw_bits / self.raw_bits_per_value
        return self.payload_bits / raw_scalars


def bits_per_fsq_position(levels: tuple[int, ...]) -> int:
    """Number of bits needed for one mixed-radix FSQ index."""

    return math.ceil(math.log2(prod(levels)))


def summarize_payload(
    payload: Mapping[str, Any],
    config: ExperimentConfig,
    *,
    stop_scale: int | None = None,
    prefix_length: int | None = None,
) -> PayloadSummary:
    if stop_scale is not None and prefix_length is not None:
        raise ValueError("Use either stop_scale or prefix_length, not both")
    raw_bits = 0
    fsq_bits = 0
    normalization_bits = 0

    for modality in config.modalities:
        entry = payload["modalities"][modality]
        batch = int(entry["mean"].shape[0])
        channels = config.channels[modality]
        raw_bits += (
            batch
            * channels
            * int(entry["input_length"])
            * config.raw_bits_per_value
        )
        # One mean and one standard deviation per batch item and channel.
        normalization_bits += (
            2 * batch * channels * config.normalization_bits_per_stat
        )

        scales = config.modality_scales[modality]
        if prefix_length is not None:
            scales = scales[: min(max(1, int(prefix_length)), len(scales))]
        elif stop_scale is not None:
            if stop_scale not in scales:
                raise ValueError(f"Scale {stop_scale} is unavailable for {modality}")
            scales = scales[: scales.index(stop_scale) + 1]
        for scale in scales:
            bits = bits_per_fsq_position(config.scale_configs[scale].fsq_levels)
            scale_payload = entry["scales"][str(scale)]
            fsq_bits += int(scale_payload["shared"].numel()) * bits
            fsq_bits += int(scale_payload["private"].numel()) * bits

    return PayloadSummary(
        raw_bits=raw_bits,
        fsq_bits=fsq_bits,
        normalization_bits=normalization_bits,
        raw_bits_per_value=config.raw_bits_per_value,
    )


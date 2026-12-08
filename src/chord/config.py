"""Dataset, architecture, and rate configuration loading."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ScaleConfig:
    """Shared width, private width, atom length, and FSQ levels."""

    n_shared: int
    n_private: int
    atom_len: int
    fsq_levels: tuple[int, ...]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ScaleConfig":
        return cls(
            n_shared=int(value["n_shared"]),
            n_private=int(value["n_private"]),
            atom_len=int(value["atom_len"]),
            fsq_levels=tuple(int(level) for level in value["fsq_levels"]),
        )


@dataclass(frozen=True)
class DatasetConfig:
    """Modality layout, data splits, and loss settings."""

    name: str
    data_subdir: str
    modalities: tuple[str, ...]
    channels: dict[str, int]
    lengths: dict[str, int]
    atom_lens: dict[str, int]
    train_split: tuple[str, ...]
    validation_split: tuple[str, ...]
    test_split: tuple[str, ...]
    modality_weights: dict[str, float]
    stft_modalities: tuple[str, ...] = ()
    dtw_modalities: tuple[str, ...] = ()
    correlation_modalities: tuple[str, ...] = ()
    label_offset: int = 0

    @classmethod
    def load(cls, path: str | Path) -> "DatasetConfig":
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle)
        return cls(
            name=str(value["name"]),
            data_subdir=str(value.get("data_subdir", "")),
            modalities=tuple(value["modalities"]),
            channels={key: int(item) for key, item in value["channels"].items()},
            lengths={key: int(item) for key, item in value["lengths"].items()},
            atom_lens={key: int(item) for key, item in value["atom_lens"].items()},
            train_split=tuple(value["splits"]["train"]),
            validation_split=tuple(value["splits"]["validation"]),
            test_split=tuple(value["splits"]["test"]),
            modality_weights={
                key: float(item) for key, item in value.get("modality_weights", {}).items()
            },
            stft_modalities=tuple(value.get("stft_modalities", ())),
            dtw_modalities=tuple(value.get("dtw_modalities", ())),
            correlation_modalities=tuple(value.get("correlation_modalities", ())),
            label_offset=int(value.get("label_offset", 0)),
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete architecture and rate configuration for one checkpoint."""

    dataset: str
    target_cr: float
    modalities: tuple[str, ...]
    channels: dict[str, int]
    lengths: dict[str, int]
    atom_lens: dict[str, int]
    modality_scales: dict[str, tuple[int, ...]]
    scale_configs: dict[int, ScaleConfig]
    latent_width: int = 256
    stem_width: int = 64
    stem_stride: int = 2
    normalization_bits_per_stat: int = 32
    raw_bits_per_value: int = 32

    @classmethod
    def load(
        cls,
        rate_path: str | Path,
        dataset_path: str | Path,
        *,
        latent_width: int = 256,
    ) -> "ExperimentConfig":
        dataset = DatasetConfig.load(dataset_path)
        with Path(rate_path).open(encoding="utf-8") as handle:
            rate = json.load(handle)

        modalities = tuple(rate["modality_channels"])
        missing = set(modalities) - set(dataset.modalities)
        if missing:
            raise ValueError(f"Rate config contains unknown modalities: {sorted(missing)}")

        scales = {
            modality: tuple(int(scale) for scale in rate["mod_scales"][modality])
            for modality in modalities
        }
        active = {scale for values in scales.values() for scale in values}
        scale_configs = {
            scale: ScaleConfig.from_mapping(rate["scale_configs"][str(scale)])
            for scale in sorted(active, reverse=True)
        }
        result = cls(
            dataset=str(rate.get("dataset", dataset.name)),
            target_cr=float(rate["target_cr"]),
            modalities=modalities,
            channels={key: int(rate["modality_channels"][key]) for key in modalities},
            lengths={key: int(rate["modality_lengths"][key]) for key in modalities},
            atom_lens={key: int(dataset.atom_lens[key]) for key in modalities},
            modality_scales=scales,
            scale_configs=scale_configs,
            latent_width=int(rate.get("latent_width", latent_width)),
            normalization_bits_per_stat=int(rate.get("normalization_bits_per_stat", 32)),
            raw_bits_per_value=int(rate.get("raw_bits_per_value", 32)),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.modalities:
            raise ValueError("At least one modality is required")
        for modality in self.modalities:
            if self.channels[modality] < 1 or self.lengths[modality] < 1:
                raise ValueError(f"Invalid shape for {modality}")
            if not self.modality_scales[modality]:
                raise ValueError(f"No scales configured for {modality}")
            if tuple(sorted(self.modality_scales[modality], reverse=True)) != self.modality_scales[modality]:
                raise ValueError(f"Scales must be ordered coarse-to-fine for {modality}")
        for scale, config in self.scale_configs.items():
            if scale < 1 or min(config.fsq_levels) < 2:
                raise ValueError(f"Invalid scale configuration at {scale}")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["scale_configs"] = {
            str(scale): asdict(config) for scale, config in self.scale_configs.items()
        }
        return value


def experiment_from_dict(value: Mapping[str, Any]) -> ExperimentConfig:
    """Restore an :class:`ExperimentConfig` saved inside a checkpoint."""

    config = ExperimentConfig(
        dataset=str(value["dataset"]),
        target_cr=float(value["target_cr"]),
        modalities=tuple(value["modalities"]),
        channels={key: int(item) for key, item in value["channels"].items()},
        lengths={key: int(item) for key, item in value["lengths"].items()},
        atom_lens={key: int(item) for key, item in value["atom_lens"].items()},
        modality_scales={
            key: tuple(int(scale) for scale in item)
            for key, item in value["modality_scales"].items()
        },
        scale_configs={
            int(scale): ScaleConfig.from_mapping(item)
            for scale, item in value["scale_configs"].items()
        },
        latent_width=int(value.get("latent_width", 256)),
        stem_width=int(value.get("stem_width", 64)),
        stem_stride=int(value.get("stem_stride", 2)),
        normalization_bits_per_stat=int(value.get("normalization_bits_per_stat", 32)),
        raw_bits_per_value=int(value.get("raw_bits_per_value", 32)),
    )
    config.validate()
    return config


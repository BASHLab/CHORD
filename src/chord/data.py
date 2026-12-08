"""Loader for native-resolution CHORD windows."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import DatasetConfig, ExperimentConfig


class PTWindowDataset(Dataset):
    """Load `.pt` dictionaries without resampling or modality concatenation."""

    def __init__(
        self,
        root: str | Path,
        split_entries: Sequence[str],
        dataset_config: DatasetConfig,
        experiment_config: ExperimentConfig,
    ):
        self.root = Path(root)
        self.dataset_config = dataset_config
        self.experiment_config = experiment_config
        self.paths: list[Path] = []
        for entry in split_entries:
            entry_path = self.root / entry
            if entry_path.is_dir():
                self.paths.extend(entry_path.rglob("*.pt"))
            elif entry_path.is_file() and entry_path.suffix == ".pt":
                self.paths.append(entry_path)
        self.paths = sorted(set(self.paths))
        if not self.paths:
            raise FileNotFoundError(
                f"No .pt windows found under {self.root} for {list(split_entries)}"
            )

    def __len__(self) -> int:
        return len(self.paths)

    @staticmethod
    def _channels_first(values: torch.Tensor, channels: int) -> torch.Tensor:
        values = torch.as_tensor(values).float()
        if values.ndim == 1 and channels == 1:
            return values.unsqueeze(0)
        if values.ndim != 2:
            raise ValueError(f"Expected a 2D modality tensor, found {tuple(values.shape)}")
        if values.shape[0] == channels:
            return values
        if values.shape[1] == channels:
            return values.transpose(0, 1).contiguous()
        raise ValueError(f"Cannot identify channel dimension in {tuple(values.shape)}")

    @staticmethod
    def _align_length(values: torch.Tensor, target_length: int) -> torch.Tensor:
        if values.shape[-1] > target_length:
            return values[..., :target_length]
        if values.shape[-1] < target_length:
            missing = target_length - values.shape[-1]
            return torch.cat((values, values[..., -1:].expand(-1, missing)), dim=-1)
        return values

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], int, str]:
        window = torch.load(self.paths[index], map_location="cpu", weights_only=False)
        modalities: dict[str, torch.Tensor] = {}
        for modality in self.experiment_config.modalities:
            if modality not in window:
                raise KeyError(f"{self.paths[index]} does not contain {modality}")
            values = self._channels_first(
                window[modality], self.experiment_config.channels[modality]
            )
            modalities[modality] = self._align_length(
                values, self.experiment_config.lengths[modality]
            )
        label = window.get("label", 0)
        if torch.is_tensor(label):
            label = int(label.item())
        label = int(label) + self.dataset_config.label_offset
        return modalities, label, str(self.paths[index])


def _seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def build_loader(
    root: str | Path,
    split_entries: Sequence[str],
    dataset_config: DatasetConfig,
    experiment_config: ExperimentConfig,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
) -> DataLoader:
    dataset = PTWindowDataset(root, split_entries, dataset_config, experiment_config)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=_seed_worker,
    )


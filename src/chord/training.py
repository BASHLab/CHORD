"""CHORD optimizer and training loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
from typing import Iterable, Mapping

import numpy as np
import torch
from torch import nn

from .checkpoint import CHECKPOINT_FORMAT_VERSION
from .config import DatasetConfig, ExperimentConfig
from .losses import CHORDObjective, ObjectiveConfig
from .model import CHORD


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 150
    learning_rate: float = 2e-4
    warmup_epochs: int = 10
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    seed: int = 0
    stage: str = "reconstruction"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: CHORD, config: TrainingConfig) -> torch.optim.Optimizer:
    """Build optimizer groups for each model component."""

    dictionary_ids = {id(parameter) for parameter in model.shared_dictionaries.parameters()}
    dictionary_ids.update(id(parameter) for parameter in model.private_dictionaries.parameters())
    synthesis_only = [
        parameter
        for parameter in model.shared_decoders.parameters()
        if id(parameter) not in dictionary_ids
    ]
    synthesis_only.extend(
        parameter
        for parameter in model.private_decoders.parameters()
        if id(parameter) not in dictionary_ids
    )
    lr = config.learning_rate
    return torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": lr},
            {"params": model.shared_dictionaries.parameters(), "lr": lr * 5},
            {"params": model.private_dictionaries.parameters(), "lr": lr * 5},
            {"params": model.shared_projectors.parameters(), "lr": lr * 2},
            {"params": model.private_projectors.parameters(), "lr": lr * 2},
            {"params": model.shared_unprojectors.parameters(), "lr": lr * 2},
            {"params": model.private_unprojectors.parameters(), "lr": lr * 2},
            {"params": synthesis_only, "lr": lr * 2},
            {"params": model.shared_quantizers.parameters(), "lr": lr},
            {"params": model.private_quantizers.parameters(), "lr": lr},
            {"params": model.decoders.parameters(), "lr": lr},
        ],
        weight_decay=config.weight_decay,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainingConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(epoch: int) -> float:
        if config.warmup_epochs and epoch < config.warmup_epochs:
            return 0.1 + 0.9 * (epoch + 1) / config.warmup_epochs
        remaining = max(1, config.epochs - config.warmup_epochs)
        progress = min(1.0, (epoch - config.warmup_epochs + 1) / remaining)
        return max(1e-7 / config.learning_rate, 0.5 * (1 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _move_batch(
    batch: Mapping[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {modality: values.to(device).float() for modality, values in batch.items()}


def train_epoch(
    model: CHORD,
    loader: Iterable,
    objective: CHORDObjective,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: TrainingConfig,
) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    steps = 0
    for modalities, _labels, _paths in loader:
        inputs = _move_batch(modalities, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs)
        losses = objective(output, inputs, stage=config.stage)
        losses["total"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        model.normalize_dictionaries()
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach())
        steps += 1
    return {name: value / max(steps, 1) for name, value in totals.items()}


@torch.no_grad()
def validate(
    model: CHORD,
    loader: Iterable,
    objective: CHORDObjective,
    device: torch.device,
    config: TrainingConfig,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    steps = 0
    for modalities, _labels, _paths in loader:
        inputs = _move_batch(modalities, device)
        output = model(inputs)
        losses = objective(output, inputs, stage=config.stage)
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach())
        steps += 1
    return {name: value / max(steps, 1) for name, value in totals.items()}


def save_checkpoint(
    path: str | Path,
    model: CHORD,
    optimizer: torch.optim.Optimizer,
    experiment: ExperimentConfig,
    training: TrainingConfig,
    objective: ObjectiveConfig,
    *,
    epoch: int,
    validation_loss: float,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "epoch": epoch,
            "validation_loss": validation_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "experiment_config": experiment.to_dict(),
            "training_config": asdict(training),
            "objective_config": asdict(objective),
        },
        path,
    )


def make_objective(
    dataset: DatasetConfig, config: ObjectiveConfig | None = None
) -> CHORDObjective:
    return CHORDObjective(dataset, config or ObjectiveConfig())


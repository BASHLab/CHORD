#!/usr/bin/env python3
"""Run a small CHORD train, encode, decode, and checkpoint-load cycle."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import torch

from _common import PROJECT_ROOT  # noqa: F401
from chord.checkpoint import load_checkpoint
from chord.config import DatasetConfig, ExperimentConfig, ScaleConfig
from chord.losses import CHORDObjective
from chord.model import CHORD
from chord.payload import summarize_payload
from chord.training import TrainingConfig, build_optimizer, save_checkpoint


def tiny_configs() -> tuple[DatasetConfig, ExperimentConfig]:
    modalities = ("accelerometer", "temperature")
    dataset = DatasetConfig(
        name="synthetic",
        data_subdir="",
        modalities=modalities,
        channels={"accelerometer": 3, "temperature": 1},
        lengths={"accelerometer": 64, "temperature": 32},
        atom_lens={"accelerometer": 5, "temperature": 3},
        train_split=(),
        validation_split=(),
        test_split=(),
        modality_weights={name: 1.0 for name in modalities},
    )
    experiment = ExperimentConfig(
        dataset="synthetic",
        target_cr=8,
        modalities=modalities,
        channels=dataset.channels,
        lengths=dataset.lengths,
        atom_lens=dataset.atom_lens,
        modality_scales={"accelerometer": (4, 2), "temperature": (2, 1)},
        scale_configs={
            4: ScaleConfig(2, 2, 5, (3, 3)),
            2: ScaleConfig(2, 2, 3, (3, 3)),
            1: ScaleConfig(1, 1, 3, (3,)),
        },
        latent_width=8,
        stem_width=8,
    )
    experiment.validate()
    return dataset, experiment


def main() -> None:
    torch.manual_seed(0)
    dataset, experiment = tiny_configs()
    model = CHORD(experiment)
    objective = CHORDObjective(dataset)
    training = TrainingConfig(epochs=1)
    optimizer = build_optimizer(model, training)
    inputs = {
        "accelerometer": torch.randn(2, 3, 64),
        "temperature": torch.randn(2, 1, 32),
    }

    model.train()
    output = model(inputs)
    loss = objective(output, inputs, stage="reconstruction")["total"]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    model.normalize_dictionaries()

    model.eval()
    payload = model.encode(inputs)
    reconstruction = model.decode(payload)
    rate = summarize_payload(payload, experiment)

    with tempfile.TemporaryDirectory() as directory:
        checkpoint_path = Path(directory) / "checkpoint.pt"
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            experiment,
            training,
            objective.config,
            epoch=1,
            validation_loss=float(loss.detach()),
        )
        restored = CHORD(experiment, use_scale_dropout=False)
        load_checkpoint(restored, checkpoint_path)
        restored.eval()
        restored_reconstruction = restored.decode(restored.encode(inputs))

    maximum_difference = max(
        float((reconstruction[name] - restored_reconstruction[name]).abs().max())
        for name in experiment.modalities
    )
    result = {
        "loss": float(loss.detach()),
        "compression_ratio": rate.compression_ratio,
        "maximum_checkpoint_round_trip_difference": maximum_difference,
        "reconstruction_shapes": {
            name: list(values.shape) for name, values in reconstruction.items()
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

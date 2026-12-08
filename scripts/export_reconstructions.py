#!/usr/bin/env python3
"""Export native-grid CHORD reconstructions."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from _common import PROJECT_ROOT  # noqa: F401
from chord.checkpoint import load_checkpoint
from chord.config import DatasetConfig, ExperimentConfig
from chord.data import build_loader
from chord.model import CHORD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--rate-config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prefix-length", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset = DatasetConfig.load(args.dataset_config)
    experiment = ExperimentConfig.load(args.rate_config, args.dataset_config)
    split = {
        "train": dataset.train_split,
        "validation": dataset.validation_split,
        "test": dataset.test_split,
    }[args.split]
    loader = build_loader(
        args.data_root,
        split,
        dataset,
        experiment,
        batch_size=args.batch_size,
        shuffle=False,
        seed=0,
    )
    model = CHORD(experiment, use_scale_dropout=False).to(device)
    load_checkpoint(model, args.checkpoint)
    model.eval()
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    output_index = 0
    for modalities, labels, source_paths in loader:
        inputs = {name: values.to(device).float() for name, values in modalities.items()}
        payload = model.encode(inputs)
        reconstruction = model.decode(
            payload, prefix_length=args.prefix_length, device=device
        )
        for item in range(labels.shape[0]):
            record = {
                modality: values[item].detach().cpu().transpose(0, 1).contiguous()
                for modality, values in reconstruction.items()
            }
            record["label"] = int(labels[item])
            record["source_path"] = source_paths[item]
            torch.save(record, output_root / f"{output_index:08d}.pt")
            output_index += 1
    print(f"Wrote {output_index} reconstructed windows to {output_root}")


if __name__ == "__main__":
    main()


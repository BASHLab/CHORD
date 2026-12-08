#!/usr/bin/env python3
"""Evaluate CHORD reconstruction fidelity and realized payload rate."""

from __future__ import annotations

import argparse
import json

import torch

from _common import PROJECT_ROOT  # noqa: F401
from chord.checkpoint import load_checkpoint
from chord.config import DatasetConfig, ExperimentConfig
from chord.data import build_loader
from chord.metrics import ReconstructionAccumulator
from chord.model import CHORD
from chord.payload import PayloadSummary, summarize_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--rate-config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefix-length", type=int)
    parser.add_argument("--max-batches", type=int)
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
        num_workers=args.num_workers,
    )
    model = CHORD(experiment, use_scale_dropout=False).to(device)
    load_checkpoint(model, args.checkpoint)
    model.eval()

    fidelity = ReconstructionAccumulator()
    raw_bits = fsq_bits = normalization_bits = 0
    for batch_index, (modalities, _labels, _paths) in enumerate(loader):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        inputs = {name: values.to(device).float() for name, values in modalities.items()}
        payload = model.encode(inputs)
        reconstruction = model.decode(
            payload, prefix_length=args.prefix_length, device=device
        )
        fidelity.update(reconstruction, inputs)
        rate = summarize_payload(
            payload, experiment, prefix_length=args.prefix_length
        )
        raw_bits += rate.raw_bits
        fsq_bits += rate.fsq_bits
        normalization_bits += rate.normalization_bits

    rate = PayloadSummary(raw_bits, fsq_bits, normalization_bits)
    result = {
        "dataset": experiment.dataset,
        "target_cr": experiment.target_cr,
        "prefix_length": args.prefix_length,
        "realized_cr": rate.compression_ratio,
        "raw_bits": rate.raw_bits,
        "fsq_bits": rate.fsq_bits,
        "normalization_bits": rate.normalization_bits,
        **fidelity.compute(),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


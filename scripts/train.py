#!/usr/bin/env python3
"""Train one CHORD checkpoint at one dataset-level payload target."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

import torch

from _common import PROJECT_ROOT  # noqa: F401 - also adds src/ to sys.path
from chord.checkpoint import load_checkpoint
from chord.config import DatasetConfig, ExperimentConfig
from chord.data import build_loader
from chord.losses import ObjectiveConfig
from chord.model import CHORD
from chord.training import (
    TrainingConfig,
    build_optimizer,
    build_scheduler,
    make_objective,
    save_checkpoint,
    set_seed,
    train_epoch,
    validate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--rate-config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=("reconstruction", "hybrid"), default="reconstruction")
    parser.add_argument("--initialize-from")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-validation-batches", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--disable-scale-dropout", action="store_true")
    return parser.parse_args()


def limit_batches(loader, limit: int | None):
    return loader if limit is None else islice(loader, limit)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    dataset = DatasetConfig.load(args.dataset_config)
    experiment = ExperimentConfig.load(args.rate_config, args.dataset_config)
    training = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        seed=args.seed,
        stage=args.stage,
    )
    objective_config = ObjectiveConfig()

    train_loader = build_loader(
        args.data_root,
        dataset.train_split,
        dataset,
        experiment,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    validation_loader = build_loader(
        args.data_root,
        dataset.validation_split,
        dataset,
        experiment,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    model = CHORD(
        experiment, use_scale_dropout=not args.disable_scale_dropout
    ).to(device)
    if args.initialize_from:
        load_checkpoint(model, args.initialize_from)
        print(json.dumps({"initialize_from": args.initialize_from}))

    objective = make_objective(dataset, objective_config).to(device)
    optimizer = build_optimizer(model, training)
    scheduler = build_scheduler(optimizer, training)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    for epoch in range(1, training.epochs + 1):
        train_metrics = train_epoch(
            model, limit_batches(train_loader, args.max_train_batches), objective, optimizer, device, training
        )
        validation_metrics = validate(
            model, limit_batches(validation_loader, args.max_validation_batches), objective, device, training
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        print(json.dumps(record, sort_keys=True))
        validation_loss = validation_metrics["total"]
        if validation_loss < best:
            best = validation_loss
            save_checkpoint(
                output / "best.pt",
                model,
                optimizer,
                experiment,
                training,
                objective_config,
                epoch=epoch,
                validation_loss=validation_loss,
            )

    save_checkpoint(
        output / "final.pt",
        model,
        optimizer,
        experiment,
        training,
        objective_config,
        epoch=training.epochs,
        validation_loss=best,
    )


if __name__ == "__main__":
    main()


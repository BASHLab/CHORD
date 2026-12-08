"""Reconstruction fidelity metrics."""

from __future__ import annotations

from typing import Mapping

import torch


class ReconstructionAccumulator:
    """Accumulate dataset-level errors before forming NMSE and SNR."""

    def __init__(self) -> None:
        self.squared_error = 0.0
        self.absolute_error = 0.0
        self.signal_energy = 0.0
        self.count = 0

    def update(self, reconstruction: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor]) -> None:
        for modality, reference in target.items():
            difference = (reconstruction[modality] - reference).double()
            self.squared_error += float(difference.square().sum())
            self.absolute_error += float(difference.abs().sum())
            self.signal_energy += float(reference.double().square().sum())
            self.count += reference.numel()

    def compute(self) -> dict[str, float]:
        if not self.count:
            raise RuntimeError("No reconstruction samples were accumulated")
        squared_error = max(self.squared_error, 1e-12)
        signal_energy = max(self.signal_energy, 1e-12)
        return {
            "mse": self.squared_error / self.count,
            "mae": self.absolute_error / self.count,
            "nmse": self.squared_error / signal_energy,
            "snr_db": 10.0 * float(torch.log10(torch.tensor(signal_energy / squared_error))),
        }


def reconstruction_metrics(
    reconstruction: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    squared_error = torch.zeros((), dtype=torch.float64)
    absolute_error = torch.zeros((), dtype=torch.float64)
    signal_energy = torch.zeros((), dtype=torch.float64)
    count = 0
    for modality, reference in target.items():
        estimate = reconstruction[modality]
        difference = (estimate - reference).double().cpu()
        squared_error += difference.square().sum()
        absolute_error += difference.abs().sum()
        signal_energy += reference.double().cpu().square().sum()
        count += reference.numel()
    mse = squared_error / count
    mae = absolute_error / count
    nmse = squared_error / signal_energy.clamp_min(1e-12)
    snr = 10 * torch.log10(signal_energy.clamp_min(1e-12) / squared_error.clamp_min(1e-12))
    return {
        "mse": float(mse),
        "mae": float(mae),
        "nmse": float(nmse),
        "snr_db": float(snr),
    }


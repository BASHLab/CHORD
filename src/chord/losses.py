"""Reconstruction and shape losses used for training."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .config import DatasetConfig
from .model import CHORDOutput


def correlation_loss(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    reconstruction = reconstruction - reconstruction.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    reconstruction = reconstruction / reconstruction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    target = target / target.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return (1 - (reconstruction * target).sum(dim=-1)).mean()


class MultiResolutionSTFTLoss(nn.Module):
    """Spectral convergence plus log-magnitude loss at multiple FFT sizes."""

    def __init__(self, fft_sizes: tuple[int, ...] = (64, 128, 256, 512)):
        super().__init__()
        self.fft_sizes = fft_sizes
        for fft_size in fft_sizes:
            self.register_buffer(
                f"window_{fft_size}", torch.hann_window(fft_size), persistent=False
            )

    def forward(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        reconstruction = reconstruction.flatten(0, 1)
        target = target.flatten(0, 1)
        losses = []
        for fft_size in self.fft_sizes:
            length = max(reconstruction.shape[-1], fft_size)
            if reconstruction.shape[-1] < length:
                pad = length - reconstruction.shape[-1]
                rec = F.pad(reconstruction, (0, pad))
                ref = F.pad(target, (0, pad))
            else:
                rec, ref = reconstruction, target
            window = getattr(self, f"window_{fft_size}")
            rec_spectrum = torch.stft(
                rec,
                n_fft=fft_size,
                hop_length=fft_size // 4,
                win_length=fft_size,
                window=window,
                return_complex=True,
                pad_mode="constant",
            ).abs().clamp_min(1e-7)
            ref_spectrum = torch.stft(
                ref,
                n_fft=fft_size,
                hop_length=fft_size // 4,
                win_length=fft_size,
                window=window,
                return_complex=True,
                pad_mode="constant",
            ).abs().clamp_min(1e-7)
            convergence = (ref_spectrum - rec_spectrum).norm() / ref_spectrum.norm().clamp_min(1e-7)
            log_magnitude = F.l1_loss(rec_spectrum.log(), ref_spectrum.log())
            losses.append(convergence + log_magnitude)
        return torch.stack(losses).mean()


def pairwise_squared_distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return (first.unsqueeze(2) - second.unsqueeze(1)).square().sum(dim=-1)


def soft_dtw_distance(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    gamma: float = 0.1,
) -> torch.Tensor:
    """Differentiable SoftDTW written only with PyTorch operations.

    Inputs have shape ``(batch, time, channels)``. Training downsamples DTW inputs to at most 128 positions.
    """

    distances = pairwise_squared_distance(first, second)
    batch, n_steps, m_steps = distances.shape
    infinity = distances.new_full((batch,), float("inf"))
    zero = distances.new_zeros(batch)
    rows: list[list[torch.Tensor]] = [
        [infinity for _ in range(m_steps + 1)] for _ in range(n_steps + 1)
    ]
    rows[0][0] = zero
    for row in range(1, n_steps + 1):
        for column in range(1, m_steps + 1):
            previous = torch.stack(
                (rows[row - 1][column - 1], rows[row - 1][column], rows[row][column - 1]),
                dim=-1,
            )
            soft_minimum = -gamma * torch.logsumexp(-previous / gamma, dim=-1)
            rows[row][column] = distances[:, row - 1, column - 1] + soft_minimum
    return rows[n_steps][m_steps]


@dataclass(frozen=True)
class ObjectiveConfig:
    lambda_stft: float = 0.1
    lambda_dtw: float = 0.1
    lambda_correlation: float = 0.1
    lambda_sparse: float = 0.01
    lambda_progressive: float = 0.1
    soft_dtw_gamma: float = 0.1
    soft_dtw_max_length: int = 128


class CHORDObjective(nn.Module):
    """Loss function for the reconstruction and hybrid stages."""

    def __init__(self, dataset: DatasetConfig, config: ObjectiveConfig | None = None):
        super().__init__()
        self.dataset = dataset
        self.config = config or ObjectiveConfig()
        self.mrstft = MultiResolutionSTFTLoss()

    @staticmethod
    def _normalize_pair(
        reconstruction: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = target.mean(dim=-1, keepdim=True)
        std = torch.sqrt(target.var(dim=-1, keepdim=True, unbiased=False) + 1e-5)
        return (reconstruction - mean) / std, (target - mean) / std

    def forward(
        self,
        output: CHORDOutput,
        targets: Mapping[str, torch.Tensor],
        *,
        stage: str,
    ) -> dict[str, torch.Tensor]:
        if stage not in {"reconstruction", "hybrid"}:
            raise ValueError("stage must be 'reconstruction' or 'hybrid'")
        reference = next(iter(targets.values()))
        reconstruction_loss = reference.new_zeros(())
        dtw_loss = reference.new_zeros(())
        shape_loss = reference.new_zeros(())

        for modality, target in targets.items():
            reconstruction, normalized_target = self._normalize_pair(
                output.reconstructions[modality], target
            )
            weight = self.dataset.modality_weights.get(modality, 1.0)
            modality_loss = F.mse_loss(reconstruction, normalized_target)
            if modality in self.dataset.stft_modalities:
                modality_loss = modality_loss + self.config.lambda_stft * self.mrstft(
                    reconstruction, normalized_target
                )
            reconstruction_loss = reconstruction_loss + weight * modality_loss

            if stage == "hybrid" and modality in self.dataset.dtw_modalities:
                actual_length = reconstruction.shape[-1]
                dtw_length = min(actual_length, self.config.soft_dtw_max_length)
                if actual_length > dtw_length:
                    reconstruction_dtw = F.adaptive_avg_pool1d(reconstruction, dtw_length)
                    target_dtw = F.adaptive_avg_pool1d(normalized_target, dtw_length)
                else:
                    reconstruction_dtw, target_dtw = reconstruction, normalized_target
                dtw_loss = dtw_loss + soft_dtw_distance(
                    reconstruction_dtw.permute(0, 2, 1),
                    target_dtw.permute(0, 2, 1),
                    gamma=self.config.soft_dtw_gamma,
                ).mean() / dtw_length

            if stage == "hybrid" and modality in self.dataset.correlation_modalities:
                shape_loss = shape_loss + correlation_loss(reconstruction, normalized_target)

        total = reconstruction_loss
        if stage == "hybrid":
            total = total + self.config.lambda_dtw * dtw_loss
            total = total + self.config.lambda_correlation * shape_loss
        # Apply coefficient and prefix losses in both stages.
        total = total + self.config.lambda_sparse * output.sparse_loss
        total = total + self.config.lambda_progressive * output.progressive_loss
        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "soft_dtw": dtw_loss,
            "correlation": shape_loss,
            "sparse": output.sparse_loss,
            "progressive": output.progressive_loss,
        }


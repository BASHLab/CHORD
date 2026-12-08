"""CHORD model and payload encoder/decoder."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .config import ExperimentConfig
from .quantization import FSQBottleneck


class PixelShuffle1D(nn.Module):
    """One-dimensional subpixel rearrangement."""

    def __init__(self, upscale_factor: int):
        super().__init__()
        self.upscale_factor = int(upscale_factor)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, expanded_channels, length = values.shape
        if expanded_channels % self.upscale_factor:
            raise ValueError("Channel count must be divisible by the upscale factor")
        channels = expanded_channels // self.upscale_factor
        values = values.view(batch, channels, self.upscale_factor, length)
        return values.permute(0, 1, 3, 2).contiguous().view(
            batch, channels, length * self.upscale_factor
        )


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.activation = nn.GELU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.conv2(self.activation(self.conv1(values)))


class ModalityStemEncoder(nn.Module):
    """Modality-specific stems with a common output width."""

    def __init__(self, config: ExperimentConfig):
        super().__init__()
        self.stems = nn.ModuleDict()
        self.scales = nn.ParameterDict()
        for modality in config.modalities:
            self.stems[modality] = nn.Sequential(
                nn.Conv1d(
                    config.channels[modality],
                    config.stem_width,
                    kernel_size=7,
                    stride=config.stem_stride,
                    padding=3,
                ),
                nn.GELU(),
                ResidualBlock1D(config.stem_width),
                ResidualBlock1D(config.stem_width),
                nn.Conv1d(config.stem_width, config.latent_width, kernel_size=1),
            )
            self.scales[modality] = nn.Parameter(torch.ones(1))

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            modality: self.stems[modality](values) * self.scales[modality]
            for modality, values in inputs.items()
        }


class ShapeletDictionary(nn.Module):
    """Learned local temporal atoms used for convolutional synthesis."""

    def __init__(self, n_shapelets: int, n_channels: int, atom_length: int):
        super().__init__()
        self.shapelets = nn.Parameter(
            torch.randn(n_shapelets, n_channels, atom_length) * 0.2
        )

    def forward(self) -> torch.Tensor:
        norm = self.shapelets.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return self.shapelets / norm

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.shapelets.div_(
            self.shapelets.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        )


class ShapeletDecoder(nn.Module):
    """Synthesize a latent sequence from shapelet coefficients."""

    def __init__(self, dictionary: ShapeletDictionary):
        super().__init__()
        self.dictionary = dictionary

    def forward(self, codes: torch.Tensor, output_length: int) -> torch.Tensor:
        # Expand coefficients to the stem grid before convolutional synthesis.
        upsampled = F.interpolate(codes, size=output_length, mode="nearest")
        return F.conv1d(upsampled, self.dictionary(), padding="same")


class OutputDecoder1D(nn.Module):
    """Modality-specific ``g^(m)`` adapted from a 1D subpixel decoder."""

    def __init__(self, latent_width: int, output_channels: int, kernel_size: int):
        super().__init__()
        self.convolution = nn.Conv1d(
            latent_width,
            output_channels * 2,
            kernel_size=kernel_size,
            padding="same",
        )
        self.shuffle = PixelShuffle1D(2)
        nn.init.normal_(self.convolution.weight, std=0.01)
        nn.init.zeros_(self.convolution.bias)

    def forward(self, latent: torch.Tensor, output_length: int) -> torch.Tensor:
        decoded = self.shuffle(self.convolution(latent))
        if decoded.shape[-1] > output_length:
            return decoded[..., :output_length]
        if decoded.shape[-1] < output_length:
            return F.pad(decoded, (0, output_length - decoded.shape[-1]))
        return decoded


@dataclass
class CHORDOutput:
    reconstructions: dict[str, torch.Tensor]
    sparse_loss: torch.Tensor
    progressive_loss: torch.Tensor
    active_scales: dict[str, tuple[int, ...]]
    means: dict[str, torch.Tensor]
    standard_deviations: dict[str, torch.Tensor]
    codes: dict[str, dict[int, dict[str, torch.Tensor]]] | None = None


class CHORD(nn.Module):
    """Progressive multimodal compressor."""

    def __init__(self, config: ExperimentConfig, *, use_scale_dropout: bool = True):
        super().__init__()
        self.config = config
        self.use_scale_dropout = bool(use_scale_dropout)
        self.scales = tuple(sorted(config.scale_configs, reverse=True))
        self.encoder = ModalityStemEncoder(config)

        # One shared pathway per scale.
        self.shared_dictionaries = nn.ModuleDict()
        self.shared_quantizers = nn.ModuleDict()
        self.shared_decoders = nn.ModuleDict()
        self.shared_projectors = nn.ModuleDict()
        self.shared_unprojectors = nn.ModuleDict()

        # One private pathway per scale and modality.
        self.private_dictionaries = nn.ModuleDict()
        self.private_quantizers = nn.ModuleDict()
        self.private_decoders = nn.ModuleDict()
        self.private_projectors = nn.ModuleDict()
        self.private_unprojectors = nn.ModuleDict()

        for scale in self.scales:
            scale_config = config.scale_configs[scale]
            shared_key = str(scale)
            n_shared = scale_config.n_shared
            self.shared_dictionaries[shared_key] = ShapeletDictionary(
                n_shared, n_shared, scale_config.atom_len
            )
            self.shared_decoders[shared_key] = ShapeletDecoder(
                self.shared_dictionaries[shared_key]
            )
            self.shared_projectors[shared_key] = nn.Conv1d(
                config.latent_width, n_shared, kernel_size=1, bias=False
            )
            self.shared_quantizers[shared_key] = FSQBottleneck(
                n_shared, scale_config.fsq_levels
            )
            self.shared_unprojectors[shared_key] = self._make_unprojector(
                n_shared, config.latent_width
            )
            self._initialize_projection_pair(
                self.shared_projectors[shared_key],
                self.shared_unprojectors[shared_key],
            )

            for modality in config.modalities:
                if scale not in config.modality_scales[modality]:
                    continue
                private_key = f"{scale}_{modality}"
                n_private = scale_config.n_private
                self.private_dictionaries[private_key] = ShapeletDictionary(
                    n_private, n_private, scale_config.atom_len
                )
                self.private_decoders[private_key] = ShapeletDecoder(
                    self.private_dictionaries[private_key]
                )
                self.private_projectors[private_key] = nn.Conv1d(
                    config.latent_width, n_private, kernel_size=1, bias=False
                )
                self.private_quantizers[private_key] = FSQBottleneck(
                    n_private, scale_config.fsq_levels
                )
                self.private_unprojectors[private_key] = self._make_unprojector(
                    n_private, config.latent_width
                )
                self._initialize_projection_pair(
                    self.private_projectors[private_key],
                    self.private_unprojectors[private_key],
                )

        self.decoders = nn.ModuleDict(
            {
                modality: OutputDecoder1D(
                    config.latent_width,
                    config.channels[modality],
                    config.atom_lens[modality],
                )
                for modality in config.modalities
            }
        )

    @staticmethod
    def _make_unprojector(input_width: int, latent_width: int) -> nn.Sequential:
        # Map pathway coefficients back to the common latent width.
        return nn.Sequential(
            nn.Conv1d(input_width, input_width * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(input_width * 4, latent_width, kernel_size=1, bias=False),
        )

    @staticmethod
    def _initialize_projection_pair(
        projector: nn.Conv1d, unprojector: nn.Sequential
    ) -> None:
        nn.init.orthogonal_(projector.weight)
        nn.init.orthogonal_(unprojector[0].weight)
        nn.init.orthogonal_(unprojector[2].weight)

    @staticmethod
    def _normalization(
        inputs: Mapping[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Normalize each channel within each window."""

        means: dict[str, torch.Tensor] = {}
        standard_deviations: dict[str, torch.Tensor] = {}
        normalized: dict[str, torch.Tensor] = {}
        for modality, values in inputs.items():
            means[modality] = values.mean(dim=-1, keepdim=True)
            standard_deviations[modality] = torch.sqrt(
                values.var(dim=-1, keepdim=True, unbiased=False) + 1e-5
            )
            normalized[modality] = (
                values - means[modality]
            ) / standard_deviations[modality]
        return means, standard_deviations, normalized

    @staticmethod
    def _pooled_residual(residual: torch.Tensor, scale: int) -> torch.Tensor:
        """Pool a residual to ``ceil(length / scale)`` positions."""

        target_positions = max(1, math.ceil(residual.shape[-1] / scale))
        pool_size = max(1, min(scale, residual.shape[-1]))
        if pool_size == 1:
            return F.adaptive_avg_pool1d(residual, target_positions)
        pooled = F.avg_pool1d(
            residual,
            kernel_size=pool_size,
            stride=pool_size,
            ceil_mode=True,
        )
        return F.adaptive_avg_pool1d(pooled, target_positions)

    def _active_scales(
        self,
        modality: str,
        prefix_length: int | None,
    ) -> tuple[int, ...]:
        scales = self.config.modality_scales[modality]
        if prefix_length is not None:
            if not 1 <= prefix_length <= len(scales):
                raise ValueError(f"Invalid prefix length for {modality}: {prefix_length}")
            return scales[:prefix_length]
        if self.training and self.use_scale_dropout:
            # Sample the retained prefix independently for each modality.
            keep = int(torch.randint(1, len(scales) + 1, ()).item())
            return scales[:keep]
        return scales

    def _synthesize_scale(
        self,
        modality: str,
        scale: int,
        pooled_residual: torch.Tensor,
        output_length: int,
        *,
        collect_codes: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        """Quantize and synthesize one shared/private scale pair."""

        shared_key = str(scale)
        private_key = f"{scale}_{modality}"

        shared_coefficients = self.shared_projectors[shared_key](pooled_residual)
        shared_quantized = self.shared_quantizers[shared_key](shared_coefficients)
        shared_synthesis = self.shared_decoders[shared_key](
            shared_quantized.reconstructed, output_length
        )
        shared_full = self.shared_unprojectors[shared_key](shared_synthesis)

        private_coefficients = self.private_projectors[private_key](pooled_residual)
        private_quantized = self.private_quantizers[private_key](private_coefficients)
        private_synthesis = self.private_decoders[private_key](
            private_quantized.reconstructed, output_length
        )
        private_full = self.private_unprojectors[private_key](private_synthesis)

        sparse = shared_quantized.reconstructed.abs().mean()
        sparse = sparse + private_quantized.reconstructed.abs().mean()
        codes = None
        if collect_codes:
            codes = {
                "shared": shared_quantized.indices,
                "private": private_quantized.indices,
            }
        return shared_full + private_full, sparse, codes

    def _run_modality_cascade(
        self,
        modality: str,
        latent: torch.Tensor,
        active_scales: tuple[int, ...],
        *,
        collect_codes: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
        """Apply the residual cascade from coarse to fine."""

        residual = latent
        accumulated = torch.zeros_like(latent)
        sparse = latent.new_zeros(())
        progressive = latent.new_zeros(())
        codes: dict[int, dict[str, torch.Tensor]] = {}

        for scale in active_scales:
            pooled = self._pooled_residual(residual, scale)
            correction, scale_sparse, scale_codes = self._synthesize_scale(
                modality,
                scale,
                pooled,
                latent.shape[-1],
                collect_codes=collect_codes,
            )
            accumulated = accumulated + correction
            residual = latent - accumulated
            sparse = sparse + scale_sparse
            # Supervise every accumulated prefix.
            progressive = progressive + F.mse_loss(accumulated, latent)
            if scale_codes is not None:
                codes[scale] = scale_codes
        return accumulated, sparse, progressive, codes

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        prefix_lengths: Mapping[str, int] | None = None,
        collect_codes: bool = False,
    ) -> CHORDOutput:
        missing = set(self.config.modalities) - set(inputs)
        if missing:
            raise KeyError(f"Missing modalities: {sorted(missing)}")

        means, standard_deviations, normalized = self._normalization(inputs)
        latents = self.encoder(normalized)
        reconstructions: dict[str, torch.Tensor] = {}
        active: dict[str, tuple[int, ...]] = {}
        all_codes: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        sparse = next(iter(inputs.values())).new_zeros(())
        progressive = next(iter(inputs.values())).new_zeros(())

        for modality in self.config.modalities:
            requested_prefix = None if prefix_lengths is None else prefix_lengths.get(modality)
            active[modality] = self._active_scales(modality, requested_prefix)
            latent_reconstruction, mod_sparse, mod_progressive, codes = (
                self._run_modality_cascade(
                    modality,
                    latents[modality],
                    active[modality],
                    collect_codes=collect_codes,
                )
            )
            normalized_reconstruction = self.decoders[modality](
                latent_reconstruction, inputs[modality].shape[-1]
            )
            reconstructions[modality] = (
                normalized_reconstruction * standard_deviations[modality]
                + means[modality]
            )
            sparse = sparse + mod_sparse
            progressive = progressive + mod_progressive / len(active[modality])
            if collect_codes:
                all_codes[modality] = codes

        return CHORDOutput(
            reconstructions=reconstructions,
            sparse_loss=sparse,
            progressive_loss=progressive,
            active_scales=active,
            means=means,
            standard_deviations=standard_deviations,
            codes=all_codes if collect_codes else None,
        )

    @torch.no_grad()
    def encode(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        """Create a self-contained payload of integer FSQ indices and statistics."""

        was_training = self.training
        self.eval()
        full_prefixes = {
            modality: len(self.config.modality_scales[modality])
            for modality in self.config.modalities
        }
        output = self(inputs, prefix_lengths=full_prefixes, collect_codes=True)
        payload = {
            "format_version": 1,
            "dataset": self.config.dataset,
            "modalities": {},
        }
        assert output.codes is not None
        for modality in self.config.modalities:
            payload["modalities"][modality] = {
                "mean": output.means[modality].detach().cpu(),
                "standard_deviation": output.standard_deviations[modality].detach().cpu(),
                "input_length": int(inputs[modality].shape[-1]),
                "encoder_length": int(math.ceil(inputs[modality].shape[-1] / self.config.stem_stride)),
                "scales": {
                    str(scale): {
                        pathway: indices.detach().cpu()
                        for pathway, indices in scale_codes.items()
                    }
                    for scale, scale_codes in output.codes[modality].items()
                },
            }
        self.train(was_training)
        return payload

    @torch.no_grad()
    def decode(
        self,
        payload: Mapping[str, Any],
        *,
        stop_scale: int | None = None,
        prefix_length: int | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode stored indices; finer scales are not evaluated after a prefix stop."""

        if stop_scale is not None and prefix_length is not None:
            raise ValueError("Use either stop_scale or prefix_length, not both")
        device = torch.device(device or next(self.parameters()).device)
        reconstructions: dict[str, torch.Tensor] = {}
        for modality in self.config.modalities:
            entry = payload["modalities"][modality]
            available = self.config.modality_scales[modality]
            if prefix_length is not None:
                keep = min(max(1, int(prefix_length)), len(available))
                active_scales = available[:keep]
            elif stop_scale is None:
                active_scales = available
            else:
                if stop_scale not in available:
                    raise ValueError(f"Scale {stop_scale} is unavailable for {modality}")
                active_scales = available[: available.index(stop_scale) + 1]

            encoder_length = int(entry["encoder_length"])
            batch = entry["mean"].shape[0]
            latent = torch.zeros(
                batch,
                self.config.latent_width,
                encoder_length,
                device=device,
            )
            for scale in active_scales:
                shared_key = str(scale)
                private_key = f"{scale}_{modality}"
                scale_payload = entry["scales"][shared_key]
                shared_codes = self.shared_quantizers[shared_key].decode_indices(
                    scale_payload["shared"].to(device)
                )
                private_codes = self.private_quantizers[private_key].decode_indices(
                    scale_payload["private"].to(device)
                )
                shared = self.shared_unprojectors[shared_key](
                    self.shared_decoders[shared_key](shared_codes, encoder_length)
                )
                private = self.private_unprojectors[private_key](
                    self.private_decoders[private_key](private_codes, encoder_length)
                )
                latent = latent + shared + private

            normalized = self.decoders[modality](latent, int(entry["input_length"]))
            mean = entry["mean"].to(device)
            std = entry["standard_deviation"].to(device)
            reconstructions[modality] = normalized * std + mean
        return reconstructions

    @torch.no_grad()
    def normalize_dictionaries(self) -> None:
        for dictionary in self.shared_dictionaries.values():
            dictionary.normalize_parameters()
        for dictionary in self.private_dictionaries.values():
            dictionary.normalize_parameters()



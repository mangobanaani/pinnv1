"""Input feature mappings (e.g., Fourier embeddings)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class FourierFeaturesConfig:
    enabled: bool = False
    num_frequencies: int = 8
    sigma: float = 1.0


class FourierFeatures:
    def __init__(
        self, config: FourierFeaturesConfig, input_dim: int, basis: torch.Tensor | None = None
    ) -> None:
        self.config = config
        self.input_dim = input_dim
        self.B: torch.Tensor | None = None
        if config.enabled:
            if basis is not None:
                self.set_basis(basis)
            else:
                self.B = (
                    torch.randn(input_dim, config.num_frequencies, dtype=torch.float32)
                    * config.sigma
                )
        else:
            self.B = None

    def get_basis(self) -> torch.Tensor | None:
        if self.B is None:
            return None
        return self.B.detach().clone()

    def set_basis(self, basis: torch.Tensor | None) -> None:
        if basis is None:
            self.B = None
            return
        if basis.dim() != 2:
            raise ValueError("Fourier basis must be a rank-2 tensor")
        self.B = basis.detach().clone().to(torch.float32)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if not self.config.enabled or self.B is None:
            return x
        if self.B.device != x.device:
            self.B = self.B.to(x.device)
        projections = 2 * math.pi * x @ self.B
        return torch.cat([x, torch.sin(projections), torch.cos(projections)], dim=1)

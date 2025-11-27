"""Adaptive sampling utilities for PINN training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict

import torch

from .config import AdaptiveConfig, PhysicsConfig, TrainingConfig
from .data import sample_collocation_points
from .physics import wave_equation_residual


@dataclass
class AdaptiveState:
    last_refresh_epoch: int = -1


class AdaptiveCollocationSampler:
    """Re-samples collocation points based on current PDE residuals."""

    def __init__(
        self,
        physics: PhysicsConfig | Any,
        training_cfg: TrainingConfig,
        config: AdaptiveConfig,
        device: torch.device,
        sampler_fn: Callable[[int, Any, torch.device], Dict[str, torch.Tensor]] | None = None,
        residual_fn: (
            Callable[[Any, Dict[str, torch.Tensor], Any], Dict[str, torch.Tensor]] | None
        ) = None,
    ) -> None:
        self.physics = physics
        self.training_cfg = training_cfg
        self.config = config
        self.device = device
        self.state = AdaptiveState()
        self.target_points = training_cfg.collocation_points
        self.sampler_fn = sampler_fn or sample_collocation_points
        self.residual_fn = residual_fn or self._default_residual

    def refresh(self, model) -> dict:
        candidate_points = max(
            self.target_points,
            int(self.target_points * self.config.candidate_multiplier),
        )
        candidates = self.sampler_fn(candidate_points, self.physics, self.device)
        keys = [key for key in candidates.keys()]
        was_training = model.training
        model.eval()
        with torch.enable_grad():
            residuals = self.residual_fn(model, candidates, self.physics)
        if was_training:
            model.train(True)
        scores = (residuals["p"].abs() + residuals["s"].abs()).squeeze(1)
        exploitation = min(
            self.target_points,
            max(1, int(self.target_points * self.config.topk_fraction)),
        )
        exploration = max(self.target_points - exploitation, 0)
        k = min(scores.shape[0], exploitation)
        selected = {key: candidates[key][:0] for key in keys}
        if k > 0:
            top_idx = torch.topk(scores, k=k, largest=True).indices
            selected = {key: candidates[key][top_idx] for key in keys}
        if exploration > 0:
            explore = self.sampler_fn(exploration, self.physics, self.device)
            selected = {key: torch.cat([selected[key], explore[key]], dim=0) for key in keys}
        return {key: selected[key][: self.target_points] for key in keys}

    def _default_residual(
        self, model, batch: Dict[str, torch.Tensor], physics
    ) -> Dict[str, torch.Tensor]:
        return wave_equation_residual(model, batch["x"], batch["t"], physics, detach=True)

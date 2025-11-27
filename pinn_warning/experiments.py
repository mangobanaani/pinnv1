"""Experiment orchestration utilities for research workflows."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from .config import PhysicsConfig, TrainingConfig, WarningConfig
from .evaluation import WarningEvaluator, WarningResult
from .model import WavePINN
from .physics import make_inputs, synthetic_wave_field
from .training import LossBreakdown, Trainer


@dataclass
class ExperimentConfig:
    identifier: str
    physics: PhysicsConfig
    training: TrainingConfig
    warning: WarningConfig
    seed: int = 0
    velocity_scale: float = 1.0
    model_kwargs: Optional[dict] = None
    notes: Optional[str] = None


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    losses: LossBreakdown
    warning: WarningResult
    waveform_mae: float
    physics: PhysicsConfig

    def to_dict(self) -> dict:
        payload = {
            "identifier": self.config.identifier,
            "seed": self.config.seed,
            "velocity_scale": self.config.velocity_scale,
            "notes": self.config.notes,
            "losses": asdict(self.losses),
            "warning": self.warning.__dict__,
            "warning_config": {
                "sensor_location": self.config.warning.sensor_location,
                "city_location": self.config.warning.city_location,
                "detection_threshold": self.config.warning.detection_threshold,
                "s_wave_threshold": self.config.warning.s_wave_threshold,
            },
            "waveform_mae": self.waveform_mae,
            "training": {
                "lambda_pde": self.config.training.lambda_pde,
                "lambda_sensor": self.config.training.lambda_sensor,
                "sensor_location": self.config.training.sensor_location,
                "sensor_noise_std": getattr(self.config.training, "sensor_noise_std", 0.0),
            },
            "physics": {
                "p_velocity": self.physics.p_velocity,
                "s_velocity": self.physics.s_velocity,
            },
        }
        return payload


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - optional
        torch.cuda.manual_seed_all(seed)


def _scaled_physics(physics: PhysicsConfig, scale: float) -> PhysicsConfig:
    if scale == 1.0:
        return physics
    return replace(
        physics,
        p_velocity=physics.p_velocity * scale,
        s_velocity=physics.s_velocity * scale,
    )


def _estimate_waveform_mae(model: WavePINN, physics: PhysicsConfig, samples: int = 2048) -> float:
    device = next(model.parameters()).device
    x = (
        torch.rand(samples, 1, device=device) * (physics.domain_x[1] - physics.domain_x[0])
        + physics.domain_x[0]
    )
    t = (
        torch.rand(samples, 1, device=device) * (physics.domain_t[1] - physics.domain_t[0])
        + physics.domain_t[0]
    )
    truth = synthetic_wave_field(x, t, physics)
    with torch.no_grad():
        preds = model(make_inputs(x, t))
    return float(F.l1_loss(preds, truth).item())


class ExperimentRunner:
    """High-level interface to launch reproducible experiment suites."""

    def __init__(self, base_dir: str = "artifacts/experiments", device: Optional[str] = None):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

    def run(self, config: ExperimentConfig) -> ExperimentResult:
        _set_seed(config.seed)
        physics = _scaled_physics(config.physics, config.velocity_scale)
        run_dir = self.base_dir / config.identifier / f"seed_{config.seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = run_dir / "model.pt"
        training_cfg = replace(config.training, checkpoint_path=str(checkpoint))
        model = WavePINN(**(config.model_kwargs or {}))
        trainer = Trainer(model, physics, training_cfg, device=self.device)
        losses = trainer.train()
        warning = WarningEvaluator(
            trainer.model, physics, config.warning, device=self.device
        ).evaluate()
        waveform_mae = _estimate_waveform_mae(trainer.model, physics)
        result = ExperimentResult(
            config=config,
            losses=losses,
            warning=warning,
            waveform_mae=waveform_mae,
            physics=physics,
        )
        with (run_dir / "result.json").open("w", encoding="utf-8") as handle:
            json.dump(result.to_dict(), handle, indent=2)
        return result

    def run_many(self, configs: Iterable[ExperimentConfig]) -> List[ExperimentResult]:
        results = []
        for cfg in configs:
            results.append(self.run(cfg))
        return results

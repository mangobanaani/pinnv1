"""Evaluation utilities turning a trained PINN into an early warning pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .config import PhysicsConfig, WarningConfig
from .physics import make_inputs


@dataclass
class WarningResult:
    detection_time: Optional[float]
    s_wave_time: Optional[float]
    lead_time: Optional[float]
    detection_amplitude: Optional[float]


@dataclass
class ProbabilisticResult:
    detection_mean: Optional[float]
    detection_std: Optional[float]
    lead_mean: Optional[float]
    lead_std: Optional[float]
    samples: list[WarningResult]


class WarningEvaluator:
    def __init__(
        self,
        model,
        physics: PhysicsConfig,
        config: WarningConfig,
        device: str | torch.device | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.physics = physics
        self.config = config
        self.model.eval()

    def _compute_series(self, x_value: float, noise_std: float = 0.0) -> torch.Tensor:
        start, end, steps = self.config.time_grid
        t = torch.linspace(start, end, steps, device=self.device).unsqueeze(1)
        x = torch.full_like(t, x_value)
        with torch.no_grad():
            preds = self.model(make_inputs(x, t))
        if noise_std > 0:
            preds = preds + noise_std * torch.randn_like(preds)
        return torch.cat([t, preds], dim=1)  # columns: t, u_p, u_s

    def evaluate(self) -> WarningResult:
        sensor_series = self._compute_series(self.config.sensor_location)
        city_series = self._compute_series(self.config.city_location)
        detection_time, detection_amp = self._first_crossing(
            sensor_series[:, 0], sensor_series[:, 1], self.config.detection_threshold
        )
        s_wave_time, _ = self._first_crossing(
            city_series[:, 0], city_series[:, 2], self.config.s_wave_threshold
        )
        lead = None
        if detection_time is not None and s_wave_time is not None:
            lead = s_wave_time - detection_time
        return WarningResult(detection_time, s_wave_time, lead, detection_amp)

    @staticmethod
    def _first_crossing(
        times: torch.Tensor, signal: torch.Tensor, threshold: float
    ) -> tuple[Optional[float], Optional[float]]:
        above = torch.where(signal >= threshold)[0]
        if len(above) == 0:
            return None, None
        idx = int(above[0].item())
        return float(times[idx].item()), float(signal[idx].item())


class ProbabilisticWarningEvaluator(WarningEvaluator):
    def __init__(
        self,
        model,
        physics: PhysicsConfig,
        config: WarningConfig,
        device: str | torch.device | None = None,
        num_samples: int = 20,
        dropout_inference: bool = True,
        noise_std: float = 0.0,
    ):
        super().__init__(model, physics, config, device=device)
        self.num_samples = num_samples
        self.dropout_inference = dropout_inference
        self.noise_std = noise_std

    def evaluate(self) -> ProbabilisticResult:
        samples: list[WarningResult] = []
        for _ in range(self.num_samples):
            if self.dropout_inference:
                self.model.train()
            else:
                self.model.eval()
            sensor_series = self._compute_series(
                self.config.sensor_location, noise_std=self.noise_std
            )
            city_series = self._compute_series(self.config.city_location, noise_std=self.noise_std)
            detection_time, detection_amp = self._first_crossing(
                sensor_series[:, 0], sensor_series[:, 1], self.config.detection_threshold
            )
            s_wave_time, _ = self._first_crossing(
                city_series[:, 0], city_series[:, 2], self.config.s_wave_threshold
            )
            lead = None
            if detection_time is not None and s_wave_time is not None:
                lead = s_wave_time - detection_time
            samples.append(WarningResult(detection_time, s_wave_time, lead, detection_amp))
        det_values = [s.detection_time for s in samples if s.detection_time is not None]
        lead_values = [s.lead_time for s in samples if s.lead_time is not None]
        detection_mean = float(torch.tensor(det_values).mean().item()) if det_values else None
        detection_std = (
            float(torch.tensor(det_values).std(unbiased=False).item())
            if len(det_values) > 1
            else None
        )
        lead_mean = float(torch.tensor(lead_values).mean().item()) if lead_values else None
        lead_std = (
            float(torch.tensor(lead_values).std(unbiased=False).item())
            if len(lead_values) > 1
            else None
        )
        self.model.eval()
        return ProbabilisticResult(detection_mean, detection_std, lead_mean, lead_std, samples)

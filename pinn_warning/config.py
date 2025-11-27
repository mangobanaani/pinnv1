"""Configuration objects used across the PINN early warning demo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ReLoBRaLoConfig:
    """Configuration for ReLoBRaLo adaptive loss balancing."""

    enabled: bool = False
    alpha: float = 0.999  # EMA smoothing factor
    temperature: float = 0.1  # Softmax temperature
    rho: float = 0.99  # Random lookback probability
    warmup_epochs: int = 10  # Warmup before activation


@dataclass
class AdaptiveConfig:
    """Controls adaptive collocation/physics-weighting behaviors."""

    enabled: bool = False
    candidate_multiplier: float = 4.0
    refresh_interval: int = 50
    topk_fraction: float = 0.7
    exploration_fraction: float = 0.2
    warmup_epochs: int = 200


@dataclass
class PhysicsConfig:
    """Physical properties and domain definition for the elastic wave problem."""

    domain_x: Tuple[float, float] = (0.0, 120.0)  # km
    domain_t: Tuple[float, float] = (0.0, 30.0)  # seconds
    p_velocity: float = 6.0  # km/s
    s_velocity: float = 3.5  # km/s
    source_center: float = 20.0  # km
    source_width: float = 5.0  # km, controls Gaussian envelope
    damping: float = 0.01  # fractional damping to keep amplitudes bounded


@dataclass
class TrainingConfig:
    """Hyperparameters for the PINN optimization loop."""

    collocation_points: int = 4000
    boundary_points: int = 400
    initial_points: int = 400
    sensor_points: int = 512
    batch_size: int = 512
    epochs: int = 2000
    learning_rate: float = 5e-4
    lambda_pde: float = 1.0
    lambda_ic: float = 5.0
    lambda_bc: float = 5.0
    lambda_sensor: float = 10.0
    sensor_location: float = 30.0
    sensor_locations: list[float] | None = None  # Multiple sensors: [30, 60, 90]
    sensor_noise_std: float = 0.0
    sensor_location_y: float | None = None
    min_hidden_dim: int = 96
    min_depth: int = 4
    checkpoint_path: str = "artifacts/pinn.pt"
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)
    relobralo: ReLoBRaLoConfig = field(default_factory=ReLoBRaLoConfig)
    curriculum_steps: int = 0
    adaptive_log_path: str | None = None
    fourier_num_frequencies: int = 16
    fourier_sigma: float = 10.0


@dataclass
class WarningConfig:
    """Parameters for the early warning calculation."""

    sensor_location: float = 30.0
    city_location: float = 90.0
    detection_threshold: float = 0.3
    s_wave_threshold: float = 0.20
    time_grid: Tuple[float, float, int] = (0.0, 30.0, 600)

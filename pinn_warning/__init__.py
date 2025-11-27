"""High-level API for the PINN-based earthquake early warning demo."""

from .config import AdaptiveConfig, PhysicsConfig, TrainingConfig, WarningConfig
from .evaluation import (
    ProbabilisticResult,
    ProbabilisticWarningEvaluator,
    WarningEvaluator,
    WarningResult,
)
from .experiments import ExperimentConfig, ExperimentResult, ExperimentRunner
from .model import WavePINN
from .physics2d import Physics2DConfig
from .physics_nd import PhysicsNDConfig
from .real_data import (
    WaveformDataset,
    WaveformSample,
    batch_lead_times,
    list_waveform_files,
    load_waveform_collection,
    load_waveform_dataset,
)
from .training import Trainer
from .training2d import Trainer2D
from .training_nd import TrainerND

__all__ = [
    "AdaptiveConfig",
    "PhysicsConfig",
    "TrainingConfig",
    "WarningConfig",
    "Physics2DConfig",
    "PhysicsNDConfig",
    "WavePINN",
    "Trainer",
    "Trainer2D",
    "TrainerND",
    "WarningEvaluator",
    "WarningResult",
    "ProbabilisticWarningEvaluator",
    "ProbabilisticResult",
    "ExperimentConfig",
    "ExperimentResult",
    "ExperimentRunner",
    "WaveformDataset",
    "WaveformSample",
    "load_waveform_dataset",
    "batch_lead_times",
    "load_waveform_collection",
    "list_waveform_files",
]

"""ReLoBRaLo: Relative Loss Balancing with Random Lookback for PINNs.

Implementation based on:
Bischof & Kraus (2025), "Multi-Objective Loss Balancing for Physics-Informed Deep Learning"
Computer Methods in Applied Mechanics and Engineering
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class ReLoBRaLoConfig:
    """Configuration for ReLoBRaLo adaptive loss balancing."""

    enabled: bool = True
    alpha: float = 0.999  # EMA smoothing factor for weights
    temperature: float = 0.1  # Softmax temperature (lower = sharper distribution)
    rho: float = 0.99  # Probability of using recent history vs random lookback
    warmup_epochs: int = 10  # Initial epochs before adaptive balancing activates


class ReLoBRaLo:
    """Adaptive loss balancing using relative progress with random lookback.

    ReLoBRaLo ensures all loss terms make equal relative progress during training,
    preventing the optimizer from neglecting terms with smaller absolute magnitudes.
    """

    def __init__(self, config: ReLoBRaLoConfig, loss_names: list[str]):
        """Initialize ReLoBRaLo balancer.

        Args:
            config: ReLoBRaLo configuration
            loss_names: Names of loss components (e.g., ['pde', 'ic', 'bc', 'sensor'])
        """
        self.config = config
        self.loss_names = loss_names
        self.n_losses = len(loss_names)

        # Track loss history for relative progress computation
        self.loss_history: Dict[str, list[float]] = {name: [] for name in loss_names}

        # Current adaptive weights (initialized to uniform)
        self.weights = {name: 1.0 for name in loss_names}

        # Exponential moving average of weights for stability
        self.weights_ema = {name: 1.0 for name in loss_names}

        # Initial losses (set on first training step)
        self.initial_losses: Dict[str, float] | None = None

        # Epoch counter
        self.epoch = 0

    def update(self, losses: Dict[str, float]) -> Dict[str, float]:
        """Update adaptive weights based on current losses.

        Args:
            losses: Current loss values for each component

        Returns:
            Updated adaptive weights for each loss component
        """
        # Store initial losses on first call
        if self.initial_losses is None:
            self.initial_losses = {name: max(losses[name], 1e-10) for name in self.loss_names}

        # Record loss history
        for name in self.loss_names:
            self.loss_history[name].append(losses[name])

        self.epoch += 1

        # During warmup, use uniform weights
        if self.epoch < self.config.warmup_epochs:
            return self.weights

        # Compute relative progress for each loss term
        relative_progress = {}
        for name in self.loss_names:
            # Random lookback: choose reference point
            if np.random.random() < self.config.rho and len(self.loss_history[name]) > 1:
                # Use recent history
                lookback_idx = max(0, len(self.loss_history[name]) - 10)
            else:
                # Random lookback
                lookback_idx = np.random.randint(0, max(1, len(self.loss_history[name]) - 1))

            # Compute relative progress: current loss / reference loss
            ref_loss = self.loss_history[name][lookback_idx]
            current_loss = losses[name]

            # Progress = how much the loss has decreased (higher = more progress)
            # Use reciprocal so that smaller relative loss → higher progress
            if ref_loss > 1e-10:
                relative_progress[name] = ref_loss / max(current_loss, 1e-10)
            else:
                relative_progress[name] = 1.0

        # Compute adaptive weights via softmax over inverse relative progress
        # Terms with less progress get higher weights
        inv_progress = np.array(
            [1.0 / max(relative_progress[name], 1e-10) for name in self.loss_names]
        )

        # Apply softmax with temperature
        exp_vals = np.exp(inv_progress / self.config.temperature)
        softmax_weights = exp_vals / exp_vals.sum()

        # Normalize to maintain total weight = n_losses (same scale as uniform weights)
        softmax_weights = softmax_weights * self.n_losses

        # Update weights with EMA for stability
        for i, name in enumerate(self.loss_names):
            target_weight = float(softmax_weights[i])
            self.weights_ema[name] = (
                self.config.alpha * self.weights_ema[name] + (1 - self.config.alpha) * target_weight
            )
            self.weights[name] = self.weights_ema[name]

        return self.weights

    def get_weights(self) -> Dict[str, float]:
        """Get current adaptive weights."""
        return self.weights.copy()

    def reset(self):
        """Reset balancer state (useful for curriculum learning or restarts)."""
        self.loss_history = {name: [] for name in self.loss_names}
        self.weights = {name: 1.0 for name in self.loss_names}
        self.weights_ema = {name: 1.0 for name in self.loss_names}
        self.initial_losses = None
        self.epoch = 0

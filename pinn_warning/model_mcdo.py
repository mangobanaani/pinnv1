"""PINN model with Monte Carlo Dropout for uncertainty quantification."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class PINNModel(nn.Module):
    """PINN with Monte Carlo Dropout for uncertainty quantification.

    This model implements MC Dropout by placing a dropout layer after the
    Fourier Feature embedding and before the first fully connected layer.
    During inference, the model remains in training mode to enable dropout
    for uncertainty sampling.
    """

    def __init__(
        self,
        input_dim: int = 7,  # x, y, t, epicenter_x, epicenter_y, magnitude, depth
        hidden_dim: int = 256,
        depth: int = 8,
        dropout_rate: float = 0.1,
        fourier_features: Optional[object] = None,
    ):
        """Initialize PINN with Monte Carlo Dropout.

        Args:
            input_dim: Input dimension (default 7 for real earthquake data)
            hidden_dim: Hidden layer dimension
            depth: Number of hidden layers
            dropout_rate: Dropout probability (default 0.1)
            fourier_features: Optional Fourier feature encoder
        """
        super().__init__()

        self.fourier_features = fourier_features
        self.dropout_rate = dropout_rate

        # Determine effective input dimension after Fourier encoding
        if fourier_features is not None and hasattr(fourier_features, "config"):
            if fourier_features.config.enabled:
                # Fourier features expand input: d -> d + 2*num_freqs
                effective_input_dim = input_dim + 2 * fourier_features.config.num_frequencies
            else:
                effective_input_dim = input_dim
        else:
            effective_input_dim = input_dim

        # CRITICAL: Dropout layer placed after Fourier embedding
        self.dropout = nn.Dropout(p=dropout_rate)

        # Build the MLP network
        layers = []

        # First layer
        layers.append(nn.Linear(effective_input_dim, hidden_dim))
        layers.append(nn.Tanh())

        # Hidden layers
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        # Output layer (2 outputs: P-wave and S-wave amplitudes)
        layers.append(nn.Linear(hidden_dim, 2))

        self.net = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Xavier initialization for network weights."""
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with MC Dropout.

        Args:
            x: Input tensor [batch_size, input_dim]

        Returns:
            Output tensor [batch_size, 2] with P and S wave predictions
        """
        # Apply Fourier feature encoding if available
        if self.fourier_features is not None:
            x = self.fourier_features.encode(x)

        # CRITICAL: Apply dropout after Fourier embedding
        x = self.dropout(x)

        # Pass through the network
        return self.net(x)

    def uncertainty_forward(
        self, x: torch.Tensor, n_samples: int = 40
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform Monte Carlo forward passes for uncertainty quantification.

        Args:
            x: Input tensor [batch_size, input_dim]
            n_samples: Number of MC samples (default 40)

        Returns:
            Tuple of (mean, std) predictions, each [batch_size, 2]
        """
        # Ensure model is in training mode to activate dropout
        was_training = self.training
        self.train()

        # Perform multiple forward passes
        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x)
                predictions.append(pred.unsqueeze(0))

        # Stack predictions: [n_samples, batch_size, 2]
        predictions = torch.cat(predictions, dim=0)

        # Calculate mean and std
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)

        # Restore original training mode
        self.train(was_training)

        return mean, std


class MCDOEnsemble:
    """Helper class for Monte Carlo Dropout ensemble predictions."""

    def __init__(self, model: PINNModel, n_samples: int = 40):
        """Initialize MCDO ensemble.

        Args:
            model: Trained PINN model with dropout
            n_samples: Number of MC samples for uncertainty estimation
        """
        self.model = model
        self.n_samples = n_samples

    def predict_with_uncertainty(self, inputs: torch.Tensor) -> dict:
        """Generate predictions with uncertainty bounds.

        Args:
            inputs: Input tensor

        Returns:
            Dictionary with mean, std, and confidence intervals
        """
        mean, std = self.model.uncertainty_forward(inputs, self.n_samples)

        # Calculate 95% confidence intervals (approximately 2 std)
        lower_bound = mean - 2 * std
        upper_bound = mean + 2 * std

        return {
            "mean": mean,
            "std": std,
            "lower_95": lower_bound,
            "upper_95": upper_bound,
            "uncertainty": std,  # Epistemic uncertainty from MC Dropout
        }

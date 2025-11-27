#!/usr/bin/env python
"""Visualize inverted velocity structure with MCDO uncertainty quantification.

This creates a 3-panel figure showing:
1. Inverted P-wave velocity c_P(x,y)
2. Inverted S-wave velocity c_S(x,y)
3. Displacement uncertainty σ_u(x,y,t) from Monte Carlo Dropout
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.colors import Normalize

# --- Configuration Constants ---
DOMAIN_MAX = 100.0  # 100 km × 100 km spatial domain
TIME_SNAPSHOT = 15.0  # Time slice for uncertainty visualization (peak displacement)


class FourierFeatureEmbedding(nn.Module):
    """Fourier Feature Embedding to overcome spectral bias."""

    def __init__(self, in_features: int, num_frequencies: int, sigma: float = 10.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(in_features, num_frequencies) * sigma, requires_grad=False
        )
        self.out_features = num_frequencies * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = x @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class PINN2DModel(nn.Module):
    """Main PINN model for displacement prediction: (x, y, t) -> (u_P, u_S)."""

    def __init__(
        self,
        input_dim: int = 3,
        output_dim: int = 2,
        hidden_dim: int = 64,
        num_layers: int = 5,
        ffe_dim: int = 64,
    ):
        super().__init__()
        self.ffe = FourierFeatureEmbedding(input_dim, ffe_dim, sigma=10.0)

        layers = [nn.Linear(self.ffe.out_features, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self.dropout = nn.Dropout(p=0.1)  # Monte Carlo Dropout

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        x = self.ffe(xyt)
        x = self.network(x)
        # For MCDO: apply dropout in both train and eval modes
        return self.dropout(x)


class VelocityNN(nn.Module):
    """Sub-network for velocity inversion: (x, y) -> (c_P, c_S)."""

    def __init__(
        self, input_dim: int = 2, output_dim: int = 2, hidden_dim: int = 32, num_layers: int = 3
    ):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Velocity bounds
        self.c_min_p = 3.5
        self.c_range_p = 3.0  # c_max=6.5
        self.c_min_s = 1.5
        self.c_range_s = 2.5  # c_max=4.0

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        raw_output = self.network(xy)

        # Scale using sigmoid to enforce bounds
        c_p = self.c_min_p + self.c_range_p * torch.sigmoid(raw_output[:, 0:1])
        c_s = self.c_min_s + self.c_range_s * torch.sigmoid(raw_output[:, 1:2])

        return torch.cat([c_p, c_s], dim=1)


def compute_mcdo_uncertainty(
    model: PINN2DModel, xyt_tensor: torch.Tensor, n_samples: int
) -> np.ndarray:
    """Perform Monte Carlo Dropout forward passes to estimate predictive uncertainty.

    Args:
        model: PINN model with dropout
        xyt_tensor: Input coordinates (N, 3)
        n_samples: Number of MC samples

    Returns:
        Standard deviation of P-wave displacement predictions
    """
    predictions = []

    # Keep dropout active for MCDO
    model.train()

    for _ in range(n_samples):
        with torch.no_grad():
            pred = model(xyt_tensor).cpu().numpy()
            predictions.append(pred)

    predictions = np.stack(predictions, axis=0)  # Shape: (n_samples, N, 2)

    # Calculate uncertainty (std of P-wave component)
    std_dev_uP = np.std(predictions[:, :, 0], axis=0)
    return std_dev_uP


def plot_inversion_results(
    pinn_model: PINN2DModel,
    vnn_model: VelocityNN,
    domain_max: float,
    n_spatial: int,
    n_mcdo_samples: int,
    output_path: str,
):
    """Generate 3-panel figure: c_P, c_S, and displacement uncertainty.

    Args:
        pinn_model: Trained PINN for displacements
        vnn_model: Trained VNN for velocities
        domain_max: Spatial domain size (km)
        n_spatial: Grid resolution
        n_mcdo_samples: Number of MCDO samples
        output_path: Output file path
    """
    # Setup spatial grid
    x_grid = np.linspace(0, domain_max, n_spatial)
    y_grid = np.linspace(0, domain_max, n_spatial)
    X, Y = np.meshgrid(x_grid, y_grid)

    xy_tensor = torch.tensor(
        np.hstack([X.flatten()[:, None], Y.flatten()[:, None]]), dtype=torch.float32
    )

    # 1. Get Velocity Predictions (Deterministic)
    vnn_model.eval()
    with torch.no_grad():
        c_pred = vnn_model(xy_tensor).cpu().numpy()

    cP_2d = c_pred[:, 0].reshape(n_spatial, n_spatial)
    cS_2d = c_pred[:, 1].reshape(n_spatial, n_spatial)

    print(f"Inverted c_P range: [{cP_2d.min():.2f}, {cP_2d.max():.2f}] km/s")
    print(f"Inverted c_S range: [{cS_2d.min():.2f}, {cS_2d.max():.2f}] km/s")
    print(f"Mean c_P: {cP_2d.mean():.2f} km/s (±{cP_2d.std():.2f})")
    print(f"Mean c_S: {cS_2d.mean():.2f} km/s (±{cS_2d.std():.2f})")

    # 2. Get Uncertainty Map (MCDO - Stochastic)
    t_tensor = torch.full((xy_tensor.shape[0], 1), TIME_SNAPSHOT, dtype=torch.float32)
    xyt_tensor = torch.cat([xy_tensor, t_tensor], dim=1)

    print(f"\nComputing MCDO uncertainty ({n_mcdo_samples} samples)...")
    std_dev_uP = compute_mcdo_uncertainty(pinn_model, xyt_tensor, n_mcdo_samples)
    std_dev_uP_2d = std_dev_uP.reshape(n_spatial, n_spatial)

    print(f"Displacement uncertainty range: [{std_dev_uP_2d.min():.4f}, {std_dev_uP_2d.max():.4f}]")
    print(f"Mean uncertainty: {std_dev_uP_2d.mean():.4f} (±{std_dev_uP_2d.std():.4f})")

    # --- Plotting ---
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Inverted P-Wave Velocity
    norm_p = Normalize(vmin=vnn_model.c_min_p, vmax=vnn_model.c_min_p + vnn_model.c_range_p)
    im1 = ax[0].imshow(
        cP_2d,
        extent=[0, domain_max, 0, domain_max],
        origin="lower",
        cmap="plasma",
        norm=norm_p,
    )
    ax[0].set_title(r"(a) Inverted P-Wave Velocity $c_P(\mathbf{x})$", fontsize=14)
    ax[0].set_xlabel("X (km)", fontsize=12)
    ax[0].set_ylabel("Y (km)", fontsize=12)
    cbar1 = fig.colorbar(im1, ax=ax[0], label="Velocity (km/s)", fraction=0.046, pad=0.04)

    # Panel 2: Inverted S-Wave Velocity
    norm_s = Normalize(vmin=vnn_model.c_min_s, vmax=vnn_model.c_min_s + vnn_model.c_range_s)
    im2 = ax[1].imshow(
        cS_2d,
        extent=[0, domain_max, 0, domain_max],
        origin="lower",
        cmap="viridis",
        norm=norm_s,
    )
    ax[1].set_title(r"(b) Inverted S-Wave Velocity $c_S(\mathbf{x})$", fontsize=14)
    ax[1].set_xlabel("X (km)", fontsize=12)
    ax[1].set_ylabel("Y (km)", fontsize=12)
    cbar2 = fig.colorbar(im2, ax=ax[1], label="Velocity (km/s)", fraction=0.046, pad=0.04)

    # Panel 3: Displacement Uncertainty (MCDO)
    im3 = ax[2].imshow(
        std_dev_uP_2d,
        extent=[0, domain_max, 0, domain_max],
        origin="lower",
        cmap="hot_r",
    )
    ax[2].set_title(
        rf"(c) Displacement Uncertainty $\sigma_{{u_P}}$ (t={TIME_SNAPSHOT}s)", fontsize=14
    )
    ax[2].set_xlabel("X (km)", fontsize=12)
    ax[2].set_ylabel("Y (km)", fontsize=12)
    cbar3 = fig.colorbar(
        im3, ax=ax[2], label=r"$\sigma_{u_P}$ (displacement)", fraction=0.046, pad=0.04
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✅ Saved comprehensive inversion figure: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize inverted velocity structure with MCDO uncertainty."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_inverse.pt",
        help="Path to trained PINN/VNN checkpoint",
    )
    parser.add_argument("--n-spatial", type=int, default=100, help="Grid resolution for plotting")
    parser.add_argument(
        "--n-mcdo-samples", type=int, default=40, help="Number of MCDO samples for uncertainty"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figures/inverted_velocity_with_uncertainty.png",
        help="Output path for figure",
    )
    args = parser.parse_args()

    # Create output directory
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    try:
        print("Loading checkpoint...")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

        # Initialize and load VNN
        velocity_nn = VelocityNN()
        velocity_nn.load_state_dict(checkpoint["vnn_state_dict"])

        # Initialize and load PINN
        pinn_model = PINN2DModel()
        pinn_model.load_state_dict(checkpoint["pinn_state_dict"])

        print(f"✅ Loaded models from {args.checkpoint}")
        print(f"   PINN parameters: {sum(p.numel() for p in pinn_model.parameters()):,}")
        print(f"   VNN parameters: {sum(p.numel() for p in velocity_nn.parameters()):,}")

        plot_inversion_results(
            pinn_model,
            velocity_nn,
            DOMAIN_MAX,
            args.n_spatial,
            args.n_mcdo_samples,
            args.output,
        )

    except FileNotFoundError:
        print(f"❌ Error: Checkpoint not found at {args.checkpoint}")
        print("   Ensure training is complete with: make train-inverse")
        sys.exit(1)
    except KeyError as e:
        print(f"❌ Error loading state dict: Missing key {e}")
        print("   Checkpoint must contain 'pinn_state_dict' and 'vnn_state_dict'")
        sys.exit(1)

#!/usr/bin/env python
"""Train 2D PINN for elastic wave propagation in heterogeneous media.

Solves the coupled 2D wave equations:
    ∂²u_P/∂t² = c_P(x,y)² (∂²u_P/∂x² + ∂²u_P/∂y²) - γ ∂u_P/∂t
    ∂²u_S/∂t² = c_S(x,y)² (∂²u_S/∂x² + ∂²u_S/∂y²) - γ ∂u_S/∂t

Domain: [0, 100] × [0, 100] km
Source: Gaussian at (10, 10) km
Basin: 40 ≤ x ≤ 60 km AND 40 ≤ y ≤ 60 km
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.optim as optim

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig
from pinn_warning.pde_2d import (
    calculate_pde_residuals_2d,
    compute_ic_loss_2d,
    velocity_profile_2d,
)


class PINN2D(nn.Module):
    """Simple 2D PINN for elastic wave propagation.

    Input: [x, y, t] (3D)
    Output: [u_P, u_S] (2D)
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        depth: int = 8,
        fourier_features: FourierFeatures | None = None,
    ):
        super().__init__()
        self.fourier_features = fourier_features

        # Determine input dimension
        if fourier_features is not None and fourier_features.config.enabled:
            input_dim = 3 + 2 * fourier_features.config.num_frequencies
        else:
            input_dim = 3  # [x, y, t]

        # Build network
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, 2))  # Output: [u_P, u_S]

        self.net = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Xavier initialization for network weights."""
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """Forward pass through the network.

        Args:
            x: Input tensor [N, 3] where each row is [x_i, y_i, t_i]

        Returns:
            Output tensor [N, 2] where each row is [u_P_i, u_S_i]
        """
        if self.fourier_features is not None:
            x = self.fourier_features.encode(x)
        return self.net(x)


def generate_training_data_2d(
    n_spatial: int = 100,
    n_time: int = 50,
    domain_x: tuple[float, float] = (0.0, 100.0),
    domain_y: tuple[float, float] = (0.0, 100.0),
    t_max: float = 20.0,
    device: torch.device = None,
) -> dict[str, torch.Tensor]:
    """Generate training collocation points for 2D PINN.

    Args:
        n_spatial: Number of spatial points per dimension (total: n_spatial²)
        n_time: Number of time points
        domain_x: Spatial domain in x (km)
        domain_y: Spatial domain in y (km)
        t_max: Maximum time (s)
        device: Torch device

    Returns:
        Dictionary with collocation points and IC points
    """
    if device is None:
        device = torch.device("cpu")

    # Generate spatial grid
    x_spatial = torch.linspace(domain_x[0], domain_x[1], n_spatial, device=device)
    y_spatial = torch.linspace(domain_y[0], domain_y[1], n_spatial, device=device)

    # Generate time points (excluding t=0 for IC)
    t_points = torch.linspace(0.0, t_max, n_time, device=device)

    # Create meshgrid for PDE collocation points
    X, Y, T = torch.meshgrid(x_spatial, y_spatial, t_points, indexing="ij")

    # Flatten to get all collocation points
    x_pde = X.flatten()
    y_pde = Y.flatten()
    t_pde = T.flatten()

    # Generate IC points at t=0
    X_ic, Y_ic = torch.meshgrid(x_spatial, y_spatial, indexing="ij")
    x_ic = X_ic.flatten()
    y_ic = Y_ic.flatten()

    print("\nTraining data generated:")
    print(f"  Spatial grid: {n_spatial} × {n_spatial} = {n_spatial**2} points")
    print(f"  Time steps: {n_time}")
    print(f"  Total PDE collocation points: {len(x_pde):,}")
    print(f"  IC points (t=0): {len(x_ic):,}")

    return {
        "x_pde": x_pde,
        "y_pde": y_pde,
        "t_pde": t_pde,
        "x_ic": x_ic,
        "y_ic": y_ic,
    }


def train_pinn_2d(
    epochs: int = 1000,
    batch_size: int = 4096,
    n_spatial: int = 100,
    n_time: int = 50,
    hidden_dim: int = 256,
    depth: int = 8,
    learning_rate: float = 1e-3,
    lambda_pde: float = 1.0,
    lambda_ic: float = 10.0,
    gamma: float = 0.01,
    fourier_freqs: int = 64,
    fourier_sigma: float = 1.0,
    sharpness_start: float = 0.5,
    sharpness_end: float = 10.0,
    checkpoint_path: str = "artifacts/pinn_2d.pt",
    device_name: str | None = None,
):
    """Train 2D PINN for heterogeneous elastic wave propagation.

    Args:
        epochs: Number of training epochs
        batch_size: Batch size for PDE collocation points
        n_spatial: Spatial resolution (grid points per dimension)
        n_time: Temporal resolution
        hidden_dim: Hidden layer dimension
        depth: Number of hidden layers
        learning_rate: Learning rate
        lambda_pde: PDE loss weight
        lambda_ic: Initial condition loss weight
        gamma: Damping coefficient
        fourier_freqs: Number of Fourier feature frequencies
        fourier_sigma: Fourier feature scale
        sharpness_start: Initial sharpness for curriculum learning
        sharpness_end: Final sharpness for curriculum learning
        checkpoint_path: Path to save trained model
        device_name: Device name (cuda/mps/cpu)
    """
    # Setup device
    if device_name:
        device = torch.device(device_name)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("2D ELASTIC WAVE PINN TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print("\nDomain: [0, 100] × [0, 100] km")
    print("Time: 0 to 20 s")
    print("Source: Gaussian at (10, 10) km")
    print("\nVelocity structure:")
    print("  Background: c_P = 6.0 km/s, c_S = 3.5 km/s")
    print("  Basin (40-60 km): c_P = 4.0 km/s, c_S = 2.0 km/s")
    print(f"  Curriculum: Sharpness {sharpness_start} -> {sharpness_end}")
    print("=" * 70)

    # Generate training data
    data = generate_training_data_2d(
        n_spatial=n_spatial,
        n_time=n_time,
        device=device,
    )

    # Create Fourier features
    ff = None
    if fourier_freqs > 0:
        print(f"\nFourier features: {fourier_freqs} frequencies, σ={fourier_sigma}")
        ff_cfg = FourierFeaturesConfig(
            enabled=True,
            num_frequencies=fourier_freqs,
            sigma=fourier_sigma,
        )
        ff = FourierFeatures(ff_cfg, input_dim=3)

    # Create model
    model = PINN2D(hidden_dim=hidden_dim, depth=depth, fourier_features=ff).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {n_params:,} parameters")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training configuration
    print("\nTraining configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  λ_PDE: {lambda_pde}")
    print(f"  λ_IC: {lambda_ic}")
    print(f"  γ (damping): {gamma}")

    print("\n" + "=" * 70)
    print("Starting training...")
    print("=" * 70)

    # Extract data
    x_pde = data["x_pde"]
    y_pde = data["y_pde"]
    t_pde = data["t_pde"]
    x_ic = data["x_ic"]
    y_ic = data["y_ic"]

    n_pde = len(x_pde)
    n_batches = (n_pde + batch_size - 1) // batch_size

    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        model.train()

        # Shuffle PDE collocation points
        perm = torch.randperm(n_pde, device=device)
        x_pde_shuffled = x_pde[perm]
        y_pde_shuffled = y_pde[perm]
        t_pde_shuffled = t_pde[perm]

        epoch_pde_loss = 0.0
        epoch_ic_loss = 0.0

        # Mini-batch training on PDE collocation points
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, n_pde)

            # Get batch
            x_batch = x_pde_shuffled[start_idx:end_idx]
            y_batch = y_pde_shuffled[start_idx:end_idx]
            t_batch = t_pde_shuffled[start_idx:end_idx]

            # Calculate current sharpness (linear schedule)
            # Reach max sharpness at 80% of epochs
            progress = min(1.0, (epoch - 1) / (epochs * 0.8))
            current_sharpness = sharpness_start + (sharpness_end - sharpness_start) * progress

            # Compute PDE residuals
            residual_P, residual_S = calculate_pde_residuals_2d(
                model, x_batch, y_batch, t_batch, gamma=gamma, sharpness=current_sharpness
            )
            pde_loss = torch.mean(residual_P**2) + torch.mean(residual_S**2)

            # Compute IC loss (on full IC set every iteration)
            ic_loss = compute_ic_loss_2d(model, x_ic, y_ic)

            # Total loss
            loss = lambda_pde * pde_loss + lambda_ic * ic_loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_pde_loss += pde_loss.item()
            epoch_ic_loss += ic_loss.item()

        # Average losses
        avg_pde_loss = epoch_pde_loss / n_batches
        avg_ic_loss = epoch_ic_loss / n_batches
        avg_total_loss = lambda_pde * avg_pde_loss + lambda_ic * avg_ic_loss

        epoch_time = time.time() - epoch_start

        # Track best model
        if avg_total_loss < best_loss:
            best_loss = avg_total_loss
            best_epoch = epoch

        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"Loss: {avg_total_loss:.2e} | "
                f"PDE: {avg_pde_loss:.2e} | "
                f"IC: {avg_ic_loss:.2e} | "
                f"Time: {epoch_time:.2f}s"
            )

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best loss: {best_loss:.2e} at epoch {best_epoch}")

    # Save checkpoint
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state": model.state_dict(),
        "config": {
            "input_dim": 3,
            "output_dim": 2,
            "hidden_dim": hidden_dim,
            "depth": depth,
            "fourier_freqs": fourier_freqs,
            "fourier_sigma": fourier_sigma,
            "lambda_pde": lambda_pde,
            "lambda_ic": lambda_ic,
            "gamma": gamma,
            "n_spatial": n_spatial,
            "n_time": n_time,
        },
        "training": {
            "epochs": epochs,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
        },
    }

    # Save Fourier basis if used
    if ff and hasattr(ff, "_basis"):
        checkpoint["fourier_basis"] = ff._basis

    torch.save(checkpoint, checkpoint_path)
    print(f"\nCheckpoint saved: {checkpoint_path}")

    # Test velocity profile at basin boundary
    print("\nVelocity profile test (basin boundary):")
    test_points = [
        (39.0, 50.0, "outside basin"),
        (40.0, 50.0, "basin edge"),
        (50.0, 50.0, "basin center"),
        (60.0, 50.0, "basin edge"),
        (61.0, 50.0, "outside basin"),
    ]

    for x_val, y_val, desc in test_points:
        x_test = torch.tensor([x_val], device=device)
        y_test = torch.tensor([y_val], device=device)
        c_p = velocity_profile_2d(x_test, y_test, "P")
        c_s = velocity_profile_2d(x_test, y_test, "S")
        print(
            f"  ({x_val:4.1f}, {y_val:4.1f}) {desc:15s}: "
            f"c_P={c_p.item():.1f} km/s, c_S={c_s.item():.1f} km/s"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train 2D PINN for elastic waves in heterogeneous media"
    )
    parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=4096, help="Batch size")
    parser.add_argument("--n-spatial", type=int, default=100, help="Spatial resolution")
    parser.add_argument("--n-time", type=int, default=50, help="Temporal resolution")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--depth", type=int, default=8, help="Network depth")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--lambda-pde", type=float, default=1.0, help="PDE loss weight")
    parser.add_argument("--lambda-ic", type=float, default=10.0, help="IC loss weight")
    parser.add_argument("--gamma", type=float, default=0.01, help="Damping coefficient")
    parser.add_argument("--fourier-freqs", type=int, default=64, help="Fourier frequencies")
    parser.add_argument("--fourier-sigma", type=float, default=1.0, help="Fourier scale")
    parser.add_argument(
        "--checkpoint", type=str, default="artifacts/pinn_2d.pt", help="Checkpoint path"
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu)")

    args = parser.parse_args()

    train_pinn_2d(
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_spatial=args.n_spatial,
        n_time=args.n_time,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        learning_rate=args.learning_rate,
        lambda_pde=args.lambda_pde,
        lambda_ic=args.lambda_ic,
        gamma=args.gamma,
        fourier_freqs=args.fourier_freqs,
        fourier_sigma=args.fourier_sigma,
        checkpoint_path=args.checkpoint,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()

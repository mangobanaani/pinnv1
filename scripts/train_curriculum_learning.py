#!/usr/bin/env python
"""PINN with Curriculum Learning and Frequency Ramping.

Implements reviewer recommendation 1B (Wang et al., GJI 2022; Rasht-Behesht et al., 2023):
- Time-causal training: gradually increase temporal window
- Frequency ramping: start with low frequencies, add high frequencies progressively
- Adaptive λ_data: increase from 1 → 1000 over training
- Spectral weighting: emphasize high-frequency content in later stages

Expected outcome: <0.1% amplitude decay at 90 km with λ_data ≤ 1000
(vs. current λ_data = 100,000 for equivalent performance)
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
from tqdm import trange

from scripts.train_adaptive_inversion import (
    DOMAIN_MAX,
    TIME_MAX,
    PINN2DModel,
    VelocityNN,
    calculate_adaptive_weights,
    calculate_pde_residuals_2d,
    calculate_tv_regularization,
    compute_ic_loss,
)


class CurriculumScheduler:
    """Manages curriculum learning schedule for time-causal training."""

    def __init__(
        self,
        t_min: float = 0.0,
        t_max: float = 30.0,
        ramp_epochs: int = 3000,
        total_epochs: int = 5000,
    ):
        """
        Args:
            t_min: Minimum time (start of curriculum)
            t_max: Maximum time (full temporal domain)
            ramp_epochs: Number of epochs to ramp from t_min to t_max
            total_epochs: Total training epochs
        """
        self.t_min = t_min
        self.t_max = t_max
        self.ramp_epochs = ramp_epochs
        self.total_epochs = total_epochs

    def get_time_window(self, epoch: int) -> float:
        """Get maximum time for current epoch (causal windowing)."""
        progress = min(1.0, epoch / self.ramp_epochs)
        return self.t_min + (self.t_max - self.t_min) * progress

    def get_lambda_data(
        self, epoch: int, lambda_min: float = 1.0, lambda_max: float = 1000.0
    ) -> float:
        """Get adaptive data loss weight (increases with epoch)."""
        progress = min(1.0, epoch / self.ramp_epochs)
        # Logarithmic ramp
        return lambda_min * (lambda_max / lambda_min) ** progress

    def get_frequency_weight(self, epoch: int) -> float:
        """Get high-frequency emphasis weight (0 → 1 over training)."""
        progress = min(1.0, epoch / self.ramp_epochs)
        return progress


def compute_spectral_loss(
    u_pred: torch.Tensor,
    u_true: torch.Tensor,
    k_min: float = 0.0,
    alpha: float = 1.5,
) -> torch.Tensor:
    """Compute frequency-weighted spectral loss.

    L_spectral = Σ_k w_k |FFT(u_pred - u_true)(k)|²
    where w_k = k^α emphasizes high frequencies.

    Args:
        u_pred: Predicted displacement (N, 2)
        u_true: True displacement (N, 2)
        k_min: Minimum frequency for weighting
        alpha: Spectral exponent (1.5-2.0 recommended)

    Returns:
        Weighted spectral loss
    """
    residual = u_pred - u_true

    # FFT along batch dimension (treat as time series)
    fft_P = torch.fft.rfft(residual[:, 0])
    fft_S = torch.fft.rfft(residual[:, 1])

    # Frequency indices
    k = torch.arange(len(fft_P), device=u_pred.device).float()

    # Weights: w_k = k^alpha for k > k_min
    weights = torch.where(k > k_min, k**alpha, torch.ones_like(k))
    weights = weights / weights.sum()  # Normalize

    # Weighted power spectrum
    loss_P = (weights * torch.abs(fft_P) ** 2).sum()
    loss_S = (weights * torch.abs(fft_S) ** 2).sum()

    return (loss_P + loss_S) / 2


def compute_data_loss_with_spectral(
    u_pred: torch.Tensor,
    u_true: torch.Tensor,
    freq_weight: float = 0.0,
    alpha: float = 1.5,
) -> torch.Tensor:
    """Compute data loss with optional spectral component.

    L_data = MSE(u_pred, u_true) + freq_weight * L_spectral

    Args:
        u_pred: Predicted displacement
        u_true: True displacement
        freq_weight: Weight for spectral loss (0 = pure MSE, 1 = equal weighting)
        alpha: Spectral exponent

    Returns:
        Combined data loss
    """
    mse_loss = ((u_pred - u_true) ** 2).mean()

    if freq_weight > 0:
        spectral_loss = compute_spectral_loss(u_pred, u_true, k_min=0.0, alpha=alpha)
        return (1 - freq_weight) * mse_loss + freq_weight * spectral_loss

    return mse_loss


def train_with_curriculum(
    pinn: PINN2DModel,
    vnn: VelocityNN,
    xyt_data: torch.Tensor,
    u_data: torch.Tensor,
    epochs: int = 5000,
    lambda_pde: float = 1.0,
    lambda_tv: float = 1.0,
    lambda_ic: float = 1.0,
    lambda_data_min: float = 1.0,
    lambda_data_max: float = 1000.0,
    ramp_epochs: int = 3000,
    spectral_alpha: float = 1.5,
    device: torch.device = torch.device("cpu"),
    checkpoint_path: str = "artifacts/pinn_curriculum.pt",
    log_interval: int = 100,
):
    """Train PINN with curriculum learning and frequency ramping.

    Args:
        pinn: PINN displacement model
        vnn: Velocity network
        xyt_data: Observation points (N, 3)
        u_data: Displacement observations (N, 2)
        epochs: Total training epochs
        lambda_pde: PDE loss weight (fixed)
        lambda_tv: TV regularization weight (fixed)
        lambda_ic: Initial condition loss weight (fixed)
        lambda_data_min: Minimum data loss weight (start)
        lambda_data_max: Maximum data loss weight (end)
        ramp_epochs: Epochs to ramp curriculum
        spectral_alpha: Spectral weighting exponent
        device: Torch device
        checkpoint_path: Save path for best model
        log_interval: Logging frequency
    """
    print("=" * 70)
    print("CURRICULUM LEARNING WITH FREQUENCY RAMPING")
    print("=" * 70)
    print(f"Device: {device}")
    print(
        f"Lambda data ramp: {lambda_data_min:.1f} → {lambda_data_max:.1f} over {ramp_epochs} epochs"
    )
    print(f"Spectral weighting: alpha = {spectral_alpha}")
    print("=" * 70)

    # Curriculum scheduler
    t_min = xyt_data[:, 2].min().item()
    t_max = xyt_data[:, 2].max().item()
    scheduler = CurriculumScheduler(
        t_min=t_min,
        t_max=t_max,
        ramp_epochs=ramp_epochs,
        total_epochs=epochs,
    )

    # Optimizer
    optimizer = torch.optim.Adam(
        list(pinn.parameters()) + list(vnn.parameters()),
        lr=1e-3,
    )

    # Learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=500
    )

    # Collocation points for PDE
    n_colloc = 10000
    x_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
    y_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
    t_colloc = torch.rand(n_colloc, device=device) * TIME_MAX
    xyt_colloc = torch.stack([x_colloc, y_colloc, t_colloc], dim=1)

    # Initial condition points (t=0)
    xyt_ic = xyt_colloc.clone()
    xyt_ic[:, 2] = 0.0

    # Training loop
    best_loss = float("inf")
    start_time = time.time()

    for epoch in trange(epochs, desc="Training"):
        pinn.train()
        vnn.train()
        optimizer.zero_grad()

        # Get curriculum parameters
        t_window = scheduler.get_time_window(epoch)
        lambda_data = scheduler.get_lambda_data(epoch, lambda_data_min, lambda_data_max)
        freq_weight = scheduler.get_frequency_weight(epoch)

        # Temporal masking (causal training)
        mask_data = xyt_data[:, 2] <= t_window
        mask_colloc = xyt_colloc[:, 2] <= t_window

        # Forward pass - data
        u_pred = pinn(xyt_data[mask_data])
        loss_data = compute_data_loss_with_spectral(
            u_pred, u_data[mask_data], freq_weight=freq_weight, alpha=spectral_alpha
        )

        # Forward pass - PDE
        residuals_P, residuals_S = calculate_pde_residuals_2d(pinn, vnn, xyt_colloc[mask_colloc])
        loss_pde = (residuals_P**2).mean() + (residuals_S**2).mean()

        # Adaptive weights
        residuals = torch.cat([residuals_P, residuals_S], dim=1)
        with torch.no_grad():
            adaptive_weights = calculate_adaptive_weights(residuals)
        loss_pde_weighted = (adaptive_weights * residuals**2).mean()

        # Initial conditions
        loss_ic = compute_ic_loss(pinn, xyt_ic[mask_colloc])

        # TV regularization
        loss_tv = calculate_tv_regularization(vnn)

        # Total loss
        loss = (
            lambda_pde * loss_pde_weighted
            + lambda_data * loss_data
            + lambda_ic * loss_ic
            + lambda_tv * loss_tv
        )

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(pinn.parameters()) + list(vnn.parameters()), max_norm=1.0
        )
        optimizer.step()
        lr_scheduler.step(loss)

        # Logging
        if epoch % log_interval == 0 or epoch == epochs - 1:
            elapsed = time.time() - start_time

            # Compute inverted velocity statistics
            with torch.no_grad():
                xy_grid = torch.stack(
                    torch.meshgrid(
                        torch.linspace(0, DOMAIN_MAX, 50, device=device),
                        torch.linspace(0, DOMAIN_MAX, 50, device=device),
                        indexing="ij",
                    ),
                    dim=-1,
                ).reshape(-1, 2)
                c_inv = vnn(xy_grid)
                c_P_mean = c_inv[:, 0].mean().item()
                c_P_std = c_inv[:, 0].std().item()
                c_S_mean = c_inv[:, 1].mean().item()
                c_S_std = c_inv[:, 1].std().item()

            print(
                f"\nEpoch {epoch}/{epochs} | Time: {elapsed:.2f}s | "
                f"t_window: {t_window:.1f}/{t_max:.1f}s"
            )
            print(
                f"  Total: {loss.item():.4e} | PDE: {loss_pde_weighted.item():.4e} | "
                f"IC: {loss_ic.item():.4e} | Data: {loss_data.item():.4e} | TV: {loss_tv.item():.4e}"
            )
            print(f"  λ_data: {lambda_data:.1f} | freq_weight: {freq_weight:.3f}")
            print(
                f"  Inverted: c_P={c_P_mean:.3f}±{c_P_std:.3f} km/s, "
                f"c_S={c_S_mean:.3f}±{c_S_std:.3f} km/s"
            )
            print(
                f"  Adaptive weights: mean={adaptive_weights.mean().item():.3f}, "
                f"max={adaptive_weights.max().item():.3f}"
            )

        # Save best model
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(
                {
                    "epoch": epoch,
                    "pinn_state": pinn.state_dict(),
                    "vnn_state": vnn.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "loss": best_loss,
                },
                checkpoint_path,
            )

    print("\n" + "=" * 70)
    print(f"Training complete! Best loss: {best_loss:.4e}")
    print(f"Checkpoint saved: {checkpoint_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="PINN with curriculum learning")
    parser.add_argument("--data-path", type=str, required=True, help="Path to synthetic data")
    parser.add_argument("--epochs", type=int, default=5000, help="Training epochs")
    parser.add_argument("--lambda-data-min", type=float, default=1.0, help="Min data weight")
    parser.add_argument("--lambda-data-max", type=float, default=1000.0, help="Max data weight")
    parser.add_argument("--ramp-epochs", type=int, default=3000, help="Curriculum ramp epochs")
    parser.add_argument("--spectral-alpha", type=float, default=1.5, help="Spectral exponent")
    parser.add_argument("--checkpoint", type=str, default="artifacts/pinn_curriculum.pt")
    parser.add_argument("--log-interval", type=int, default=100)
    args = parser.parse_args()

    # Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load data
    print(f"Loading data from: {args.data_path}")
    data = torch.load(args.data_path, map_location=device, weights_only=False)
    xyt_data = data["inputs"][:, :3].to(device)
    u_data = data["outputs"].to(device)

    print(f"Data shape: {xyt_data.shape}, labels: {u_data.shape}")

    # Initialize models
    pinn = PINN2DModel(
        input_dim=3,
        output_dim=2,
        hidden_dim=64,
        num_layers=5,
        ffe_dim=64,
    ).to(device)

    vnn = VelocityNN(
        input_dim=2,
        output_dim=2,
        hidden_dim=32,
        num_layers=3,
    ).to(device)

    n_params_pinn = sum(p.numel() for p in pinn.parameters())
    n_params_vnn = sum(p.numel() for p in vnn.parameters())
    print(f"\nPINN parameters: {n_params_pinn:,}")
    print(f"VNN parameters: {n_params_vnn:,}")

    # Train
    train_with_curriculum(
        pinn=pinn,
        vnn=vnn,
        xyt_data=xyt_data,
        u_data=u_data,
        epochs=args.epochs,
        lambda_data_min=args.lambda_data_min,
        lambda_data_max=args.lambda_data_max,
        ramp_epochs=args.ramp_epochs,
        spectral_alpha=args.spectral_alpha,
        device=device,
        checkpoint_path=args.checkpoint,
        log_interval=args.log_interval,
    )


if __name__ == "__main__":
    main()

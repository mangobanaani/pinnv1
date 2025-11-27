#!/usr/bin/env python
"""Enhanced PINN Inversion with Travel-Time Constraints.

Based on technical review recommendations (2024):
- Adds travel-time loss to break effective-medium degeneracy
- Implements phase-based loss following Fichtner et al. (2008)
- Uses first-arrival picking for P and S waves

Reference implementation from review feedback.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.signal import hilbert
from tqdm import trange

# Import existing components
from scripts.train_adaptive_inversion import (
    DOMAIN_MAX,
    TIME_MAX,
    PINN2DModel,
    VelocityNN,
    calculate_adaptive_weights,
    calculate_pde_residuals_2d,
    calculate_tv_regularization,
    compute_data_loss,
    compute_ic_loss,
)


def extract_first_arrivals(
    u_waveform: torch.Tensor, t_samples: torch.Tensor, threshold_ratio: float = 0.05
) -> torch.Tensor:
    """Extract first-arrival travel times from displacement waveforms.

    Args:
        u_waveform: (N,) displacement time series
        t_samples: (N,) time samples
        threshold_ratio: Detection threshold as fraction of max amplitude

    Returns:
        t_arrival: First-arrival time (scalar)
    """
    u_abs = torch.abs(u_waveform)
    threshold = threshold_ratio * u_abs.max()

    # Find first crossing
    crossings = torch.where(u_abs > threshold)[0]

    if len(crossings) == 0:
        return torch.tensor(TIME_MAX)  # No arrival detected

    return t_samples[crossings[0]]


def compute_envelope_misfit(u_pred: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
    """Compute envelope-based misfit (insensitive to phase shifts).

    Follows Fichtner et al. (2008) multi-scale approach.

    Args:
        u_pred: Predicted displacement (N, 2) - P and S waves
        u_true: True displacement (N, 2)

    Returns:
        Envelope misfit (scalar)
    """
    # Compute analytic signal via Hilbert transform
    u_pred_np = u_pred.detach().cpu().numpy()
    u_true_np = u_true.detach().cpu().numpy()

    # Envelope = |H(u)|
    env_pred_P = np.abs(hilbert(u_pred_np[:, 0]))
    env_true_P = np.abs(hilbert(u_true_np[:, 0]))
    env_pred_S = np.abs(hilbert(u_pred_np[:, 1]))
    env_true_S = np.abs(hilbert(u_true_np[:, 1]))

    env_pred = torch.tensor(
        np.stack([env_pred_P, env_pred_S], axis=1), dtype=torch.float32, device=u_pred.device
    )
    env_true = torch.tensor(
        np.stack([env_true_P, env_true_S], axis=1), dtype=torch.float32, device=u_true.device
    )

    # L2 misfit on envelopes
    return ((env_pred - env_true) ** 2).mean()


def compute_traveltime_loss(
    model: PINN2DModel, xyt_data: torch.Tensor, u_true: torch.Tensor, threshold: float = 0.05
) -> torch.Tensor:
    """Compute travel-time loss for first P and S arrivals.

    Args:
        model: PINN model
        xyt_data: (N, 3) - x, y, t coordinates
        u_true: (N, 2) - true P and S displacements
        threshold: Arrival detection threshold

    Returns:
        Travel-time loss (scalar)
    """
    device = xyt_data.device

    # Group by unique (x, y) receiver locations
    # Use CPU fallback for torch.unique (not supported on MPS device)
    xy_unique = torch.unique(xyt_data[:, :2].cpu(), dim=0).to(device)

    traveltime_losses = []

    for xy in xy_unique:
        # Find all time samples for this receiver
        mask = (xyt_data[:, 0] == xy[0]) & (xyt_data[:, 1] == xy[1])

        if mask.sum() < 3:  # Need enough samples
            continue

        t_samples = xyt_data[mask, 2]
        u_true_samples = u_true[mask]

        # Predict waveforms
        with torch.no_grad():
            u_pred_samples = model(xyt_data[mask])

        # Extract P-wave arrival
        t_P_pred = extract_first_arrivals(u_pred_samples[:, 0], t_samples, threshold)
        t_P_true = extract_first_arrivals(u_true_samples[:, 0], t_samples, threshold)

        # Extract S-wave arrival
        t_S_pred = extract_first_arrivals(u_pred_samples[:, 1], t_samples, threshold)
        t_S_true = extract_first_arrivals(u_true_samples[:, 1], t_samples, threshold)

        # Travel-time residuals
        if t_P_true < TIME_MAX and t_P_pred < TIME_MAX:
            traveltime_losses.append((t_P_pred - t_P_true) ** 2)
        if t_S_true < TIME_MAX and t_S_pred < TIME_MAX:
            traveltime_losses.append((t_S_pred - t_S_true) ** 2)

    if len(traveltime_losses) == 0:
        return torch.tensor(0.0, device=device)

    return torch.stack(traveltime_losses).mean()


def train_with_traveltime_constraints(args):
    """Train PINN with travel-time constraints to break effective-medium degeneracy."""

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("ENHANCED PINN WITH TRAVEL-TIME CONSTRAINTS")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Travel-time weight: λ_tt = {args.lambda_tt}")
    print(f"Envelope weight: λ_env = {args.lambda_env}")
    print("=" * 70)

    # Initialize models
    pinn_model = PINN2DModel(
        input_dim=3, output_dim=2, hidden_dim=args.hidden_dim, num_layers=args.num_layers
    ).to(device)

    velocity_nn = VelocityNN(input_dim=2, output_dim=2, hidden_dim=32, num_layers=3).to(device)

    # Joint optimizer
    params = list(pinn_model.parameters()) + list(velocity_nn.parameters())
    optimizer = torch.optim.Adam(params, lr=args.learning_rate)

    print(f"\nPINN parameters: {sum(p.numel() for p in pinn_model.parameters()):,}")
    print(f"VNN parameters: {sum(p.numel() for p in velocity_nn.parameters()):,}")

    # Load data (checkerboard or real)
    data = torch.load(args.data_path, map_location=device, weights_only=False)
    xyt_all = data["inputs"]
    u_true_all = data["outputs"]

    # Normalize to domain
    x_min, x_max = xyt_all[:, 0].min(), xyt_all[:, 0].max()
    y_min, y_max = xyt_all[:, 1].min(), xyt_all[:, 1].max()
    t_min, t_max = xyt_all[:, 2].min(), xyt_all[:, 2].max()

    xyt_normalized = xyt_all.clone()
    xyt_normalized[:, 0] = (xyt_all[:, 0] - x_min) / (x_max - x_min) * DOMAIN_MAX
    xyt_normalized[:, 1] = (xyt_all[:, 1] - y_min) / (y_max - y_min) * DOMAIN_MAX
    xyt_normalized[:, 2] = (xyt_all[:, 2] - t_min) / (t_max - t_min) * TIME_MAX

    xyt_data = xyt_normalized.to(device)
    u_true_data = u_true_all.to(device)

    print(f"\nData points: {xyt_data.shape[0]}")
    print(f"Spatial range: X=[{x_min:.1f}, {x_max:.1f}], Y=[{y_min:.1f}, {y_max:.1f}]")
    print(f"Time range: [{t_min:.1f}, {t_max:.1f}] s")

    # Collocation points
    n_pde = args.n_spatial * args.n_spatial * args.n_time
    x_pde = torch.rand(n_pde, 1) * DOMAIN_MAX
    y_pde = torch.rand(n_pde, 1) * DOMAIN_MAX
    t_pde = torch.rand(n_pde, 1) * TIME_MAX
    xyt_pde = torch.cat([x_pde, y_pde, t_pde], dim=1).to(device)

    # Initial condition points
    xyt_ic = torch.cat(
        [
            torch.rand(args.n_ic, 1) * DOMAIN_MAX,
            torch.rand(args.n_ic, 1) * DOMAIN_MAX,
            torch.zeros(args.n_ic, 1),
        ],
        dim=1,
    ).to(device)

    # Training loop
    start_time = time.time()
    best_loss = float("inf")

    print("\nStarting training...")
    print("=" * 70)

    for epoch in trange(args.epochs, desc="Training"):
        pinn_model.train()
        velocity_nn.train()

        optimizer.zero_grad()

        # Standard PINN losses
        R_total, c_pred = calculate_pde_residuals_2d(pinn_model, velocity_nn, xyt_pde)
        weights = calculate_adaptive_weights(R_total, lambda_pde_base=args.lambda_pde)
        loss_pde = (weights * R_total.pow(2)).mean()

        loss_ic = compute_ic_loss(pinn_model, xyt_ic)
        loss_data = compute_data_loss(pinn_model, xyt_data, u_true_data)
        loss_tv = calculate_tv_regularization(velocity_nn, n_samples=2500, domain_max=DOMAIN_MAX)

        # NEW: Travel-time loss
        loss_tt = compute_traveltime_loss(pinn_model, xyt_data, u_true_data, threshold=0.05)

        # NEW: Envelope misfit (optional)
        if args.lambda_env > 0:
            u_pred = pinn_model(xyt_data)
            loss_env = compute_envelope_misfit(u_pred, u_true_data)
        else:
            loss_env = torch.tensor(0.0, device=device)

        # Total loss with new terms
        loss_total = (
            loss_pde
            + args.lambda_ic * loss_ic
            + args.lambda_data * loss_data
            + args.lambda_tv * loss_tv
            + args.lambda_tt * loss_tt  # NEW
            + args.lambda_env * loss_env  # NEW
        )

        loss_total.backward()
        optimizer.step()

        # Logging
        if (epoch + 1) % args.log_interval == 0:
            elapsed = time.time() - start_time
            print(
                f"\nEpoch {epoch+1}/{args.epochs} | Time: {elapsed:.2f}s\n"
                f"  Total: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | "
                f"Data: {args.lambda_data * loss_data.item():.4e}\n"
                f"  TT: {args.lambda_tt * loss_tt.item():.4e} | "
                f"Env: {args.lambda_env * loss_env.item():.4e} | "
                f"TV: {args.lambda_tv * loss_tv.item():.4e}"
            )

            c_p_mean = c_pred[:, 0].mean().item()
            c_s_mean = c_pred[:, 1].mean().item()
            c_p_std = c_pred[:, 0].std().item()
            c_s_std = c_pred[:, 1].std().item()
            print(
                f"  Velocity: c_P={c_p_mean:.3f}±{c_p_std:.3f} km/s, "
                f"c_S={c_s_mean:.3f}±{c_s_std:.3f} km/s"
            )

        # Save best
        if loss_total.item() < best_loss:
            best_loss = loss_total.item()
            torch.save(
                {
                    "pinn_state_dict": pinn_model.state_dict(),
                    "vnn_state_dict": velocity_nn.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "loss": best_loss,
                },
                args.checkpoint,
            )

    print("\n" + "=" * 70)
    print(f"Training complete! Best loss: {best_loss:.4e}")
    print(f"Checkpoint saved: {args.checkpoint}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="PINN with Travel-Time Constraints")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--n-spatial", type=int, default=50)
    parser.add_argument("--n-time", type=int, default=25)
    parser.add_argument("--n-ic", type=int, default=10000)
    parser.add_argument("--lambda-pde", type=float, default=1.0)
    parser.add_argument("--lambda-ic", type=float, default=10.0)
    parser.add_argument("--lambda-data", type=float, default=1000.0)
    parser.add_argument("--lambda-tv", type=float, default=1.0)
    parser.add_argument(
        "--lambda-tt", type=float, default=100.0, help="Travel-time loss weight (NEW)"
    )
    parser.add_argument(
        "--lambda-env", type=float, default=0.0, help="Envelope misfit weight (optional)"
    )
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="artifacts/pinn_enhanced.pt")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()
    train_with_traveltime_constraints(args)


if __name__ == "__main__":
    main()

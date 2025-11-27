#!/usr/bin/env python
"""Adaptive Inverse PINN: Simultaneous velocity inversion with adaptive loss weighting.

This implements two major innovations:
1. Adaptive Loss Weighting (ALW): Dynamic reweighting of PDE residuals
2. Velocity Inversion: Learn c_P(x,y) and c_S(x,y) alongside displacement fields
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
from tqdm import trange

# --- Configuration Constants ---
# Mindanao data domain (will be updated from real data)
DOMAIN_MAX = 100.0  # Spatial domain (km)
TIME_MAX = 30.0  # Time domain (s)
GAMMA = 0.01  # Damping factor


def load_mindanao_data(device: torch.device, multi_event: bool = False):
    """Load real earthquake wavefield data (single or multi-event).

    Args:
        device: Torch device
        multi_event: If True, load and combine all 3 Philippine earthquakes
    """
    if multi_event:
        event_files = [
            "data/real_waveforms/wavefield_snapshots_2012_Negros_M6.7.pt",
            "data/real_waveforms/wavefield_snapshots_2013_Bohol_M7.2.pt",
            "data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt",
        ]
        print("Loading MULTI-EVENT data (3 Philippine earthquakes)...")

        xyt_list = []
        u_list = []

        for event_path in event_files:
            data = torch.load(event_path, map_location=device, weights_only=False)
            inputs_full = data["inputs"]
            xyt = inputs_full[:, :3]  # (N, 3): x, y, t
            u = data["outputs"]  # (N, 2): u_P, u_S
            xyt_list.append(xyt)
            u_list.append(u)
            print(
                f"  Loaded {event_path.split('_')[-2]} {event_path.split('_')[-1][:-3]}: {xyt.shape[0]} points"
            )

        # Concatenate all events
        xyt_all = torch.cat(xyt_list, dim=0)
        u_all = torch.cat(u_list, dim=0)

        print(f"Combined dataset: {xyt_all.shape[0]} total observations")

    else:
        data_path = "data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt"
        print(f"Loading single-event data from: {data_path}")
        data = torch.load(data_path, map_location=device, weights_only=False)
        inputs_full = data["inputs"]
        xyt_all = inputs_full[:, :3]
        u_all = data["outputs"]

    # Normalize coordinates to [0, DOMAIN_MAX]
    x_min, x_max = xyt_all[:, 0].min(), xyt_all[:, 0].max()
    y_min, y_max = xyt_all[:, 1].min(), xyt_all[:, 1].max()
    t_min, t_max = xyt_all[:, 2].min(), xyt_all[:, 2].max()

    xyt_normalized = xyt_all.clone()
    xyt_normalized[:, 0] = (xyt_all[:, 0] - x_min) / (x_max - x_min) * DOMAIN_MAX
    xyt_normalized[:, 1] = (xyt_all[:, 1] - y_min) / (y_max - y_min) * DOMAIN_MAX
    xyt_normalized[:, 2] = (xyt_all[:, 2] - t_min) / (t_max - t_min) * TIME_MAX

    print(f"Spatial domain: X=[{x_min:.1f}, {x_max:.1f}] km, Y=[{y_min:.1f}, {y_max:.1f}] km")
    print(f"Time range: [{t_min:.1f}, {t_max:.1f}] s")
    print(f"Displacement range: u_P=[{u_all[:, 0].min():.4f}, {u_all[:, 0].max():.4f}]")
    print(f"                     u_S=[{u_all[:, 1].min():.4f}, {u_all[:, 1].max():.4f}]")

    metadata = {"multi_event": multi_event, "n_events": 3 if multi_event else 1}
    return xyt_normalized.to(device), u_all.to(device), metadata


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
        if self.training:
            return self.dropout(x)
        return x


class VelocityNN(nn.Module):
    """Sub-network for velocity inversion: (x, y) -> (c_P, c_S).

    Output is constrained to physical ranges (e.g., 2.0 to 6.5 km/s for c_P).
    """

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


def calculate_pde_residuals_2d(
    model: PINN2DModel, velocity_nn: VelocityNN, xyt_pde: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes PDE residuals for coupled system with inverted velocities."""
    x = xyt_pde[:, 0:1].requires_grad_(True)
    y = xyt_pde[:, 1:2].requires_grad_(True)
    t = xyt_pde[:, 2:3].requires_grad_(True)

    # Get displacements
    u_pred = model(torch.cat([x, y, t], dim=1))
    u_P = u_pred[:, 0:1]
    u_S = u_pred[:, 1:2]

    # Get inverted velocities
    c_pred = velocity_nn(torch.cat([x, y], dim=1))
    c_P = c_pred[:, 0:1]
    c_S = c_pred[:, 1:2]

    # P-wave derivatives
    u_P_t = torch.autograd.grad(
        u_P, t, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
    )[0]
    u_P_tt = torch.autograd.grad(
        u_P_t, t, grad_outputs=torch.ones_like(u_P_t), create_graph=True, retain_graph=True
    )[0]

    u_P_x = torch.autograd.grad(
        u_P, x, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
    )[0]
    u_P_xx = torch.autograd.grad(
        u_P_x, x, grad_outputs=torch.ones_like(u_P_x), create_graph=True, retain_graph=True
    )[0]

    u_P_y = torch.autograd.grad(
        u_P, y, grad_outputs=torch.ones_like(u_P), create_graph=True, retain_graph=True
    )[0]
    u_P_yy = torch.autograd.grad(
        u_P_y, y, grad_outputs=torch.ones_like(u_P_y), create_graph=True, retain_graph=True
    )[0]

    # PDE residual for P-wave
    R_P = u_P_tt - c_P.pow(2) * (u_P_xx + u_P_yy) + GAMMA * u_P_t

    # S-wave derivatives
    u_S_t = torch.autograd.grad(
        u_S, t, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
    )[0]
    u_S_tt = torch.autograd.grad(
        u_S_t, t, grad_outputs=torch.ones_like(u_S_t), create_graph=True, retain_graph=True
    )[0]

    u_S_x = torch.autograd.grad(
        u_S, x, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
    )[0]
    u_S_xx = torch.autograd.grad(
        u_S_x, x, grad_outputs=torch.ones_like(u_S_x), create_graph=True, retain_graph=True
    )[0]

    u_S_y = torch.autograd.grad(
        u_S, y, grad_outputs=torch.ones_like(u_S), create_graph=True, retain_graph=True
    )[0]
    u_S_yy = torch.autograd.grad(
        u_S_y, y, grad_outputs=torch.ones_like(u_S_y), create_graph=True, retain_graph=True
    )[0]

    # PDE residual for S-wave
    R_S = u_S_tt - c_S.pow(2) * (u_S_xx + u_S_yy) + GAMMA * u_S_t

    # Combined residuals
    R_total = torch.cat([R_P, R_S], dim=1)

    return R_total, c_pred


def calculate_tv_regularization(
    vnn_model: nn.Module, n_samples: int = 2500, domain_max: float = DOMAIN_MAX
) -> torch.Tensor:
    """Calculate Total Variation (TV) regularization for VelocityNN.

    Penalizes large spatial gradients in c_P(x,y) and c_S(x,y), enforcing
    smooth velocity structure (geological prior for ill-posed inverse problem).

    Args:
        vnn_model: VelocityNN model
        n_samples: Number of grid points for TV calculation
        domain_max: Spatial domain size

    Returns:
        Total TV loss (scalar)
    """
    device = next(vnn_model.parameters()).device
    grid_size = int(n_samples**0.5)

    # Generate uniform spatial grid
    x_coords = torch.linspace(0, domain_max, grid_size, device=device, requires_grad=True)
    y_coords = torch.linspace(0, domain_max, grid_size, device=device, requires_grad=True)
    X, Y = torch.meshgrid(x_coords, y_coords, indexing="ij")

    xy_input = torch.stack([X.flatten(), Y.flatten()], dim=1).requires_grad_(True)

    # Forward pass through VNN
    c_pred = vnn_model(xy_input)  # (N, 2): [c_P, c_S]

    # --- TV for c_P ---
    c_P = c_pred[:, 0]
    grad_cP = torch.autograd.grad(c_P.sum(), xy_input, create_graph=True)[0]
    grad_x_p = grad_cP[:, 0]
    grad_y_p = grad_cP[:, 1]
    tv_loss_p = torch.mean(torch.abs(grad_x_p)) + torch.mean(torch.abs(grad_y_p))

    # --- TV for c_S ---
    c_S = c_pred[:, 1]
    grad_cS = torch.autograd.grad(c_S.sum(), xy_input, create_graph=True)[0]
    grad_x_s = grad_cS[:, 0]
    grad_y_s = grad_cS[:, 1]
    tv_loss_s = torch.mean(torch.abs(grad_x_s)) + torch.mean(torch.abs(grad_y_s))

    total_tv_loss = tv_loss_p + tv_loss_s
    return total_tv_loss


def calculate_adaptive_weights(
    residuals: torch.Tensor, lambda_pde_base: float = 1.0
) -> torch.Tensor:
    """Calculates dynamic loss weights based on residual magnitude.

    Points with larger residuals (harder to satisfy) get higher weight.
    """
    # Mean residual magnitude per point
    res_mean = torch.mean(residuals.abs(), dim=1)
    res_magnitude = res_mean.detach()

    # Average across batch
    res_avg = res_magnitude.mean()

    # Adaptive weight: scale by relative magnitude
    weights = lambda_pde_base * (res_magnitude / (res_avg + 1e-8))

    # Clip to prevent instability
    weights = torch.clamp(weights, max=lambda_pde_base * 5.0)

    return weights.unsqueeze(1)


def initial_condition_2d(
    x: torch.Tensor,
    y: torch.Tensor,
    t: float = 0.0,
    a: float = 1.0,
    width: float = 5.0,
    x0: float = 10.0,
    y0: float = 10.0,
) -> torch.Tensor:
    """Gaussian source function for initial displacement."""
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    gaussian = a * torch.exp(-r2 / (2 * width**2))
    return gaussian


def compute_ic_loss(model: PINN2DModel, xyt_ic: torch.Tensor) -> torch.Tensor:
    """Enforces u_P(x,y,0) = 0 and u_S(x,y,0) = 0."""
    u_pred = model(xyt_ic)
    u_P = u_pred[:, 0:1]
    u_S = u_pred[:, 1:2]

    return (u_P.pow(2)).mean() + (u_S.pow(2)).mean()


def compute_data_loss(
    model: PINN2DModel, xyt_data: torch.Tensor, u_true: torch.Tensor
) -> torch.Tensor:
    """Enforces fidelity to sparse sensor data."""
    u_pred = model(xyt_data)
    return ((u_pred - u_true).pow(2)).mean()


def train_pinn_inversion(args):
    """Train PINN with adaptive loss weighting and velocity inversion."""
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
    print("ADAPTIVE INVERSE PINN TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print("Adaptive Loss Weighting: Enabled")
    print("Velocity Inversion: Enabled (c_P, c_S)")
    print("=" * 70)

    # Initialize networks
    pinn_model = PINN2DModel(
        input_dim=3, output_dim=2, hidden_dim=args.hidden_dim, num_layers=args.num_layers
    ).to(device)

    velocity_nn = VelocityNN(input_dim=2, output_dim=2, hidden_dim=32, num_layers=3).to(device)

    # Joint optimizer
    params = list(pinn_model.parameters()) + list(velocity_nn.parameters())
    optimizer = torch.optim.Adam(params, lr=args.learning_rate)

    print(f"\nPINN parameters: {sum(p.numel() for p in pinn_model.parameters()):,}")
    print(f"VNN parameters: {sum(p.numel() for p in velocity_nn.parameters()):,}")

    # Generate collocation points (PDE)
    n_pde = args.n_spatial * args.n_spatial * args.n_time

    x_pde = torch.rand(n_pde, 1) * DOMAIN_MAX
    y_pde = torch.rand(n_pde, 1) * DOMAIN_MAX
    t_pde = torch.rand(n_pde, 1) * TIME_MAX
    xyt_pde = torch.cat([x_pde, y_pde, t_pde], dim=1).to(device)

    # Initial condition points (t=0)
    xyt_ic = torch.cat(
        [
            torch.rand(args.n_ic, 1) * DOMAIN_MAX,
            torch.rand(args.n_ic, 1) * DOMAIN_MAX,
            torch.zeros(args.n_ic, 1),
        ],
        dim=1,
    ).to(device)

    # Load real Mindanao earthquake sensor data
    print("\n" + "=" * 70)
    xyt_all, u_true_all, metadata = load_mindanao_data(device, multi_event=args.multi_event)

    # Subsample for training efficiency (optional - use all data or subset)
    # Single event: 15,840 points | Multi-event: 47,520 points
    n_sensors = min(args.n_sensors, xyt_all.shape[0]) if args.n_sensors > 0 else xyt_all.shape[0]

    if n_sensors < xyt_all.shape[0]:
        # Random subsample
        indices = torch.randperm(xyt_all.shape[0])[:n_sensors]
        xyt_data = xyt_all[indices]
        u_true_data = u_true_all[indices]
        print(f"Using {n_sensors} subsampled data points from {xyt_all.shape[0]} total")
    else:
        xyt_data = xyt_all
        u_true_data = u_true_all
        print(f"Using all {xyt_data.shape[0]} real sensor data points")
    print("=" * 70)

    print(f"\nCollocation points: {n_pde:,}")
    print(f"IC points: {args.n_ic:,}")
    print(f"Data points: {n_sensors}")

    # Training loop
    start_time = time.time()
    best_loss = float("inf")

    print("\nStarting training...")
    print("=" * 70)

    for epoch in trange(args.epochs, desc="Training"):
        pinn_model.train()
        velocity_nn.train()

        optimizer.zero_grad()

        # PDE loss with adaptive weighting
        R_total, c_pred = calculate_pde_residuals_2d(pinn_model, velocity_nn, xyt_pde)
        weights = calculate_adaptive_weights(R_total, lambda_pde_base=args.lambda_pde)
        loss_pde = (weights * R_total.pow(2)).mean()

        # IC loss
        loss_ic = compute_ic_loss(pinn_model, xyt_ic)

        # Data loss
        loss_data = compute_data_loss(pinn_model, xyt_data, u_true_data)

        # TV regularization (geological smoothness prior)
        loss_tv = calculate_tv_regularization(velocity_nn, n_samples=2500, domain_max=DOMAIN_MAX)

        # Total loss (with aggressive data weighting and TV regularization)
        loss_total = (
            loss_pde
            + args.lambda_ic * loss_ic
            + args.lambda_data * loss_data
            + args.lambda_tv * loss_tv
        )

        loss_total.backward()
        optimizer.step()

        # Logging
        if (epoch + 1) % args.log_interval == 0:
            elapsed = time.time() - start_time
            print(
                f"\nEpoch {epoch+1}/{args.epochs} | Time: {elapsed:.2f}s | "
                f"Total: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | "
                f"IC: {args.lambda_ic * loss_ic.item():.4e} | Data: {args.lambda_data * loss_data.item():.4e} | "
                f"TV: {args.lambda_tv * loss_tv.item():.4e}"
            )

            # Check inverted velocities
            c_p_mean = c_pred[:, 0].mean().item()
            c_s_mean = c_pred[:, 1].mean().item()
            c_p_std = c_pred[:, 0].std().item()
            c_s_std = c_pred[:, 1].std().item()
            print(
                f"  Inverted: c_P={c_p_mean:.3f}±{c_p_std:.3f} km/s, "
                f"c_S={c_s_mean:.3f}±{c_s_std:.3f} km/s"
            )
            print(f"  Adaptive weights: mean={weights.mean():.3f}, max={weights.max():.3f}")

        # Save best model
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
    parser = argparse.ArgumentParser(description="Train Adaptive Inverse 2D PINN")
    parser.add_argument("--epochs", type=int, default=5000, help="Training epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--n-spatial", type=int, default=50, help="Spatial grid size (N^2)")
    parser.add_argument("--n-time", type=int, default=25, help="Time grid size")
    parser.add_argument("--n-ic", type=int, default=10000, help="Initial condition points")
    parser.add_argument("--n-sensors", type=int, default=500, help="Sensor data points")
    parser.add_argument("--lambda-pde", type=float, default=1.0, help="Base PDE weight (adaptive)")
    parser.add_argument("--lambda-ic", type=float, default=10.0, help="IC loss weight")
    parser.add_argument(
        "--lambda-data", type=float, default=100000.0, help="Data loss weight (critical)"
    )
    parser.add_argument(
        "--lambda-tv", type=float, default=1.0, help="TV regularization weight (smoothness prior)"
    )
    parser.add_argument("--log-interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden layer width")
    parser.add_argument("--num-layers", type=int, default=5, help="Number of layers")
    parser.add_argument(
        "--checkpoint", type=str, default="artifacts/pinn_inverse.pt", help="Checkpoint path"
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu/mps)")
    parser.add_argument(
        "--multi-event",
        action="store_true",
        help="Use multi-event data (all 3 Philippine earthquakes: 47,520 observations)",
    )

    args = parser.parse_args()
    train_pinn_inversion(args)


if __name__ == "__main__":
    main()

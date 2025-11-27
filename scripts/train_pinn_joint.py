#!/usr/bin/env python
"""Train PINN with joint multi-modal constraints: dispersion + travel times.

This is the complete Phase 5 implementation integrating three complementary
data types for velocity inversion:
    1. Surface displacement observations (baseline)
    2. Rayleigh wave dispersion curves (S-wave sensitive)
    3. P-wave first-arrival travel times (P-wave sensitive)

The joint optimization should achieve heterogeneity recovery for BOTH
P-wave and S-wave velocity fields.

Loss function:
    L_total = λ_pde * L_pde
            + λ_data * L_data_surface
            + λ_disp * L_dispersion      # S-wave constraint
            + λ_tt * L_traveltime         # P-wave constraint (NEW)
            + λ_ic * L_ic
            + λ_tv * L_tv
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
import torch.nn as nn
import torch.optim as optim

from src.physics.dispersion_calculator import compute_dispersion_curves
from src.physics.eikonal_solver import extract_travel_times_at_receivers, solve_eikonal_2d


class VelocityNN(nn.Module):
    """Sub-network for velocity inversion: (x, y) or (x, y, z) -> (c_P, c_S).

    Accepts either 2D (x, y) or 3D (x, y, z) input. For 3D input, z is ignored.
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
        # Handle both 2D (x, y) and 3D (x, y, z) input
        # If 3D, use only first 2 columns (x, y) - dispersion calculator compatibility
        if xy.shape[1] == 3:
            xy = xy[:, :2]

        raw_output = self.network(xy)

        # Scale using sigmoid to enforce bounds
        c_p = self.c_min_p + self.c_range_p * torch.sigmoid(raw_output[:, 0:1])
        c_s = self.c_min_s + self.c_range_s * torch.sigmoid(raw_output[:, 1:2])

        return torch.cat([c_p, c_s], dim=1)


class PINN_Joint(nn.Module):
    """PINN with joint dispersion + travel-time constraints.

    Architecture:
        - Waveform network: (x, y, t) → (u_P, u_S)
        - Velocity network: (x, y) → (c_P, c_S)
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        depth: int = 6,
        vnn_hidden_dim: int = 64,
        vnn_depth: int = 4,
    ):
        super().__init__()

        # Waveform network
        layers = [nn.Linear(3, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 2))
        self.waveform_net = nn.Sequential(*layers)

        # Velocity network
        self.velocity_net = VelocityNN(
            input_dim=2,
            output_dim=2,
            hidden_dim=vnn_hidden_dim,
            num_layers=vnn_depth,
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.waveform_net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_waveform(self, x, y, t):
        xyt = torch.cat([x, y, t], dim=1)
        return self.waveform_net(xyt)

    def forward_velocity(self, x, y):
        xy = torch.cat([x, y], dim=1)
        return self.velocity_net(xy)


def load_surface_data(data_path: Path, device: torch.device):
    """Load surface displacement observations."""
    data = torch.load(data_path, weights_only=False)
    inputs = data["inputs"].to(device)
    outputs = data["outputs"].to(device)

    return {
        "x": inputs[:, 0:1],
        "y": inputs[:, 1:2],
        "t": inputs[:, 2:3],
        "u_P": outputs[:, 0:1],
        "u_S": outputs[:, 1:2],
    }


def load_dispersion_data(data_path: Path, device: torch.device):
    """Load dispersion curve observations."""
    data = torch.load(data_path, weights_only=False)

    return {
        "stations": data["stations"].to(device),
        "pairs": data["pairs"].to(device),
        "distances": data["distances"].to(device),
        "c_rayleigh_obs": data["c_rayleigh_obs"].to(device),
        "n_pairs": len(data["pairs"]),
    }


def load_traveltime_data(data_path: Path, device: torch.device):
    """Load P-wave travel time observations."""
    data = torch.load(data_path, weights_only=False)

    return {
        "sources": data["sources"].to(device),
        "receivers": data["receivers"].to(device),
        "travel_times_obs": data["travel_times_obs"].to(device),
        "source_indices": data["source_indices"].to(device),
        "receiver_indices": data["receiver_indices"].to(device),
        "n_observations": len(data["travel_times_obs"]),
    }


def compute_traveltime_loss(
    model,
    tt_data,
    grid_size=100,
    dx=1.0,
    batch_size=100,
):
    """Compute travel-time loss using Eikonal equation.

    Args:
        model: PINN model with velocity network
        tt_data: Travel time data dictionary
        grid_size: Size of velocity grid for Eikonal solver
        dx: Grid spacing in km
        batch_size: Number of observations per batch

    Returns:
        Travel-time loss (MSE between predicted and observed times)
    """
    device = tt_data["sources"].device

    # Extract velocity model from VNN on regular grid
    x_grid = torch.linspace(0, grid_size * dx, grid_size, device=device)
    y_grid = torch.linspace(0, grid_size * dx, grid_size, device=device)

    Y, X = torch.meshgrid(y_grid, x_grid, indexing="ij")
    xy_flat = torch.stack([X.ravel(), Y.ravel()], dim=1)

    with torch.no_grad():
        c_pred = model.forward_velocity(xy_flat[:, 0:1], xy_flat[:, 1:2])

    c_P_grid = c_pred[:, 0].reshape(grid_size, grid_size).cpu().numpy()

    # Compute travel times for each unique source
    sources_np = tt_data["sources"].cpu().numpy()
    receivers_np = tt_data["receivers"].cpu().numpy()
    source_indices = tt_data["source_indices"].cpu().numpy()
    receiver_indices = tt_data["receiver_indices"].cpu().numpy()
    t_obs = tt_data["travel_times_obs"]

    n_sources = len(sources_np)

    # Batch processing to avoid memory issues
    all_t_pred = []

    x_coords = x_grid.cpu().numpy()
    y_coords = y_grid.cpu().numpy()

    for src_idx in range(n_sources):
        src_x, src_y = sources_np[src_idx]
        src_x_idx = int(src_x / dx)
        src_y_idx = int(src_y / dx)

        # Solve Eikonal for this source
        T_field = solve_eikonal_2d(c_P_grid, (src_x_idx, src_y_idx), dx=dx)

        # Get receivers for this source
        mask = source_indices == src_idx
        receivers_this_src = receivers_np[receiver_indices[mask]]

        # Extract travel times at receivers
        t_pred_src = extract_travel_times_at_receivers(
            T_field, receivers_this_src, x_coords, y_coords
        )

        all_t_pred.append(t_pred_src)

    t_pred_all = np.concatenate(all_t_pred)
    t_pred_tensor = torch.tensor(t_pred_all, dtype=torch.float32, device=device)

    # MSE loss
    loss_tt = torch.mean((t_pred_tensor - t_obs) ** 2)

    return loss_tt


def compute_pde_residual(model, x, y, t, gamma=0.01):
    """Compute PDE residual."""
    x.requires_grad_(True)
    y.requires_grad_(True)
    t.requires_grad_(True)

    u = model.forward_waveform(x, y, t)
    u_P, u_S = u[:, 0:1], u[:, 1:2]

    c = model.forward_velocity(x, y)
    c_P, c_S = c[:, 0:1], c[:, 1:2]

    u_P_t = torch.autograd.grad(u_P, t, torch.ones_like(u_P), create_graph=True)[0]
    u_S_t = torch.autograd.grad(u_S, t, torch.ones_like(u_S), create_graph=True)[0]

    u_P_x = torch.autograd.grad(u_P, x, torch.ones_like(u_P), create_graph=True)[0]
    u_P_y = torch.autograd.grad(u_P, y, torch.ones_like(u_P), create_graph=True)[0]
    u_S_x = torch.autograd.grad(u_S, x, torch.ones_like(u_S), create_graph=True)[0]
    u_S_y = torch.autograd.grad(u_S, y, torch.ones_like(u_S), create_graph=True)[0]

    u_P_tt = torch.autograd.grad(u_P_t, t, torch.ones_like(u_P_t), create_graph=True)[0]
    u_S_tt = torch.autograd.grad(u_S_t, t, torch.ones_like(u_S_t), create_graph=True)[0]

    u_P_xx = torch.autograd.grad(u_P_x, x, torch.ones_like(u_P_x), create_graph=True)[0]
    u_P_yy = torch.autograd.grad(u_P_y, y, torch.ones_like(u_P_y), create_graph=True)[0]
    u_S_xx = torch.autograd.grad(u_S_x, x, torch.ones_like(u_S_x), create_graph=True)[0]
    u_S_yy = torch.autograd.grad(u_S_y, y, torch.ones_like(u_S_y), create_graph=True)[0]

    laplacian_u_P = u_P_xx + u_P_yy
    laplacian_u_S = u_S_xx + u_S_yy

    residual_P = u_P_tt - c_P**2 * laplacian_u_P + gamma * u_P_t
    residual_S = u_S_tt - c_S**2 * laplacian_u_S + gamma * u_S_t

    return residual_P, residual_S


def compute_ic_loss(model, x, y):
    """Initial condition loss."""
    t_0 = torch.zeros_like(x)
    t_0.requires_grad_(True)

    u = model.forward_waveform(x, y, t_0)
    u_P, u_S = u[:, 0:1], u[:, 1:2]

    u_P_t = torch.autograd.grad(u_P, t_0, torch.ones_like(u_P), create_graph=True)[0]
    u_S_t = torch.autograd.grad(u_S, t_0, torch.ones_like(u_S), create_graph=True)[0]

    return torch.mean(u_P**2) + torch.mean(u_S**2) + torch.mean(u_P_t**2) + torch.mean(u_S_t**2)


def compute_tv_loss(model, x, y):
    """Total variation loss."""
    x.requires_grad_(True)
    y.requires_grad_(True)

    c = model.forward_velocity(x, y)
    c_P, c_S = c[:, 0:1], c[:, 1:2]

    c_P_x = torch.autograd.grad(c_P, x, torch.ones_like(c_P), create_graph=True)[0]
    c_P_y = torch.autograd.grad(c_P, y, torch.ones_like(c_P), create_graph=True)[0]
    c_S_x = torch.autograd.grad(c_S, x, torch.ones_like(c_S), create_graph=True)[0]
    c_S_y = torch.autograd.grad(c_S, y, torch.ones_like(c_S), create_graph=True)[0]

    tv_P = torch.mean(torch.abs(c_P_x)) + torch.mean(torch.abs(c_P_y))
    tv_S = torch.mean(torch.abs(c_S_x)) + torch.mean(torch.abs(c_S_y))

    return tv_P + tv_S


def train_joint_pinn(
    checkerboard_path: str,
    dispersion_path: str,
    traveltime_path: str,
    epochs: int = 3000,
    batch_size: int = 512,
    hidden_dim: int = 128,
    depth: int = 6,
    vnn_hidden_dim: int = 64,
    vnn_depth: int = 4,
    learning_rate: float = 1e-3,
    lambda_pde: float = 1.0,
    lambda_data: float = 100000.0,
    lambda_disp: float = 1000.0,
    lambda_tt: float = 500.0,  # NEW: travel-time weight
    lambda_ic: float = 10.0,
    lambda_tv: float = 0.01,
    gamma: float = 0.01,
    checkpoint_path: str = "artifacts/pinn_joint_full.pt",
    device_name: str | None = None,
):
    """Train joint PINN with all three data types."""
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
    print("PHASE 5: JOINT MULTI-MODAL PINN TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print("\nData integration:")
    print("  1. Surface displacement (baseline)")
    print("  2. Rayleigh wave dispersion (S-wave)")
    print("  3. P-wave travel times (P-wave)")
    print("=" * 70)

    # Load all data
    surface_data = load_surface_data(Path(checkerboard_path), device)
    disp_data = load_dispersion_data(Path(dispersion_path), device)
    tt_data = load_traveltime_data(Path(traveltime_path), device)

    print("\nData loaded:")
    print(f"  Surface observations: {len(surface_data['x']):,}")
    print(f"  Dispersion curves: {disp_data['n_pairs']:,} station pairs")
    print(f"  Travel times: {tt_data['n_observations']:,} picks")
    print(
        f"  TOTAL CONSTRAINTS: {len(surface_data['x']) + disp_data['n_pairs'] + tt_data['n_observations']:,}"
    )

    # Create model
    model = PINN_Joint(
        hidden_dim=hidden_dim,
        depth=depth,
        vnn_hidden_dim=vnn_hidden_dim,
        vnn_depth=vnn_depth,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {n_params:,} parameters")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("\nTraining configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print("  Loss weights:")
    print(f"    λ_PDE:  {lambda_pde}")
    print(f"    λ_data: {lambda_data}")
    print(f"    λ_disp: {lambda_disp}")
    print(f"    λ_tt:   {lambda_tt} (NEW)")
    print(f"    λ_IC:   {lambda_ic}")
    print(f"    λ_TV:   {lambda_tv}")

    print("\n" + "=" * 70)
    print("Starting training...")
    print("=" * 70)

    # Collocation points
    n_colloc = batch_size * 10
    x_colloc = torch.rand(n_colloc, 1, device=device) * 100.0
    y_colloc = torch.rand(n_colloc, 1, device=device) * 100.0
    t_colloc = torch.rand(n_colloc, 1, device=device) * 20.0

    # IC points
    n_ic = 10000
    x_ic = torch.rand(n_ic, 1, device=device) * 100.0
    y_ic = torch.rand(n_ic, 1, device=device) * 100.0

    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()

        # PDE loss
        perm = torch.randperm(n_colloc, device=device)[:batch_size]
        residual_P, residual_S = compute_pde_residual(
            model, x_colloc[perm], y_colloc[perm], t_colloc[perm], gamma
        )
        pde_loss = torch.mean(residual_P**2) + torch.mean(residual_S**2)

        # Surface data loss
        n_surf = len(surface_data["x"])
        surf_perm = torch.randperm(n_surf, device=device)[:batch_size]
        u_pred = model.forward_waveform(
            surface_data["x"][surf_perm], surface_data["y"][surf_perm], surface_data["t"][surf_perm]
        )
        u_true = torch.cat([surface_data["u_P"][surf_perm], surface_data["u_S"][surf_perm]], dim=1)
        data_loss = torch.mean((u_pred - u_true) ** 2)

        # Dispersion loss
        c_rayleigh_pred = compute_dispersion_curves(
            model.velocity_net, disp_data["stations"], disp_data["pairs"], n_points=30
        )
        disp_loss = torch.mean((c_rayleigh_pred - disp_data["c_rayleigh_obs"]) ** 2)

        # Travel-time loss (compute every 5 epochs to save time)
        if epoch % 5 == 0 or epoch == 1:
            tt_loss = compute_traveltime_loss(model, tt_data)
            tt_loss_value = tt_loss.item()
        else:
            tt_loss = torch.tensor(0.0, device=device)
            tt_loss_value = tt_loss_value  # Use cached value

        # IC loss
        ic_loss = compute_ic_loss(model, x_ic, y_ic)

        # TV loss
        tv_perm = torch.randperm(n_colloc, device=device)[:1000]
        tv_loss = compute_tv_loss(model, x_colloc[tv_perm], y_colloc[tv_perm])

        # Total loss
        total_loss = (
            lambda_pde * pde_loss
            + lambda_data * data_loss
            + lambda_disp * disp_loss
            + lambda_tt * tt_loss
            + lambda_ic * ic_loss
            + lambda_tv * tv_loss
        )

        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        epoch_time = time.time() - epoch_start

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_epoch = epoch

        if epoch % 50 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"Loss: {total_loss.item():.2e} | "
                f"PDE: {pde_loss.item():.2e} | "
                f"Data: {data_loss.item():.2e} | "
                f"Disp: {disp_loss.item():.2e} | "
                f"TT: {tt_loss_value:.2e} | "
                f"IC: {ic_loss.item():.2e} | "
                f"TV: {tv_loss.item():.2e} | "
                f"Time: {epoch_time:.1f}s"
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
            "hidden_dim": hidden_dim,
            "depth": depth,
            "vnn_hidden_dim": vnn_hidden_dim,
            "vnn_depth": vnn_depth,
            "lambda_pde": lambda_pde,
            "lambda_data": lambda_data,
            "lambda_disp": lambda_disp,
            "lambda_tt": lambda_tt,
            "lambda_ic": lambda_ic,
            "lambda_tv": lambda_tv,
            "gamma": gamma,
        },
        "training": {"epochs": epochs, "best_loss": best_loss, "best_epoch": best_epoch},
    }

    torch.save(checkpoint, checkpoint_path)
    print(f"\nCheckpoint saved: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description="Train joint PINN")
    parser.add_argument("--checkerboard-data", type=str, required=True)
    parser.add_argument("--dispersion-data", type=str, required=True)
    parser.add_argument("--traveltime-data", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lambda-data", type=float, default=100000.0)
    parser.add_argument("--lambda-disp", type=float, default=1000.0)
    parser.add_argument("--lambda-tt", type=float, default=500.0)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--checkpoint", type=str, default="artifacts/pinn_joint_full.pt")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    train_joint_pinn(
        checkerboard_path=args.checkerboard_data,
        dispersion_path=args.dispersion_data,
        traveltime_path=args.traveltime_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lambda_data=args.lambda_data,
        lambda_disp=args.lambda_disp,
        lambda_tt=args.lambda_tt,
        gamma=args.gamma,
        checkpoint_path=args.checkpoint,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()

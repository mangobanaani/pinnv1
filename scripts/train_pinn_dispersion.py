#!/usr/bin/env python
"""Train PINN with Rayleigh wave dispersion constraints for velocity inversion.

This extends the baseline PINN to incorporate Rayleigh wave dispersion curve
observations, which provide path-averaged S-wave velocity constraints between
station pairs. Unlike sparse borehole data, dispersion curves offer dense
lateral sampling through surface wave propagation.

Data sources:
    1. Surface displacement observations (x, y, t) → (u_P, u_S)
    2. Rayleigh wave dispersion: station pairs → c_Rayleigh(path)

Loss function:
    L_total = λ_pde * L_pde
            + λ_data * L_data_surface
            + λ_disp * L_dispersion    # NEW: path-averaged constraints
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

import torch
import torch.nn as nn
import torch.optim as optim

from src.physics.dispersion_calculator import compute_dispersion_curves

# Damping constant
GAMMA = 0.01


class PINN_Dispersion(nn.Module):
    """PINN with dispersion-enhanced velocity inversion.

    Architecture:
        - Waveform network: (x, y, t) → (u_P, u_S)  [2D surface waves]
        - Velocity network: (x, y) → (c_P, c_S)     [2D heterogeneity]
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        depth: int = 6,
        vnn_hidden_dim: int = 64,
        vnn_depth: int = 4,
    ):
        super().__init__()

        # Waveform network: (x, y, t) → (u_P, u_S)
        layers = [nn.Linear(3, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 2))
        self.waveform_net = nn.Sequential(*layers)

        # Velocity network: (x, y) → (c_P, c_S)
        vnn_layers = [nn.Linear(2, vnn_hidden_dim), nn.Tanh()]
        for _ in range(vnn_depth - 1):
            vnn_layers.extend([nn.Linear(vnn_hidden_dim, vnn_hidden_dim), nn.Tanh()])
        vnn_layers.append(nn.Linear(vnn_hidden_dim, 2))
        self.velocity_net = nn.Sequential(*vnn_layers)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.waveform_net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        for m in self.velocity_net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_waveform(self, x, y, t):
        xyt = torch.cat([x, y, t], dim=1)
        return self.waveform_net(xyt)

    def forward_velocity(self, x, y):
        xy = torch.cat([x, y], dim=1)
        c = self.velocity_net(xy)
        # Apply bounds: c_P in [3.5, 6.5], c_S in [1.5, 4.0]
        c_P = 3.5 + 3.0 * torch.sigmoid(c[:, 0:1])
        c_S = 1.5 + 2.5 * torch.sigmoid(c[:, 1:2])
        return torch.cat([c_P, c_S], dim=1)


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
    """Load Rayleigh wave dispersion curve observations."""
    data = torch.load(data_path, weights_only=False)

    return {
        "stations": data["stations"].to(device),
        "pairs": data["pairs"].to(device),
        "distances": data["distances"].to(device),
        "c_rayleigh_obs": data["c_rayleigh_obs"].to(device),
        "n_pairs": len(data["pairs"]),
    }


def compute_pde_residual(model, x, y, t, gamma=GAMMA):
    """Compute PDE residual for 2D wave equation.

    Wave equations:
        ∂²u_P/∂t² = c_P(x,y)² * (∂²u_P/∂x² + ∂²u_P/∂y²) - γ * ∂u_P/∂t
        ∂²u_S/∂t² = c_S(x,y)² * (∂²u_S/∂x² + ∂²u_S/∂y²) - γ * ∂u_S/∂t

    2D Laplacian: ∂²/∂x² + ∂²/∂y²
    """
    x.requires_grad_(True)
    y.requires_grad_(True)
    t.requires_grad_(True)

    # Forward pass
    u = model.forward_waveform(x, y, t)
    u_P = u[:, 0:1]
    u_S = u[:, 1:2]

    # Get velocity (2D only)
    c = model.forward_velocity(x, y)
    c_P = c[:, 0:1]
    c_S = c[:, 1:2]

    # First derivatives
    u_P_t = torch.autograd.grad(u_P, t, torch.ones_like(u_P), create_graph=True)[0]
    u_S_t = torch.autograd.grad(u_S, t, torch.ones_like(u_S), create_graph=True)[0]

    u_P_x = torch.autograd.grad(u_P, x, torch.ones_like(u_P), create_graph=True)[0]
    u_P_y = torch.autograd.grad(u_P, y, torch.ones_like(u_P), create_graph=True)[0]
    u_S_x = torch.autograd.grad(u_S, x, torch.ones_like(u_S), create_graph=True)[0]
    u_S_y = torch.autograd.grad(u_S, y, torch.ones_like(u_S), create_graph=True)[0]

    # Second derivatives
    u_P_tt = torch.autograd.grad(u_P_t, t, torch.ones_like(u_P_t), create_graph=True)[0]
    u_S_tt = torch.autograd.grad(u_S_t, t, torch.ones_like(u_S_t), create_graph=True)[0]

    u_P_xx = torch.autograd.grad(u_P_x, x, torch.ones_like(u_P_x), create_graph=True)[0]
    u_P_yy = torch.autograd.grad(u_P_y, y, torch.ones_like(u_P_y), create_graph=True)[0]
    u_S_xx = torch.autograd.grad(u_S_x, x, torch.ones_like(u_S_x), create_graph=True)[0]
    u_S_yy = torch.autograd.grad(u_S_y, y, torch.ones_like(u_S_y), create_graph=True)[0]

    # Laplacian (2D)
    laplacian_u_P = u_P_xx + u_P_yy
    laplacian_u_S = u_S_xx + u_S_yy

    # PDE residuals with damping
    residual_P = u_P_tt - c_P**2 * laplacian_u_P + gamma * u_P_t
    residual_S = u_S_tt - c_S**2 * laplacian_u_S + gamma * u_S_t

    return residual_P, residual_S


def compute_ic_loss(model, x, y):
    """Initial condition loss: u(x,y,0) = 0 and ∂u/∂t(0) = 0."""
    t_0 = torch.zeros_like(x)
    t_0.requires_grad_(True)

    u = model.forward_waveform(x, y, t_0)
    u_P, u_S = u[:, 0:1], u[:, 1:2]

    u_P_t = torch.autograd.grad(u_P, t_0, torch.ones_like(u_P), create_graph=True)[0]
    u_S_t = torch.autograd.grad(u_S, t_0, torch.ones_like(u_S), create_graph=True)[0]

    return torch.mean(u_P**2) + torch.mean(u_S**2) + torch.mean(u_P_t**2) + torch.mean(u_S_t**2)


def compute_tv_loss(model, x, y):
    """Total variation loss for velocity smoothness."""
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


class VelocityNetWrapper(nn.Module):
    """Wrapper to adapt PINN_Dispersion.velocity_net to dispersion calculator interface.

    The dispersion calculator expects (x, y, z) → (c_P, c_S), but our 2D network
    only uses (x, y) → (c_P, c_S).
    """
    def __init__(self, velocity_net_2d):
        super().__init__()
        self.velocity_net_2d = velocity_net_2d

    def forward(self, xyz):
        """Extract x, y from xyz input and call 2D velocity network."""
        x = xyz[:, 0:1]
        y = xyz[:, 1:2]
        # z coordinate is ignored for 2D model
        return self.velocity_net_2d.forward_velocity(x, y)


def train_dispersion_pinn(
    checkerboard_path: str,
    dispersion_path: str,
    epochs: int = 2000,
    batch_size: int = 1024,
    hidden_dim: int = 128,
    depth: int = 6,
    vnn_hidden_dim: int = 64,
    vnn_depth: int = 4,
    learning_rate: float = 1e-3,
    lambda_pde: float = 1.0,
    lambda_data: float = 100000.0,
    lambda_disp: float = 1000.0,  # High weight for dispersion constraints
    lambda_ic: float = 10.0,
    lambda_tv: float = 0.01,
    gamma: float = GAMMA,
    checkpoint_path: str = "artifacts/pinn_dispersion.pt",
    device_name: str | None = None,
):
    """Train PINN with dispersion curve constraints."""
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
    print("DISPERSION-ENHANCED PINN TRAINING (2D)")
    print("=" * 70)
    print(f"Device: {device}")
    print("\nMulti-modal data integration:")
    print("  1. Surface displacement observations")
    print("  2. Rayleigh wave dispersion curves (path-averaged)")
    print("=" * 70)

    # Load data
    surface_data = load_surface_data(Path(checkerboard_path), device)
    disp_data = load_dispersion_data(Path(dispersion_path), device)

    print("\nData loaded:")
    print(f"  Surface observations: {len(surface_data['x']):,} points")
    print(f"  Dispersion curves: {disp_data['n_pairs']:,} station pairs")

    # Create model
    model = PINN_Dispersion(
        hidden_dim=hidden_dim,
        depth=depth,
        vnn_hidden_dim=vnn_hidden_dim,
        vnn_depth=vnn_depth,
    ).to(device)

    n_params_wave = sum(p.numel() for p in model.waveform_net.parameters())
    n_params_vel = sum(p.numel() for p in model.velocity_net.parameters())

    print(f"\nModel: {n_params_wave + n_params_vel:,} parameters")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("\nTraining configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  λ_PDE: {lambda_pde}, λ_data: {lambda_data}, λ_disp: {lambda_disp}")
    print(f"  λ_IC: {lambda_ic}, λ_TV: {lambda_tv}")
    print(f"  γ (damping): {gamma}")

    print("\n" + "=" * 70)
    print("Starting training...")
    print("=" * 70)

    # PDE collocation points
    n_colloc = batch_size * 10
    x_colloc = torch.rand(n_colloc, 1, device=device) * 100.0
    y_colloc = torch.rand(n_colloc, 1, device=device) * 100.0
    t_colloc = torch.rand(n_colloc, 1, device=device) * 20.0

    # IC points
    n_ic = 10000
    x_ic = torch.rand(n_ic, 1, device=device) * 100.0
    y_ic = torch.rand(n_ic, 1, device=device) * 100.0

    # Wrap velocity network for dispersion calculator
    velocity_wrapper = VelocityNetWrapper(model)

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

        # Dispersion loss (use all pairs, already moderate size ~3k)
        c_rayleigh_pred = compute_dispersion_curves(
            velocity_wrapper,
            disp_data["stations"],
            disp_data["pairs"],
            n_points=30,  # Reduced for speed
        )
        disp_loss = torch.mean((c_rayleigh_pred - disp_data["c_rayleigh_obs"]) ** 2)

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
                f"IC: {ic_loss.item():.2e} | "
                f"TV: {tv_loss.item():.2e} | "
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
            "hidden_dim": hidden_dim,
            "depth": depth,
            "vnn_hidden_dim": vnn_hidden_dim,
            "vnn_depth": vnn_depth,
            "lambda_pde": lambda_pde,
            "lambda_data": lambda_data,
            "lambda_disp": lambda_disp,
            "lambda_ic": lambda_ic,
            "lambda_tv": lambda_tv,
            "gamma": gamma,
        },
        "training": {"epochs": epochs, "best_loss": best_loss, "best_epoch": best_epoch},
    }

    torch.save(checkpoint, checkpoint_path)
    print(f"\nCheckpoint saved: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description="Train PINN with dispersion constraints (2D)")
    parser.add_argument("--checkerboard-data", type=str, required=True)
    parser.add_argument("--dispersion-data", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--vnn-hidden-dim", type=int, default=64)
    parser.add_argument("--vnn-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lambda-pde", type=float, default=1.0)
    parser.add_argument("--lambda-data", type=float, default=100000.0)
    parser.add_argument("--lambda-disp", type=float, default=1000.0)
    parser.add_argument("--lambda-ic", type=float, default=10.0)
    parser.add_argument("--lambda-tv", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--checkpoint", type=str, default="artifacts/pinn_dispersion.pt")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    train_dispersion_pinn(
        checkerboard_path=args.checkerboard_data,
        dispersion_path=args.dispersion_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        vnn_hidden_dim=args.vnn_hidden_dim,
        vnn_depth=args.vnn_depth,
        learning_rate=args.learning_rate,
        lambda_pde=args.lambda_pde,
        lambda_data=args.lambda_data,
        lambda_disp=args.lambda_disp,
        lambda_ic=args.lambda_ic,
        lambda_tv=args.lambda_tv,
        gamma=args.gamma,
        checkpoint_path=args.checkpoint,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()

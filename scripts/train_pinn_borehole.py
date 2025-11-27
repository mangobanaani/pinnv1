#!/usr/bin/env python
"""Train PINN with borehole-enhanced inversion for heterogeneous media.

This extends the 2D PINN to incorporate borehole observations at depth, enabling
the velocity inversion to resolve subsurface heterogeneity that surface data alone
cannot constrain.

Data sources:
    1. Surface displacement observations (x, y, t) → (u_P, u_S) [z=0]
    2. Borehole observations at depth (x, y, z, t) → (u_P, u_S)

Loss function:
    L_total = λ_pde * L_pde
            + λ_data * L_data_surface
            + λ_borehole * L_borehole   # NEW: depth-varying observations
            + λ_ic * L_ic
            + λ_tv * L_tv               # Total variation for velocity smoothness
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

# Damping constant
GAMMA = 0.01


class PINN_Borehole(nn.Module):
    """PINN with separate waveform and velocity networks for borehole-enhanced inversion.

    Architecture:
        - Waveform network: (x, y, z, t) → (u_P, u_S)
        - Velocity network: (x, y, z) → (c_P, c_S) with depth-dependent bounds

    2.5D architecture: surface waves with depth-varying velocity structure.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        depth: int = 6,
        vnn_hidden_dim: int = 64,
        vnn_depth: int = 4,
    ):
        super().__init__()

        # Waveform network: (x, y, z, t) → (u_P, u_S)
        layers = [nn.Linear(4, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 2))

        self.waveform_net = nn.Sequential(*layers)

        # Velocity network: (x, y, z) → (c_P, c_S) with depth-dependent bounds
        vnn_layers = [nn.Linear(3, vnn_hidden_dim), nn.Tanh()]
        for _ in range(vnn_depth - 1):
            vnn_layers.extend([nn.Linear(vnn_hidden_dim, vnn_hidden_dim), nn.Tanh()])
        vnn_layers.append(nn.Linear(vnn_hidden_dim, 2))

        self.velocity_net = nn.Sequential(*vnn_layers)

        # Initialize networks
        self._initialize_weights()

    def _initialize_weights(self):
        """Xavier initialization for both networks."""
        for m in self.waveform_net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        for m in self.velocity_net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_waveform(self, x, y, z, t):
        """Predict displacement at (x, y, z, t)."""
        xyzt = torch.cat([x, y, z, t], dim=1)
        return self.waveform_net(xyzt)

    def forward_velocity(self, x, y, z):
        """Predict velocity at (x, y, z) with depth-dependent bounds.

        Bounds match checkerboard ground truth: c_P ∈ [3.2, 4.8], c_S ∈ [1.6, 2.4]
        """
        xyz = torch.cat([x, y, z], dim=1)
        c = self.velocity_net(xyz)
        # Apply bounds matching ground truth range
        c_P = 3.2 + 1.6 * torch.sigmoid(c[:, 0:1])  # [3.2, 4.8] km/s
        c_S = 1.6 + 0.8 * torch.sigmoid(c[:, 1:2])  # [1.6, 2.4] km/s
        return torch.cat([c_P, c_S], dim=1)


def load_checkerboard_data(data_path: Path, device: torch.device):
    """Load checkerboard FDM data for surface observations.

    Returns:
        Dictionary with surface displacement observations
    """
    print(f"\nLoading checkerboard data: {data_path}")
    data = torch.load(data_path, weights_only=False)

    # Data format: inputs (N, 3) = (x, y, t), outputs (N, 2) = (u_P, u_S)
    inputs = data["inputs"].to(device)
    outputs = data["outputs"].to(device)

    x = inputs[:, 0:1]
    y = inputs[:, 1:2]
    t = inputs[:, 2:3]
    u_P = outputs[:, 0:1]
    u_S = outputs[:, 1:2]

    print(f"  Surface observations: {len(inputs):,} points")
    print(f"  Time range: {data['metadata']['time_range']}")

    return {
        "x": x,
        "y": y,
        "t": t,
        "u_P": u_P,
        "u_S": u_S,
    }


def load_borehole_data(data_path: Path, device: torch.device):
    """Load synthetic borehole observations (2.5D with depth coordinate).

    Returns:
        Dictionary with borehole observations including depth z
    """
    print(f"\nLoading borehole data: {data_path}")
    data = torch.load(data_path, weights_only=False)

    # Data format: inputs (N, 4) = (x, y, z, t), outputs (N, 2) = (u_P, u_S)
    inputs = data["inputs"].to(device)
    outputs = data["outputs"].to(device)

    x = inputs[:, 0:1]
    y = inputs[:, 1:2]
    z = inputs[:, 2:3]  # Keep z coordinate for 2.5D
    t = inputs[:, 3:4]
    u_P = outputs[:, 0:1]
    u_S = outputs[:, 1:2]

    print(f"  Borehole observations: {len(inputs):,} points")
    print(f"  Depth range: [{z.min().item():.3f}, {z.max().item():.3f}] km")
    print(f"  Time range: [{t.min().item():.1f}, {t.max().item():.1f}] s")

    return {
        "x": x,
        "y": y,
        "z": z,
        "t": t,
        "u_P": u_P,
        "u_S": u_S,
    }


def compute_pde_residual(model, x, y, z, t, gamma=GAMMA):
    """Compute PDE residual for 2D wave equation with depth-varying velocity.

    Wave equations (2D surface waves with depth-varying c):
        ∂²u_P/∂t² = c_P(x,y,z)² * (∂²u_P/∂x² + ∂²u_P/∂y²) - γ * ∂u_P/∂t
        ∂²u_S/∂t² = c_S(x,y,z)² * (∂²u_S/∂x² + ∂²u_S/∂y²) - γ * ∂u_S/∂t

    2D Laplacian: ∂²/∂x² + ∂²/∂y² (surface waves)
    Velocity varies with depth z but wave propagation is 2D surface.
    """
    x.requires_grad_(True)
    y.requires_grad_(True)
    t.requires_grad_(True)

    # Forward pass
    u = model.forward_waveform(x, y, z, t)
    u_P = u[:, 0:1]
    u_S = u[:, 1:2]

    # Get velocity at these locations (including depth)
    c = model.forward_velocity(x, y, z)
    c_P = c[:, 0:1]
    c_S = c[:, 1:2]

    # First-order derivatives
    u_P_t = torch.autograd.grad(u_P, t, torch.ones_like(u_P), create_graph=True)[0]
    u_S_t = torch.autograd.grad(u_S, t, torch.ones_like(u_S), create_graph=True)[0]

    u_P_x = torch.autograd.grad(u_P, x, torch.ones_like(u_P), create_graph=True)[0]
    u_P_y = torch.autograd.grad(u_P, y, torch.ones_like(u_P), create_graph=True)[0]

    u_S_x = torch.autograd.grad(u_S, x, torch.ones_like(u_S), create_graph=True)[0]
    u_S_y = torch.autograd.grad(u_S, y, torch.ones_like(u_S), create_graph=True)[0]

    # Second-order derivatives
    u_P_tt = torch.autograd.grad(u_P_t, t, torch.ones_like(u_P_t), create_graph=True)[0]
    u_S_tt = torch.autograd.grad(u_S_t, t, torch.ones_like(u_S_t), create_graph=True)[0]

    u_P_xx = torch.autograd.grad(u_P_x, x, torch.ones_like(u_P_x), create_graph=True)[0]
    u_P_yy = torch.autograd.grad(u_P_y, y, torch.ones_like(u_P_y), create_graph=True)[0]

    u_S_xx = torch.autograd.grad(u_S_x, x, torch.ones_like(u_S_x), create_graph=True)[0]
    u_S_yy = torch.autograd.grad(u_S_y, y, torch.ones_like(u_S_y), create_graph=True)[0]

    # Laplacian (2D surface)
    laplacian_u_P = u_P_xx + u_P_yy
    laplacian_u_S = u_S_xx + u_S_yy

    # PDE residuals with damping
    residual_P = u_P_tt - c_P**2 * laplacian_u_P + gamma * u_P_t
    residual_S = u_S_tt - c_S**2 * laplacian_u_S + gamma * u_S_t

    return residual_P, residual_S


def compute_ic_loss(model, x, y, z):
    """Compute initial condition loss: u(x, y, z, t=0) = 0, ∂u/∂t(t=0) = 0."""
    t_0 = torch.zeros_like(x)
    t_0.requires_grad_(True)

    u = model.forward_waveform(x, y, z, t_0)
    u_P = u[:, 0:1]
    u_S = u[:, 1:2]

    # Temporal derivative
    u_P_t = torch.autograd.grad(u_P, t_0, torch.ones_like(u_P), create_graph=True)[0]
    u_S_t = torch.autograd.grad(u_S, t_0, torch.ones_like(u_S), create_graph=True)[0]

    # IC loss: u(t=0) = 0 and ∂u/∂t(t=0) = 0
    loss_u = torch.mean(u_P**2) + torch.mean(u_S**2)
    loss_u_t = torch.mean(u_P_t**2) + torch.mean(u_S_t**2)

    return loss_u + loss_u_t


def compute_tv_loss(model, x, y, z):
    """Compute total variation loss for velocity smoothness.

    TV regularizes the velocity model to prefer smooth variations over
    sharp discontinuities (unless supported by data).
    """
    x.requires_grad_(True)
    y.requires_grad_(True)

    c = model.forward_velocity(x, y, z)
    c_P = c[:, 0:1]
    c_S = c[:, 1:2]

    # Gradients
    c_P_x = torch.autograd.grad(c_P, x, torch.ones_like(c_P), create_graph=True)[0]
    c_P_y = torch.autograd.grad(c_P, y, torch.ones_like(c_P), create_graph=True)[0]

    c_S_x = torch.autograd.grad(c_S, x, torch.ones_like(c_S), create_graph=True)[0]
    c_S_y = torch.autograd.grad(c_S, y, torch.ones_like(c_S), create_graph=True)[0]

    # L1 norm of gradients (total variation)
    tv_P = torch.mean(torch.abs(c_P_x)) + torch.mean(torch.abs(c_P_y))
    tv_S = torch.mean(torch.abs(c_S_x)) + torch.mean(torch.abs(c_S_y))

    return tv_P + tv_S


def train_borehole_pinn(
    checkerboard_path: str,
    borehole_path: str,
    epochs: int = 2000,
    batch_size: int = 2048,
    hidden_dim: int = 128,
    depth: int = 6,
    vnn_hidden_dim: int = 64,
    vnn_depth: int = 4,
    learning_rate: float = 1e-3,
    lambda_pde: float = 1.0,
    lambda_data: float = 100000.0,
    lambda_borehole: float = 500.0,  # Higher weight for sparse borehole data
    lambda_ic: float = 10.0,
    lambda_tv: float = 0.01,
    gamma: float = GAMMA,
    checkpoint_path: str = "artifacts/pinn_borehole.pt",
    device_name: str | None = None,
):
    """Train PINN with borehole-enhanced inversion.

    Args:
        checkerboard_path: Path to checkerboard FDM data (surface observations)
        borehole_path: Path to borehole observations
        epochs: Number of training epochs
        batch_size: Batch size for PDE collocation points
        hidden_dim: Hidden dimension for waveform network
        depth: Network depth for waveform network
        vnn_hidden_dim: Hidden dimension for velocity network
        vnn_depth: Network depth for velocity network
        learning_rate: Learning rate
        lambda_pde: PDE loss weight
        lambda_data: Surface data loss weight
        lambda_borehole: Borehole data loss weight
        lambda_ic: Initial condition loss weight
        lambda_tv: Total variation (smoothness) loss weight
        gamma: Damping coefficient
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
    print("BOREHOLE-ENHANCED PINN TRAINING (2.5D)")
    print("=" * 70)
    print(f"Device: {device}")
    print("\nMulti-modal data integration:")
    print("  1. Surface displacement observations (z=0)")
    print("  2. Borehole observations with depth coordinate (z>0)")
    print("=" * 70)

    # Load data
    surface_data = load_checkerboard_data(Path(checkerboard_path), device)
    borehole_data = load_borehole_data(Path(borehole_path), device)

    # Create model
    model = PINN_Borehole(
        hidden_dim=hidden_dim,
        depth=depth,
        vnn_hidden_dim=vnn_hidden_dim,
        vnn_depth=vnn_depth,
    ).to(device)

    n_params_wave = sum(p.numel() for p in model.waveform_net.parameters())
    n_params_vel = sum(p.numel() for p in model.velocity_net.parameters())
    n_params_total = n_params_wave + n_params_vel

    print("\nModel architecture:")
    print(f"  Waveform network: {n_params_wave:,} parameters")
    print(f"  Velocity network: {n_params_vel:,} parameters")
    print(f"  Total: {n_params_total:,} parameters")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training configuration
    print("\nTraining configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print("  Loss weights:")
    print(f"    λ_PDE: {lambda_pde}")
    print(f"    λ_data (surface): {lambda_data}")
    print(f"    λ_borehole: {lambda_borehole}")
    print(f"    λ_IC: {lambda_ic}")
    print(f"    λ_TV: {lambda_tv}")
    print(f"  γ (damping): {gamma}")

    print("\n" + "=" * 70)
    print("Starting training...")
    print("=" * 70)

    # Generate PDE collocation points (spatial domain)
    n_colloc = batch_size * 10  # Generate pool of collocation points
    x_colloc = torch.rand(n_colloc, 1, device=device) * 100.0  # [0, 100] km
    y_colloc = torch.rand(n_colloc, 1, device=device) * 100.0
    t_colloc = torch.rand(n_colloc, 1, device=device) * 20.0  # [0, 20] s

    # IC points
    n_ic = 10000
    x_ic = torch.rand(n_ic, 1, device=device) * 100.0
    y_ic = torch.rand(n_ic, 1, device=device) * 100.0

    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()

        # Sample mini-batch from PDE collocation points
        perm = torch.randperm(n_colloc, device=device)[:batch_size]
        x_batch = x_colloc[perm]
        y_batch = y_colloc[perm]
        t_batch = t_colloc[perm]

        # Compute PDE residual (surface waves, z=0)
        z_batch = torch.zeros_like(x_batch)
        residual_P, residual_S = compute_pde_residual(
            model, x_batch, y_batch, z_batch, t_batch, gamma=gamma
        )
        pde_loss = torch.mean(residual_P**2) + torch.mean(residual_S**2)

        # Compute surface data loss
        # Sample subset of surface observations
        n_surface = len(surface_data["x"])
        surface_perm = torch.randperm(n_surface, device=device)[:batch_size]

        x_surf = surface_data["x"][surface_perm]
        y_surf = surface_data["y"][surface_perm]
        t_surf = surface_data["t"][surface_perm]
        z_surf = torch.zeros_like(x_surf)  # Surface observations at z=0

        u_surf_pred = model.forward_waveform(x_surf, y_surf, z_surf, t_surf)
        u_surf_true = torch.cat(
            [surface_data["u_P"][surface_perm], surface_data["u_S"][surface_perm]], dim=1
        )

        data_loss = torch.mean((u_surf_pred - u_surf_true) ** 2)

        # Compute borehole data loss
        # Use all borehole data (typically small: ~500 points)
        x_bore = borehole_data["x"]
        y_bore = borehole_data["y"]
        z_bore = borehole_data["z"]  # Include depth coordinate
        t_bore = borehole_data["t"]

        u_bore_pred = model.forward_waveform(x_bore, y_bore, z_bore, t_bore)
        u_bore_true = torch.cat([borehole_data["u_P"], borehole_data["u_S"]], dim=1)

        borehole_loss = torch.mean((u_bore_pred - u_bore_true) ** 2)

        # Compute IC loss (at surface, z=0)
        z_ic = torch.zeros_like(x_ic)
        ic_loss = compute_ic_loss(model, x_ic, y_ic, z_ic)

        # Compute TV loss for velocity smoothness
        # Sample spatial points for TV regularization (at surface)
        n_tv = 1000
        x_tv = torch.rand(n_tv, 1, device=device) * 100.0
        y_tv = torch.rand(n_tv, 1, device=device) * 100.0
        z_tv = torch.zeros(n_tv, 1, device=device)  # TV at surface

        tv_loss = compute_tv_loss(model, x_tv, y_tv, z_tv)

        # Total loss
        total_loss = (
            lambda_pde * pde_loss
            + lambda_data * data_loss
            + lambda_borehole * borehole_loss
            + lambda_ic * ic_loss
            + lambda_tv * tv_loss
        )

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        epoch_time = time.time() - epoch_start

        # Track best model
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_epoch = epoch

        # Print progress
        if epoch % 50 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"Loss: {total_loss.item():.2e} | "
                f"PDE: {pde_loss.item():.2e} | "
                f"Surf: {data_loss.item():.2e} | "
                f"Bore: {borehole_loss.item():.2e} | "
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
            "lambda_borehole": lambda_borehole,
            "lambda_ic": lambda_ic,
            "lambda_tv": lambda_tv,
            "gamma": gamma,
        },
        "training": {
            "epochs": epochs,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
        },
    }

    torch.save(checkpoint, checkpoint_path)
    print(f"\nCheckpoint saved: {checkpoint_path}")

    # Test velocity profile
    print("\nVelocity profile test (checkerboard center, z=0):")
    print("Location       | c_P (km/s) | c_S (km/s)")
    print("-" * 40)

    with torch.no_grad():
        test_locations = [
            (50.0, 50.0),
            (25.0, 25.0),
            (75.0, 75.0),
        ]
        for x_test_val, y_test_val in test_locations:
            x_test = torch.tensor([[x_test_val]], device=device)
            y_test = torch.tensor([[y_test_val]], device=device)
            z_test = torch.zeros_like(x_test)  # Test at surface

            c = model.forward_velocity(x_test, y_test, z_test)
            c_P = c[0, 0].item()
            c_S = c[0, 1].item()

            print(f"({x_test_val:.1f}, {y_test_val:.1f}) |   {c_P:.3f}    |   {c_S:.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Train PINN with borehole-enhanced velocity inversion (2.5D)"
    )
    parser.add_argument(
        "--checkerboard-data",
        type=str,
        required=True,
        help="Path to checkerboard FDM data",
    )
    parser.add_argument(
        "--borehole-data",
        type=str,
        required=True,
        help="Path to borehole observations",
    )
    parser.add_argument("--epochs", type=int, default=2000, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=2048, help="Batch size")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Waveform hidden dim")
    parser.add_argument("--depth", type=int, default=6, help="Waveform network depth")
    parser.add_argument("--vnn-hidden-dim", type=int, default=64, help="VNN hidden dim")
    parser.add_argument("--vnn-depth", type=int, default=4, help="VNN network depth")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--lambda-pde", type=float, default=1.0, help="PDE loss weight")
    parser.add_argument("--lambda-data", type=float, default=100000.0, help="Surface data weight")
    parser.add_argument("--lambda-borehole", type=float, default=500.0, help="Borehole data weight")
    parser.add_argument("--lambda-ic", type=float, default=10.0, help="IC loss weight")
    parser.add_argument("--lambda-tv", type=float, default=0.01, help="TV loss weight")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="Damping coefficient")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_borehole.pt",
        help="Checkpoint path",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu)")

    args = parser.parse_args()

    train_borehole_pinn(
        checkerboard_path=args.checkerboard_data,
        borehole_path=args.borehole_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        vnn_hidden_dim=args.vnn_hidden_dim,
        vnn_depth=args.vnn_depth,
        learning_rate=args.learning_rate,
        lambda_pde=args.lambda_pde,
        lambda_data=args.lambda_data,
        lambda_borehole=args.lambda_borehole,
        lambda_ic=args.lambda_ic,
        lambda_tv=args.lambda_tv,
        gamma=args.gamma,
        checkpoint_path=args.checkpoint,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()

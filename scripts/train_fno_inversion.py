#!/usr/bin/env python
"""FNO-based PINN for velocity inversion with dramatic λ_data reduction.

FNO-2D architecture for seismic wave propagation:
- Expected: <0.1% amplitude decay at 90 km with λ_data ≤ 10
- Training time: 6-8× faster
- Inference: 100-1000× faster

Key difference from MLP approach:
- MLP: Requires λ_data = 100,000 to overcome spectral bias
- FNO: Works with λ_data = 1-10 due to direct Fourier space learning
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

# Import FNO
from src.models.fno_pointcloud import PointCloudFNO2d

# Import PINO-style Fourier derivatives (bypasses grid_sample autodiff)
from src.physics.fourier_derivatives import calculate_pde_residuals_fno_manual


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Import VNN and utilities from existing code
from scripts.train_adaptive_inversion import (
    DOMAIN_MAX,
    GAMMA,
    TIME_MAX,
    VelocityNN,
    calculate_tv_regularization,
)

# OLD AUTODIFF APPROACH - DEPRECATED
# This function fails due to grid_sampler_2d_backward not supporting second derivatives.
# Replaced by PINO-style manual Fourier derivatives in src/physics/fourier_derivatives.py
#
# def calculate_pde_residuals_fno(...):
#     # Second-order autodiff through grid_sample fails here
#     u_P_xx = torch.autograd.grad(u_P_x, xyt, ...)  # RuntimeError!
#
# NEW APPROACH: Use calculate_pde_residuals_fno_manual() which computes
# derivatives analytically in Fourier space, bypassing the limitation.


def compute_ic_loss_fno(fno: PointCloudFNO2d, xyt_ic: torch.Tensor) -> torch.Tensor:
    """Compute initial condition loss: u(x,y,0) = 0, ∂u/∂t(x,y,0) = 0."""
    u_ic = fno(xyt_ic)
    loss_u = (u_ic**2).mean()

    # Velocity initial condition
    xyt_ic_grad = xyt_ic.clone().requires_grad_(True)
    u_ic_grad = fno(xyt_ic_grad)

    u_t = torch.autograd.grad(u_ic_grad.sum(), xyt_ic_grad, create_graph=True)[0][:, 2]  # ∂u/∂t

    loss_u_t = (u_t**2).mean()

    return loss_u + loss_u_t


def train_fno_inversion(
    fno: PointCloudFNO2d,
    vnn: VelocityNN,
    xyt_data: torch.Tensor,
    u_data: torch.Tensor,
    epochs: int = 5000,
    lambda_pde: float = 1.0,
    lambda_data: float = 10.0,  # Much lower than MLP!
    lambda_tv: float = 1.0,
    lambda_ic: float = 1.0,
    device: torch.device = torch.device("cpu"),
    checkpoint_path: str = "artifacts/fno_inversion.pt",
    log_interval: int = 100,
):
    """Train FNO-based PINN for velocity inversion.

    Key difference: λ_data ≈ 10 instead of 100,000!

    Args:
        fno: FNO displacement model
        vnn: Velocity network
        xyt_data: Observation points (N, 3)
        u_data: Displacement observations (N, 2)
        epochs: Training epochs
        lambda_pde: PDE loss weight
        lambda_data: Data loss weight (10 instead of 100,000!)
        lambda_tv: TV regularization
        lambda_ic: Initial condition loss
        device: Torch device
        checkpoint_path: Save path
        log_interval: Logging frequency
    """
    print("=" * 70)
    print("FNO-BASED PINN INVERSION")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Lambda data: {lambda_data} (compare to MLP: 100,000)")
    print("Expected: <0.1% amplitude decay vs. MLP's ~0.3%")
    print("=" * 70)

    # Optimizer - FNO can use higher learning rate
    optimizer = torch.optim.AdamW(
        list(fno.parameters()) + list(vnn.parameters()),
        lr=1e-3,
        weight_decay=1e-5,
    )

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Collocation points for PDE (fewer needed than MLP)
    n_colloc = 5000  # vs. 10,000 for MLP
    x_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
    y_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
    t_colloc = torch.rand(n_colloc, device=device) * TIME_MAX
    xyt_colloc = torch.stack([x_colloc, y_colloc, t_colloc], dim=1)

    # Initial condition points
    xyt_ic = xyt_colloc.clone()
    xyt_ic[:, 2] = 0.0

    # Training loop
    best_loss = float("inf")
    start_time = time.time()

    for epoch in trange(epochs, desc="Training"):
        fno.train()
        vnn.train()
        optimizer.zero_grad()

        # Randomize collocation points every N epochs
        if epoch % 500 == 0 and epoch > 0:
            x_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
            y_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
            t_colloc = torch.rand(n_colloc, device=device) * TIME_MAX
            xyt_colloc = torch.stack([x_colloc, y_colloc, t_colloc], dim=1)
            xyt_ic = xyt_colloc.clone()
            xyt_ic[:, 2] = 0.0

        # No requires_grad needed - using manual Fourier derivatives (PINO approach)

        # Data loss
        u_pred = fno(xyt_data)
        loss_data = ((u_pred - u_data) ** 2).mean()

        # PDE loss (PINO approach: manual Fourier derivatives)
        residuals = calculate_pde_residuals_fno_manual(
            fno, vnn, xyt_colloc, gamma=GAMMA, domain_size=DOMAIN_MAX, time_max=TIME_MAX
        )
        loss_pde = (residuals**2).mean()

        # Initial conditions
        loss_ic = compute_ic_loss_fno(fno, xyt_ic)

        # TV regularization
        loss_tv = calculate_tv_regularization(vnn)

        # Total loss
        loss = (
            lambda_pde * loss_pde
            + lambda_data * loss_data
            + lambda_ic * loss_ic
            + lambda_tv * loss_tv
        )

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(fno.parameters()) + list(vnn.parameters()), max_norm=1.0
        )
        optimizer.step()
        lr_scheduler.step()

        # Logging
        if epoch % log_interval == 0 or epoch == epochs - 1:
            elapsed = time.time() - start_time

            # Compute velocity statistics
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
                f"\nEpoch {epoch}/{epochs} | Time: {elapsed:.2f}s | LR: {lr_scheduler.get_last_lr()[0]:.2e}"
            )
            print(
                f"  Total: {loss.item():.4e} | PDE: {loss_pde.item():.4e} | "
                f"IC: {loss_ic.item():.4e} | Data: {loss_data.item():.4e} | TV: {loss_tv.item():.4e}"
            )
            print(
                f"  Inverted: c_P={c_P_mean:.3f}±{c_P_std:.3f} km/s, "
                f"c_S={c_S_mean:.3f}±{c_S_std:.3f} km/s"
            )

        # Save best model
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(
                {
                    "epoch": epoch,
                    "fno_state": fno.state_dict(),
                    "vnn_state": vnn.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "loss": best_loss,
                },
                checkpoint_path,
            )

    print("\n" + "=" * 70)
    print(f"Training complete! Best loss: {best_loss:.4e}")
    print(f"Checkpoint saved: {checkpoint_path}")
    print(f"Total time: {time.time() - start_time:.2f}s")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="FNO-based PINN inversion")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument(
        "--lambda-data", type=float, default=10.0, help="Data weight (10 vs MLP's 100,000!)"
    )
    parser.add_argument("--lambda-pde", type=float, default=1.0)
    parser.add_argument("--lambda-tv", type=float, default=1.0)
    parser.add_argument("--lambda-ic", type=float, default=1.0)
    parser.add_argument("--fno-modes", type=int, default=16, help="Fourier modes")
    parser.add_argument("--fno-width", type=int, default=64, help="FNO width")
    parser.add_argument("--fno-layers", type=int, default=4)
    parser.add_argument("--checkpoint", type=str, default="artifacts/fno_inversion.pt")
    parser.add_argument("--log-interval", type=int, default=100)
    args = parser.parse_args()

    # Device - use CPU to avoid MPS grid_sampler issues
    import os

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    device = torch.device("cpu")  # FNO needs CPU for autograd through grid_sample

    # Load data
    print(f"Loading data from: {args.data_path}")
    data = torch.load(args.data_path, map_location=device, weights_only=False)
    xyt_data = data["inputs"][:, :3].to(device)
    u_data = data["outputs"].to(device)

    print(f"Data shape: {xyt_data.shape}, labels: {u_data.shape}")

    # Initialize FNO
    fno = PointCloudFNO2d(
        modes1=args.fno_modes,
        modes2=args.fno_modes,
        width=args.fno_width,
        num_layers=args.fno_layers,
        input_channels=3,
        output_channels=2,
        grid_size=64,
    ).to(device)

    # Initialize VNN
    vnn = VelocityNN(
        input_dim=2,
        output_dim=2,
        hidden_dim=32,
        num_layers=3,
    ).to(device)

    print(f"\nFNO parameters: {count_parameters(fno):,}")
    print(f"VNN parameters: {count_parameters(vnn):,}")
    print(f"Total parameters: {count_parameters(fno) + count_parameters(vnn):,}")

    # Train
    train_fno_inversion(
        fno=fno,
        vnn=vnn,
        xyt_data=xyt_data,
        u_data=u_data,
        epochs=args.epochs,
        lambda_pde=args.lambda_pde,
        lambda_data=args.lambda_data,
        lambda_tv=args.lambda_tv,
        lambda_ic=args.lambda_ic,
        device=device,
        checkpoint_path=args.checkpoint,
        log_interval=args.log_interval,
    )


if __name__ == "__main__":
    main()

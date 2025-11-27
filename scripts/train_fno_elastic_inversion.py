#!/usr/bin/env python
"""FNO + Full Elastic Wave Equation: Combined approach.

Combines FNO-2D with full elastic wave equation:
1. FNO-2D: Direct Fourier learning → works with λ_data ≤ 10
2. Full Elastic: Coupled vector formulation → breaks effective medium degeneracy

Expected results:
- <0.1% amplitude decay at 90 km (from FNO)
- Recovery of ±15% velocity anomalies (from elastic coupling)
- Training time: 6-8× faster than MLP
- Physical correctness: P-S conversions at interfaces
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

# Import utilities
from scripts.train_adaptive_inversion import (
    DOMAIN_MAX,
    GAMMA,
    TIME_MAX,
    VelocityNN,
)

# Import FNO
from src.models.fno_pointcloud import PointCloudFNO2d

# Import full elastic physics
from src.physics.full_elastic import calculate_elastic_pde_residuals_simple


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_ic_loss_elastic(fno: PointCloudFNO2d, xyt_ic: torch.Tensor) -> torch.Tensor:
    """Compute initial conditions for elastic system."""
    u_ic = fno(xyt_ic)
    loss_u = (u_ic**2).mean()

    # Velocity IC
    xyt_ic_grad = xyt_ic.clone().requires_grad_(True)
    u_ic_grad = fno(xyt_ic_grad)

    u_t = torch.autograd.grad(u_ic_grad.sum(), xyt_ic_grad, create_graph=True)[0][:, 2]

    loss_u_t = (u_t**2).mean()

    return loss_u + loss_u_t


def compute_anisotropic_tv(
    vnn: VelocityNN, device: torch.device, interface_weight: float = 0.1
) -> torch.Tensor:
    """Anisotropic TV that allows sharp interfaces (Reviewer 2C).

    Instead of penalizing all gradients equally, this adaptively weights:
    - Low penalty where gradients are strong (interfaces)
    - High penalty where gradients are weak (smooth regions)

    This is the "learned regularization" mentioned in 2C.
    """
    n_samples = 50
    xy = torch.stack(
        torch.meshgrid(
            torch.linspace(0, DOMAIN_MAX, n_samples, device=device),
            torch.linspace(0, DOMAIN_MAX, n_samples, device=device),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 2)

    xy.requires_grad_(True)

    c = vnn(xy)
    c_P = c[:, 0]

    # Compute gradient magnitude
    grad_c = torch.autograd.grad(c_P.sum(), xy, create_graph=True)[0]

    grad_norm = torch.norm(grad_c, dim=1, keepdim=True)

    # Adaptive weighting: w = 1 / (1 + α|∇c|)
    # Where gradient is strong (interfaces), weight is low
    # Where gradient is weak (smooth), weight is high
    weights = 1.0 / (1.0 + interface_weight * grad_norm)

    # Weighted TV
    tv_loss = (weights * grad_norm**2).mean()

    return tv_loss


def train_fno_elastic(
    fno: PointCloudFNO2d,
    vnn: VelocityNN,
    xyt_data: torch.Tensor,
    u_data: torch.Tensor,
    epochs: int = 5000,
    lambda_pde: float = 1.0,
    lambda_data: float = 10.0,  # FNO advantage
    lambda_tv: float = 0.5,  # Reduced since anisotropic
    lambda_ic: float = 1.0,
    device: torch.device = torch.device("cpu"),
    checkpoint_path: str = "artifacts/fno_elastic.pt",
    log_interval: int = 100,
):
    """Train FNO with full elastic formulation.

    The ultimate combination: operator learning + physical coupling.
    """
    print("=" * 70)
    print("FNO + FULL ELASTIC WAVE EQUATION")
    print("=" * 70)
    print("Combines:")
    print("  1A. FNO-2D → λ_data = 10 (vs. MLP: 100,000)")
    print("  2A. Full Elastic → P-S coupling breaks degeneracy")
    print("  2C. Anisotropic TV → Sharp interfaces allowed")
    print("=" * 70)

    optimizer = torch.optim.AdamW(
        list(fno.parameters()) + list(vnn.parameters()),
        lr=1e-3,
        weight_decay=1e-5,
    )

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Fewer collocation points needed (FNO efficiency)
    n_colloc = 5000
    x_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
    y_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
    t_colloc = torch.rand(n_colloc, device=device) * TIME_MAX
    xyt_colloc = torch.stack([x_colloc, y_colloc, t_colloc], dim=1)

    xyt_ic = xyt_colloc.clone()
    xyt_ic[:, 2] = 0.0

    best_loss = float("inf")
    start_time = time.time()

    for epoch in trange(epochs, desc="Training"):
        fno.train()
        vnn.train()
        optimizer.zero_grad()

        # Refresh collocation points periodically
        if epoch % 500 == 0 and epoch > 0:
            x_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
            y_colloc = torch.rand(n_colloc, device=device) * DOMAIN_MAX
            t_colloc = torch.rand(n_colloc, device=device) * TIME_MAX
            xyt_colloc = torch.stack([x_colloc, y_colloc, t_colloc], dim=1)
            xyt_ic = xyt_colloc.clone()
            xyt_ic[:, 2] = 0.0

        xyt_colloc.requires_grad_(True)

        # Data loss
        u_pred = fno(xyt_data)
        loss_data = ((u_pred - u_data) ** 2).mean()

        # PDE loss (full elastic)
        residuals = calculate_elastic_pde_residuals_simple(fno, vnn, xyt_colloc, gamma=GAMMA)
        loss_pde = (residuals**2).mean()

        # Initial conditions
        loss_ic = compute_ic_loss_elastic(fno, xyt_ic)

        # Anisotropic TV (allows interfaces)
        loss_tv = compute_anisotropic_tv(vnn, device, interface_weight=0.1)

        # Total loss
        loss = (
            lambda_pde * loss_pde
            + lambda_data * loss_data
            + lambda_ic * loss_ic
            + lambda_tv * loss_tv
        )

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(fno.parameters()) + list(vnn.parameters()), max_norm=1.0
        )
        optimizer.step()
        lr_scheduler.step()

        # Logging
        if epoch % log_interval == 0 or epoch == epochs - 1:
            elapsed = time.time() - start_time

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

            # Check for heterogeneity recovery
            if c_P_std > 0.1:
                print(f"  ✓ HETEROGENEITY DETECTED (σ = {c_P_std:.3f} km/s)")

        # Save best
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
    print(f"Total time: {time.time() - start_time:.2f}s")
    print(f"Checkpoint saved: {checkpoint_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="FNO + Full Elastic inversion")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--lambda-data", type=float, default=10.0)
    parser.add_argument("--lambda-pde", type=float, default=1.0)
    parser.add_argument("--lambda-tv", type=float, default=0.5)
    parser.add_argument("--lambda-ic", type=float, default=1.0)
    parser.add_argument("--fno-modes", type=int, default=12)
    parser.add_argument("--fno-width", type=int, default=32)
    parser.add_argument("--fno-layers", type=int, default=4)
    parser.add_argument("--checkpoint", type=str, default="artifacts/fno_elastic.pt")
    parser.add_argument("--log-interval", type=int, default=100)
    args = parser.parse_args()

    import os

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    device = torch.device("cpu")  # FNO needs CPU for autograd through grid_sample

    print(f"Loading data from: {args.data_path}")
    data = torch.load(args.data_path, map_location=device, weights_only=False)
    xyt_data = data["inputs"][:, :3].to(device)
    u_data = data["outputs"].to(device)

    print(f"Data: {xyt_data.shape} points")

    # Initialize FNO
    fno = PointCloudFNO2d(
        modes1=args.fno_modes,
        modes2=args.fno_modes,
        width=args.fno_width,
        num_layers=args.fno_layers,
        input_channels=3,
        output_channels=2,  # u_x, u_y (vector displacement)
        grid_size=64,
    ).to(device)

    vnn = VelocityNN(input_dim=2, output_dim=2, hidden_dim=32, num_layers=3).to(device)

    print(f"\nFNO: {count_parameters(fno):,} parameters")
    print(f"VNN: {count_parameters(vnn):,} parameters")
    print(f"Total: {count_parameters(fno) + count_parameters(vnn):,}")

    train_fno_elastic(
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

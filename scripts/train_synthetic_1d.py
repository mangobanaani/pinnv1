#!/usr/bin/env python
"""Train synthetic 1D PINN for energy conservation validation (gamma=0).

This script is for NUMERICAL VERIFICATION ONLY. It trains a PINN on a simple
1D wave equation with NO damping (gamma=0) to verify that the method can
correctly model conservative physical systems. This is distinct from the real
earthquake experiments which use realistic damping (gamma > 0).

The resulting checkpoint can be used with scripts/plot_energy.py to verify
that energy is conserved within ±1%.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402, N812
from tqdm import trange  # noqa: E402

from pinn_warning.config import PhysicsConfig, TrainingConfig  # noqa: E402
from pinn_warning.data import (  # noqa: E402
    assemble_training_data,
    build_training_batch,
)
from pinn_warning.features import FourierFeatures, FourierFeaturesConfig  # noqa: E402
from pinn_warning.model import WavePINN  # noqa: E402
from pinn_warning.physics import wave_equation_residual  # noqa: E402


def train_validation_pinn(
    epochs: int = 10000,
    hidden_dim: int = 128,
    depth: int = 6,
    fourier_freqs: int = 16,
    fourier_sigma: float = 3.0,
    learning_rate: float = 1e-3,
    batch_size: int = 512,
    checkpoint_path: str = "artifacts/pinn_validation_gamma0.pt",
    device: str | None = None,
):
    """Train 1D PINN for energy conservation validation with gamma=0.

    Args:
        epochs: Number of training epochs
        hidden_dim: Hidden layer width
        depth: Number of hidden layers
        fourier_freqs: Fourier feature frequencies (0 to disable)
        fourier_sigma: Fourier feature sigma
        learning_rate: Adam learning rate
        batch_size: Batch size for training
        checkpoint_path: Where to save the trained model
        device: Device (cpu/cuda/mps)
    """
    # Setup device
    if device:
        dev = torch.device(device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    print(f"\n{'='*60}")
    print("SYNTHETIC 1D VALIDATION TRAINING (γ=0 Energy Conservation)")
    print(f"{'='*60}")
    print(f"Device: {dev}")
    print("Purpose: Verify PINN can model conservative wave equation")
    print("Note: This is NOT the main earthquake research (see train_real_data.py)")
    print(f"{'='*60}\n")

    # Physics configuration with CRITICAL: damping = 0.0
    physics = PhysicsConfig(
        domain_x=(0.0, 100.0),
        domain_t=(0.0, 20.0),
        p_velocity=6.0,
        s_velocity=3.5,
        source_center=20.0,
        source_width=5.0,
        damping=0.0,  # CRITICAL: No damping for energy conservation test
    )

    print("Physics Configuration:")
    print(f"  Domain: x ∈ [{physics.domain_x[0]}, {physics.domain_x[1]}] km")
    print(f"  Time: t ∈ [{physics.domain_t[0]}, {physics.domain_t[1]}] s")
    print(f"  P-wave velocity: {physics.p_velocity} km/s")
    print(f"  S-wave velocity: {physics.s_velocity} km/s")
    print(f"  Damping γ: {physics.damping} (ZERO for conservation)")
    print()

    # Training configuration
    training_cfg = TrainingConfig(
        collocation_points=4000,
        boundary_points=800,
        initial_points=800,
        sensor_points=512,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        lambda_pde=1.0,
        lambda_ic=10.0,
        lambda_bc=10.0,
        lambda_sensor=0.1,
        sensor_location=30.0,
        checkpoint_path=checkpoint_path,
        fourier_num_frequencies=fourier_freqs,
        fourier_sigma=fourier_sigma,
    )

    # Create Fourier features
    ff = None
    if fourier_freqs > 0:
        ff_cfg = FourierFeaturesConfig(
            enabled=True,
            num_frequencies=fourier_freqs,
            sigma=fourier_sigma,
        )
        ff = FourierFeatures(ff_cfg, input_dim=2)
        print(f"Fourier Features: {fourier_freqs} frequencies, σ={fourier_sigma}")
    else:
        print("Fourier Features: Disabled")

    # Create model
    model = WavePINN(
        input_dim=2,  # (x, t)
        hidden_dim=hidden_dim,
        depth=depth,
        fourier_features=ff,
    ).to(dev)

    print("\nModel Architecture:")
    print(f"  Hidden dimensions: {hidden_dim}")
    print(f"  Depth: {depth} layers")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # Generate training data
    print("Generating training data...")
    training_data = assemble_training_data(physics, training_cfg, dev)

    print(f"  Collocation points: {training_data.collocation['x'].shape[0]}")
    print(f"  Boundary points: {training_data.boundary['x'].shape[0]}")
    print(f"  Initial points: {training_data.initial['x'].shape[0]}")
    print(f"  Sensor points: {training_data.sensors['x'].shape[0]}")
    print()

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    print(f"Starting training for {epochs} epochs...")
    print()

    best_loss = float("inf")
    loop = trange(epochs, desc="Training")

    for epoch in loop:
        model.train()

        # Sample batch
        batch = build_training_batch(training_data, batch_size)

        # PDE loss (collocation points)
        coll = batch.collocation
        residual = wave_equation_residual(model, coll["x"], coll["t"], physics)
        loss_pde = F.mse_loss(residual["p"], torch.zeros_like(residual["p"])) + F.mse_loss(
            residual["s"], torch.zeros_like(residual["s"])
        )

        # Initial condition loss - both u(x,0) and du/dt(x,0) = 0
        ic = batch.initial
        ic_x = ic["x"].clone().detach().requires_grad_(True)
        ic_t = ic["t"].clone().detach().requires_grad_(True)
        pred_ic = model(torch.cat([ic_x, ic_t], dim=1))

        # Loss on initial displacement
        loss_ic_u = F.mse_loss(pred_ic, ic["target"])

        # Loss on initial velocity (should be zero for energy conservation)
        du_p_dt = torch.autograd.grad(
            pred_ic[:, 0:1],
            ic_t,
            grad_outputs=torch.ones_like(pred_ic[:, 0:1]),
            create_graph=True,
            retain_graph=True,
        )[0]
        du_s_dt = torch.autograd.grad(
            pred_ic[:, 1:2],
            ic_t,
            grad_outputs=torch.ones_like(pred_ic[:, 1:2]),
            create_graph=True,
        )[0]

        loss_ic_v = F.mse_loss(du_p_dt, torch.zeros_like(du_p_dt)) + F.mse_loss(
            du_s_dt, torch.zeros_like(du_s_dt)
        )

        loss_ic = loss_ic_u + loss_ic_v

        # Boundary condition loss - REFLECTIVE boundaries (du/dx = 0)
        bc = batch.boundary
        bc_x = bc["x"].clone().detach().requires_grad_(True)
        bc_t = bc["t"].clone().detach().requires_grad_(True)
        pred_bc = model(torch.cat([bc_x, bc_t], dim=1))

        # Compute spatial gradients for reflective BC
        du_p_dx = torch.autograd.grad(
            pred_bc[:, 0:1],
            bc_x,
            grad_outputs=torch.ones_like(pred_bc[:, 0:1]),
            create_graph=True,
            retain_graph=True,
        )[0]
        du_s_dx = torch.autograd.grad(
            pred_bc[:, 1:2],
            bc_x,
            grad_outputs=torch.ones_like(pred_bc[:, 1:2]),
            create_graph=True,
        )[0]

        # Reflective BC: du/dx = 0 at boundaries
        loss_bc = F.mse_loss(du_p_dx, torch.zeros_like(du_p_dx)) + F.mse_loss(
            du_s_dx, torch.zeros_like(du_s_dx)
        )

        # Sensor data loss
        sens = batch.sensors
        pred_sens = model(torch.cat([sens["x"], sens["t"]], dim=1))
        loss_sensor = F.mse_loss(pred_sens, sens["target"])

        # Total loss
        total_loss = (
            training_cfg.lambda_pde * loss_pde
            + training_cfg.lambda_ic * loss_ic
            + training_cfg.lambda_bc * loss_bc
            + training_cfg.lambda_sensor * loss_sensor
        )

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Update progress bar
        loop.set_postfix(
            {
                "total": f"{total_loss.item():.3e}",
                "pde": f"{loss_pde.item():.3e}",
                "ic": f"{loss_ic.item():.3e}",
                "bc": f"{loss_bc.item():.3e}",
                "sens": f"{loss_sensor.item():.3e}",
            }
        )

        # Save best checkpoint
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()

    # Save final checkpoint
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state": model.state_dict(),
        "config": {
            "hidden_dim": hidden_dim,
            "depth": depth,
            "fourier_freqs": fourier_freqs,
            "fourier_sigma": fourier_sigma,
            "epochs": epochs,
            "final_loss": total_loss.item(),
        },
        "physics": {
            "domain_x": physics.domain_x,
            "domain_t": physics.domain_t,
            "p_velocity": physics.p_velocity,
            "s_velocity": physics.s_velocity,
            "damping": physics.damping,  # Should be 0.0
        },
    }

    # Save Fourier basis if using Fourier features
    if ff and hasattr(ff, "_basis"):
        checkpoint["fourier_basis"] = ff._basis.detach().cpu()

    torch.save(checkpoint, checkpoint_path)

    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Final loss: {total_loss.item():.6e}")
    print(f"Best loss: {best_loss:.6e}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    print()
    print("Next steps:")
    print("  1. Verify energy conservation:")
    print(f"     python scripts/plot_energy.py --checkpoint {checkpoint_path}")
    print()
    print("  2. Or use Makefile:")
    print("     make plot-energy")
    print()
    print("Expected result: Flat energy curve (E(t)/E(0) ≈ 1.0 ± 0.01)")
    print(f"{'='*60}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train synthetic 1D PINN for energy conservation validation (gamma=0)"
    )
    parser.add_argument("--epochs", type=int, default=10000, help="Training epochs")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer width")
    parser.add_argument("--depth", type=int, default=6, help="Number of hidden layers")
    parser.add_argument(
        "--fourier-freqs",
        type=int,
        default=16,
        help="Fourier feature frequencies (0 to disable)",
    )
    parser.add_argument("--fourier-sigma", type=float, default=3.0, help="Fourier feature sigma")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_validation_gamma0.pt",
        help="Checkpoint path",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda/mps)")
    return parser.parse_args()


def main():
    args = parse_args()
    train_validation_pinn(
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        fourier_freqs=args.fourier_freqs,
        fourier_sigma=args.fourier_sigma,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )


if __name__ == "__main__":
    main()

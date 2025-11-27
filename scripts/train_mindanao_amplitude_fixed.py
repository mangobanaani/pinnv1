#!/usr/bin/env python
"""Train PINN on Mindanao earthquake with amplitude fix and MC Dropout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import trange

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig
from pinn_warning.model_mcdo import PINNModel

# CRITICAL AMPLITUDE PRESERVATION HYPERPARAMETERS
FOURIER_SIGMA = 10.0  # High-frequency features for S-wave preservation
LAMBDA_DATA = 1000.0  # Strong data fitting to preserve amplitudes
LAMBDA_PDE = 1.0  # PDE regularization weight

# MONTE CARLO DROPOUT HYPERPARAMETERS
DROPOUT_RATE = 0.1  # Dropout probability for uncertainty quantification
UNCERTAINTY_SAMPLES = 40  # Number of MC samples for uncertainty estimation

# TRAINING HYPERPARAMETERS
EPOCHS = 1000
BATCH_SIZE = 512
LEARNING_RATE = 1e-4
HIDDEN_DIM = 256
DEPTH = 8
FOURIER_FREQS = 128


def load_mindanao_data(device: torch.device):
    """Load Mindanao 2019 M6.6 earthquake wavefield data."""
    data_path = "data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt"

    print(f"Loading data from: {data_path}")
    data = torch.load(data_path, map_location=device, weights_only=False)

    inputs = data["inputs"].to(device)
    outputs = data["outputs"].to(device)
    metadata = data.get("metadata", {})

    print(f"Earthquake: {metadata.get('earthquake', 'Unknown')}")
    print(f"Data points: {inputs.shape[0]}")
    print(f"Input shape: {inputs.shape}")
    print(f"Output shape: {outputs.shape}")

    return inputs, outputs, metadata


def compute_physics_loss(model, inputs):
    """Compute PDE residuals for wave equation."""
    inputs_grad = inputs.clone().requires_grad_(True)
    outputs = model(inputs_grad)

    u_p = outputs[:, 0:1]  # P-wave
    u_s = outputs[:, 1:2]  # S-wave

    # Wave velocities
    c_p = 6.0  # km/s
    c_s = 3.5  # km/s

    # Compute second derivatives
    def compute_laplacian(u, inputs):
        grad = torch.autograd.grad(
            u, inputs, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True
        )[0]

        u_t = grad[:, 2:3]  # time derivative
        u_x = grad[:, 0:1]  # x derivative
        u_y = grad[:, 1:2]  # y derivative

        u_tt = torch.autograd.grad(
            u_t, inputs, grad_outputs=torch.ones_like(u_t), create_graph=True, retain_graph=True
        )[0][:, 2:3]

        u_xx = torch.autograd.grad(
            u_x, inputs, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True
        )[0][:, 0:1]

        u_yy = torch.autograd.grad(
            u_y, inputs, grad_outputs=torch.ones_like(u_y), create_graph=True, retain_graph=True
        )[0][:, 1:2]

        return u_tt, u_xx, u_yy

    u_p_tt, u_p_xx, u_p_yy = compute_laplacian(u_p, inputs_grad)
    u_s_tt, u_s_xx, u_s_yy = compute_laplacian(u_s, inputs_grad)

    # Wave equation residuals
    residual_p = u_p_tt - c_p**2 * (u_p_xx + u_p_yy)
    residual_s = u_s_tt - c_s**2 * (u_s_xx + u_s_yy)

    return F.mse_loss(residual_p, torch.zeros_like(residual_p)) + F.mse_loss(
        residual_s, torch.zeros_like(residual_s)
    )


def train_mcdo_pinn(
    checkpoint_path: str = "artifacts/pinn_mindanao_mcdo.pt",
    device_name: str | None = None,
):
    """Train PINN with Monte Carlo Dropout on Mindanao earthquake data."""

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
    print("MONTE CARLO DROPOUT PINN TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Dropout rate: {DROPOUT_RATE}")
    print(f"MC samples: {UNCERTAINTY_SAMPLES}")
    print(f"Fourier σ: {FOURIER_SIGMA} (high-freq for S-waves)")
    print(f"λ_data: {LAMBDA_DATA} (amplitude preservation)")
    print(f"λ_PDE: {LAMBDA_PDE}")
    print("=" * 70)
    print()

    # Load data
    inputs, outputs, metadata = load_mindanao_data(device)

    # Train/val split (80/20)
    n_samples = inputs.shape[0]
    n_train = int(0.8 * n_samples)
    indices = torch.randperm(n_samples)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    train_inputs = inputs[train_idx]
    train_outputs = outputs[train_idx]
    val_inputs = inputs[val_idx]
    val_outputs = outputs[val_idx]

    print(f"\nTraining samples: {n_train}")
    print(f"Validation samples: {len(val_idx)}")

    # Create Fourier features with high sigma for S-wave preservation
    ff_cfg = FourierFeaturesConfig(
        enabled=True,
        num_frequencies=FOURIER_FREQS,
        sigma=FOURIER_SIGMA,
    )
    ff = FourierFeatures(ff_cfg, input_dim=7)

    print(f"\nFourier features: {FOURIER_FREQS} frequencies, σ={FOURIER_SIGMA}")

    # Create model with MC Dropout
    model = PINNModel(
        input_dim=7,
        hidden_dim=HIDDEN_DIM,
        depth=DEPTH,
        dropout_rate=DROPOUT_RATE,
        fourier_features=ff,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Architecture: {DEPTH} layers × {HIDDEN_DIM} units")
    print("Dropout placement: After Fourier embedding")
    print()

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    print("Starting training...")
    print("=" * 70)

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []

    for epoch in trange(EPOCHS, desc="Training"):
        model.train()  # Ensure dropout is active during training

        # Mini-batch training
        indices = torch.randperm(n_train)
        epoch_loss = 0.0
        data_loss_total = 0.0
        pde_loss_total = 0.0
        n_batches = 0

        for i in range(0, n_train, BATCH_SIZE):
            batch_idx = indices[i : i + BATCH_SIZE]
            batch_in = train_inputs[batch_idx]
            batch_out = train_outputs[batch_idx]

            optimizer.zero_grad()

            # Data fitting loss (strongly weighted for amplitude preservation)
            preds = model(batch_in)
            loss_data = F.mse_loss(preds, batch_out)

            # Physics loss
            loss_pde = compute_physics_loss(model, batch_in)

            # Total loss with critical amplitude-preserving weights
            total_loss = LAMBDA_DATA * loss_data + LAMBDA_PDE * loss_pde

            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()
            data_loss_total += loss_data.item()
            pde_loss_total += loss_pde.item()
            n_batches += 1

        # Validation with uncertainty estimation
        model.train()  # Keep in training mode for MC Dropout
        with torch.no_grad():
            # Standard validation
            val_preds = model(val_inputs)
            val_loss = F.mse_loss(val_preds, val_outputs).item()

            # Uncertainty estimation on subset
            if (epoch + 1) % 100 == 0:
                subset_idx = torch.randperm(val_inputs.shape[0])[:100]
                subset_in = val_inputs[subset_idx]
                subset_out = val_outputs[subset_idx]

                mean_pred, std_pred = model.uncertainty_forward(subset_in, n_samples=20)
                uncertainty = std_pred.mean().item()

        avg_epoch_loss = epoch_loss / n_batches
        avg_data_loss = data_loss_total / n_batches
        avg_pde_loss = pde_loss_total / n_batches

        train_losses.append(avg_epoch_loss)
        val_losses.append(val_loss)

        # Print progress
        if (epoch + 1) % 100 == 0:
            print(f"\nEpoch {epoch+1}/{EPOCHS}")
            print(f"  Train loss: {avg_epoch_loss:.2e}")
            print(f"  Data loss: {avg_data_loss:.2e}")
            print(f"  PDE loss: {avg_pde_loss:.2e}")
            print(f"  Val loss: {val_loss:.2e}")
            print(f"  Val S-wave MAE: {(val_preds[:, 1] - val_outputs[:, 1]).abs().mean():.6f}")
            if (epoch + 1) % 100 == 0:
                print(f"  Epistemic uncertainty: {uncertainty:.6f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1

    print("\n" + "=" * 70)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.2e} at epoch {best_epoch}")
    print("=" * 70)

    # Save final checkpoint
    checkpoint_data = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": {
            "hidden_dim": HIDDEN_DIM,
            "depth": DEPTH,
            "fourier_freqs": FOURIER_FREQS,
            "fourier_sigma": FOURIER_SIGMA,
            "lambda_data": LAMBDA_DATA,
            "lambda_pde": LAMBDA_PDE,
            "dropout_rate": DROPOUT_RATE,
            "uncertainty_samples": UNCERTAINTY_SAMPLES,
        },
        "metadata": metadata,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
    }

    # Save Fourier basis if used
    if ff and hasattr(ff, "get_basis"):
        checkpoint_data["fourier_basis"] = ff.get_basis()
    elif ff and hasattr(ff, "_basis"):
        checkpoint_data["fourier_basis"] = ff._basis

    torch.save(checkpoint_data, checkpoint_path)
    print(f"\nCheckpoint saved: {checkpoint_path}")

    # Test uncertainty quantification
    print("\n" + "=" * 70)
    print("UNCERTAINTY QUANTIFICATION TEST")
    print("=" * 70)

    test_idx = torch.randperm(val_inputs.shape[0])[:5]
    test_inputs = val_inputs[test_idx]
    test_outputs = val_outputs[test_idx]

    mean_pred, std_pred = model.uncertainty_forward(test_inputs, n_samples=UNCERTAINTY_SAMPLES)

    print(f"\nTesting with {UNCERTAINTY_SAMPLES} MC samples:")
    print("Sample | True S-wave | Mean pred | Std dev | 95% CI")
    print("-" * 60)

    for i in range(5):
        true_s = test_outputs[i, 1].item()
        mean_s = mean_pred[i, 1].item()
        std_s = std_pred[i, 1].item()
        ci_lower = mean_s - 2 * std_s
        ci_upper = mean_s + 2 * std_s

        print(
            f"  {i+1:3d}  | {true_s:10.6f} | {mean_s:9.6f} | {std_s:7.6f} | [{ci_lower:.6f}, {ci_upper:.6f}]"
        )

    print("\n" + "=" * 70)
    print("MC Dropout implementation complete!")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train MCDO PINN on Mindanao earthquake")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_mindanao_mcdo.pt",
        help="Path to save checkpoint",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu/mps)")

    args = parser.parse_args()
    train_mcdo_pinn(checkpoint_path=args.checkpoint, device_name=args.device)


if __name__ == "__main__":
    main()

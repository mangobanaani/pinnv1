#!/usr/bin/env python3
"""
Evaluate enhanced checkpoint and compute metrics for comparison with baseline.

This script loads the enhanced PINN checkpoint (with travel-time constraints),
evaluates the velocity model, and computes the same metrics as the baseline
for direct comparison.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(str(Path(__file__).parent.parent))

from scripts.train_adaptive_inversion import PINN2DModel, VelocityNN


def load_model_from_checkpoint(checkpoint_path, device="cpu"):
    """Load PINN and VNN from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Initialize models (matching training architecture)
    pinn = PINN2DModel(input_dim=3, output_dim=2, hidden_dim=64, num_layers=5, ffe_dim=64).to(
        device
    )

    vnn = VelocityNN(input_dim=2, output_dim=2, hidden_dim=32, num_layers=3).to(device)

    # Load state dicts
    pinn.load_state_dict(checkpoint["pinn_state_dict"])
    vnn.load_state_dict(checkpoint["vnn_state_dict"])

    pinn.eval()
    vnn.eval()

    return pinn, vnn


def evaluate_velocity_model(vnn, grid_size=100, device="cpu"):
    """Evaluate velocity model on a regular grid."""
    # Create grid
    x = np.linspace(0, 100, grid_size)
    y = np.linspace(0, 100, grid_size)
    X, Y = np.meshgrid(x, y)

    # Flatten and normalize
    x_flat = X.flatten()
    y_flat = Y.flatten()

    # Normalize to [-1, 1]
    x_norm = (x_flat - 50) / 50
    y_norm = (y_flat - 50) / 50

    # Evaluate
    xy = torch.tensor(np.stack([x_norm, y_norm], axis=1), dtype=torch.float32).to(device)

    with torch.no_grad():
        output = vnn(xy)
        c_P = output[:, 0:1]
        c_S = output[:, 1:2]

    c_P = c_P.cpu().numpy().reshape(grid_size, grid_size)
    c_S = c_S.cpu().numpy().reshape(grid_size, grid_size)

    return c_P, c_S, X, Y


def load_ground_truth(data_path):
    """Load ground truth velocity model."""
    data = torch.load(data_path, map_location="cpu", weights_only=False)

    c_P_true = data["ground_truth_c_P"].numpy()
    c_S_true = data["ground_truth_c_S"].numpy()

    return c_P_true, c_S_true


def compute_metrics(c_pred, c_true):
    """Compute correlation, RMSE, and SSIM."""
    from skimage.metrics import structural_similarity as ssim

    # Flatten for correlation
    c_pred_flat = c_pred.flatten()
    c_true_flat = c_true.flatten()

    # Correlation
    corr = np.corrcoef(c_pred_flat, c_true_flat)[0, 1]

    # RMSE
    rmse = np.sqrt(np.mean((c_pred - c_true) ** 2))

    # SSIM (need to normalize to [0, 1] range)
    data_range = c_true.max() - c_true.min()
    ssim_val = ssim(c_true, c_pred, data_range=data_range)

    return corr, rmse, ssim_val


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="artifacts/pinn_enhanced_tt_25km.pt")
    parser.add_argument("--data", type=str, default="data/synthetic/checkerboard.pt")
    parser.add_argument("--output", type=str, default="artifacts/enhanced_results.pt")
    parser.add_argument("--figure", type=str, default="artifacts/enhanced_comparison.png")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load model
    print(f"Loading checkpoint from {args.checkpoint}...")
    pinn, vnn = load_model_from_checkpoint(args.checkpoint, device)

    # Evaluate velocity model
    print("Evaluating velocity model...")
    c_P_inv, c_S_inv, X, Y = evaluate_velocity_model(vnn, grid_size=100, device=device)

    # Load ground truth
    print(f"Loading ground truth from {args.data}...")
    c_P_true, c_S_true = load_ground_truth(args.data)

    # Compute metrics
    print("Computing metrics...")
    corr_p, rmse_p, ssim_p = compute_metrics(c_P_inv, c_P_true)
    corr_s, rmse_s, ssim_s = compute_metrics(c_S_inv, c_S_true)

    # Compute variance statistics
    true_p_std = c_P_true.std()
    inv_p_std = c_P_inv.std()
    true_s_std = c_S_true.std()
    inv_s_std = c_S_inv.std()

    var_ratio_p = (inv_p_std / true_p_std) * 100
    var_ratio_s = (inv_s_std / true_s_std) * 100

    # Print results
    print("\n" + "=" * 70)
    print("ENHANCED METHOD RESULTS (with travel-time constraints)")
    print("=" * 70)
    print("\nP-WAVE VELOCITY:")
    print(f"  Correlation:     {corr_p:>8.4f}")
    print(f"  RMSE:            {rmse_p:>8.4f} km/s")
    print(f"  SSIM:            {ssim_p:>8.4f}")
    print(f"  Ground truth:    mean={c_P_true.mean():.3f} km/s, σ={true_p_std:.4f} km/s")
    print(f"  Inverted:        mean={c_P_inv.mean():.3f} km/s, σ={inv_p_std:.4f} km/s")
    print(f"  Variance ratio:  {var_ratio_p:>7.1f}%")

    print("\nS-WAVE VELOCITY:")
    print(f"  Correlation:     {corr_s:>8.4f}")
    print(f"  RMSE:            {rmse_s:>8.4f} km/s")
    print(f"  SSIM:            {ssim_s:>8.4f}")
    print(f"  Ground truth:    mean={c_S_true.mean():.3f} km/s, σ={true_s_std:.4f} km/s")
    print(f"  Inverted:        mean={c_S_inv.mean():.3f} km/s, σ={inv_s_std:.4f} km/s")
    print(f"  Variance ratio:  {var_ratio_s:>7.1f}%")
    print("=" * 70)

    # Save results in same format as baseline
    results = {
        "metrics": {
            "corr_p": corr_p,
            "corr_s": corr_s,
            "rmse_p": rmse_p,
            "rmse_s": rmse_s,
            "ssim_p": ssim_p,
            "ssim_s": ssim_s,
            "recovery_p": 100.0,
            "recovery_s": 100.0,
            "c_P_inv": c_P_inv,
            "c_S_inv": c_S_inv,
            "c_P_true": c_P_true,
            "c_S_true": c_S_true,
        },
        "metadata": {
            "c_P_true": torch.from_numpy(c_P_true),
            "c_S_true": torch.from_numpy(c_S_true),
            "x_grid": torch.from_numpy(X),
            "y_grid": torch.from_numpy(Y),
            "block_size": 25.0,
            "contrast": 0.2,
            "method": "enhanced_travel_time",
            "lambda_tt": 100.0,
        },
        "hyperparameters": {"checkpoint": args.checkpoint},
        "best_loss": 0.0,
    }

    torch.save(results, args.output)
    print(f"\nResults saved to: {args.output}")

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # P-wave results
    im0 = axes[0, 0].imshow(c_P_true, cmap="seismic", vmin=3.2, vmax=4.8)
    axes[0, 0].set_title("Ground Truth (P-wave)", fontweight="bold")
    axes[0, 0].set_ylabel("Enhanced Method", fontweight="bold")
    plt.colorbar(im0, ax=axes[0, 0], label="Velocity (km/s)")

    im1 = axes[0, 1].imshow(c_P_inv, cmap="seismic", vmin=3.2, vmax=4.8)
    axes[0, 1].set_title(f"Inverted\nCorr={corr_p:.3f}, σ={inv_p_std:.4f}", fontsize=11)
    plt.colorbar(im1, ax=axes[0, 1], label="Velocity (km/s)")

    residual_p = c_P_inv - c_P_true
    im2 = axes[0, 2].imshow(residual_p, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 2].set_title(f"Residual\nRMSE={rmse_p:.3f}", fontsize=11)
    plt.colorbar(im2, ax=axes[0, 2], label="Error (km/s)")

    # S-wave results
    im3 = axes[1, 0].imshow(c_S_true, cmap="seismic", vmin=1.6, vmax=2.4)
    axes[1, 0].set_title("Ground Truth (S-wave)", fontweight="bold")
    plt.colorbar(im3, ax=axes[1, 0], label="Velocity (km/s)")

    im4 = axes[1, 1].imshow(c_S_inv, cmap="seismic", vmin=1.6, vmax=2.4)
    axes[1, 1].set_title(f"Inverted\nCorr={corr_s:.3f}, σ={inv_s_std:.4f}", fontsize=11)
    plt.colorbar(im4, ax=axes[1, 1], label="Velocity (km/s)")

    residual_s = c_S_inv - c_S_true
    im5 = axes[1, 2].imshow(residual_s, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    axes[1, 2].set_title(f"Residual\nRMSE={rmse_s:.3f}", fontsize=11)
    plt.colorbar(im5, ax=axes[1, 2], label="Error (km/s)")

    plt.suptitle("Enhanced Method Results (λ_tt=100)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(args.figure, dpi=150, bbox_inches="tight")
    print(f"Visualization saved to: {args.figure}")
    plt.close()

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Evaluate borehole-enhanced velocity inversion against ground truth.

This script loads a trained borehole-PINN model and evaluates the inverted
velocity model against the ground truth checkerboard pattern.

Metrics computed:
    1. Spatial correlation (Pearson's r)
    2. Variance recovery (fraction of ground truth variance explained)
    3. RMSE (root mean squared error)
    4. Visualization of predicted vs ground truth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.train_pinn_borehole import PINN_Borehole


def load_model(checkpoint_path: Path, device: torch.device):
    """Load trained PINN model from checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)

    config = checkpoint["config"]
    model = PINN_Borehole(
        hidden_dim=config["hidden_dim"],
        depth=config["depth"],
        vnn_hidden_dim=config["vnn_hidden_dim"],
        vnn_depth=config["vnn_depth"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"  Best training loss: {checkpoint['training']['best_loss']:.2e}")
    print(f"  Best epoch: {checkpoint['training']['best_epoch']}")

    return model


def load_ground_truth(data_path: Path, device: torch.device):
    """Load ground truth velocity fields from checkerboard data."""
    print(f"\nLoading ground truth: {data_path}")
    data = torch.load(data_path, weights_only=False)

    c_P_true = data["ground_truth_c_P"].to(device)  # (nx, ny)
    c_S_true = data["ground_truth_c_S"].to(device)
    x_grid = data["x_grid"].to(device)  # (nx, ny)
    y_grid = data["y_grid"].to(device)

    print(f"  Ground truth grid: {c_P_true.shape}")
    print(f"  c_P range: [{c_P_true.min().item():.2f}, {c_P_true.max().item():.2f}] km/s")
    print(f"  c_S range: [{c_S_true.min().item():.2f}, {c_S_true.max().item():.2f}] km/s")

    return c_P_true, c_S_true, x_grid, y_grid


def predict_velocity_field(model, x_grid, y_grid, z_depth, device):
    """Predict velocity field at given depth using trained model.

    Args:
        model: Trained PINN model
        x_grid: X coordinates (nx, ny)
        y_grid: Y coordinates (nx, ny)
        z_depth: Depth in km (scalar)
        device: torch device

    Returns:
        c_P_pred, c_S_pred: Predicted velocity fields (nx, ny)
    """
    nx, ny = x_grid.shape

    # Flatten grid
    x_flat = x_grid.reshape(-1, 1)
    y_flat = y_grid.reshape(-1, 1)
    z_flat = torch.full_like(x_flat, z_depth)

    # Predict velocities
    with torch.no_grad():
        c_pred = model.forward_velocity(x_flat, y_flat, z_flat)

    c_P_pred = c_pred[:, 0].reshape(nx, ny)
    c_S_pred = c_pred[:, 1].reshape(nx, ny)

    return c_P_pred, c_S_pred


def compute_metrics(pred, true):
    """Compute correlation and variance recovery metrics.

    Args:
        pred: Predicted field (nx, ny)
        true: Ground truth field (nx, ny)

    Returns:
        Dictionary with metrics
    """
    # Flatten
    pred_flat = pred.flatten().cpu().numpy()
    true_flat = true.flatten().cpu().numpy()

    # Correlation
    corr = np.corrcoef(pred_flat, true_flat)[0, 1]

    # Variance recovery
    var_true = np.var(true_flat)
    var_pred = np.var(pred_flat)
    var_recovery = (var_pred / var_true) * 100.0  # Percentage

    # RMSE
    rmse = np.sqrt(np.mean((pred_flat - true_flat) ** 2))

    # Mean bias
    bias = np.mean(pred_flat - true_flat)

    return {
        "correlation": corr,
        "variance_recovery": var_recovery,
        "rmse": rmse,
        "bias": bias,
        "var_pred": var_pred,
        "var_true": var_true,
    }


def visualize_comparison(
    c_P_true,
    c_P_pred,
    c_S_true,
    c_S_pred,
    x_grid,
    y_grid,
    metrics_P,
    metrics_S,
    output_path: Path,
):
    """Create comparison visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # P-wave velocity
    # Ground truth
    im0 = axes[0, 0].pcolormesh(
        x_grid.cpu(), y_grid.cpu(), c_P_true.cpu(), shading="auto", cmap="RdBu_r"
    )
    axes[0, 0].set_title("Ground Truth $c_P$")
    axes[0, 0].set_xlabel("x (km)")
    axes[0, 0].set_ylabel("y (km)")
    plt.colorbar(im0, ax=axes[0, 0], label="km/s")

    # Predicted
    im1 = axes[0, 1].pcolormesh(
        x_grid.cpu(), y_grid.cpu(), c_P_pred.cpu(), shading="auto", cmap="RdBu_r"
    )
    axes[0, 1].set_title(
        f'Predicted $c_P$ (r={metrics_P["correlation"]:.3f}, '
        f'Var={metrics_P["variance_recovery"]:.1f}%)'
    )
    axes[0, 1].set_xlabel("x (km)")
    axes[0, 1].set_ylabel("y (km)")
    plt.colorbar(im1, ax=axes[0, 1], label="km/s")

    # Difference
    diff_P = (c_P_pred - c_P_true).cpu()
    im2 = axes[0, 2].pcolormesh(
        x_grid.cpu(), y_grid.cpu(), diff_P, shading="auto", cmap="seismic", vmin=-1, vmax=1
    )
    axes[0, 2].set_title(f'Difference (RMSE={metrics_P["rmse"]:.3f} km/s)')
    axes[0, 2].set_xlabel("x (km)")
    axes[0, 2].set_ylabel("y (km)")
    plt.colorbar(im2, ax=axes[0, 2], label="km/s")

    # S-wave velocity
    # Ground truth
    im3 = axes[1, 0].pcolormesh(
        x_grid.cpu(), y_grid.cpu(), c_S_true.cpu(), shading="auto", cmap="RdBu_r"
    )
    axes[1, 0].set_title("Ground Truth $c_S$")
    axes[1, 0].set_xlabel("x (km)")
    axes[1, 0].set_ylabel("y (km)")
    plt.colorbar(im3, ax=axes[1, 0], label="km/s")

    # Predicted
    im4 = axes[1, 1].pcolormesh(
        x_grid.cpu(), y_grid.cpu(), c_S_pred.cpu(), shading="auto", cmap="RdBu_r"
    )
    axes[1, 1].set_title(
        f'Predicted $c_S$ (r={metrics_S["correlation"]:.3f}, '
        f'Var={metrics_S["variance_recovery"]:.1f}%)'
    )
    axes[1, 1].set_xlabel("x (km)")
    axes[1, 1].set_ylabel("y (km)")
    plt.colorbar(im4, ax=axes[1, 1], label="km/s")

    # Difference
    diff_S = (c_S_pred - c_S_true).cpu()
    im5 = axes[1, 2].pcolormesh(
        x_grid.cpu(), y_grid.cpu(), diff_S, shading="auto", cmap="seismic", vmin=-0.5, vmax=0.5
    )
    axes[1, 2].set_title(f'Difference (RMSE={metrics_S["rmse"]:.3f} km/s)')
    axes[1, 2].set_xlabel("x (km)")
    axes[1, 2].set_ylabel("y (km)")
    plt.colorbar(im5, ax=axes[1, 2], label="km/s")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nVisualization saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate borehole-enhanced velocity inversion")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--checkerboard-data",
        type=str,
        required=True,
        help="Path to checkerboard data (ground truth)",
    )
    parser.add_argument(
        "--depth",
        type=float,
        default=0.0,
        help="Depth (km) at which to evaluate velocity model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for visualization (default: auto-generate)",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu)")

    args = parser.parse_args()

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
    print("BOREHOLE-ENHANCED INVERSION EVALUATION")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Evaluation depth: {args.depth:.3f} km")
    print("=" * 70)

    # Load model and data
    model = load_model(Path(args.checkpoint), device)
    c_P_true, c_S_true, x_grid, y_grid = load_ground_truth(Path(args.checkerboard_data), device)

    # Predict velocity field
    print(f"\nPredicting velocity field at z={args.depth:.3f} km...")
    c_P_pred, c_S_pred = predict_velocity_field(model, x_grid, y_grid, args.depth, device)

    print(f"  c_P predicted range: [{c_P_pred.min().item():.2f}, {c_P_pred.max().item():.2f}] km/s")
    print(f"  c_S predicted range: [{c_S_pred.min().item():.2f}, {c_S_pred.max().item():.2f}] km/s")

    # Compute metrics
    print("\nComputing metrics...")
    metrics_P = compute_metrics(c_P_pred, c_P_true)
    metrics_S = compute_metrics(c_S_pred, c_S_true)

    # Print results
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print("\nP-wave velocity (c_P):")
    print(f"  Correlation (r):      {metrics_P['correlation']:7.4f}")
    print(f"  Variance recovery:    {metrics_P['variance_recovery']:7.2f}%")
    print(f"  RMSE:                 {metrics_P['rmse']:7.4f} km/s")
    print(f"  Mean bias:            {metrics_P['bias']:7.4f} km/s")

    print("\nS-wave velocity (c_S):")
    print(f"  Correlation (r):      {metrics_S['correlation']:7.4f}")
    print(f"  Variance recovery:    {metrics_S['variance_recovery']:7.2f}%")
    print(f"  RMSE:                 {metrics_S['rmse']:7.4f} km/s")
    print(f"  Mean bias:            {metrics_S['bias']:7.4f} km/s")

    # Create visualization
    if args.output:
        output_path = Path(args.output)
    else:
        checkpoint_name = Path(args.checkpoint).stem
        output_path = Path(args.checkpoint).parent / f"{checkpoint_name}_evaluation.png"

    visualize_comparison(
        c_P_true,
        c_P_pred,
        c_S_true,
        c_S_pred,
        x_grid,
        y_grid,
        metrics_P,
        metrics_S,
        output_path,
    )

    # Save metrics to file
    metrics_path = Path(args.checkpoint).parent / f"{Path(args.checkpoint).stem}_metrics.txt"
    with open(metrics_path, "w") as f:
        f.write("BOREHOLE-ENHANCED INVERSION EVALUATION\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Evaluation depth: {args.depth:.3f} km\n\n")
        f.write("P-wave velocity (c_P):\n")
        f.write(f"  Correlation (r):      {metrics_P['correlation']:7.4f}\n")
        f.write(f"  Variance recovery:    {metrics_P['variance_recovery']:7.2f}%\n")
        f.write(f"  RMSE:                 {metrics_P['rmse']:7.4f} km/s\n")
        f.write(f"  Mean bias:            {metrics_P['bias']:7.4f} km/s\n\n")
        f.write("S-wave velocity (c_S):\n")
        f.write(f"  Correlation (r):      {metrics_S['correlation']:7.4f}\n")
        f.write(f"  Variance recovery:    {metrics_S['variance_recovery']:7.2f}%\n")
        f.write(f"  RMSE:                 {metrics_S['rmse']:7.4f} km/s\n")
        f.write(f"  Mean bias:            {metrics_S['bias']:7.4f} km/s\n")

    print(f"\nMetrics saved: {metrics_path}")
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

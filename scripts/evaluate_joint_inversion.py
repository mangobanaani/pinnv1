#!/usr/bin/env python
"""Evaluate Phase 5 joint inversion results: dispersion + travel times.

This script evaluates the complete multi-modal PINN inversion and compares
results across all phases:
    - Phase 1: Surface only (baseline)
    - Phase 3: Surface + sparse boreholes
    - Phase 4: Surface + dense dispersion
    - Phase 5: Surface + dispersion + travel times (COMPLETE)

Expected breakthrough: Both P-wave AND S-wave heterogeneity recovered.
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

from scripts.train_pinn_joint import PINN_Joint


def load_model(checkpoint_path: Path, device: torch.device):
    """Load trained joint PINN model."""
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)

    config = checkpoint["config"]
    model = PINN_Joint(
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
    """Load ground truth velocity fields."""
    print(f"\nLoading ground truth: {data_path}")
    data = torch.load(data_path, weights_only=False)

    c_P_true = data["ground_truth_c_P"].to(device)
    c_S_true = data["ground_truth_c_S"].to(device)
    x_grid = data["x_grid"].to(device)
    y_grid = data["y_grid"].to(device)

    print(f"  Grid: {c_P_true.shape}")
    print(f"  c_P range: [{c_P_true.min().item():.2f}, {c_P_true.max().item():.2f}] km/s")
    print(f"  c_S range: [{c_S_true.min().item():.2f}, {c_S_true.max().item():.2f}] km/s")

    return c_P_true, c_S_true, x_grid, y_grid


def predict_velocity_field(model, x_grid, y_grid, device):
    """Predict velocity field using trained model."""
    nx, ny = x_grid.shape

    x_flat = x_grid.reshape(-1, 1)
    y_flat = y_grid.reshape(-1, 1)
    z_flat = torch.zeros_like(x_flat)

    xyz = torch.cat([x_flat, y_flat, z_flat], dim=1)

    with torch.no_grad():
        c_pred = model.forward_velocity(xyz)

    c_P_pred = c_pred[:, 0].reshape(nx, ny)
    c_S_pred = c_pred[:, 1].reshape(nx, ny)

    return c_P_pred, c_S_pred


def compute_metrics(pred, true, name):
    """Compute evaluation metrics."""
    pred_np = pred.cpu().numpy()
    true_np = true.cpu().numpy()

    # Correlation
    corr = np.corrcoef(pred_np.ravel(), true_np.ravel())[0, 1]

    # Variance recovery
    var_pred = np.var(pred_np)
    var_true = np.var(true_np)
    var_ratio = (var_pred / var_true) * 100

    # RMSE
    rmse = np.sqrt(np.mean((pred_np - true_np) ** 2))

    # SSIM (simplified)
    mean_pred = np.mean(pred_np)
    mean_true = np.mean(true_np)
    std_pred = np.std(pred_np)
    std_true = np.std(true_np)
    covar = np.mean((pred_np - mean_pred) * (true_np - mean_true))
    ssim = (
        (2 * mean_pred * mean_true + 1e-10)
        * (2 * covar + 1e-10)
        / ((mean_pred**2 + mean_true**2 + 1e-10) * (std_pred**2 + std_true**2 + 1e-10))
    )

    print(f"\n{name}:")
    print(f"  Correlation:      {corr:+.4f}")
    print(f"  Variance ratio:   {var_ratio:.1f}%")
    print(f"  Std dev (pred):   {std_pred:.3f} km/s")
    print(f"  Std dev (true):   {std_true:.3f} km/s")
    print(f"  RMSE:             {rmse:.3f} km/s")
    print(f"  SSIM:             {ssim:.3f}")

    return {
        "corr": corr,
        "var_ratio": var_ratio,
        "rmse": rmse,
        "ssim": ssim,
        "std_pred": std_pred,
        "std_true": std_true,
    }


def create_comprehensive_figure(
    c_P_true, c_S_true, c_P_pred, c_S_pred, metrics_P, metrics_S, output_path: Path
):
    """Create comprehensive evaluation figure."""
    c_P_true_np = c_P_true.cpu().numpy()
    c_S_true_np = c_S_true.cpu().numpy()
    c_P_pred_np = c_P_pred.cpu().numpy()
    c_S_pred_np = c_S_pred.cpu().numpy()

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

    extent = [0, 100, 0, 100]

    # Row 1: P-wave results
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(c_P_true_np, extent=extent, origin="lower", cmap="RdBu_r", vmin=3.2, vmax=4.8)
    ax.set_title("P-wave: Ground Truth", fontweight="bold", fontsize=12)
    ax.set_ylabel("Y (km)", fontsize=10)
    plt.colorbar(im, ax=ax, label="$c_P$ (km/s)", fraction=0.046)

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(c_P_pred_np, extent=extent, origin="lower", cmap="RdBu_r", vmin=3.2, vmax=4.8)
    color = "green" if metrics_P["corr"] > 0.5 else "orange" if metrics_P["corr"] > 0.3 else "red"
    ax.set_title(
        f'P-wave: Joint PINN\n(r={metrics_P["corr"]:.3f}, var={metrics_P["var_ratio"]:.1f}%)',
        fontweight="bold",
        fontsize=12,
        color=color,
    )
    plt.colorbar(im, ax=ax, label="$c_P$ (km/s)", fraction=0.046)

    ax = fig.add_subplot(gs[0, 2])
    residual_P = c_P_pred_np - c_P_true_np
    im = ax.imshow(residual_P, extent=extent, origin="lower", cmap="seismic", vmin=-1.0, vmax=1.0)
    ax.set_title("P-wave: Residual", fontweight="bold", fontsize=12)
    plt.colorbar(im, ax=ax, label="Error (km/s)", fraction=0.046)

    ax = fig.add_subplot(gs[0, 3])
    ax.scatter(c_P_true_np.ravel(), c_P_pred_np.ravel(), alpha=0.3, s=5)
    ax.plot(
        [c_P_true_np.min(), c_P_true_np.max()],
        [c_P_true_np.min(), c_P_true_np.max()],
        "r--",
        linewidth=2,
    )
    ax.set_xlabel("True $c_P$ (km/s)", fontsize=10)
    ax.set_ylabel("Predicted $c_P$ (km/s)", fontsize=10)
    ax.set_title(f'P-wave Correlation\nr = {metrics_P["corr"]:.3f}', fontweight="bold", fontsize=12)
    ax.grid(True, alpha=0.3)

    # Row 2: S-wave results
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(c_S_true_np, extent=extent, origin="lower", cmap="RdBu_r", vmin=1.6, vmax=2.4)
    ax.set_title("S-wave: Ground Truth", fontweight="bold", fontsize=12)
    ax.set_ylabel("Y (km)", fontsize=10)
    plt.colorbar(im, ax=ax, label="$c_S$ (km/s)", fraction=0.046)

    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(c_S_pred_np, extent=extent, origin="lower", cmap="RdBu_r", vmin=1.6, vmax=2.4)
    color = "green" if metrics_S["corr"] > 0.5 else "orange" if metrics_S["corr"] > 0.3 else "red"
    ax.set_title(
        f'S-wave: Joint PINN\n(r={metrics_S["corr"]:.3f}, var={metrics_S["var_ratio"]:.1f}%)',
        fontweight="bold",
        fontsize=12,
        color=color,
    )
    plt.colorbar(im, ax=ax, label="$c_S$ (km/s)", fraction=0.046)

    ax = fig.add_subplot(gs[1, 2])
    residual_S = c_S_pred_np - c_S_true_np
    im = ax.imshow(residual_S, extent=extent, origin="lower", cmap="seismic", vmin=-0.5, vmax=0.5)
    ax.set_title("S-wave: Residual", fontweight="bold", fontsize=12)
    plt.colorbar(im, ax=ax, label="Error (km/s)", fraction=0.046)

    ax = fig.add_subplot(gs[1, 3])
    ax.scatter(c_S_true_np.ravel(), c_S_pred_np.ravel(), alpha=0.3, s=5)
    ax.plot(
        [c_S_true_np.min(), c_S_true_np.max()],
        [c_S_true_np.min(), c_S_true_np.max()],
        "r--",
        linewidth=2,
    )
    ax.set_xlabel("True $c_S$ (km/s)", fontsize=10)
    ax.set_ylabel("Predicted $c_S$ (km/s)", fontsize=10)
    ax.set_title(f'S-wave Correlation\nr = {metrics_S["corr"]:.3f}', fontweight="bold", fontsize=12)
    ax.grid(True, alpha=0.3)

    # Row 3: Four-phase comparison
    phases = ["Surface\nonly", "Sparse\nborehole", "Dense\ndispersion", "Joint\n(disp+TT)"]

    # P-wave comparison
    ax = fig.add_subplot(gs[2, 0])
    p_corr = [-0.019, 0.005, 0.073, metrics_P["corr"]]
    colors = ["red", "orange", "orange", "green" if metrics_P["corr"] > 0.5 else "orange"]
    bars = ax.bar(phases, p_corr, color=colors, alpha=0.7, edgecolor="black", linewidth=1.5)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.axhline(0.5, color="green", linestyle=":", linewidth=2, alpha=0.5, label="Target")
    ax.set_ylabel("P-wave Correlation", fontsize=10)
    ax.set_title("P-wave Resolution Progression", fontweight="bold", fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([-0.1, max(0.7, metrics_P["corr"] + 0.1)])

    ax = fig.add_subplot(gs[2, 1])
    p_var = [1.5, 0.0, 0.3, metrics_P["var_ratio"]]
    bars = ax.bar(phases, p_var, color=colors, alpha=0.7, edgecolor="black", linewidth=1.5)
    ax.axhline(50, color="green", linestyle=":", linewidth=2, alpha=0.5, label="Target")
    ax.set_ylabel("P-wave Variance Recovery (%)", fontsize=10)
    ax.set_title("P-wave Variance Recovery", fontweight="bold", fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # S-wave comparison
    ax = fig.add_subplot(gs[2, 2])
    s_corr = [-0.025, -0.098, 0.536, metrics_S["corr"]]
    colors_s = ["red", "orange", "green", "green" if metrics_S["corr"] > 0.5 else "orange"]
    bars = ax.bar(phases, s_corr, color=colors_s, alpha=0.7, edgecolor="black", linewidth=1.5)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.axhline(0.5, color="green", linestyle=":", linewidth=2, alpha=0.5, label="Target")
    ax.set_ylabel("S-wave Correlation", fontsize=10)
    ax.set_title("S-wave Resolution Progression", fontweight="bold", fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = fig.add_subplot(gs[2, 3])
    s_var = [2.1, 0.0, 69.9, metrics_S["var_ratio"]]
    bars = ax.bar(phases, s_var, color=colors_s, alpha=0.7, edgecolor="black", linewidth=1.5)
    ax.axhline(50, color="green", linestyle=":", linewidth=2, alpha=0.5, label="Target")
    ax.set_ylabel("S-wave Variance Recovery (%)", fontsize=10)
    ax.set_title("S-wave Variance Recovery", fontweight="bold", fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.suptitle(
        "Phase 5: Joint Multi-Modal Inversion Results", fontsize=16, fontweight="bold", y=0.995
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Saved figure: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate joint inversion")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/pinn_joint_full.pt"),
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--checkerboard-data",
        type=Path,
        default=Path("data/synthetic/checkerboard_25km.pt"),
        help="Path to ground truth data",
    )
    parser.add_argument(
        "--output-figure",
        type=Path,
        default=Path("artifacts/pinn_joint_full_evaluation.png"),
        help="Output path for evaluation figure",
    )
    parser.add_argument(
        "--output-metrics",
        type=Path,
        default=Path("artifacts/pinn_joint_full_metrics.txt"),
        help="Output path for metrics text file",
    )

    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load model and data
    model = load_model(args.checkpoint, device)
    c_P_true, c_S_true, x_grid, y_grid = load_ground_truth(args.checkerboard_data, device)

    # Predict
    print("\nPredicting velocity fields...")
    c_P_pred, c_S_pred = predict_velocity_field(model, x_grid, y_grid, device)

    print(f"  c_P pred range: [{c_P_pred.min().item():.2f}, {c_P_pred.max().item():.2f}] km/s")
    print(f"  c_S pred range: [{c_S_pred.min().item():.2f}, {c_S_pred.max().item():.2f}] km/s")

    # Compute metrics
    print("\n" + "=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)

    metrics_P = compute_metrics(c_P_pred, c_P_true, "P-wave")
    metrics_S = compute_metrics(c_S_pred, c_S_true, "S-wave")

    # Save metrics to file
    with open(args.output_metrics, "w") as f:
        f.write("PHASE 5: JOINT MULTI-MODAL INVERSION RESULTS\n")
        f.write("=" * 70 + "\n\n")
        f.write("P-wave Metrics:\n")
        f.write(f"  Correlation:      {metrics_P['corr']:+.4f}\n")
        f.write(f"  Variance ratio:   {metrics_P['var_ratio']:.1f}%\n")
        f.write(f"  RMSE:             {metrics_P['rmse']:.3f} km/s\n")
        f.write(f"  SSIM:             {metrics_P['ssim']:.3f}\n\n")
        f.write("S-wave Metrics:\n")
        f.write(f"  Correlation:      {metrics_S['corr']:+.4f}\n")
        f.write(f"  Variance ratio:   {metrics_S['var_ratio']:.1f}%\n")
        f.write(f"  RMSE:             {metrics_S['rmse']:.3f} km/s\n")
        f.write(f"  SSIM:             {metrics_S['ssim']:.3f}\n")

    print(f"\n✓ Saved metrics: {args.output_metrics}")

    # Create figure
    print("\nCreating evaluation figure...")
    create_comprehensive_figure(
        c_P_true, c_S_true, c_P_pred, c_S_pred, metrics_P, metrics_S, args.output_figure
    )

    # Print summary
    print("\n" + "=" * 70)
    print("PHASE 5 EVALUATION COMPLETE")
    print("=" * 70)

    # Determine success
    p_success = metrics_P["corr"] > 0.5 and metrics_P["var_ratio"] > 50
    s_success = metrics_S["corr"] > 0.5 and metrics_S["var_ratio"] > 50

    if p_success and s_success:
        print("\nCOMPLETE SUCCESS: Both P-wave AND S-wave recovered!")
        print(f"  P-wave: r = {metrics_P['corr']:.3f}, var = {metrics_P['var_ratio']:.1f}%")
        print(f"  S-wave: r = {metrics_S['corr']:.3f}, var = {metrics_S['var_ratio']:.1f}%")
    elif s_success:
        print("\nPARTIAL SUCCESS: S-wave recovered, P-wave improvement")
        print(f"  P-wave: r = {metrics_P['corr']:.3f}, var = {metrics_P['var_ratio']:.1f}%")
        print(f"  S-wave: r = {metrics_S['corr']:.3f}, var = {metrics_S['var_ratio']:.1f}%")
    else:
        print("\n~ INCREMENTAL PROGRESS")
        print(f"  P-wave: r = {metrics_P['corr']:.3f}, var = {metrics_P['var_ratio']:.1f}%")
        print(f"  S-wave: r = {metrics_S['corr']:.3f}, var = {metrics_S['var_ratio']:.1f}%")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()

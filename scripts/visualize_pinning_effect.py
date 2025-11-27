#!/usr/bin/env python
"""Visualize the "pinning effect" from sparse borehole constraints.

This creates a publication-quality figure demonstrating that:
1. Borehole data constrains velocity at 4 discrete (x,y) locations
2. Between boreholes, the network collapses to effective medium
3. Result: 4 "pins" in a uniform field (no lateral spatial resolution)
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

    return model, checkpoint


def load_ground_truth(data_path: Path, device: torch.device):
    """Load ground truth velocity fields."""
    data = torch.load(data_path, weights_only=False)
    return (
        data["ground_truth_c_P"].to(device),
        data["ground_truth_c_S"].to(device),
        data["x_grid"].to(device),
        data["y_grid"].to(device),
    )


def predict_velocity_field(model, x_grid, y_grid, z_depth):
    """Predict velocity field at given depth."""
    nx, ny = x_grid.shape
    x_flat = x_grid.reshape(-1, 1)
    y_flat = y_grid.reshape(-1, 1)
    z_flat = torch.full_like(x_flat, z_depth)

    with torch.no_grad():
        c_pred = model.forward_velocity(x_flat, y_flat, z_flat)

    c_P_pred = c_pred[:, 0].reshape(nx, ny)
    c_S_pred = c_pred[:, 1].reshape(nx, ny)

    return c_P_pred, c_S_pred


def create_pinning_visualization(
    c_P_true,
    c_P_pred,
    c_S_true,
    c_S_pred,
    x_grid,
    y_grid,
    borehole_locations,
    output_path: Path,
):
    """Create comprehensive pinning effect visualization.

    Layout:
    - Top row: P-wave (Ground Truth, Predicted, Difference)
    - Bottom row: S-wave (Ground Truth, Predicted, Difference)
    - Borehole locations marked with white triangles
    """
    fig = plt.figure(figsize=(18, 12))

    # Create grid spec for better control
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Borehole locations for plotting
    bh_x = [loc[0] for loc in borehole_locations]
    bh_y = [loc[1] for loc in borehole_locations]

    # ========================================================================
    # P-WAVE ROW
    # ========================================================================

    # P-wave ground truth
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.pcolormesh(
        x_grid.cpu(),
        y_grid.cpu(),
        c_P_true.cpu(),
        shading="auto",
        cmap="RdBu_r",
        vmin=3.2,
        vmax=4.8,
    )
    ax1.scatter(
        bh_x,
        bh_y,
        marker="^",
        s=200,
        c="white",
        edgecolors="black",
        linewidths=2,
        zorder=10,
        label="Boreholes",
    )
    ax1.set_title("(a) Ground Truth $c_P$", fontsize=14, fontweight="bold")
    ax1.set_xlabel("x (km)", fontsize=12)
    ax1.set_ylabel("y (km)", fontsize=12)
    ax1.set_aspect("equal")
    ax1.legend(loc="upper right", fontsize=10)
    plt.colorbar(im1, ax=ax1, label="Velocity (km/s)", fraction=0.046)

    # P-wave predicted
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.pcolormesh(
        x_grid.cpu(),
        y_grid.cpu(),
        c_P_pred.cpu(),
        shading="auto",
        cmap="RdBu_r",
        vmin=3.2,
        vmax=4.8,
    )
    ax2.scatter(
        bh_x, bh_y, marker="^", s=200, c="white", edgecolors="black", linewidths=2, zorder=10
    )

    # Calculate and display statistics
    c_P_pred_np = c_P_pred.cpu().numpy()
    pred_mean = np.mean(c_P_pred_np)
    pred_std = np.std(c_P_pred_np)

    ax2.set_title(
        f"(b) Predicted $c_P$ (Borehole-Enhanced)\n"
        f"Mean = {pred_mean:.3f} km/s, Std = {pred_std:.4f} km/s",
        fontsize=14,
        fontweight="bold",
    )
    ax2.set_xlabel("x (km)", fontsize=12)
    ax2.set_ylabel("y (km)", fontsize=12)
    ax2.set_aspect("equal")
    plt.colorbar(im2, ax=ax2, label="Velocity (km/s)", fraction=0.046)

    # Add text annotation about effective medium collapse
    ax2.text(
        0.5,
        0.02,
        "Effective Medium Collapse:\nNearly Uniform Field",
        transform=ax2.transAxes,
        fontsize=11,
        ha="center",
        bbox=dict(boxstyle="round", facecolor="yellow", alpha=0.7),
    )

    # P-wave difference
    ax3 = fig.add_subplot(gs[0, 2])
    diff_P = (c_P_pred - c_P_true).cpu().numpy()
    im3 = ax3.pcolormesh(
        x_grid.cpu(), y_grid.cpu(), diff_P, shading="auto", cmap="seismic", vmin=-1.0, vmax=1.0
    )
    ax3.scatter(
        bh_x, bh_y, marker="^", s=200, c="white", edgecolors="black", linewidths=2, zorder=10
    )

    rmse_P = np.sqrt(np.mean(diff_P**2))
    ax3.set_title(
        f"(c) Difference (Predicted - Truth)\nRMSE = {rmse_P:.3f} km/s",
        fontsize=14,
        fontweight="bold",
    )
    ax3.set_xlabel("x (km)", fontsize=12)
    ax3.set_ylabel("y (km)", fontsize=12)
    ax3.set_aspect("equal")
    plt.colorbar(im3, ax=ax3, label="Difference (km/s)", fraction=0.046)

    # ========================================================================
    # S-WAVE ROW
    # ========================================================================

    # S-wave ground truth
    ax4 = fig.add_subplot(gs[1, 0])
    im4 = ax4.pcolormesh(
        x_grid.cpu(),
        y_grid.cpu(),
        c_S_true.cpu(),
        shading="auto",
        cmap="RdBu_r",
        vmin=1.6,
        vmax=2.4,
    )
    ax4.scatter(
        bh_x,
        bh_y,
        marker="^",
        s=200,
        c="white",
        edgecolors="black",
        linewidths=2,
        zorder=10,
        label="Boreholes",
    )
    ax4.set_title("(d) Ground Truth $c_S$", fontsize=14, fontweight="bold")
    ax4.set_xlabel("x (km)", fontsize=12)
    ax4.set_ylabel("y (km)", fontsize=12)
    ax4.set_aspect("equal")
    plt.colorbar(im4, ax=ax4, label="Velocity (km/s)", fraction=0.046)

    # S-wave predicted
    ax5 = fig.add_subplot(gs[1, 1])
    im5 = ax5.pcolormesh(
        x_grid.cpu(),
        y_grid.cpu(),
        c_S_pred.cpu(),
        shading="auto",
        cmap="RdBu_r",
        vmin=1.6,
        vmax=2.4,
    )
    ax5.scatter(
        bh_x, bh_y, marker="^", s=200, c="white", edgecolors="black", linewidths=2, zorder=10
    )

    c_S_pred_np = c_S_pred.cpu().numpy()
    pred_mean_S = np.mean(c_S_pred_np)
    pred_std_S = np.std(c_S_pred_np)

    ax5.set_title(
        f"(e) Predicted $c_S$ (Borehole-Enhanced)\n"
        f"Mean = {pred_mean_S:.3f} km/s, Std = {pred_std_S:.4f} km/s",
        fontsize=14,
        fontweight="bold",
    )
    ax5.set_xlabel("x (km)", fontsize=12)
    ax5.set_ylabel("y (km)", fontsize=12)
    ax5.set_aspect("equal")
    plt.colorbar(im5, ax=ax5, label="Velocity (km/s)", fraction=0.046)

    # S-wave difference
    ax6 = fig.add_subplot(gs[1, 2])
    diff_S = (c_S_pred - c_S_true).cpu().numpy()
    im6 = ax6.pcolormesh(
        x_grid.cpu(), y_grid.cpu(), diff_S, shading="auto", cmap="seismic", vmin=-0.5, vmax=0.5
    )
    ax6.scatter(
        bh_x, bh_y, marker="^", s=200, c="white", edgecolors="black", linewidths=2, zorder=10
    )

    rmse_S = np.sqrt(np.mean(diff_S**2))
    ax6.set_title(
        f"(f) Difference (Predicted - Truth)\nRMSE = {rmse_S:.3f} km/s",
        fontsize=14,
        fontweight="bold",
    )
    ax6.set_xlabel("x (km)", fontsize=12)
    ax6.set_ylabel("y (km)", fontsize=12)
    ax6.set_aspect("equal")
    plt.colorbar(im6, ax=ax6, label="Difference (km/s)", fraction=0.046)

    # Overall title
    fig.suptitle(
        'The "Pinning Effect": Sparse Borehole Constraints Fail to Resolve Lateral Heterogeneity\n'
        "4 Boreholes (70 km spacing) Cannot Constrain Checkerboard Pattern (25 km blocks)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    # Add explanation text box
    explanation = (
        "Key Finding: Despite 504 depth-varying observations at 4 borehole locations,\n"
        "the predicted velocity field collapses to near-uniform (effective medium).\n"
        'Sparse spatial sampling (4 "pins") lacks lateral connectivity to resolve\n'
        "heterogeneity between stations. Nyquist sampling would require ~64 boreholes."
    )

    fig.text(
        0.5,
        0.01,
        explanation,
        ha="center",
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nPinning effect visualization saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize the pinning effect from sparse borehole constraints"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained borehole model checkpoint",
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
        help="Depth (km) at which to evaluate",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/pinning_effect_visualization.png",
        help="Output path for visualization",
    )
    parser.add_argument("--device", type=str, default=None, help="Device")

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
    print("PINNING EFFECT VISUALIZATION")
    print("=" * 70)

    # Load model and data
    print(f"\nLoading checkpoint: {args.checkpoint}")
    model, checkpoint = load_model(Path(args.checkpoint), device)

    print(f"Loading ground truth: {args.checkerboard_data}")
    c_P_true, c_S_true, x_grid, y_grid = load_ground_truth(Path(args.checkerboard_data), device)

    # Predict velocity field
    print(f"\nPredicting velocity field at z={args.depth:.3f} km...")
    c_P_pred, c_S_pred = predict_velocity_field(model, x_grid, y_grid, args.depth)

    # Borehole locations (from generate_synthetic_boreholes.py)
    borehole_locations = [
        (15.0, 15.0),
        (15.0, 85.0),
        (85.0, 15.0),
        (85.0, 85.0),
    ]

    # Statistics
    print("\nPredicted field statistics:")
    print(
        f"  P-wave: mean = {c_P_pred.mean().item():.4f} km/s, "
        f"std = {c_P_pred.std().item():.4f} km/s"
    )
    print(
        f"  S-wave: mean = {c_S_pred.mean().item():.4f} km/s, "
        f"std = {c_S_pred.std().item():.4f} km/s"
    )

    print("\nGround truth statistics:")
    print(
        f"  P-wave: mean = {c_P_true.mean().item():.4f} km/s, "
        f"std = {c_P_true.std().item():.4f} km/s"
    )
    print(
        f"  S-wave: mean = {c_S_true.mean().item():.4f} km/s, "
        f"std = {c_S_true.std().item():.4f} km/s"
    )

    # Create visualization
    print("\nCreating pinning effect visualization...")
    create_pinning_visualization(
        c_P_true,
        c_P_pred,
        c_S_true,
        c_S_pred,
        x_grid,
        y_grid,
        borehole_locations,
        Path(args.output),
    )

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

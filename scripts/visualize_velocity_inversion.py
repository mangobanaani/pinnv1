#!/usr/bin/env python
"""Visualize inverted velocity structure from trained Adaptive Inverse PINN."""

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
from matplotlib.colors import Normalize

from scripts.train_adaptive_inversion import DOMAIN_MAX, VelocityNN


def plot_velocity_map(vnn_model: VelocityNN, domain_max: float, n_spatial: int, output_path: str):
    """Generate and plot 2D c_P(x,y) and c_S(x,y) maps predicted by VNN."""

    x_grid = np.linspace(0, domain_max, n_spatial)
    y_grid = np.linspace(0, domain_max, n_spatial)
    X, Y = np.meshgrid(x_grid, y_grid)

    # Flatten for VNN inference
    xy_tensor = torch.tensor(
        np.hstack([X.flatten()[:, None], Y.flatten()[:, None]]), dtype=torch.float32
    )

    vnn_model.eval()
    with torch.no_grad():
        c_pred = vnn_model(xy_tensor).cpu().numpy()

    cP_2d = c_pred[:, 0].reshape(n_spatial, n_spatial)
    cS_2d = c_pred[:, 1].reshape(n_spatial, n_spatial)

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # P-wave velocity map
    norm_p = Normalize(vmin=cP_2d.min(), vmax=cP_2d.max())
    im1 = ax[0].imshow(
        cP_2d, extent=[0, domain_max, 0, domain_max], origin="lower", cmap="plasma", norm=norm_p
    )
    ax[0].set_title(r"Inverted P-Wave Velocity $c_P(x,y)$ (km/s)", fontsize=14)
    ax[0].set_xlabel("X (km)")
    ax[0].set_ylabel("Y (km)")
    fig.colorbar(im1, ax=ax[0], label="Velocity (km/s)")

    # S-wave velocity map
    norm_s = Normalize(vmin=cS_2d.min(), vmax=cS_2d.max())
    im2 = ax[1].imshow(
        cS_2d, extent=[0, domain_max, 0, domain_max], origin="lower", cmap="viridis", norm=norm_s
    )
    ax[1].set_title(r"Inverted S-Wave Velocity $c_S(x,y)$ (km/s)", fontsize=14)
    ax[1].set_xlabel("X (km)")
    ax[1].set_ylabel("Y (km)")
    fig.colorbar(im2, ax=ax[1], label="Velocity (km/s)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Generated inverted velocity maps: {output_path}")

    # Print statistics
    print("\nVelocity Statistics:")
    print(f"  c_P: min={cP_2d.min():.3f}, max={cP_2d.max():.3f}, mean={cP_2d.mean():.3f} km/s")
    print(f"  c_S: min={cS_2d.min():.3f}, max={cS_2d.max():.3f}, mean={cS_2d.mean():.3f} km/s")


def main():
    parser = argparse.ArgumentParser(description="Visualize Inverted Velocity Structure")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/pinn_inverse.pt",
        help="Path to trained checkpoint",
    )
    parser.add_argument("--n-spatial", type=int, default=100, help="Grid resolution for plotting")
    parser.add_argument(
        "--output",
        type=str,
        default="figures/inverted_velocity_map.png",
        help="Output figure path",
    )

    args = parser.parse_args()

    # Create output directory
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    # Initialize and load VNN
    velocity_nn = VelocityNN().to("cpu")
    velocity_nn.load_state_dict(checkpoint["vnn_state_dict"])

    print(f"Generating {args.n_spatial}x{args.n_spatial} velocity maps...")
    plot_velocity_map(velocity_nn, DOMAIN_MAX, args.n_spatial, args.output)


if __name__ == "__main__":
    main()

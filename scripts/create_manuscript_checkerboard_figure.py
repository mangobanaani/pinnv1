#!/usr/bin/env python
"""Create checkerboard figure for manuscript with panel labels.

Creates a 2x2 figure showing:
(a) Ground truth P-wave velocity
(b) Inverted P-wave velocity
(c) Ground truth S-wave velocity
(d) Inverted S-wave velocity
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import pearsonr

# Import VelocityNN to reconstruct inverted fields
from scripts.train_adaptive_inversion import VelocityNN

# Load ground truth from synthetic data
synth_data_path = ROOT / "data" / "synthetic" / "checkerboard.pt"
if not synth_data_path.exists():
    print(f"❌ Synthetic data not found: {synth_data_path}")
    sys.exit(1)

synth_data = torch.load(synth_data_path, weights_only=False)
c_P_true = synth_data["ground_truth_c_P"].cpu().numpy()
c_S_true = synth_data["ground_truth_c_S"].cpu().numpy()
x_grid = synth_data["x_grid"].cpu().numpy()
y_grid = synth_data["y_grid"].cpu().numpy()

# Load inverted model from ensemble baseline (use seed 0 as representative)
checkpoint_path = ROOT / "artifacts" / "ensemble_baseline" / "checkpoint_seed0.pt"
if not checkpoint_path.exists():
    print(f"❌ Checkpoint not found: {checkpoint_path}")
    sys.exit(1)

checkpoint = torch.load(checkpoint_path, weights_only=False)

# Reconstruct VNN to get inverted velocities
device = torch.device("cpu")
vnn = VelocityNN(hidden_dim=32, num_layers=3).to(device)
vnn.load_state_dict(checkpoint["vnn_state_dict"])
vnn.eval()

# Evaluate VNN on grid
with torch.no_grad():
    xy_grid = torch.stack([
        torch.from_numpy(x_grid).flatten(),
        torch.from_numpy(y_grid).flatten()
    ], dim=1).float().to(device)

    velocities = vnn(xy_grid)  # (N, 2) where columns are [c_P, c_S]
    c_P_inv = velocities[:, 0].reshape(x_grid.shape).cpu().numpy()
    c_S_inv = velocities[:, 1].reshape(x_grid.shape).cpu().numpy()

# Calculate metrics
corr_P, _ = pearsonr(c_P_true.flatten(), c_P_inv.flatten())
corr_S, _ = pearsonr(c_S_true.flatten(), c_S_inv.flatten())
rmse_P = np.sqrt(np.mean((c_P_true - c_P_inv)**2))
rmse_S = np.sqrt(np.mean((c_S_true - c_S_inv)**2))

# Create figure
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Panel (a): Ground truth P-wave
im_a = axes[0, 0].imshow(c_P_true, cmap="RdBu_r", origin="lower", extent=[0, 100, 0, 100])
axes[0, 0].set_xlabel("X (km)", fontsize=12)
axes[0, 0].set_ylabel("Y (km)", fontsize=12)
axes[0, 0].set_title("Ground Truth $c_P$\n(Block size: 25 km)", fontsize=13, fontweight="bold")
cbar_a = plt.colorbar(im_a, ax=axes[0, 0])
cbar_a.set_label("km/s", fontsize=11)
# Add panel label
axes[0, 0].text(0.02, 0.98, "(a)", transform=axes[0, 0].transAxes,
                fontsize=16, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=1.5))

# Panel (b): Inverted P-wave
im_b = axes[0, 1].imshow(c_P_inv, cmap="RdBu_r", origin="lower", extent=[0, 100, 0, 100])
axes[0, 1].set_xlabel("X (km)", fontsize=12)
axes[0, 1].set_ylabel("Y (km)", fontsize=12)
axes[0, 1].set_title(f"Inverted $c_P$\n(Corr={corr_P:.3f}, RMSE={rmse_P:.3f} km/s)",
                     fontsize=13, fontweight="bold")
cbar_b = plt.colorbar(im_b, ax=axes[0, 1])
cbar_b.set_label("km/s", fontsize=11)
# Add panel label
axes[0, 1].text(0.02, 0.98, "(b)", transform=axes[0, 1].transAxes,
                fontsize=16, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=1.5))

# Panel (c): Ground truth S-wave
im_c = axes[1, 0].imshow(c_S_true, cmap="RdBu_r", origin="lower", extent=[0, 100, 0, 100])
axes[1, 0].set_xlabel("X (km)", fontsize=12)
axes[1, 0].set_ylabel("Y (km)", fontsize=12)
axes[1, 0].set_title("Ground Truth $c_S$", fontsize=13, fontweight="bold")
cbar_c = plt.colorbar(im_c, ax=axes[1, 0])
cbar_c.set_label("km/s", fontsize=11)
# Add panel label
axes[1, 0].text(0.02, 0.98, "(c)", transform=axes[1, 0].transAxes,
                fontsize=16, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=1.5))

# Panel (d): Inverted S-wave
im_d = axes[1, 1].imshow(c_S_inv, cmap="RdBu_r", origin="lower", extent=[0, 100, 0, 100])
axes[1, 1].set_xlabel("X (km)", fontsize=12)
axes[1, 1].set_ylabel("Y (km)", fontsize=12)
axes[1, 1].set_title(f"Inverted $c_S$\n(Corr={corr_S:.3f}, RMSE={rmse_S:.3f} km/s)",
                     fontsize=13, fontweight="bold")
cbar_d = plt.colorbar(im_d, ax=axes[1, 1])
cbar_d.set_label("km/s", fontsize=11)
# Add panel label
axes[1, 1].text(0.02, 0.98, "(d)", transform=axes[1, 1].transAxes,
                fontsize=16, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=1.5))

plt.tight_layout()

# Save to artifacts
output_path = ROOT / "artifacts" / "checkerboard_combined_figure.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"✓ Saved: {output_path}")

# Also copy to figures directory for manuscript
figures_path = ROOT / "figures" / "checkerboard_combined_figure.png"
import shutil

shutil.copy(output_path, figures_path)
print(f"✓ Copied to: {figures_path}")

plt.close()

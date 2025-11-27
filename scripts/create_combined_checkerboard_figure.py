#!/usr/bin/env python
"""Create combined checkerboard figure for manuscript."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.image import imread

# Load images
artifacts = Path("artifacts")
sizes = ["10km", "25km", "40km"]
correlations = [0.010, 0.008, -0.040]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for i, (size, corr) in enumerate(zip(sizes, correlations)):
    img_path = artifacts / f"checkerboard_{size}_comparison.png"

    if img_path.exists():
        img = imread(img_path)
        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(
            f"{size} blocks\nCorrelation: r = {corr:.3f}",
            fontsize=14,
            fontweight="bold",
        )
    else:
        axes[i].text(0.5, 0.5, f"Missing:\n{img_path}", ha="center", va="center", fontsize=12)
        axes[i].axis("off")

fig.suptitle(
    "Checkerboard Resolution Tests: Surface Displacement Data Alone Cannot Resolve Heterogeneity",
    fontsize=16,
    fontweight="bold",
    y=0.98,
)

plt.tight_layout()
output_path = artifacts / "checkerboard_combined_figure.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"✓ Saved: {output_path}")

# Also create a version for presentations (higher contrast)
fig.patch.set_facecolor("white")
output_path_pres = artifacts / "checkerboard_combined_figure_presentation.png"
plt.savefig(output_path_pres, dpi=150, bbox_inches="tight", facecolor="white")
print(f"✓ Saved: {output_path_pres}")

plt.close()

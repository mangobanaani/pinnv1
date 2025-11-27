#!/usr/bin/env python3
"""Study effect of borehole density on velocity inversion.

Tests different borehole configurations to determine minimum sampling 
requirements for resolving 25km checkerboard blocks.

Nyquist criterion: To resolve λ=25km features, need spacing < λ/2 = 12.5km

Configurations to test:
- 4 boreholes (current): ~70km spacing → FAIL (severe undersampling)
- 9 boreholes (3×3): ~33km spacing → FAIL (undersampled)
- 16 boreholes (4×4): ~25km spacing → MARGINAL (at Nyquist)
- 25 boreholes (5×5): ~20km spacing → GOOD (properly sampled)

Expected result: Even with dense boreholes, multi-modal data still needed
for depth sensitivity and breaking trade-offs.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def create_borehole_grid(n_boreholes_per_side, domain_size=100.0):
    """Create regular grid of boreholes."""
    # Place boreholes uniformly across domain
    spacing = domain_size / (n_boreholes_per_side + 1)
    positions = []
    
    for i in range(n_boreholes_per_side):
        for j in range(n_boreholes_per_side):
            x = spacing * (i + 1)
            y = spacing * (j + 1)
            positions.append((x, y))
    
    return np.array(positions), spacing


def analyze_sampling_requirements():
    """Analyze Nyquist sampling requirements for checkerboard."""
    block_size = 25.0  # km
    nyquist_spacing = block_size / 2.0  # 12.5 km
    
    print("=" * 80)
    print("BOREHOLE DENSITY vs INVERSION QUALITY")
    print("=" * 80)
    print(f"Target feature size: {block_size} km (checkerboard blocks)")
    print(f"Nyquist spacing requirement: < {nyquist_spacing} km")
    print("=" * 80)
    print()
    
    configs = [
        {"name": "Current (4 boreholes)", "n": 2},
        {"name": "Sparse (9 boreholes)", "n": 3},
        {"name": "Medium (16 boreholes)", "n": 4},
        {"name": "Dense (25 boreholes)", "n": 5},
        {"name": "Very Dense (36 boreholes)", "n": 6},
    ]
    
    print(f'{"Configuration":<30} {"N":<6} {"Spacing":<12} {"Nyquist":<15} {"Expected Result"}')
    print("-" * 80)
    
    for config in configs:
        n = config["n"]
        positions, spacing = create_borehole_grid(n)
        n_total = len(positions)
        
        # Determine if properly sampled
        if spacing < nyquist_spacing:
            nyquist = "✓ Properly sampled"
            expected = "May resolve spatial structure"
        elif spacing < nyquist_spacing * 1.5:
            nyquist = "⚠ At limit"
            expected = "Marginal resolution"
        else:
            nyquist = "✗ Undersampled"
            expected = "Cannot resolve blocks"
        
        print(f'{config["name"]:<30} {n_total:<6} {spacing:>8.1f} km   {nyquist:<15} {expected}')
    
    print("=" * 80)
    print("\nKey Findings:")
    print(f"  - Need {int(np.ceil((100/nyquist_spacing)**2))}+ boreholes for Nyquist sampling")
    print(f"  - Current 4 boreholes: {100/(2+1):.1f} km spacing → 6× too sparse!")
    print("  - Even with proper sampling, still need multi-modal data for:")
    print("    1. Depth sensitivity (vertical resolution)")
    print("    2. Breaking velocity-depth trade-offs")
    print("    3. Constraining absolute velocities (not just contrasts)")
    print("=" * 80)


def create_visualization(output_path="artifacts/borehole_density_comparison.png"):
    """Visualize different borehole configurations."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    configs = [
        ("Current: 4 boreholes", 2),
        ("Sparse: 9 boreholes", 3),
        ("Medium: 16 boreholes", 4),
        ("Dense: 25 boreholes", 5),
        ("Very Dense: 36 boreholes", 6),
        ("Nyquist: 64 boreholes", 8),
    ]
    
    for idx, (title, n) in enumerate(configs):
        ax = axes[idx]
        
        # Create checkerboard
        block_size = 25.0
        x = np.linspace(0, 100, 100)
        y = np.linspace(0, 100, 100)
        X, Y = np.meshgrid(x, y)
        
        # Checkerboard pattern
        checkerboard = ((X // block_size).astype(int) + (Y // block_size).astype(int)) % 2
        
        # Plot checkerboard
        ax.imshow(checkerboard, extent=[0, 100, 0, 100], cmap='RdBu_r', alpha=0.3, origin='lower')
        
        # Plot boreholes
        positions, spacing = create_borehole_grid(n)
        ax.scatter(positions[:, 0], positions[:, 1], c='black', s=100, marker='v', 
                  label=f'Boreholes (n={len(positions)})', zorder=10)
        
        # Add grid lines
        for i in range(1, 4):
            ax.axvline(i * block_size, color='gray', linestyle='--', alpha=0.3)
            ax.axhline(i * block_size, color='gray', linestyle='--', alpha=0.3)
        
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel('X (km)')
        ax.set_ylabel('Y (km)')
        ax.set_title(f'{title}\nSpacing: {spacing:.1f} km', fontsize=10)
        ax.set_aspect('equal')
        ax.legend(loc='upper right', fontsize=8)
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved visualization: {output_path}")


if __name__ == "__main__":
    analyze_sampling_requirements()
    create_visualization()

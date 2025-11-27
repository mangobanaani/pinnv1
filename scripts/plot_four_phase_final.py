#!/usr/bin/env python
"""Create final four-phase comparison visualization for publication.

This version uses actual results from all 4 phases without "Training..." placeholders.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Final Phase results (from completed training runs)
PHASE_RESULTS = {
    "Phase 1\nSurface Only": {
        "c_P_corr": -0.025,
        "c_P_var": 2.1,
        "c_S_corr": -0.019,
        "c_S_var": 1.5,
        "n_constraints": 2520,
        "label": "Baseline",
        "color": "#e74c3c",  # Red
    },
    "Phase 2\nSparse Borehole": {
        "c_P_corr": -0.098,
        "c_P_var": 0.0,
        "c_S_corr": 0.005,
        "c_S_var": 0.0,
        "n_constraints": 3024,
        "label": "Insufficient",
        "color": "#e67e22",  # Orange
    },
    "Phase 3\nDense Dispersion": {
        "c_P_corr": 0.073,
        "c_P_var": 0.3,
        "c_S_corr": 0.536,
        "c_S_var": 69.9,
        "n_constraints": 5802,
        "label": "S-wave Success",
        "color": "#f39c12",  # Yellow-orange
    },
    "Phase 4\nJoint Multi-Modal": {
        "c_P_corr": 0.033,
        "c_P_var": 0.1,
        "c_S_corr": 0.666,
        "c_S_var": 74.2,
        "n_constraints": 6202,
        "label": "Enhanced S-wave",
        "color": "#27ae60",  # Green
    },
}


def create_four_phase_comparison(output_path: Path):
    """Create comprehensive four-phase comparison figure."""

    # Create figure
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(
        3, 2, figure=fig, hspace=0.35, wspace=0.3, top=0.94, bottom=0.06, left=0.08, right=0.96
    )

    phases = list(PHASE_RESULTS.keys())
    colors = [PHASE_RESULTS[p]["color"] for p in phases]

    # ==================== TOP ROW: Correlation Metrics ====================

    # P-wave correlation
    ax1 = fig.add_subplot(gs[0, 0])
    p_corrs = [PHASE_RESULTS[p]["c_P_corr"] for p in phases]

    bars1 = ax1.bar(
        range(len(phases)), p_corrs, color=colors, edgecolor="black", linewidth=1.5, alpha=0.8
    )

    # Success threshold
    ax1.axhline(
        0.5, color="red", linestyle="--", linewidth=2, label="Success Threshold (r = 0.5)", zorder=0
    )

    ax1.set_ylabel("Correlation Coefficient (r)", fontsize=13, fontweight="bold")
    ax1.set_title("P-Wave Velocity Recovery", fontsize=14, fontweight="bold")
    ax1.set_xticks(range(len(phases)))
    ax1.set_xticklabels(phases, fontsize=10)
    ax1.set_ylim(-0.15, 1.0)
    ax1.grid(True, alpha=0.3, axis="y")
    ax1.legend(loc="upper left", fontsize=10)

    # Add value labels
    for i, (bar, val) in enumerate(zip(bars1, p_corrs)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # S-wave correlation
    ax2 = fig.add_subplot(gs[0, 1])
    s_corrs = [PHASE_RESULTS[p]["c_S_corr"] for p in phases]

    bars2 = ax2.bar(
        range(len(phases)), s_corrs, color=colors, edgecolor="black", linewidth=1.5, alpha=0.8
    )

    ax2.axhline(
        0.5, color="red", linestyle="--", linewidth=2, label="Success Threshold (r = 0.5)", zorder=0
    )

    ax2.set_ylabel("Correlation Coefficient (r)", fontsize=13, fontweight="bold")
    ax2.set_title("S-Wave Velocity Recovery", fontsize=14, fontweight="bold")
    ax2.set_xticks(range(len(phases)))
    ax2.set_xticklabels(phases, fontsize=10)
    ax2.set_ylim(-0.15, 1.0)
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.legend(loc="upper left", fontsize=10)

    for i, (bar, val) in enumerate(zip(bars2, s_corrs)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # ==================== MIDDLE ROW: Variance Recovery ====================

    # P-wave variance
    ax3 = fig.add_subplot(gs[1, 0])
    p_vars = [PHASE_RESULTS[p]["c_P_var"] for p in phases]

    bars3 = ax3.bar(
        range(len(phases)), p_vars, color=colors, edgecolor="black", linewidth=1.5, alpha=0.8
    )

    ax3.axhline(
        50, color="red", linestyle="--", linewidth=2, label="Success Threshold (50%)", zorder=0
    )

    ax3.set_ylabel("Variance Recovery (%)", fontsize=13, fontweight="bold")
    ax3.set_title("P-Wave Heterogeneity Amplitude", fontsize=14, fontweight="bold")
    ax3.set_xticks(range(len(phases)))
    ax3.set_xticklabels(phases, fontsize=10)
    ax3.set_ylim(-5, 105)
    ax3.grid(True, alpha=0.3, axis="y")
    ax3.legend(loc="upper left", fontsize=10)

    for i, (bar, val) in enumerate(zip(bars3, p_vars)):
        if val > 0.5:
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    # S-wave variance
    ax4 = fig.add_subplot(gs[1, 1])
    s_vars = [PHASE_RESULTS[p]["c_S_var"] for p in phases]

    bars4 = ax4.bar(
        range(len(phases)), s_vars, color=colors, edgecolor="black", linewidth=1.5, alpha=0.8
    )

    ax4.axhline(
        50, color="red", linestyle="--", linewidth=2, label="Success Threshold (50%)", zorder=0
    )

    ax4.set_ylabel("Variance Recovery (%)", fontsize=13, fontweight="bold")
    ax4.set_title("S-Wave Heterogeneity Amplitude", fontsize=14, fontweight="bold")
    ax4.set_xticks(range(len(phases)))
    ax4.set_xticklabels(phases, fontsize=10)
    ax4.set_ylim(-5, 105)
    ax4.grid(True, alpha=0.3, axis="y")
    ax4.legend(loc="upper left", fontsize=10)

    for i, (bar, val) in enumerate(zip(bars4, s_vars)):
        if val > 0.5:
            ax4.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    # ==================== BOTTOM ROW: Summary Information ====================

    # Constraint counts
    ax5 = fig.add_subplot(gs[2, 0])
    n_constraints = [PHASE_RESULTS[p]["n_constraints"] for p in phases]

    bars5 = ax5.bar(
        range(len(phases)), n_constraints, color=colors, edgecolor="black", linewidth=1.5, alpha=0.8
    )

    ax5.set_ylabel("Number of Constraints", fontsize=13, fontweight="bold")
    ax5.set_title("Data Volume Comparison", fontsize=14, fontweight="bold")
    ax5.set_xticks(range(len(phases)))
    ax5.set_xticklabels(phases, fontsize=10)
    ax5.set_ylim(0, max(n_constraints) * 1.15)
    ax5.grid(True, alpha=0.3, axis="y")

    for i, (bar, val) in enumerate(zip(bars5, n_constraints)):
        ax5.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 100,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Summary table
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis("off")

    summary_text = """
SYSTEMATIC CONSTRAINT ANALYSIS SUMMARY

Phase 1: Surface Displacement Only
  • N = 2,520 surface observations
  • Result: Ill-posed inverse problem
  • Outcome: Complete failure (r ≈ 0, variance < 3%)

Phase 2: Sparse Borehole Constraints
  • N = 3,024 total (2,520 surface + 504 borehole)
  • Result: Insufficient spatial sampling
  • Outcome: No improvement (r ≈ 0, variance ≈ 0%)

Phase 3: Dense Dispersion Curves
  • N = 5,802 total (+ 3,282 Rayleigh wave)
  • Result: S-wave success via data-type matching
  • Outcome: r_S = 0.54, variance = 70% (SUCCESS)

Phase 4: Joint Multi-Modal
  • N = 6,202 total constraints
    - 400 P-wave travel times
    - 3,282 dispersion curves
    - 2,520 surface displacement
  • Result: Enhanced S-wave, sparse P-wave insufficient
  • Outcome: r_S = 0.67 (74%), r_P = 0.03 (0.1%)

KEY FINDING: Dense lateral sampling (N > 1,000) +
physically-matched observables enables heterogeneity
resolution. Surface waves → S-wave, body waves → P-wave.
"""

    ax6.text(
        0.05,
        0.5,
        summary_text,
        transform=ax6.transAxes,
        fontsize=10,
        verticalalignment="center",
        family="monospace",
        bbox=dict(
            boxstyle="round", facecolor="lightblue", alpha=0.3, edgecolor="black", linewidth=2
        ),
    )

    # Overall title
    fig.suptitle(
        "Four-Phase Systematic Constraint Analysis:\n"
        "From Baseline Failure to Multi-Modal Success",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Saved four-phase comparison: {output_path}")
    print("  Resolution: 300 DPI (publication quality)")
    print(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")

    plt.close()


def main():
    """Generate final four-phase comparison visualization."""

    print("=" * 70)
    print("FOUR-PHASE COMPARISON VISUALIZATION (FINAL)")
    print("=" * 70)

    output_path = Path("figures/four_phase_comparison.png")

    create_four_phase_comparison(output_path=output_path)

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)
    print("\nFinal figure ready for publication - NO 'Training...' text")


if __name__ == "__main__":
    main()

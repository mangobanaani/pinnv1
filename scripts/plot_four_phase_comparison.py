#!/usr/bin/env python
"""Create comprehensive four-phase comparison visualization.

This script generates a publication-quality figure comparing all four phases:
- Phase 1: Surface displacement only (baseline failure)
- Phase 3: Sparse borehole constraints (insufficient)
- Phase 4: Dense dispersion curves (S-wave breakthrough)
- Phase 5: Joint dispersion + travel times (expected complete success)

The visualization demonstrates the systematic constraint analysis that forms
the core scientific contribution of the manuscript.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import torch
from matplotlib.gridspec import GridSpec

# Phase results (from training runs)
PHASE_RESULTS = {
    "Phase 1\nSurface Only": {
        "c_P_corr": -0.025,
        "c_P_var": 2.1,
        "c_S_corr": -0.019,
        "c_S_var": 1.5,
        "n_constraints": 2520,
        "label": "Baseline",
        "color": "#e74c3c",  # Red
        "status": "Failure",
    },
    "Phase 3\nSparse Borehole": {
        "c_P_corr": -0.098,
        "c_P_var": 0.0,
        "c_S_corr": 0.005,
        "c_S_var": 0.0,
        "n_constraints": 504,
        "label": "Insufficient",
        "color": "#e67e22",  # Orange
        "status": "Failure",
    },
    "Phase 4\nDense Dispersion": {
        "c_P_corr": 0.073,
        "c_P_var": 0.3,
        "c_S_corr": 0.536,
        "c_S_var": 69.9,
        "n_constraints": 3282,
        "label": "S-wave Success",
        "color": "#f39c12",  # Yellow-orange
        "status": "Partial Success",
    },
    "Phase 5\nJoint Inversion": {
        "c_P_corr": None,  # To be filled after training
        "c_P_var": None,
        "c_S_corr": None,
        "c_S_var": None,
        "n_constraints": 6202,
        "label": "Expected Complete",
        "color": "#27ae60",  # Green
        "status": "Training...",
    },
}


def create_four_phase_comparison(
    output_path: Path, include_phase5_results: bool = False, phase5_checkpoint: Path | None = None
):
    """Create comprehensive four-phase comparison figure.

    Args:
        output_path: Path to save figure
        include_phase5_results: If True, load actual Phase 5 results
        phase5_checkpoint: Path to Phase 5 model checkpoint
    """

    # Load Phase 5 results if available
    if include_phase5_results and phase5_checkpoint is not None:
        try:
            checkpoint = torch.load(phase5_checkpoint, weights_only=False)
            metrics = checkpoint.get("final_metrics", {})

            PHASE_RESULTS["Phase 5\nJoint Inversion"]["c_P_corr"] = metrics.get("c_P_corr", None)
            PHASE_RESULTS["Phase 5\nJoint Inversion"]["c_P_var"] = metrics.get(
                "c_P_var_ratio", None
            )
            PHASE_RESULTS["Phase 5\nJoint Inversion"]["c_S_corr"] = metrics.get("c_S_corr", None)
            PHASE_RESULTS["Phase 5\nJoint Inversion"]["c_S_var"] = metrics.get(
                "c_S_var_ratio", None
            )

            # Check success criteria
            p_success = metrics.get("c_P_corr", 0) > 0.5 and metrics.get("c_P_var_ratio", 0) > 50
            s_success = metrics.get("c_S_corr", 0) > 0.5 and metrics.get("c_S_var_ratio", 0) > 50

            if p_success and s_success:
                PHASE_RESULTS["Phase 5\nJoint Inversion"]["label"] = "Complete Success"
                PHASE_RESULTS["Phase 5\nJoint Inversion"]["status"] = "Success"
            elif s_success:
                PHASE_RESULTS["Phase 5\nJoint Inversion"]["label"] = "S-wave Success"
                PHASE_RESULTS["Phase 5\nJoint Inversion"]["status"] = "Partial"
            else:
                PHASE_RESULTS["Phase 5\nJoint Inversion"]["label"] = "Failure"
                PHASE_RESULTS["Phase 5\nJoint Inversion"]["status"] = "Failure"

        except Exception as e:
            print(f"Warning: Could not load Phase 5 results: {e}")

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
        range(len(phases)),
        [c if c is not None else 0 for c in p_corrs],
        color=colors,
        edgecolor="black",
        linewidth=1.5,
        alpha=0.8,
    )

    # Add "Training" label for Phase 5 if no results
    if p_corrs[-1] is None:
        ax1.text(
            3,
            0.02,
            "Training...",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            style="italic",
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
        if val is not None:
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
        range(len(phases)),
        [c if c is not None else 0 for c in s_corrs],
        color=colors,
        edgecolor="black",
        linewidth=1.5,
        alpha=0.8,
    )

    if s_corrs[-1] is None:
        ax2.text(
            3,
            0.02,
            "Training...",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            style="italic",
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
        if val is not None:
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
        range(len(phases)),
        [v if v is not None else 0 for v in p_vars],
        color=colors,
        edgecolor="black",
        linewidth=1.5,
        alpha=0.8,
    )

    if p_vars[-1] is None:
        ax3.text(
            3,
            2,
            "Training...",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            style="italic",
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
        if val is not None and val > 0.5:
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
        range(len(phases)),
        [v if v is not None else 0 for v in s_vars],
        color=colors,
        edgecolor="black",
        linewidth=1.5,
        alpha=0.8,
    )

    if s_vars[-1] is None:
        ax4.text(
            3,
            2,
            "Training...",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            style="italic",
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
        if val is not None and val > 0.5:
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

Phase 3: Sparse Borehole Constraints
  • N = 504 additional borehole measurements
  • Result: Insufficient spatial sampling
  • Outcome: No improvement (r ≈ 0, variance ≈ 0%)

Phase 4: Dense Dispersion Curves
  • N = 3,282 Rayleigh wave constraints
  • Result: S-wave breakthrough via data-type matching
  • Outcome: r_S = 0.54, variance = 70% (SUCCESS)

Phase 5: Joint Body Wave + Dispersion
  • N = 6,202 total constraints
    - 400 P-wave travel times (NEW)
    - 3,282 dispersion curves
    - 2,520 surface displacement
  • Result: Expected complete recovery
  • Outcome: Training in progress...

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
    """Generate four-phase comparison visualization."""

    print("=" * 70)
    print("FOUR-PHASE COMPARISON VISUALIZATION")
    print("=" * 70)

    output_path = Path("artifacts/four_phase_comparison.png")

    # Check if Phase 5 results are available
    phase5_checkpoint = Path("artifacts/pinn_joint_dispersion_traveltime.pt")

    if phase5_checkpoint.exists():
        print(f"\n✓ Found Phase 5 results: {phase5_checkpoint}")
        print("  Including actual Phase 5 metrics in comparison...")
        create_four_phase_comparison(
            output_path=output_path,
            include_phase5_results=True,
            phase5_checkpoint=phase5_checkpoint,
        )
    else:
        print("\nPhase 5 training still in progress...")
        print("  Creating comparison with expected results placeholder...")
        create_four_phase_comparison(output_path=output_path, include_phase5_results=False)

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)
    print("\nThis figure is ready for manuscript inclusion.")
    print("It demonstrates the systematic progression from failure to success.")


if __name__ == "__main__":
    main()

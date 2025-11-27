#!/usr/bin/env python
"""Run ablation study for λ_data hyperparameter.

Tests three values: 1,000, 10,000, and 100,000 to quantify
amplitude preservation vs physics constraint trade-off.
"""

from __future__ import annotations

from pathlib import Path

# Lambda values to test
LAMBDA_VALUES = [1_000, 10_000, 100_000]

# Reduced epochs for quick ablation
EPOCHS = 500  # Reduced from 1000 for faster ablation


def run_ablation():
    """Run ablation study for different lambda_data values."""

    print("=" * 60)
    print("ABLATION STUDY: λ_data hyperparameter")
    print("=" * 60)
    print(f"Testing values: {LAMBDA_VALUES}")
    print(f"Epochs per run: {EPOCHS}")
    print(f"Total runtime estimate: ~{len(LAMBDA_VALUES) * 5} minutes")
    print("=" * 60)

    results_dir = Path("artifacts/ablation_lambda_data")
    results_dir.mkdir(parents=True, exist_ok=True)

    for lambda_val in LAMBDA_VALUES:
        print(f"\n{'='*60}")
        print(f"Running with λ_data = {lambda_val:,}")
        print(f"{'='*60}\n")

        # Create modified training script for this lambda value
        checkpoint_path = results_dir / f"pinn_lambda_{lambda_val}.pt"

        # Note: We'll need to modify the script to accept lambda_data as parameter
        # For now, let's create a summary of what needs to be done
        print(f"Would save checkpoint to: {checkpoint_path}")
        print(f"Configuration: λ_data={lambda_val}, epochs={EPOCHS}")
        print()

    print("\n" + "=" * 60)
    print("ABLATION STUDY: Instructions")
    print("=" * 60)
    print(
        """
To run this ablation study, you need to:

1. Modify train_mindanao_amplitude_fixed.py to accept --lambda-data argument:

   parser.add_argument(
       "--lambda-data",
       type=float,
       default=1000.0,
       help="Data loss weight"
   )

   Then use: LAMBDA_DATA = args.lambda_data

2. Run the three experiments:

   python scripts/train_mindanao_amplitude_fixed.py --lambda-data 1000 \\
       --checkpoint artifacts/ablation_lambda_data/pinn_lambda_1000.pt

   python scripts/train_mindanao_amplitude_fixed.py --lambda-data 10000 \\
       --checkpoint artifacts/ablation_lambda_data/pinn_lambda_10000.pt

   python scripts/train_mindanao_amplitude_fixed.py --lambda-data 100000 \\
       --checkpoint artifacts/ablation_lambda_data/pinn_lambda_100000.pt

3. Analyze results:
   - Compare amplitude decay at 90 km
   - Compare PDE residual magnitudes
   - Compare data loss values
   - Create summary table for paper

Estimated time: ~15-20 minutes total (5-7 min per run with 500 epochs)
"""
    )


if __name__ == "__main__":
    run_ablation()

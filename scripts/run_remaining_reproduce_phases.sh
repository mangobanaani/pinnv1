#!/bin/bash
# Run remaining reproduce phases with fixed Phase 2
# Runs autonomously for 6+ hours

set -e  # Exit on error

BASEDIR="/Users/pekka/Documents/pinn/warning"
cd "$BASEDIR"

echo "=================================================================================================="
echo "RUNNING REMAINING REPRODUCE PHASES"
echo "Started: $(date)"
echo "=================================================================================================="

# Activate virtual environment
source .venv/bin/activate

# Phase 3: Dispersion Curves
echo ""
echo "==================================================================================================  "
echo "PHASE 3: Dispersion Curve Constraints"
echo "=================================================================================================="
python scripts/train_pinn_dispersion.py \
    --checkerboard-data data/synthetic/checkerboard.pt \
    --dispersion-data data/synthetic/dispersion_curves.pt \
    --epochs 5000 \
    --gamma 0.01 \
    --lambda-data 100000.0 \
    --checkpoint artifacts/pinn_phase3.pt \
    2>&1 | tee artifacts/phase3_dispersion.log

echo "Phase 3 complete: $(date)"

# Phase 4: Joint Inversion
echo ""
echo "=================================================================================================="
echo "PHASE 4: Joint Inversion (Dispersion + Travel Times)"
echo "=================================================================================================="
python scripts/train_pinn_joint.py \
    --checkerboard-data data/synthetic/checkerboard.pt \
    --dispersion-data data/synthetic/dispersion_curves.pt \
    --traveltime-data data/synthetic/pwave_travel_times.pt \
    --epochs 5000 \
    --lambda-data 100000.0 \
    --lambda-disp 500.0 \
    --lambda-tt 500.0 \
    --gamma 0.01 \
    --checkpoint artifacts/pinn_joint_full.pt \
    2>&1 | tee artifacts/phase4_joint.log

echo "Phase 4 complete: $(date)"

# Ensemble Baseline
echo ""
echo "=================================================================================================="
echo "ENSEMBLE BASELINE: Running N=50 ensemble for uncertainty quantification"
echo "=================================================================================================="
bash scripts/run_ensemble_baseline.sh 50 false 2>&1 | tee artifacts/ensemble_baseline.log || echo "Ensemble skipped (script may not exist)"

echo "Ensemble complete: $(date)"

# Generate Paper Figures
echo ""
echo "=================================================================================================="
echo "GENERATING PAPER FIGURES"
echo "=================================================================================================="

# Combined checkerboard figure
python scripts/create_combined_checkerboard_figure.py 2>&1 | tee artifacts/figures_combined.log || echo "Combined figure skipped"

# Ensemble convergence
python scripts/plot_ensemble_convergence.py 2>&1 | tee artifacts/figures_ensemble.log || echo "Ensemble figure skipped"

# Four-phase comparison
python scripts/plot_four_phase_comparison.py 2>&1 | tee artifacts/figures_comparison.log || echo "Comparison figure skipped"

echo "Figures complete: $(date)"

# Ablation Study Evaluation
echo ""
echo "=================================================================================================="
echo "ABLATION STUDY: Quantitative Evaluation"
echo "=================================================================================================="
python scripts/evaluate_all_phases.py 2>&1 | tee artifacts/ablation_evaluation.log || echo "Ablation evaluation skipped"

echo ""
echo "=================================================================================================="
echo "ALL PHASES COMPLETE"
echo "Finished: $(date)"
echo "=================================================================================================="
echo "Generated artifacts:"
ls -lh artifacts/pinn_phase*.pt artifacts/pinn_joint*.pt 2>/dev/null || true
echo ""
echo "Logs saved to artifacts/*_*.log"
echo "=================================================================================================="

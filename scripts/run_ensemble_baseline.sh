#!/bin/bash
#
# Run ensemble of baseline inversions with different random seeds
#
# This script launches N independent PINN training runs with different
# random initializations to enable uncertainty quantification.
#
# Usage:
#   bash scripts/run_ensemble_baseline.sh [N_ENSEMBLE] [PARALLEL]
#
# Arguments:
#   N_ENSEMBLE: Number of ensemble members (default: 10)
#   PARALLEL: Run in parallel? true/false (default: false)
#
# Example:
#   bash scripts/run_ensemble_baseline.sh 50 true  # 50 members, parallel
#   bash scripts/run_ensemble_baseline.sh 10 false # 10 members, serial
#

set -e  # Exit on error

# Configuration
N_ENSEMBLE=${1:-10}
PARALLEL=${2:-false}
DATA_PATH="data/synthetic/checkerboard.pt"
OUTPUT_DIR="artifacts/ensemble_baseline"
LOG_DIR="$OUTPUT_DIR/logs"

# Hyperparameters (matching Phase 1 baseline)
EPOCHS=5000
LAMBDA_DATA=1000.0
LAMBDA_PDE=1.0
LAMBDA_IC=10.0
LAMBDA_TV=1.0

# Create output directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

echo "======================================================================="
echo "ENSEMBLE TRAINING - BASELINE METHOD"
echo "======================================================================="
echo "Number of ensemble members: $N_ENSEMBLE"
echo "Data path: $DATA_PATH"
echo "Output directory: $OUTPUT_DIR"
echo "Parallel execution: $PARALLEL"
echo "Hyperparameters: epochs=$EPOCHS, λ_data=$LAMBDA_DATA"
echo "======================================================================="
echo ""

# Function to run single realization
run_single() {
    local seed=$1
    local output_file="$OUTPUT_DIR/results_seed${seed}.pt"
    local checkpoint_file="$OUTPUT_DIR/checkpoint_seed${seed}.pt"
    local log_file="$LOG_DIR/training_seed${seed}.log"

    echo "[Seed $seed] Starting training..."

    python scripts/test_checkerboard_inversion.py \
        --data-path "$DATA_PATH" \
        --epochs "$EPOCHS" \
        --lambda-data "$LAMBDA_DATA" \
        --lambda-pde "$LAMBDA_PDE" \
        --lambda-ic "$LAMBDA_IC" \
        --lambda-tv "$LAMBDA_TV" \
        --random-seed "$seed" \
        --checkpoint "$checkpoint_file" \
        --output-results "$output_file" \
        --output-figure "$OUTPUT_DIR/comparison_seed${seed}.png" \
        --log-interval 500 \
        > "$log_file" 2>&1

    if [ $? -eq 0 ]; then
        echo "[Seed $seed] ✓ Training complete"
    else
        echo "[Seed $seed] ✗ Training failed (check $log_file)"
        return 1
    fi
}

# Export function for parallel execution
export -f run_single
export OUTPUT_DIR LOG_DIR DATA_PATH EPOCHS LAMBDA_DATA LAMBDA_PDE LAMBDA_IC LAMBDA_TV

# Run ensemble
if [ "$PARALLEL" = "true" ]; then
    echo "Running $N_ENSEMBLE members in parallel..."
    echo "(Note: Requires sufficient GPU memory for parallel execution)"
    echo ""

    # Use GNU parallel if available, otherwise basic backgrounding
    if command -v parallel &> /dev/null; then
        seq 0 $((N_ENSEMBLE-1)) | parallel -j 4 run_single {}
    else
        echo "GNU parallel not found, using basic backgrounding (max 4 concurrent)"
        for seed in $(seq 0 $((N_ENSEMBLE-1))); do
            # Limit to 4 concurrent jobs
            while [ $(jobs -r | wc -l) -ge 4 ]; do
                sleep 5
            done
            run_single $seed &
        done
        wait  # Wait for all background jobs
    fi
else
    echo "Running $N_ENSEMBLE members serially..."
    echo "(This will take approximately $((N_ENSEMBLE * 2)) hours)"
    echo ""

    for seed in $(seq 0 $((N_ENSEMBLE-1))); do
        run_single $seed
    done
fi

echo ""
echo "======================================================================="
echo "ENSEMBLE TRAINING COMPLETE"
echo "======================================================================="
echo "Results saved to: $OUTPUT_DIR/results_seed*.pt"
echo "Logs saved to: $LOG_DIR/training_seed*.log"
echo ""
echo "Next steps:"
echo "  1. Analyze results: python scripts/analyze_ensemble.py --ensemble-dir $OUTPUT_DIR"
echo "  2. Check for failures: grep -l 'failed' $LOG_DIR/*.log"
echo "  3. Review convergence: python scripts/plot_ensemble_convergence.py"
echo "======================================================================="

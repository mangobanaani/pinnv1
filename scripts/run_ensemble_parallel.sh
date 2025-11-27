#!/bin/bash
#
# Run ensemble of baseline inversions in parallel with better control
#
# Usage:
#   bash scripts/run_ensemble_parallel.sh [N_ENSEMBLE] [MAX_PARALLEL]
#
# Arguments:
#   N_ENSEMBLE: Number of ensemble members (default: 50)
#   MAX_PARALLEL: Maximum parallel jobs (default: 8)
#
# Example:
#   bash scripts/run_ensemble_parallel.sh 50 8  # 50 members, 8 at a time
#

set -e

# Configuration
N_ENSEMBLE=${1:-50}
MAX_PARALLEL=${2:-2}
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
echo "PARALLEL ENSEMBLE TRAINING - BASELINE METHOD"
echo "======================================================================="
echo "Number of ensemble members: $N_ENSEMBLE"
echo "Maximum parallel jobs: $MAX_PARALLEL"
echo "Data path: $DATA_PATH"
echo "Output directory: $OUTPUT_DIR"
echo "Hyperparameters: epochs=$EPOCHS, λ_data=$LAMBDA_DATA"
echo "======================================================================="
echo ""

# Function to run single realization
run_single() {
    local seed=$1
    local output_file="$OUTPUT_DIR/results_seed${seed}.pt"
    local checkpoint_file="$OUTPUT_DIR/checkpoint_seed${seed}.pt"
    local log_file="$LOG_DIR/training_seed${seed}.log"

    # Skip if already completed
    if [ -f "$output_file" ]; then
        echo "[$(date '+%H:%M:%S')] [Seed $seed] ⊙ Already completed, skipping..."
        return 0
    fi

    echo "[$(date '+%H:%M:%S')] [Seed $seed] Starting training..."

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
        echo "[$(date '+%H:%M:%S')] [Seed $seed] ✓ Training complete"
    else
        echo "[$(date '+%H:%M:%S')] [Seed $seed] ✗ Training failed"
        return 1
    fi
}

# Export function and variables for parallel execution
export -f run_single
export OUTPUT_DIR LOG_DIR DATA_PATH EPOCHS LAMBDA_DATA LAMBDA_PDE LAMBDA_IC LAMBDA_TV

# Track timing
START_TIME=$(date +%s)

# Run ensemble with controlled parallelism
echo "Running $N_ENSEMBLE members with max $MAX_PARALLEL parallel jobs..."
echo "Started at: $(date)"
echo ""

# Use job control to limit parallel jobs
for seed in $(seq 0 $((N_ENSEMBLE-1))); do
    # Wait if at max parallel jobs
    while [ $(jobs -r | wc -l) -ge $MAX_PARALLEL ]; do
        sleep 1
    done

    # Launch job in background
    run_single $seed &
done

# Wait for all jobs to complete
echo ""
echo "All jobs launched. Waiting for completion..."
wait

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo "======================================================================="
echo "ENSEMBLE TRAINING COMPLETE"
echo "======================================================================="
echo "Total time: ${HOURS}h ${MINUTES}m"
echo "Results saved to: $OUTPUT_DIR/results_seed*.pt"
echo "Logs saved to: $LOG_DIR/training_seed*.log"
echo ""

# Count successes and failures
SUCCESS=$(ls $OUTPUT_DIR/results_seed*.pt 2>/dev/null | wc -l)
FAILED=$((N_ENSEMBLE - SUCCESS))

echo "Summary:"
echo "  Successful: $SUCCESS / $N_ENSEMBLE"
echo "  Failed: $FAILED / $N_ENSEMBLE"
echo ""

if [ $FAILED -gt 0 ]; then
    echo "Failed seeds:"
    for seed in $(seq 0 $((N_ENSEMBLE-1))); do
        if [ ! -f "$OUTPUT_DIR/results_seed${seed}.pt" ]; then
            echo "  - Seed $seed (check $LOG_DIR/training_seed${seed}.log)"
        fi
    done
    echo ""
fi

echo "Next steps:"
echo "  1. Analyze results: python scripts/analyze_ensemble.py --ensemble-dir $OUTPUT_DIR"
echo "  2. Check for failures: grep -l 'failed\\|error' $LOG_DIR/*.log"
echo "  3. Monitor progress: bash scripts/monitor_ensemble.sh"
echo "======================================================================="

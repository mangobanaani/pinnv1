#!/bin/bash
#
# Monitor ensemble training progress
#
# Usage:
#   bash scripts/monitor_ensemble.sh [ENSEMBLE_DIR]
#
# Arguments:
#   ENSEMBLE_DIR: Ensemble output directory (default: artifacts/ensemble_baseline)
#

ENSEMBLE_DIR=${1:-"artifacts/ensemble_baseline"}
LOG_DIR="$ENSEMBLE_DIR/logs"

if [ ! -d "$LOG_DIR" ]; then
    echo "Error: Log directory not found: $LOG_DIR"
    exit 1
fi

echo "======================================================================="
echo "ENSEMBLE TRAINING MONITOR"
echo "======================================================================="
echo "Ensemble directory: $ENSEMBLE_DIR"
echo "Log directory: $LOG_DIR"
echo ""

# Count total members
N_LOGS=$(ls $LOG_DIR/training_seed*.log 2>/dev/null | wc -l)
echo "Total members: $N_LOGS"

# Count completed
N_COMPLETE=$(grep -l "Training complete" $LOG_DIR/*.log 2>/dev/null | wc -l)
echo "Completed: $N_COMPLETE / $N_LOGS"

# Count failed
N_FAILED=$(grep -l "error\|failed" $LOG_DIR/*.log 2>/dev/null | wc -l)
echo "Failed: $N_FAILED / $N_LOGS"

# Count running
N_RUNNING=$((N_LOGS - N_COMPLETE - N_FAILED))
echo "Running: $N_RUNNING / $N_LOGS"

echo ""
echo "Progress: $N_COMPLETE / $N_LOGS ($(( N_COMPLETE * 100 / N_LOGS ))%)"
echo ""

# Show running jobs with epoch progress
echo "----------------------------------------------------------------------"
echo "Running Jobs:"
echo "----------------------------------------------------------------------"

for log in $(ls $LOG_DIR/training_seed*.log 2>/dev/null); do
    SEED=$(basename $log | sed 's/training_seed\([0-9]*\).log/\1/')

    # Check if complete
    if grep -q "Training complete" "$log"; then
        continue
    fi

    # Check if failed
    if grep -q "error\|failed" "$log"; then
        continue
    fi

    # Extract latest epoch
    LATEST=$(grep -E "Epoch [0-9]+/5000" "$log" | tail -1)

    if [ ! -z "$LATEST" ]; then
        EPOCH=$(echo "$LATEST" | grep -oE "Epoch [0-9]+" | grep -oE "[0-9]+")
        PERCENT=$(( EPOCH * 100 / 5000 ))
        echo "Seed $SEED: Epoch $EPOCH/5000 (${PERCENT}%)"
    else
        echo "Seed $SEED: Starting..."
    fi
done

echo ""
echo "----------------------------------------------------------------------"
echo "Recently Completed:"
echo "----------------------------------------------------------------------"

# Show last 5 completed
grep -l "Training complete" $LOG_DIR/*.log 2>/dev/null | tail -5 | while read log; do
    SEED=$(basename $log | sed 's/training_seed\([0-9]*\).log/\1/')
    COMPLETE_TIME=$(grep "Training complete" "$log" | tail -1)
    echo "Seed $SEED: $COMPLETE_TIME"
done

echo ""
echo "----------------------------------------------------------------------"
echo "Failed Jobs:"
echo "----------------------------------------------------------------------"

# Show failed jobs
grep -l "error\|failed" $LOG_DIR/*.log 2>/dev/null | while read log; do
    SEED=$(basename $log | sed 's/training_seed\([0-9]*\).log/\1/')
    ERROR=$(grep -E "error|failed" "$log" | tail -1 | cut -c1-70)
    echo "Seed $SEED: $ERROR..."
done

if [ $N_FAILED -eq 0 ]; then
    echo "No failed jobs"
fi

echo ""
echo "======================================================================="
echo "Press Ctrl+C to exit. Run with 'watch' for auto-refresh:"
echo "  watch -n 10 bash scripts/monitor_ensemble.sh"
echo "======================================================================="

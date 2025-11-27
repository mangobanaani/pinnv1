#!/bin/bash
# Monitor and pause ensemble after current batch completes

ENSEMBLE_DIR="artifacts/ensemble_baseline"
INITIAL_COUNT=$(ls $ENSEMBLE_DIR/results_seed*.pt 2>/dev/null | wc -l | xargs)

echo "Initial completed seeds: $INITIAL_COUNT"
echo "Waiting for batch completion..."

while true; do
    CURRENT_COUNT=$(ls $ENSEMBLE_DIR/results_seed*.pt 2>/dev/null | wc -l | xargs)
    RUNNING=$(ps aux | grep "test_checkerboard_inversion.py" | grep -v grep | wc -l | xargs)

    echo "[$(date '+%H:%M:%S')] Completed: $CURRENT_COUNT/50, Running: $RUNNING"

    # Check if batch completed (count increased and no processes running)
    if [ $CURRENT_COUNT -gt $INITIAL_COUNT ] && [ $RUNNING -eq 0 ]; then
        echo "Batch complete! Completed: $CURRENT_COUNT seeds"
        echo "Killing ensemble script to prevent next batch..."

        # Kill the parent ensemble script
        pkill -f "run_ensemble_parallel.sh"

        echo "Ensemble paused. Resume with: bash scripts/run_ensemble_parallel.sh 50 8"
        exit 0
    fi

    sleep 10
done

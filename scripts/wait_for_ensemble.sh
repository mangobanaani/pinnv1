#!/bin/bash
#
# Wait for ensemble to reach specific completion percentage
#
# Usage:
#   bash scripts/wait_for_ensemble.sh [TARGET_N] [ENSEMBLE_DIR]
#

TARGET_N=${1:-50}
ENSEMBLE_DIR=${2:-"artifacts/ensemble_baseline"}

echo "Waiting for $TARGET_N ensemble members to complete in $ENSEMBLE_DIR"
echo "Started: $(date)"
echo ""

CHECK_COUNT=0
LAST_N=0

while true; do
    # Count completed members
    N_COMPLETE=$(ls $ENSEMBLE_DIR/results_seed*.pt 2>/dev/null | wc -l | tr -d ' ')

    # Report if changed
    if [ $N_COMPLETE -gt $LAST_N ]; then
        TIMESTAMP=$(date '+%H:%M:%S')
        PERCENT=$(( N_COMPLETE * 100 / TARGET_N ))
        echo "[$TIMESTAMP] Progress: $N_COMPLETE/$TARGET_N ($PERCENT%) [+$(($N_COMPLETE - $LAST_N)) new]"
        LAST_N=$N_COMPLETE

        # Quick preview every 10 members
        if [ $(( N_COMPLETE % 10 )) -eq 0 ] && [ $N_COMPLETE -ge 10 ]; then
            echo "  Quick stats preview:"
            python scripts/preview_ensemble.py --ensemble-dir "$ENSEMBLE_DIR" 2>&1 | \
                grep -E "P-wave Correlation|Variance Ratio" | head -2 | sed 's/^/    /'
            echo ""
        fi
    fi

    # Check if target reached
    if [ $N_COMPLETE -ge $TARGET_N ]; then
        echo ""
        echo "✓ Target reached: $N_COMPLETE/$TARGET_N complete"
        echo "Completed: $(date)"
        break
    fi

    # Periodic status (every 10 checks = ~10 minutes)
    CHECK_COUNT=$((CHECK_COUNT + 1))
    if [ $(( CHECK_COUNT % 10 )) -eq 0 ]; then
        TIMESTAMP=$(date '+%H:%M:%S')
        echo "[$TIMESTAMP] Still waiting... ($N_COMPLETE/$TARGET_N)"
    fi

    # Wait 1 minute between checks
    sleep 60
done

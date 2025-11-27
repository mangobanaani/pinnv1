#!/bin/bash
#
# Monitor ensemble progress and auto-analyze when complete
#
# Usage:
#   bash scripts/monitor_and_analyze.sh [ENSEMBLE_DIR] [CHECK_INTERVAL]
#
# Arguments:
#   ENSEMBLE_DIR: Directory to monitor (default: artifacts/ensemble_baseline)
#   CHECK_INTERVAL: Seconds between checks (default: 300 = 5 minutes)
#

ENSEMBLE_DIR=${1:-"artifacts/ensemble_baseline"}
CHECK_INTERVAL=${2:-300}
LOG_FILE="$ENSEMBLE_DIR/monitoring.log"

echo "================================================================================"
echo "ENSEMBLE MONITORING AND AUTO-ANALYSIS"
echo "================================================================================"
echo "Ensemble directory: $ENSEMBLE_DIR"
echo "Check interval: ${CHECK_INTERVAL}s ($(($CHECK_INTERVAL / 60)) minutes)"
echo "Log file: $LOG_FILE"
echo "================================================================================"
echo ""

# Initialize log
echo "Monitoring started: $(date)" > "$LOG_FILE"

# Track last reported percentage
LAST_PERCENT=0

while true; do
    # Count completed members
    N_COMPLETE=$(ls $ENSEMBLE_DIR/results_seed*.pt 2>/dev/null | wc -l | tr -d ' ')

    # Count total expected (look for log files or default to 50)
    N_TOTAL=$(ls $ENSEMBLE_DIR/logs/training_seed*.log 2>/dev/null | wc -l | tr -d ' ')
    if [ $N_TOTAL -eq 0 ]; then
        N_TOTAL=50  # Default
    fi

    # Calculate progress
    if [ $N_TOTAL -gt 0 ]; then
        PERCENT=$(( N_COMPLETE * 100 / N_TOTAL ))
    else
        PERCENT=0
    fi

    # Report milestones (every 10%)
    if [ $(( PERCENT / 10 )) -gt $(( LAST_PERCENT / 10 )) ]; then
        TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
        echo "[$TIMESTAMP] Progress: $N_COMPLETE/$N_TOTAL ($PERCENT%)" | tee -a "$LOG_FILE"
        LAST_PERCENT=$PERCENT

        # Show quick preview if enough members
        if [ $N_COMPLETE -ge 5 ]; then
            echo "  Quick preview:" | tee -a "$LOG_FILE"
            python scripts/preview_ensemble.py --ensemble-dir "$ENSEMBLE_DIR" 2>&1 | \
                grep -E "P-wave Correlation|Variance Ratio" | \
                head -2 | tee -a "$LOG_FILE"
        fi
        echo "" | tee -a "$LOG_FILE"
    fi

    # Check if complete
    if [ $N_COMPLETE -ge $N_TOTAL ]; then
        TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
        echo "================================================================================" | tee -a "$LOG_FILE"
        echo "[$TIMESTAMP] ENSEMBLE COMPLETE: $N_COMPLETE/$N_TOTAL" | tee -a "$LOG_FILE"
        echo "================================================================================" | tee -a "$LOG_FILE"
        echo "" | tee -a "$LOG_FILE"

        # Run full analysis
        echo "Running full ensemble analysis..." | tee -a "$LOG_FILE"
        python scripts/analyze_ensemble.py \
            --ensemble-dir "$ENSEMBLE_DIR" \
            --output-dir "$ENSEMBLE_DIR" 2>&1 | tee -a "$LOG_FILE"

        echo "" | tee -a "$LOG_FILE"
        echo "Running convergence analysis..." | tee -a "$LOG_FILE"
        python scripts/plot_ensemble_convergence.py \
            --ensemble-dir "$ENSEMBLE_DIR" \
            --output-path "$ENSEMBLE_DIR/convergence_analysis.png" 2>&1 | tee -a "$LOG_FILE"

        echo "" | tee -a "$LOG_FILE"
        echo "================================================================================" | tee -a "$LOG_FILE"
        echo "ANALYSIS COMPLETE" | tee -a "$LOG_FILE"
        echo "================================================================================" | tee -a "$LOG_FILE"
        echo "Results:" | tee -a "$LOG_FILE"
        echo "  - Statistics: $ENSEMBLE_DIR/ensemble_statistics.pt" | tee -a "$LOG_FILE"
        echo "  - Distributions: $ENSEMBLE_DIR/ensemble_distributions.png" | tee -a "$LOG_FILE"
        echo "  - Convergence: $ENSEMBLE_DIR/convergence_analysis.png" | tee -a "$LOG_FILE"
        echo "  - Monitoring log: $LOG_FILE" | tee -a "$LOG_FILE"
        echo "================================================================================" | tee -a "$LOG_FILE"

        break
    fi

    # Wait before next check
    sleep $CHECK_INTERVAL
done

echo "Monitoring complete: $(date)" >> "$LOG_FILE"

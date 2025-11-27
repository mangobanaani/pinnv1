#!/bin/bash
# Monitor reproduction pipeline progress

MAINLOG="artifacts/reproduce_runner.log"
LOGDIR="artifacts/logs"

echo "========================================================================"
echo "REPRODUCTION PIPELINE MONITOR"
echo "========================================================================"
echo ""

# Check if runner is active
if pgrep -f "run_reproduce_safe.sh" > /dev/null; then
    echo "Status: ✓ Pipeline RUNNING"
    echo "PID: $(pgrep -f run_reproduce_safe.sh)"
else
    echo "Status: ✗ Pipeline NOT RUNNING"
fi
echo ""

# Check phase completion
echo "Phase Completion:"
echo "-----------------"
for phase in 1 2 3 4; do
    checkpoint="artifacts/pinn_phase${phase}.pt"
    results="artifacts/phase${phase}_results.pt"

    if [[ -f "$checkpoint" ]] && [[ -f "$results" ]]; then
        size=$(ls -lh "$checkpoint" | awk '{print $5}')
        mtime=$(stat -f "%Sm" -t "%Y-%m-%d %H:%M" "$checkpoint" 2>/dev/null || stat -c "%y" "$checkpoint" 2>/dev/null | cut -d. -f1)
        echo "✓ Phase $phase: COMPLETE ($size, saved at $mtime)"
    elif [[ -f "$checkpoint" ]]; then
        echo "⏳ Phase $phase: IN PROGRESS (checkpoint exists, no results yet)"
    else
        echo "⏸  Phase $phase: NOT STARTED"
    fi
done
echo ""

# Check for running training processes
echo "Active Training Processes:"
echo "--------------------------"
if pgrep -f "train_pinn" > /dev/null; then
    ps aux | grep -E "python.*train_pinn" | grep -v grep | awk '{printf "PID %s: %s (CPU: %s%%, MEM: %s%%, TIME: %s)\n", $2, $11, $3, $4, $10}'
else
    echo "None"
fi
echo ""

# Show latest log activity
if [[ -f "$MAINLOG" ]]; then
    echo "Latest Activity (last 10 lines of $MAINLOG):"
    echo "----------------------------------------------"
    tail -10 "$MAINLOG"
    echo ""
fi

# Show disk usage
echo "Disk Usage:"
echo "-----------"
echo "Artifacts: $(du -sh artifacts 2>/dev/null | cut -f1)"
echo "Data: $(du -sh data 2>/dev/null | cut -f1)"
echo ""

# Estimate time remaining (if Phase 3 is running)
if [[ -f "$LOGDIR/phase3_training.log" ]]; then
    latest_epoch=$(grep -oE "Epoch\s+[0-9]+" "$LOGDIR/phase3_training.log" 2>/dev/null | tail -1 | awk '{print $2}')
    if [[ -n "$latest_epoch" ]]; then
        total_epochs=5000
        remaining=$((total_epochs - latest_epoch))
        pct=$((latest_epoch * 100 / total_epochs))
        echo "Phase 3 Progress: Epoch $latest_epoch / $total_epochs ($pct%)"
        echo "Remaining: ~$remaining epochs"
    fi
fi

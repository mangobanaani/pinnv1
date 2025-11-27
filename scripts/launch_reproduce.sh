#!/bin/bash
# Launch reproduction pipeline in background with crash protection

RUNNER="scripts/run_reproduce_safe.sh"
LOGFILE="artifacts/reproduce_runner.log"
PIDFILE="artifacts/reproduce_runner.pid"

# Check if already running
if [[ -f "$PIDFILE" ]]; then
    OLD_PID=$(cat "$PIDFILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        echo "ERROR: Reproduction pipeline is already running (PID: $OLD_PID)"
        echo "To monitor: tail -f $LOGFILE"
        echo "To stop: kill $OLD_PID && rm $PIDFILE"
        exit 1
    else
        echo "Stale PID file found, removing..."
        rm -f "$PIDFILE"
    fi
fi

# Create log directory
mkdir -p artifacts/logs

# Launch in background with nohup
echo "Starting reproduction pipeline in background..."
echo "Logs: $LOGFILE"
echo "Monitor: bash scripts/monitor_reproduce.sh"
echo ""

nohup bash "$RUNNER" > /dev/null 2>&1 &
PID=$!
echo $PID > "$PIDFILE"

echo "Pipeline started successfully!"
echo "PID: $PID (saved to $PIDFILE)"
echo ""
echo "Commands:"
echo "  Monitor progress:    bash scripts/monitor_reproduce.sh"
echo "  View main log:       tail -f $LOGFILE"
echo "  View phase logs:     tail -f artifacts/logs/phase*_training.log"
echo "  Stop pipeline:       kill $PID"
echo ""

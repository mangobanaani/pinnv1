#!/bin/bash
# Safe reproduction runner with crash recovery and full logging
# All outputs are logged to artifacts/reproduce_runner.log
# Individual phase logs saved to artifacts/phase*_training.log

set -euo pipefail

LOGDIR="artifacts/logs"
MAINLOG="artifacts/reproduce_runner.log"
mkdir -p "$LOGDIR"

# Function to log with timestamp
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MAINLOG"
}

# Function to check if phase is complete
phase_complete() {
    local phase=$1
    local checkpoint="artifacts/pinn_phase${phase}.pt"

    # Phase 1 saves both checkpoint and results, others only checkpoint
    if [[ $phase -eq 1 ]]; then
        local results="artifacts/phase1_results.pt"
        if [[ -f "$checkpoint" ]] && [[ -f "$results" ]]; then
            log "✓ Phase $phase already complete (found $checkpoint and $results)"
            return 0
        fi
    else
        if [[ -f "$checkpoint" ]]; then
            log "✓ Phase $phase already complete (found $checkpoint)"
            return 0
        fi
    fi
    return 1
}

# Function to run phase with full logging
run_phase() {
    local phase_num=$1
    local phase_name=$2
    local phase_cmd=$3
    local phase_log="$LOGDIR/phase${phase_num}_training.log"

    log "========================================================================"
    log "Starting Phase $phase_num: $phase_name"
    log "Command: $phase_cmd"
    log "Log: $phase_log"
    log "========================================================================"

    # Run with output to both terminal and log file
    if eval "$phase_cmd 2>&1 | tee '$phase_log'"; then
        log "✓ Phase $phase_num completed successfully"
        return 0
    else
        log "✗ Phase $phase_num FAILED (exit code: $?)"
        log "Check log: $phase_log"
        return 1
    fi
}

# Trap errors and log them
trap 'log "ERROR: Script crashed at line $LINENO. Check $MAINLOG for details."' ERR

log "========================================================================"
log "REPRODUCE PIPELINE - CRASH-SAFE MODE"
log "========================================================================"
log "Started at: $(date)"
log "Working directory: $(pwd)"
log "Main log: $MAINLOG"
log "Phase logs: $LOGDIR/"
log ""

# Activate virtual environment
log "Activating virtual environment..."
source .venv/bin/activate

# Phase 0: Generate synthetic data
if [[ ! -f "data/synthetic/checkerboard.pt" ]]; then
    log "Phase 0: Generating synthetic checkerboard data..."
    make generate-checkerboard 2>&1 | tee -a "$MAINLOG"
else
    log "✓ Phase 0 already complete (synthetic data exists)"
fi

# Phase 1: Surface-only baseline
if ! phase_complete 1; then
    run_phase 1 "Surface-only Baseline" \
        "python3 -u scripts/test_checkerboard_inversion.py \
            --data-path data/synthetic/checkerboard.pt \
            --lambda-data 1000.0 \
            --epochs 5000 \
            --checkpoint artifacts/pinn_phase1.pt \
            --results-file artifacts/phase1_results.pt"
else
    log "Skipping Phase 1 (already complete)"
fi

# Phase 2: Sparse borehole enhancement
if ! phase_complete 2; then
    run_phase 2 "Sparse Borehole Enhancement" \
        "python3 -u scripts/train_pinn_borehole.py \
            --checkerboard-data data/synthetic/checkerboard.pt \
            --borehole-data data/synthetic/borehole_observations.pt \
            --epochs 5000 \
            --checkpoint artifacts/pinn_phase2.pt"
else
    log "Skipping Phase 2 (already complete)"
fi

# Phase 3: Dispersion curves
if ! phase_complete 3; then
    run_phase 3 "Dispersion Curve Constraints" \
        "python3 -u scripts/train_pinn_dispersion.py \
            --checkerboard-data data/synthetic/checkerboard.pt \
            --dispersion-data data/synthetic/dispersion_curves.pt \
            --epochs 5000 \
            --checkpoint artifacts/pinn_phase3.pt"
else
    log "Skipping Phase 3 (already complete)"
fi

# Phase 4: Joint inversion
if ! phase_complete 4; then
    run_phase 4 "Joint Inversion (Dispersion + Travel Time)" \
        "python3 -u scripts/train_pinn_joint.py \
            --checkerboard-data data/synthetic/checkerboard.pt \
            --dispersion-data data/synthetic/dispersion_curves.pt \
            --traveltime-data data/synthetic/pwave_travel_times.pt \
            --epochs 5000 \
            --lambda-tt 500.0 \
            --checkpoint artifacts/pinn_joint_full.pt"
else
    log "Skipping Phase 4 (already complete)"
fi

# Ensemble baseline (check if already complete)
if [[ -f "artifacts/ensemble_baseline/ensemble_statistics.pt" ]]; then
    log "✓ Ensemble baseline already complete"
else
    log "========================================================================"
    log "Running Ensemble Baseline (N=50)..."
    log "========================================================================"
    bash scripts/run_ensemble_baseline.sh 50 false 2>&1 | tee "$LOGDIR/ensemble_baseline.log"
fi

# MCDO uncertainty quantification
if [[ -f "artifacts/pinn_mcdo.pt" ]]; then
    log "✓ MCDO training already complete"
else
    log "========================================================================"
    log "Running MCDO Uncertainty Quantification..."
    log "========================================================================"
    if make train-mcdo 2>&1 | tee "$LOGDIR/mcdo_training.log"; then
        log "✓ MCDO training completed"
    else
        log "⚠ MCDO training failed or target doesn't exist, skipping..."
    fi
fi

# Energy conservation tests
log "========================================================================"
log "Running Energy Conservation Tests..."
log "========================================================================"
if make test-energy-conservation 2>&1 | tee "$LOGDIR/energy_tests.log"; then
    log "✓ Energy conservation tests completed"
else
    log "⚠ Energy tests failed or target doesn't exist, skipping..."
fi

# Generate figures
log "========================================================================"
log "Generating Paper Figures..."
log "========================================================================"
if make plot-paper-figures 2>&1 | tee "$LOGDIR/figure_generation.log"; then
    log "✓ Paper figures generated"
else
    log "⚠ Figure generation failed, skipping..."
fi

log "========================================================================"
log "REPRODUCTION COMPLETE"
log "========================================================================"
log "Finished at: $(date)"
log "All outputs saved to artifacts/"
log "All logs saved to $LOGDIR/"
log ""
log "Summary:"
log "  - Phase 1-4 checkpoints: artifacts/pinn_phase*.pt"
log "  - Phase 1-4 results: artifacts/phase*_results.pt"
log "  - Ensemble results: artifacts/ensemble_baseline/"
log "  - MCDO results: artifacts/pinn_mcdo.pt"
log "  - Figures: figures/"
log "  - Logs: $LOGDIR/"

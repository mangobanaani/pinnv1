#!/bin/bash
# Launch all experiments for comprehensive comparison

echo "========================================================================"
echo "LAUNCHING COMPREHENSIVE EXPERIMENTAL SUITE"
echo "========================================================================"
echo ""
echo "Methods to test:"
echo "  1. Baseline MLP (λ_data=100,000) - COMPLETED"
echo "  2. Curriculum Learning (λ_data=1→1000)"
echo "  3. FNO (λ_data=10)"
echo "  4. FNO + Full Elastic (λ_data=10 + P-S coupling)"
echo "  5. Travel-Time Constraint - RUNNING"
echo ""
echo "Tests:"
echo "  A. Checkerboard 25km (synthetic, ground truth known)"
echo "  B. Real Mindanao data (2019 M6.6)"
echo "========================================================================"
echo ""

# Create output directory
mkdir -p artifacts/comprehensive_comparison
mkdir -p logs

# Test 1: Curriculum Learning on Checkerboard
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Test 1: Curriculum Learning (Reviewer 1B)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ ! -f "artifacts/comprehensive_comparison/curriculum_25km.pt" ]; then
    echo "Launching: Curriculum learning on checkerboard_25km..."
    nohup python scripts/train_curriculum_learning.py \
        --data-path data/synthetic/checkerboard_25km.pt \
        --epochs 5000 \
        --lambda-data-min 1.0 \
        --lambda-data-max 1000.0 \
        --ramp-epochs 3000 \
        --checkpoint artifacts/comprehensive_comparison/curriculum_25km.pt \
        > logs/curriculum_25km.log 2>&1 &
    echo "  PID: $!"
else
    echo "  ✓ Already complete"
fi
echo ""

# Test 2: FNO on Checkerboard
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Test 2: FNO (Reviewer 1A) - λ_data = 10"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ ! -f "artifacts/comprehensive_comparison/fno_25km.pt" ]; then
    echo "Launching: FNO on checkerboard_25km..."
    nohup python scripts/train_fno_inversion.py \
        --data-path data/synthetic/checkerboard_25km.pt \
        --epochs 3000 \
        --lambda-data 10.0 \
        --fno-modes 12 \
        --fno-width 32 \
        --checkpoint artifacts/comprehensive_comparison/fno_25km.pt \
        > logs/fno_25km.log 2>&1 &
    echo "  PID: $!"
else
    echo "  ✓ Already complete"
fi
echo ""

# Test 3: FNO + Full Elastic on Checkerboard
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Test 3: FNO + Full Elastic (Reviewer 1A + 2A) - ULTIMATE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ ! -f "artifacts/comprehensive_comparison/fno_elastic_25km.pt" ]; then
    echo "Launching: FNO+Elastic on checkerboard_25km..."
    nohup python scripts/train_fno_elastic_inversion.py \
        --data-path data/synthetic/checkerboard_25km.pt \
        --epochs 3000 \
        --lambda-data 10.0 \
        --fno-modes 12 \
        --fno-width 32 \
        --checkpoint artifacts/comprehensive_comparison/fno_elastic_25km.pt \
        > logs/fno_elastic_25km.log 2>&1 &
    echo "  PID: $!"
else
    echo "  ✓ Already complete"
fi
echo ""

# Test 4: Real Mindanao Data - FNO
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Test 4: FNO on Real Mindanao Data"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ -f "data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt" ]; then
    if [ ! -f "artifacts/comprehensive_comparison/fno_mindanao.pt" ]; then
        echo "Launching: FNO on real Mindanao data..."
        nohup python scripts/train_fno_inversion.py \
            --data-path data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt \
            --epochs 3000 \
            --lambda-data 10.0 \
            --checkpoint artifacts/comprehensive_comparison/fno_mindanao.pt \
            > logs/fno_mindanao.log 2>&1 &
        echo "  PID: $!"
    else
        echo "  ✓ Already complete"
    fi
else
    echo "  ⚠ Mindanao data not found - skipping"
fi
echo ""

# Test 5: Real Mindanao Data - FNO + Elastic
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Test 5: FNO + Elastic on Real Mindanao Data"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ -f "data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt" ]; then
    if [ ! -f "artifacts/comprehensive_comparison/fno_elastic_mindanao.pt" ]; then
        echo "Launching: FNO+Elastic on real Mindanao data..."
        nohup python scripts/train_fno_elastic_inversion.py \
            --data-path data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt \
            --epochs 3000 \
            --lambda-data 10.0 \
            --checkpoint artifacts/comprehensive_comparison/fno_elastic_mindanao.pt \
            > logs/fno_elastic_mindanao.log 2>&1 &
        echo "  PID: $!"
    else
        echo "  ✓ Already complete"
    fi
else
    echo "  ⚠ Mindanao data not found - skipping"
fi
echo ""

echo "========================================================================"
echo "All experiments launched!"
echo "========================================================================"
echo ""
echo "Monitor progress:"
echo "  ps aux | grep -E '(curriculum|fno)'"
echo "  tail -f logs/fno_25km.log"
echo ""
echo "Current running processes:"
ps aux | grep -E 'python.*train' | grep -v grep | awk '{print "  PID "$2": "$11" "$12" "$13}'
echo ""
echo "Estimated completion:"
echo "  - Curriculum: ~8 hours"
echo "  - FNO tests: ~4 hours each (faster than MLP!)"
echo "  - FNO+Elastic: ~5 hours each"
echo "  - Total: ~24 hours for all tests"
echo "========================================================================"

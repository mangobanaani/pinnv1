#!/bin/bash
# Launch curriculum learning test on 25km checkerboard

echo "========================================================================"
echo "LAUNCHING CURRICULUM LEARNING TEST"
echo "========================================================================"
echo "Method: Time-causal + Frequency ramping (Reviewer Recommendation 1B)"
echo "Expected: Reduce λ_data from 100,000 → 1,000 (100× improvement)"
echo "Duration: ~8 hours on M1 Max"
echo "========================================================================"
echo ""

# Check if data exists
if [ ! -f "data/synthetic/checkerboard_25km.pt" ]; then
    echo "ERROR: data/synthetic/checkerboard_25km.pt not found"
    echo "Run generate_checkerboard_synthetic.py first"
    exit 1
fi

# Create log directory
mkdir -p artifacts

# Launch training
nohup python scripts/train_curriculum_learning.py \
    --data-path data/synthetic/checkerboard_25km.pt \
    --epochs 5000 \
    --lambda-data-min 1.0 \
    --lambda-data-max 1000.0 \
    --ramp-epochs 3000 \
    --spectral-alpha 1.5 \
    --checkpoint artifacts/pinn_curriculum_25km.pt \
    --log-interval 100 \
    > artifacts/curriculum_25km_training.log 2>&1 &

PID=$!

echo "Training launched in background!"
echo "PID: $PID"
echo ""
echo "Monitor progress:"
echo "  tail -f artifacts/curriculum_25km_training.log"
echo ""
echo "Check process:"
echo "  ps -p $PID"
echo ""
echo "Kill if needed:"
echo "  kill $PID"
echo ""
echo "========================================================================"

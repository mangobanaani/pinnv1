.PHONY: help install lint format test train-real-mindanao train-real-bohol train-real-negros predict-warning real-data inspect-wavefield paper clean \
	train-mcdo test-energy-conservation plot-energy-heterogeneous save-waveforms clean-all \
	train-2d test-2d validate-2d train-inverse visualize-inverse all reproduce \
	sanity-checks pga-advanced intensity-prediction gmpe-residual test-catalog-generalization

PYTHON := python3
VENV ?= .venv
ACTIVATE := source $(VENV)/bin/activate
REQ := requirements.txt
REAL_DATA_SCRIPT := scripts/real_data_preview.py

help:
	@echo "Earthquake Early Warning PINN - Complete Pipeline"
	@echo ""
	@echo "Available targets:"
	@echo "  make install              # create venv and install requirements"
	@echo "  make lint                 # run ruff or basic lint"
	@echo "  make format               # run black on src files"
	@echo "  make test                 # run minimal smoke test"
	@echo ""
	@echo "  === REAL EARTHQUAKE DATA ==="
	@echo "  make download-all-earthquakes # download all 4 Philippine earthquakes from IRIS"
	@echo "  make download-surigao     # download held-out Surigao 2017 event"
	@echo "  make train-real-mindanao  # train on Mindanao 2019 M6.6 earthquake"
	@echo "  make train-real-bohol     # train on Bohol 2013 M7.2 earthquake"
	@echo "  make train-real-negros    # train on Negros 2012 M6.7 earthquake"
	@echo "  make predict-warning      # generate early warning prediction"
	@echo "  make inspect-wavefield    # inspect real wavefield snapshot data"
	@echo "  make real-data            # preview all real waveform datasets"
	@echo ""
	@echo "  === CROSS-EVENT GENERALIZATION ==="
	@echo "  make cross-event-generalization  # full generalization experiment"
	@echo "  make cross-event-quick           # quick test (100 epochs)"
	@echo ""
	@echo "  === CATALOG-BASED EXPERIMENTS (50 events) ==="
	@echo "  make sanity-checks               # test waveform predictability limits"
	@echo "  make pga-advanced                # PGA prediction with all methods"
	@echo "  make intensity-prediction        # GMPE vs NN comparison"
	@echo "  make gmpe-residual               # GMPE + neural residual approach"
	@echo "  make test-catalog-generalization # run all catalog tests"
	@echo ""
	@echo "  === MCDO UNCERTAINTY QUANTIFICATION ==="
	@echo "  make train-mcdo           # train MCDO model with dropout for uncertainty"
	@echo "  make save-waveforms       # generate waveforms with uncertainty bounds"
	@echo ""
	@echo "  === ENERGY CONSERVATION ANALYSIS ==="
	@echo "  make test-energy-conservation    # run energy conservation unit tests"
	@echo "  make plot-energy-heterogeneous   # plot energy for heterogeneous media"
	@echo ""
	@echo "  === 2D ELASTIC WAVE PROPAGATION ==="
	@echo "  make test-2d              # validate 2D PDE implementation"
	@echo "  make train-2d             # train 2D PINN with heterogeneous media"
	@echo "  make validate-2d          # run all 2D validation tests"
	@echo ""
	@echo "  === ADAPTIVE INVERSE PINN (Advanced) ==="
	@echo "  make train-inverse        # train with adaptive loss + velocity inversion"
	@echo "  make visualize-inverse    # visualize inverted velocity structure"
	@echo ""
	@echo "  === PAPER REPRODUCTION PHASES ==="
	@echo "  make generate-checkerboard # Phase 0: Generate synthetic data"
	@echo "  make train-phase1-baseline # Phase 1: Surface-only (Baseline)"
	@echo "  make train-phase2-borehole # Phase 2: Sparse Boreholes"
	@echo "  make train-phase3-dispersion # Phase 3: Dispersion Curves"
	@echo "  make train-phase4-joint    # Phase 4: Joint Inversion (Travel-time + Dispersion)"
	@echo "  make run-ensemble-baseline # Run N=50 ensemble for uncertainty"
	@echo "  make plot-paper-figures    # Generate all paper figures"
	@echo ""
	@echo "  === NUMERICAL VALIDATION (Synthetic 1D) ==="
	@echo "  make train-validation     # train gamma=0 checkpoint for validation"
	@echo "  make plot-energy          # plot energy conservation"
	@echo ""
	@echo "  === COMPLETE WORKFLOW ==="
	@echo "  make all                  # run complete pipeline (clean → train → validate)"
	@echo "  make reproduce            # reproduce all paper results"
	@echo ""
	@echo "  make paper                # rebuild LaTeX manuscript"
	@echo "  make clean                # remove artifacts/figures only"
	@echo "  make clean-all            # remove artifacts/figures/data (full reset)"

$(VENV):
	python3 -m venv $(VENV)
	$(ACTIVATE); pip install --upgrade pip
	$(ACTIVATE); pip install -r $(REQ)

install: $(VENV)

lint: $(VENV)
	@if command -v ruff >/dev/null 2>&1; then \
		$(ACTIVATE); ruff check pinn_warning scripts ;\
	else \
		echo "ruff not found, running basic syntax check"; \
		$(ACTIVATE); python -m py_compile $(shell find pinn_warning scripts -name '*.py'); \
	fi

format: $(VENV)
	@if command -v black >/dev/null 2>&1; then \
		$(ACTIVATE); black pinn_warning scripts; \
	else \
		echo "black not found, skipping format"; \
	fi

test: $(VENV)
	@echo "Running smoke test on real data pipeline..."
	$(ACTIVATE); $(PYTHON) scripts/train_real_data.py \
		--data data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt \
		--checkpoint artifacts/smoke_test.pt \
		--epochs 5 \
		--hidden-dim 64 \
		--depth 4 \
		--fourier-freqs 32 \
		--batch-size 256
	@echo "Smoke test passed!"

real-data: $(VENV)
	$(ACTIVATE); $(PYTHON) $(REAL_DATA_SCRIPT) --dataset data/real_waveforms --threshold 0.4

# === REAL EARTHQUAKE DATA DOWNLOAD ===
# Downloads waveforms from IRIS for Philippine earthquakes
DOWNLOAD_SCRIPT := scripts/download_philippine_earthquakes.py

download-all-earthquakes: $(VENV)
	@echo "Downloading all Philippine earthquake waveforms from IRIS..."
	$(ACTIVATE); $(PYTHON) $(DOWNLOAD_SCRIPT) --all

download-surigao: $(VENV)
	@echo "Downloading Surigao 2017 M6.7 waveforms (held-out validation)..."
	$(ACTIVATE); $(PYTHON) $(DOWNLOAD_SCRIPT) --event surigao

# === CROSS-EVENT GENERALIZATION ===
# Tests if PINN trained on some earthquakes generalizes to unseen events
GENERALIZATION_SCRIPT := scripts/cross_event_generalization.py
GENERALIZATION_RESULTS := artifacts/generalization_results.json

cross-event-generalization: $(VENV)
	@echo "Running cross-event generalization experiment..."
	@echo "  Train: Negros 2012 + Bohol 2013"
	@echo "  Test: Mindanao 2019"
	@echo "  Validation (held-out): Surigao 2017"
	$(ACTIVATE); $(PYTHON) $(GENERALIZATION_SCRIPT) \
		--epochs 1000 \
		--hidden-dim $(REAL_HIDDEN) \
		--num-layers $(REAL_DEPTH) \
		--n-fourier $(REAL_FOURIER) \
		--output $(GENERALIZATION_RESULTS)

cross-event-quick: $(VENV)
	@echo "Quick cross-event generalization test..."
	$(ACTIVATE); $(PYTHON) $(GENERALIZATION_SCRIPT) --quick --output artifacts/generalization_quick.json

# Real earthquake data training targets
TRAIN_REAL_SCRIPT := scripts/train_real_data.py
PREDICT_SCRIPT := scripts/predict_early_warning.py
MINDANAO_DATA := data/real_waveforms/wavefield_snapshots_2019_Mindanao_M6.6.pt
BOHOL_DATA := data/real_waveforms/wavefield_snapshots_2013_Bohol_M7.2.pt
NEGROS_DATA := data/real_waveforms/wavefield_snapshots_2012_Negros_M6.7.pt
REAL_EPOCHS := 1000
REAL_HIDDEN := 256
REAL_DEPTH := 8
REAL_FOURIER := 128
REAL_SIGMA := 10.0        # CRITICAL: High-frequency features for S-wave preservation
LAMBDA_DATA := 1000.0     # CRITICAL: Strong data fitting to preserve amplitudes
LAMBDA_PDE := 1.0

train-real-mindanao: $(VENV)
	$(ACTIVATE); $(PYTHON) $(TRAIN_REAL_SCRIPT) \
		--data $(MINDANAO_DATA) \
		--checkpoint artifacts/pinn_mindanao_real.pt \
		--epochs $(REAL_EPOCHS) \
		--hidden-dim $(REAL_HIDDEN) \
		--depth $(REAL_DEPTH) \
		--fourier-freqs $(REAL_FOURIER) \
		--fourier-sigma $(REAL_SIGMA) \
		--lambda-data $(LAMBDA_DATA) \
		--lambda-pde $(LAMBDA_PDE)

train-real-bohol: $(VENV)
	$(ACTIVATE); $(PYTHON) $(TRAIN_REAL_SCRIPT) \
		--data $(BOHOL_DATA) \
		--checkpoint artifacts/pinn_bohol_real.pt \
		--epochs $(REAL_EPOCHS) \
		--hidden-dim $(REAL_HIDDEN) \
		--depth $(REAL_DEPTH) \
		--fourier-freqs $(REAL_FOURIER) \
		--fourier-sigma $(REAL_SIGMA) \
		--lambda-data $(LAMBDA_DATA) \
		--lambda-pde $(LAMBDA_PDE)

train-real-negros: $(VENV)
	$(ACTIVATE); $(PYTHON) $(TRAIN_REAL_SCRIPT) \
		--data $(NEGROS_DATA) \
		--checkpoint artifacts/pinn_negros_real.pt \
		--epochs $(REAL_EPOCHS) \
		--hidden-dim $(REAL_HIDDEN) \
		--depth $(REAL_DEPTH) \
		--fourier-freqs $(REAL_FOURIER) \
		--fourier-sigma $(REAL_SIGMA) \
		--lambda-data $(LAMBDA_DATA) \
		--lambda-pde $(LAMBDA_PDE)

predict-warning: $(VENV)
	$(ACTIVATE); $(PYTHON) $(PREDICT_SCRIPT) \
		--checkpoint artifacts/pinn_mindanao_real.pt \
		--threshold 0.3 \
		--output artifacts/early_warning_prediction.png

inspect-wavefield: $(VENV)
	@echo "=== Mindanao 2019 M6.6 Wavefield Data ==="
	@$(ACTIVATE); $(PYTHON) -c "\
import torch; \
data = torch.load('$(MINDANAO_DATA)', map_location='cpu', weights_only=False); \
meta = data['metadata']; \
print('Event:', meta['earthquake']); \
print('Snapshot times:', meta['snapshot_times']); \
print('Domain bounds:', meta['domain_bounds']); \
print('Input shape:', data['inputs'].shape); \
print('Output shape:', data['outputs'].shape); \
print('P-wave amplitude range: [{:.4f}, {:.4f}]'.format( \
    data['outputs'][:, 0].min().item(), data['outputs'][:, 0].max().item())); \
print('S-wave amplitude range: [{:.4f}, {:.4f}]'.format( \
    data['outputs'][:, 1].min().item(), data['outputs'][:, 1].max().item())); \
"

# Numerical validation on synthetic 1D (for method verification)
SYNTHETIC_TRAIN_SCRIPT := scripts/train_synthetic_1d.py
ENERGY_PLOT_SCRIPT := scripts/plot_energy.py
VALIDATION_CHECKPOINT := artifacts/pinn_validation_gamma0.pt

train-validation: $(VENV)
	@echo "Training synthetic 1D PINN with gamma=0 for energy conservation validation..."
	$(ACTIVATE); $(PYTHON) $(SYNTHETIC_TRAIN_SCRIPT) \
		--epochs 10000 \
		--hidden-dim 128 \
		--depth 6 \
		--fourier-freqs 16 \
		--fourier-sigma 3.0 \
		--learning-rate 1e-3 \
		--checkpoint $(VALIDATION_CHECKPOINT)

plot-energy: $(VENV)
	@if [ ! -f "$(VALIDATION_CHECKPOINT)" ]; then \
		echo "ERROR: Validation checkpoint not found!"; \
		echo "Run 'make train-validation' first to create $(VALIDATION_CHECKPOINT)"; \
		echo ""; \
		echo "Falling back to existing checkpoint (will show energy decay if gamma > 0)..."; \
		$(ACTIVATE); $(PYTHON) $(ENERGY_PLOT_SCRIPT) \
			--checkpoint artifacts/pinn_fixed.pt \
			--output figures/energy_conservation.png \
			--n-t 50 \
			--n-x 300; \
	else \
		echo "Plotting energy conservation from validation checkpoint..."; \
		$(ACTIVATE); $(PYTHON) $(ENERGY_PLOT_SCRIPT) \
			--checkpoint $(VALIDATION_CHECKPOINT) \
			--output figures/energy_conservation.png \
			--n-t 50 \
			--n-x 300; \
	fi

# MCDO Uncertainty Quantification
MCDO_TRAIN_SCRIPT := scripts/train_mindanao_amplitude_fixed.py
SAVE_WAVEFORMS_SCRIPT := scripts/save_waveforms.py
MCDO_CHECKPOINT := artifacts/pinn_mindanao_mcdo.pt
MCDO_EPOCHS := 1000
DROPOUT_RATE := 0.1
UNCERTAINTY_SAMPLES := 40

train-mcdo: $(VENV)
	@echo "Training MCDO model with dropout for uncertainty quantification..."
	$(ACTIVATE); $(PYTHON) $(MCDO_TRAIN_SCRIPT) \
		--data $(MINDANAO_DATA) \
		--checkpoint $(MCDO_CHECKPOINT) \
		--epochs $(MCDO_EPOCHS) \
		--hidden-dim $(REAL_HIDDEN) \
		--depth $(REAL_DEPTH) \
		--fourier-freqs $(REAL_FOURIER) \
		--fourier-sigma $(REAL_SIGMA) \
		--lambda-data $(LAMBDA_DATA) \
		--lambda-pde $(LAMBDA_PDE) \
		--dropout-rate $(DROPOUT_RATE)

save-waveforms: $(VENV)
	@if [ ! -f "$(MCDO_CHECKPOINT)" ]; then \
		echo "ERROR: MCDO checkpoint not found!"; \
		echo "Run 'make train-mcdo' first to create $(MCDO_CHECKPOINT)"; \
		exit 1; \
	fi
	@echo "Generating waveforms with uncertainty bounds..."
	$(ACTIVATE); $(PYTHON) $(SAVE_WAVEFORMS_SCRIPT) \
		--checkpoint $(MCDO_CHECKPOINT) \
		--output-dir data/waveforms \
		--n-samples $(UNCERTAINTY_SAMPLES)

# Energy Conservation Analysis
TEST_ENERGY_SCRIPT := scripts/test_energy_conservation.py
PLOT_ENERGY_HETERO_SCRIPT := scripts/plot_energy_heterogeneous.py

test-energy-conservation: $(VENV)
	@echo "Running energy conservation unit tests..."
	$(ACTIVATE); $(PYTHON) $(TEST_ENERGY_SCRIPT)

plot-energy-heterogeneous: $(VENV)
	@if [ ! -f "$(MCDO_CHECKPOINT)" ]; then \
		echo "ERROR: MCDO checkpoint not found!"; \
		echo "Run 'make train-mcdo' first to create $(MCDO_CHECKPOINT)"; \
		exit 1; \
	fi
	@echo "Plotting energy conservation for heterogeneous media..."
	$(ACTIVATE); $(PYTHON) $(PLOT_ENERGY_HETERO_SCRIPT) \
		--checkpoint $(MCDO_CHECKPOINT) \
		--velocity-type smooth \
		--output figures/energy_conservation_heterogeneous.png \
		--n-x 500 \
		--n-t 100

# 2D Elastic Wave Propagation
TEST_2D_SCRIPT := scripts/test_pde_2d.py
TRAIN_2D_SCRIPT := scripts/train_pinn_2d.py
CHECKPOINT_2D := artifacts/pinn_2d.pt
EPOCHS_2D := 1000
N_SPATIAL_2D := 100
N_TIME_2D := 50

test-2d: $(VENV)
	@echo "Validating 2D PDE implementation..."
	$(ACTIVATE); $(PYTHON) $(TEST_2D_SCRIPT)

train-2d: $(VENV)
	@echo "Training 2D PINN with heterogeneous media..."
	$(ACTIVATE); $(PYTHON) $(TRAIN_2D_SCRIPT) \
		--epochs $(EPOCHS_2D) \
		--batch-size 4096 \
		--n-spatial $(N_SPATIAL_2D) \
		--n-time $(N_TIME_2D) \
		--hidden-dim $(REAL_HIDDEN) \
		--depth $(REAL_DEPTH) \
		--learning-rate 1e-3 \
		--lambda-pde 1.0 \
		--lambda-ic 10.0 \
		--gamma 0.01 \
		--fourier-freqs 64 \
		--fourier-sigma 1.0 \
		--sharpness-start 0.5 \
		--sharpness-end 10.0 \
		--checkpoint $(CHECKPOINT_2D)

validate-2d: test-2d
	@echo "All 2D validation tests completed!"

# Adaptive Inverse PINN (Advanced)
TRAIN_INVERSE_SCRIPT := scripts/train_adaptive_inversion.py
VISUALIZE_INVERSE_SCRIPT := scripts/visualize_velocity_inversion.py
INVERSE_CHECKPOINT := artifacts/pinn_inverse.pt
INVERSE_EPOCHS := 5000

train-inverse: $(VENV)
	@echo "Training Adaptive Inverse PINN with velocity inversion..."
	@echo "This implements:"
	@echo "  1. Adaptive Loss Weighting (ALW) - dynamic PDE reweighting"
	@echo "  2. Velocity Inversion - learn c_P(x,y) and c_S(x,y) simultaneously"
	$(ACTIVATE); $(PYTHON) $(TRAIN_INVERSE_SCRIPT) \
		--epochs $(INVERSE_EPOCHS) \
		--learning-rate 1e-4 \
		--n-spatial 50 \
		--n-time 25 \
		--n-ic 10000 \
		--n-sensors 500 \
		--lambda-pde 1.0 \
		--lambda-ic 10.0 \
		--lambda-data 100000.0 \
		--hidden-dim 64 \
		--num-layers 5 \
		--checkpoint $(INVERSE_CHECKPOINT)

visualize-inverse: $(VENV)
	@if [ ! -f "$(INVERSE_CHECKPOINT)" ]; then \
		echo "ERROR: Inverse checkpoint not found!"; \
		echo "Run 'make train-inverse' first to create $(INVERSE_CHECKPOINT)"; \
		exit 1; \
	fi
	@echo "Visualizing inverted velocity structure c_P(x,y) and c_S(x,y)..."
	$(ACTIVATE); $(PYTHON) $(VISUALIZE_INVERSE_SCRIPT) \
		--checkpoint $(INVERSE_CHECKPOINT) \
		--n-spatial 100 \
		--output figures/inverted_velocity_map.png



# Complete Workflow Targets
all: clean-all install train-mcdo test-energy-conservation save-waveforms train-2d test-2d train-inverse train-joint
	@echo ""
	@echo "========================================================================"
	@echo "COMPLETE PIPELINE FINISHED"
	@echo "========================================================================"
	@echo "Results:"
	@echo "  - MCDO checkpoint: $(MCDO_CHECKPOINT)"
	@echo "  - Waveforms: data/waveforms/"
	@echo "  - Energy plot: figures/energy_conservation_heterogeneous.png"
	@echo "  - 2D checkpoint: $(CHECKPOINT_2D)"
	@echo "  - Inverse checkpoint: $(INVERSE_CHECKPOINT)"
	@echo "  - Joint checkpoint: $(JOINT_CHECKPOINT)"
	@echo "========================================================================"

# --- PAPER REPRODUCTION PHASES ---

generate-checkerboard:
	@echo "Generating synthetic checkerboard data (Phase 0)..."
	$(ACTIVATE); $(PYTHON) scripts/generate_checkerboard_synthetic.py --output data/synthetic/checkerboard.pt
	@echo "Generating synthetic borehole data..."
	$(ACTIVATE); $(PYTHON) scripts/generate_synthetic_boreholes.py --checkerboard-data data/synthetic/checkerboard.pt --output data/synthetic/borehole_observations.pt
	@echo "Generating synthetic dispersion curves..."
	$(ACTIVATE); $(PYTHON) scripts/generate_dispersion_curves.py --checkerboard-data data/synthetic/checkerboard.pt --output data/synthetic/dispersion_curves.pt
	@echo "Generating synthetic P-wave travel times..."
	$(ACTIVATE); $(PYTHON) scripts/generate_pwave_travel_times.py --checkerboard-data data/synthetic/checkerboard.pt --output data/synthetic/pwave_travel_times.pt

train-phase1-baseline:
	@echo "Running Phase 1: Surface-only Baseline (Expect low resolution)..."
	$(ACTIVATE); $(PYTHON) scripts/test_checkerboard_inversion.py \
		--data-path data/synthetic/checkerboard.pt \
		--lambda-data 1000.0 \
		--epochs 5000 \
		--checkpoint artifacts/pinn_phase1.pt \
		--output-results artifacts/phase1_results.pt

train-phase2-borehole:
	@echo "Running Phase 2: Sparse Borehole Enhancement (2.5D with correct bounds)..."
	$(ACTIVATE); $(PYTHON) scripts/train_pinn_borehole.py \
		--checkerboard-data data/synthetic/checkerboard.pt \
		--borehole-data data/synthetic/borehole_observations.pt \
		--epochs 5000 \
		--gamma 0.01 \
		--lambda-data 100000.0 \
		--lambda-borehole 500.0 \
		--checkpoint artifacts/pinn_phase2.pt

train-phase3-dispersion:
	@echo "Running Phase 3: Dispersion Curve Constraints..."
	$(ACTIVATE); $(PYTHON) scripts/train_pinn_dispersion.py \
		--checkerboard-data data/synthetic/checkerboard.pt \
		--dispersion-data data/synthetic/dispersion_curves.pt \
		--epochs 5000 \
		--gamma 0.01 \
		--lambda-data 100000.0 \
		--checkpoint artifacts/pinn_phase3.pt

train-phase4-joint: train-joint

train-joint:
	@echo "Training Joint Inversion (Dispersion + Travel Time)..."
	$(ACTIVATE); $(PYTHON) scripts/train_pinn_joint.py \
		--checkerboard-data data/synthetic/checkerboard.pt \
		--dispersion-data data/synthetic/dispersion_curves.pt \
		--traveltime-data data/synthetic/pwave_travel_times.pt \
		--epochs 5000 \
		--lambda-data 100000.0 \
		--lambda-disp 500.0 \
		--lambda-tt 500.0 \
		--gamma 0.01 \
		--checkpoint artifacts/pinn_joint_full.pt

run-ensemble-baseline:
	@echo "Running Ensemble Validation (N=50)..."
	$(ACTIVATE); bash scripts/run_ensemble_baseline.sh 50 false

plot-paper-figures:
	@echo "Generating Paper Figures..."
	$(ACTIVATE); $(PYTHON) scripts/create_combined_checkerboard_figure.py
	$(ACTIVATE); $(PYTHON) scripts/plot_ensemble_convergence.py
	$(ACTIVATE); $(PYTHON) scripts/plot_four_phase_comparison.py

# === CATALOG-BASED EXPERIMENTS (50 Philippine events) ===
SANITY_SCRIPT := scripts/sanity_checks.py
PGA_SCRIPT := scripts/pga_advanced.py
CATALOG_DIR := data/philippine_catalog
SANITY_RESULTS := artifacts/sanity_check_results.json
PGA_RESULTS := artifacts/pga_advanced_results.json

sanity-checks: $(VENV)
	@echo "Running sanity checks on catalog data..."
	@echo "  Tests: within-event, PGA, P/S ratio, classification, overfit"
	$(ACTIVATE); $(PYTHON) $(SANITY_SCRIPT) \
		--catalog-dir $(CATALOG_DIR) \
		--epochs 500
	@echo "Results saved to $(SANITY_RESULTS)"

pga-advanced: $(VENV)
	@echo "Running advanced PGA prediction experiments..."
	@echo "  Methods: vanilla, log-domain, physics-loss, ensemble, gradient-penalty, residual, huber"
	@echo "  Train: 40 events, Test: 10 events"
	$(ACTIVATE); $(PYTHON) $(PGA_SCRIPT) \
		--catalog-dir $(CATALOG_DIR) \
		--epochs 1000 \
		--n-train 40
	@echo "Results saved to $(PGA_RESULTS)"

intensity-prediction: $(VENV)
	@echo "Running intensity prediction: GMPE vs Neural Network comparison..."
	@echo "  GMPEs: Boore-Atkinson 2008, Abrahamson-Silva 2014"
	@echo "  Neural Network: Physics-informed loss"
	$(ACTIVATE); $(PYTHON) scripts/intensity_prediction.py \
		--epochs 2000 \
		--n-train 40

gmpe-residual: $(VENV)
	@echo "Running GMPE-residual prediction..."
	@echo "  Concept: PGA = GMPE + neural_residual"
	$(ACTIVATE); $(PYTHON) scripts/gmpe_residual_prediction.py \
		--catalog-dir $(CATALOG_DIR) \
		--epochs 2000 \
		--n-train 40
	@echo "Results saved to artifacts/gmpe_residual_results.json"

test-catalog-generalization: sanity-checks pga-advanced intensity-prediction gmpe-residual
	@echo ""
	@echo "========================================================================"
	@echo "CATALOG GENERALIZATION TESTS COMPLETE"
	@echo "========================================================================"
	@echo "Results:"
	@echo "  - Sanity checks: $(SANITY_RESULTS)"
	@echo "  - PGA prediction: $(PGA_RESULTS)"
	@echo ""
	@echo "Key findings:"
	@echo "  - Waveform prediction: r ≈ 0 (fails at all levels)"
	@echo "  - PGA prediction: r ≈ 0.2-0.4 (works with physics-informed loss)"
	@echo "========================================================================"

reproduce: clean-all
	@echo "========================================================================"
	@echo "REPRODUCING ALL PAPER RESULTS"
	@echo "========================================================================"
	@$(MAKE) install
	@$(MAKE) generate-checkerboard
	@$(MAKE) train-phase1-baseline
	@$(MAKE) train-phase2-borehole
	@$(MAKE) train-phase3-dispersion
	@$(MAKE) train-phase4-joint
	@$(MAKE) run-ensemble-baseline
	@$(MAKE) train-mcdo
	@$(MAKE) test-energy-conservation
	@$(MAKE) plot-energy-heterogeneous
	@$(MAKE) save-waveforms
	@$(MAKE) train-2d
	@$(MAKE) test-2d
	@$(MAKE) cross-event-generalization
	@$(MAKE) plot-paper-figures
	@echo ""
	@echo "========================================================================"
	@echo "REPRODUCTION COMPLETE"
	@echo "========================================================================"
	@echo "All results have been regenerated. Check:"
	@echo "  - artifacts/       (trained models & results)"
	@echo "  - figures/         (visualizations)"
	@echo "  - data/waveforms/  (waveform predictions)"
	@echo "========================================================================"

paper:
	cd docs/paper && pdflatex main.tex >/dev/null && pdflatex main.tex >/dev/null

clean:
	rm -rf artifacts figures

clean-all:
	@echo "Running comprehensive cleanup..."
	$(ACTIVATE); $(PYTHON) scripts/clean_all.py || true
	@echo "Cleanup complete!"

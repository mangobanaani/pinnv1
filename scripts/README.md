# Scripts Directory

This directory contains Python scripts for training, evaluating, and analyzing Physics-Informed Neural Networks for earthquake early warning.

## Quick Reference

**Data Setup:**
```bash
python download_philippine_earthquakes.py --all
python generate_checkerboard_synthetic.py
```

**Key Experiments:**
```bash
python sanity_checks.py              # Part 2: Waveform prediction limits
python pga_advanced.py               # Part 4: PGA prediction methods
python gmpe_residual_prediction.py   # Part 4: Optimal approach (r=0.943)
```

**Paper Figures:**
```bash
python plot_four_phase_comparison.py
python plot_ensemble_convergence.py
```

---

## Data Download & Generation

### Download Scripts
- **download_philippine_earthquakes.py** - Download earthquake waveforms from USGS/IRIS for Philippine events
- **download_philippine_catalog.py** - Download 50-event Philippine catalog metadata
- **download_all_real_waveforms.py** - Download all real waveform datasets
- **download_real_waveforms.py** - Download specific real earthquake waveforms

### Synthetic Data Generation
- **generate_checkerboard_synthetic.py** - Generate synthetic checkerboard velocity models for testing
- **generate_synthetic_boreholes.py** - Create synthetic borehole observations from checkerboard models
- **generate_dispersion_curves.py** - Generate Rayleigh wave dispersion curves
- **generate_pwave_travel_times.py** - Generate P-wave travel time data for eikonal testing
- **generate_borehole_density_sweep.py** - Create multiple borehole configurations (4, 16, 36, 64 boreholes)

### Data Utilities
- **extract_travel_times.py** - Extract P/S-wave arrival times from waveforms
- **extract_travel_times_snapshots.py** - Extract travel times from snapshot data
- **diagnose_data_quality.py** - Check data integrity and quality metrics
- **real_data_preview.py** - Preview real earthquake waveform datasets
- **clean_all.py** - Clean up artifacts, figures, and generated data

---

## Training Scripts

### Core PINN Training
- **train_real_data.py** - Train PINN on real earthquake waveforms (Mindanao, Bohol, Negros)
- **train_synthetic_1d.py** - Train 1D PINN for numerical validation
- **train_pinn_2d.py** - Train 2D PINN with heterogeneous media
- **train_mindanao_amplitude_fixed.py** - Train MCDO PINN with dropout for uncertainty quantification

### Velocity Inversion (Paper Phases)
- **train_pinn_borehole.py** - Phase 2: Train with sparse borehole constraints
- **train_pinn_dispersion.py** - Phase 3: Train with dispersion curve constraints
- **train_pinn_joint.py** - Phase 4: Joint inversion (travel-time + dispersion)
- **test_checkerboard_inversion.py** - Phase 1: Surface-only baseline inversion

### Advanced Methods
- **train_adaptive_inversion.py** - Adaptive loss weighting + velocity inversion
- **train_curriculum_learning.py** - Curriculum learning with progressive refinement
- **train_fno_inversion.py** - Fourier Neural Operator for velocity inversion
- **train_fno_elastic_inversion.py** - FNO for elastic wave inversion
- **improved_inversion_with_traveltime.py** - Enhanced inversion with travel-time data

---

## Evaluation & Analysis

### Core Evaluation
- **sanity_checks.py** - Part 2: Test waveform predictability limits (within-event, cross-event, overfit tests)
- **evaluate_all_phases.py** - Evaluate all four paper phases (baseline → joint inversion)
- **evaluate_borehole_inversion.py** - Evaluate Phase 2 borehole results
- **evaluate_enhanced_checkpoint.py** - Evaluate enhanced travel-time checkpoints
- **evaluate_joint_inversion.py** - Evaluate Phase 4 joint inversion performance

### Cross-Event Generalization
- **cross_event_generalization.py** - Test generalization to unseen earthquakes (train: Negros+Bohol, test: Mindanao)
- **analyze_cross_event.py** - Analyze cross-event prediction results

### Catalog-Based Experiments (50 Events)
- **pga_advanced.py** - Part 4: Advanced PGA prediction (7 methods, 162 configurations)
- **intensity_prediction.py** - Compare GMPEs vs neural networks for intensity prediction
- **gmpe_residual_prediction.py** - Optimal approach: predict AS14 GMPE residuals (r=0.943)
- **source_conditioned_catalog.py** - Source-conditioned predictions on full catalog
- **source_conditioned_pinn.py** - PINN with earthquake source parameters
- **true_pinn_catalog.py** - Pure PINN approach on catalog data

### Ensemble Analysis
- **analyze_ensemble.py** - Analyze N=50 ensemble convergence and uncertainty
- **compare_two_ensembles.py** - Compare two ensemble runs
- **preview_ensemble.py** - Preview ensemble statistics during training

### Ablation Studies
- **architecture_ablation.py** - Systematic architecture search (depth, width, features)
- **architecture_sweep.py** - Hyperparameter sweep over architectures
- **create_ablation_matrix.py** - Create ablation study matrix
- **run_lambda_ablation.py** - Ablation over loss weight parameters
- **method_matrix.py** - 162-configuration systematic search (Part 4)

### Baseline Comparisons
- **fwi_baseline.py** - Full-waveform inversion baseline
- **fwi_multiscale.py** - Multiscale FWI for comparison
- **compare_baseline_vs_enhanced.py** - Compare baseline vs enhanced methods
- **compare_inversion_methods.py** - Compare velocity inversion approaches
- **analyze_baseline_checkerboards.py** - Analyze baseline checkerboard results

### Other Analysis
- **analyze_travel_time_picks.py** - Analyze P/S-wave arrival time picks
- **study_borehole_density.py** - Study effect of borehole density on inversion
- **run_borehole_density_sweep.py** - Run sweep over borehole configurations
- **calculate_warning_time.py** - Calculate achievable early warning times
- **advanced_transfer.py** - Transfer learning experiments
- **transferable_pinn.py** - Test PINN transferability across events
- **velocity_uncertainty.py** - Quantify velocity model uncertainty

---

## Visualization & Plotting

### Paper Figures
- **plot_four_phase_comparison.py** - Main results: 4-phase velocity inversion comparison
- **plot_four_phase_final.py** - Final polished version of 4-phase figure
- **plot_ensemble_convergence.py** - Ensemble convergence analysis (N=1 to N=50)
- **create_combined_checkerboard_figure.py** - Combined checkerboard results figure
- **create_manuscript_checkerboard_figure.py** - Manuscript-quality checkerboard figure

### Waveform & Energy Plots
- **plot_amplitude_comparison.py** - Compare predicted vs true amplitudes
- **plot_energy_heterogeneous.py** - Energy conservation in heterogeneous media
- **save_waveforms.py** - Generate and save waveform predictions with uncertainty

### Velocity Visualization
- **visualize_velocity_inversion.py** - Visualize inverted velocity structures
- **visualize_velocity_uncertainty.py** - Visualize velocity uncertainty maps
- **visualize_pinning_effect.py** - Visualize PINN pinning effect phenomenon

### Other Plotting
- **predict_early_warning.py** - Generate early warning predictions and plots
- **fill_results_template.py** - Fill results template with experiment data

---

## Validation & Testing

### PDE Validation
- **test_pde_2d.py** - Validate 2D PDE implementation
- **test_energy_conservation.py** - Unit tests for energy conservation
- **analytical_validation.py** - Validate against analytical solutions
- **specfem2d_validation.py** - Cross-validate against SPECFEM2D numerical solver

---

## Script Categories Summary

| Category | Count | Purpose |
|----------|-------|---------|
| Data Download | 4 | Download earthquake data from USGS/IRIS |
| Data Generation | 5 | Generate synthetic test data |
| Data Utilities | 4 | Extract features, diagnose quality |
| Training | 13 | Train PINNs with various methods |
| Core Evaluation | 5 | Evaluate paper phases and checkpoints |
| Experiments | 7 | Catalog-based experiments (50 events) |
| Analysis | 12 | Ablation studies, comparisons, ensembles |
| Visualization | 10 | Generate paper figures and plots |
| Validation | 4 | PDE validation and testing |
| **Total** | **77** | |

---

## Common Usage Patterns

### Full Paper Reproduction
```bash
# 1. Download data
python download_philippine_earthquakes.py --all

# 2. Generate synthetic data
python generate_checkerboard_synthetic.py
python generate_synthetic_boreholes.py
python generate_dispersion_curves.py
python generate_pwave_travel_times.py

# 3. Train all phases
python test_checkerboard_inversion.py       # Phase 1
python train_pinn_borehole.py               # Phase 2
python train_pinn_dispersion.py             # Phase 3
python train_pinn_joint.py                  # Phase 4

# 4. Run ensemble validation
bash run_ensemble_baseline.sh 50 false

# 5. Generate figures
python plot_four_phase_comparison.py
python plot_ensemble_convergence.py
```

### Quick Experiments
```bash
# Test waveform prediction limits
python sanity_checks.py --epochs 500

# Run 162-configuration search
python method_matrix.py --n-train 40 --epochs 1000

# Optimal GMPE-residual approach
python gmpe_residual_prediction.py --epochs 2000
```

### Data Exploration
```bash
# Preview earthquake data
python real_data_preview.py --dataset data/real_waveforms

# Check data quality
python diagnose_data_quality.py

# Extract travel times
python extract_travel_times.py
```

---

## Notes

- Most scripts support `--help` flag for detailed usage
- Experiments save results to `artifacts/`
- Figures save to `figures/` (excluded from git)
- See `Makefile` for automated workflows
- Scripts use configuration from `pinn_warning/config.py`

# PINN Warning

Core library for Physics-Informed Neural Networks applied to earthquake early warning.

## Modules

**Models:**
- `model.py` - PINN model with Fourier features and physics-informed loss
- `model_mcdo.py` - Monte Carlo Dropout variant for uncertainty quantification

**Physics:**
- `physics.py` - 1D elastic wave equation PDE residuals
- `physics2d.py` - 2D elastic wave equation
- `physics_nd.py` - N-dimensional elastic wave physics

**Data Handling:**
- `data.py` - 1D wave data loaders
- `data2d.py` - 2D wave data loaders
- `data_nd.py` - N-dimensional data loaders
- `real_data.py` - Real earthquake waveform processing

**Training:**
- `training.py` - 1D training loop
- `training2d.py` - 2D training loop
- `training_nd.py` - N-dimensional training loop
- `adaptive.py` - Adaptive loss weighting (GradNorm, inverse gradient magnitude)

**Features & Utils:**
- `features.py` - Fourier feature embeddings for high-frequency learning
- `evaluation.py` - Model evaluation and metrics
- `experiments.py` - Experiment configuration and runners
- `energy_utils.py` - Energy conservation analysis
- `velocity.py` - Velocity model parameterizations
- `visualization.py` - Plotting utilities

**Configuration:**
- `config.py` - Default hyperparameters and settings
- `pde_2d.py` - 2D PDE utilities
- `relobralo.py` - Relocate Broadly (reLoBraLo) algorithm utilities

## Usage

```python
from pinn_warning.model import PINN
from pinn_warning.physics import compute_pde_residual
from pinn_warning.training import train_pinn

# Create model
pinn = PINN(hidden_dim=256, depth=8, n_fourier=128)

# Train with physics-informed loss
train_pinn(pinn, data, lambda_pde=1.0, lambda_data=1000.0)
```

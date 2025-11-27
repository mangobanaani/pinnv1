# Source (Advanced Components)

Advanced neural network architectures and physics solvers for specialized experiments.

## models/

Neural network architectures beyond standard PINNs:

- `fno_2d.py` - Fourier Neural Operator for 2D wave propagation
- `fno_pointcloud.py` - Point cloud FNO for irregular geometries
- `velocity_network_3d.py` - 2.5D velocity neural network for inversion

## physics/

Specialized physics solvers and calculators:

- `dispersion_calculator.py` - Rayleigh wave dispersion curve computation
- `dispersion_solver.py` - Surface wave dispersion solver (Thomson-Haskell method)
- `eikonal_solver.py` - Eikonal equation solver for travel-time computation
- `fourier_derivatives.py` - Spectral derivatives via FFT for high-accuracy gradients
- `full_elastic.py` - Full elastic wave equation (P+S waves coupled)

## Usage

These modules support specialized experiments:
- Velocity inversion using dispersion curves
- Travel-time tomography via eikonal solver
- FNO-based surrogate models for fast forward simulation
- High-accuracy derivative computation for complex physics

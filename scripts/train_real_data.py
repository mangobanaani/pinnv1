#!/usr/bin/env python
"""Train PINN on real earthquake wavefield snapshots for early warning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402, N812
from tqdm import trange  # noqa: E402

from pinn_warning.features import FourierFeatures, FourierFeaturesConfig  # noqa: E402


class Normalizer:
    """Simple MinMax normalizer for inputs and outputs."""
    def __init__(self, data: torch.Tensor, feature_range=(-1, 1)):
        self.min = data.min(dim=0, keepdim=True)[0]
        self.max = data.max(dim=0, keepdim=True)[0]
        self.range = feature_range
        # Avoid division by zero
        self.scale = self.max - self.min
        self.scale[self.scale == 0] = 1.0

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_std = (x - self.min) / self.scale
        return x_std * (self.range[1] - self.range[0]) + self.range[0]

    def decode(self, x_norm: torch.Tensor) -> torch.Tensor:
        x_std = (x_norm - self.range[0]) / (self.range[1] - self.range[0])
        return x_std * self.scale + self.min
    
    def to(self, device):
        self.min = self.min.to(device)
        self.max = self.max.to(device)
        self.scale = self.scale.to(device)
        return self


def load_real_wavefield_data(data_path: str, device: torch.device):
    """Load real earthquake wavefield snapshot data."""
    data = torch.load(data_path, map_location=device, weights_only=False)

    inputs = data["inputs"].to(device)  # [N, 7]: x, y, t, epi_x, epi_y, mag, depth
    outputs = data["outputs"].to(device)  # [N, 2]: p_amp, s_amp
    metadata = data["metadata"]

    print(f"\nLoaded {inputs.shape[0]} samples from {metadata['earthquake']['name']}")
    print(f"Time snapshots: {metadata['snapshot_times']}")
    print(f"Domain: {metadata['domain_bounds']}")
    print(f"P-wave amplitude range: [{outputs[:, 0].min():.4e}, {outputs[:, 0].max():.4e}]")
    print(f"S-wave amplitude range: [{outputs[:, 1].min():.4e}, {outputs[:, 1].max():.4e}]")

    return inputs, outputs, metadata


def split_train_val(inputs: torch.Tensor, outputs: torch.Tensor, val_fraction: float = 0.2):
    """Split data into training and validation sets."""
    n_samples = inputs.shape[0]
    indices = torch.randperm(n_samples)

    val_size = int(n_samples * val_fraction)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    return (inputs[train_idx], outputs[train_idx], inputs[val_idx], outputs[val_idx])


class RealDataPINN(nn.Module):
    """PINN for real earthquake wavefield prediction.

    Input: (x, y, t, epicenter_x, epicenter_y, magnitude, depth)
    Output: (p_amplitude, s_amplitude)
    """

    def __init__(
        self, hidden_dim: int = 256, depth: int = 8, fourier_features: FourierFeatures | None = None
    ):
        super().__init__()

        self.ff = fourier_features
        # Fourier features: original(7) + sin(128) + cos(128) = 7 + 256 = 263
        if fourier_features and fourier_features.config.enabled:
            # We will concatenate original inputs with Fourier features
            input_dim = 7 + 2 * fourier_features.config.num_frequencies
        else:
            input_dim = 7

        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, 2))  # p_amp, s_amp

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, 7] -> [N, 2]"""
        if self.ff:
            # Explicitly concatenate original input with Fourier embeddings
            # to match the input_dim calculation in __init__
            x_proj = self.ff.encode(x)
            x = torch.cat([x, x_proj], dim=-1)
            
        return self.network(x)


def compute_physics_loss(model: RealDataPINN, inputs: torch.Tensor, input_normalizer: Normalizer, output_normalizer: Normalizer, gamma: float = 0.01):
    """Compute wave equation residuals for PDE physics loss.

    Wave equation with damping: ∂²u/∂t² + γ∂u/∂t - c²∇²u = 0
    """
    # We need gradients w.r.t the NORMALIZED inputs that enter the model
    # But physics is defined in PHYSICAL coordinates.
    # Chain rule: d/dx_phys = d/dx_norm * dx_norm/dx_phys
    # dx_norm/dx_phys = 1 / scale
    
    # To simplify, we can just feed normalized inputs and scale the derivatives
    # Or, we can unnormalize inside. 
    # Let's assume 'inputs' passed here are already normalized (batch_in).
    
    inputs_grad = inputs.clone().requires_grad_(True)
    
    # Predict (outputs are normalized)
    preds_norm = model(inputs_grad)
    
    # We need to compute derivatives of the PHYSICAL output w.r.t PHYSICAL input
    # u_phys = u_norm * out_scale + out_min
    # x_phys = x_norm * in_scale + in_min
    
    # It's cleaner to compute derivatives in normalized space and apply chain rule factors
    # Factor for 1st derivative w.r.t x: (out_scale / in_scale_x)
    # Factor for 2nd derivative w.r.t x: (out_scale / in_scale_x^2)
    
    # Extract scales
    in_scale = input_normalizer.scale  # [7]
    out_scale = output_normalizer.scale # [2]
    
    # Time scale (index 2)
    dt_factor = 1.0 / in_scale[2]
    dt2_factor = 1.0 / (in_scale[2]**2)
    
    # Space scales (x=0, y=1)
    dx2_factor = 1.0 / (in_scale[0]**2)
    dy2_factor = 1.0 / (in_scale[1]**2)

    # Compute gradients for P-wave (idx 0) and S-wave (idx 1)
    u_p = preds_norm[:, 0:1]
    u_s = preds_norm[:, 1:2]

    # --- P-wave Derivatives (Normalized Space) ---
    grads_p = torch.autograd.grad(u_p.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_p_t_norm = grads_p[:, 2:3]
    u_p_x_norm = grads_p[:, 0:1]
    u_p_y_norm = grads_p[:, 1:2]
    
    grads_p_t = torch.autograd.grad(u_p_t_norm.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_p_tt_norm = grads_p_t[:, 2:3]
    
    grads_p_x = torch.autograd.grad(u_p_x_norm.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_p_xx_norm = grads_p_x[:, 0:1]
    
    grads_p_y = torch.autograd.grad(u_p_y_norm.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_p_yy_norm = grads_p_y[:, 1:2]

    # --- S-wave Derivatives (Normalized Space) ---
    grads_s = torch.autograd.grad(u_s.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_s_t_norm = grads_s[:, 2:3]
    u_s_x_norm = grads_s[:, 0:1]
    u_s_y_norm = grads_s[:, 1:2]
    
    grads_s_t = torch.autograd.grad(u_s_t_norm.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_s_tt_norm = grads_s_t[:, 2:3]
    
    grads_s_x = torch.autograd.grad(u_s_x_norm.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_s_xx_norm = grads_s_x[:, 0:1]
    
    grads_s_y = torch.autograd.grad(u_s_y_norm.sum(), inputs_grad, create_graph=True, retain_graph=True)[0]
    u_s_yy_norm = grads_s_y[:, 1:2]

    # --- Convert to Physical Derivatives ---
    # Note: We don't multiply by out_scale yet, we can factor it out or apply it to the whole residual.
    # Let's apply it to make the residual have physical units (amplitude/s^2)
    
    # P-wave
    u_p_t_phys = u_p_t_norm * dt_factor * out_scale[0]
    u_p_tt_phys = u_p_tt_norm * dt2_factor * out_scale[0]
    u_p_xx_phys = u_p_xx_norm * dx2_factor * out_scale[0]
    u_p_yy_phys = u_p_yy_norm * dy2_factor * out_scale[0]
    
    # S-wave
    u_s_t_phys = u_s_t_norm * dt_factor * out_scale[1]
    u_s_tt_phys = u_s_tt_norm * dt2_factor * out_scale[1]
    u_s_xx_phys = u_s_xx_norm * dx2_factor * out_scale[1]
    u_s_yy_phys = u_s_yy_norm * dy2_factor * out_scale[1]

    # Wave velocities (km/s)
    c_p = 6.0
    c_s = 3.5

    # Wave equation residuals with DAMPING
    # ∂²u/∂t² + γ∂u/∂t - c²∇²u = 0
    residual_p = u_p_tt_phys + gamma * u_p_t_phys - c_p**2 * (u_p_xx_phys + u_p_yy_phys)
    residual_s = u_s_tt_phys + gamma * u_s_t_phys - c_s**2 * (u_s_xx_phys + u_s_yy_phys)

    return F.mse_loss(residual_p, torch.zeros_like(residual_p)) + F.mse_loss(
        residual_s, torch.zeros_like(residual_s)
    )


def train_real_data_pinn(
    data_path: str,
    epochs: int = 5000,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    hidden_dim: int = 256,
    depth: int = 8,
    fourier_freqs: int = 128,
    fourier_sigma: float = 1.0,
    lambda_data: float = 100000.0,  # Updated default
    lambda_pde: float = 1.0,
    gamma: float = 0.01,            # Added damping param
    checkpoint_path: str = "artifacts/pinn_real_data.pt",
    device: str | None = None,
):
    """Train PINN on real earthquake wavefield data."""

    # Setup device
    if device:
        dev = torch.device(device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    print(f"\nUsing device: {dev}")

    # Load data
    inputs, outputs, metadata = load_real_wavefield_data(data_path, dev)
    
    # --- Normalization ---
    # Normalize inputs to [-1, 1]
    in_norm = Normalizer(inputs, feature_range=(-1, 1)).to(dev)
    inputs_norm = in_norm.encode(inputs)
    
    # Normalize outputs to [-1, 1] (or standard scaler, but minmax is fine for bounded amplitude)
    out_norm = Normalizer(outputs, feature_range=(-1, 1)).to(dev)
    outputs_norm = out_norm.encode(outputs)
    
    print(f"Data normalized. Input range: {in_norm.range}, Output range: {out_norm.range}")

    train_in, train_out, val_in, val_out = split_train_val(inputs_norm, outputs_norm)

    print(f"\nTraining samples: {train_in.shape[0]}")
    print(f"Validation samples: {val_in.shape[0]}")

    # Create model
    ff_cfg = FourierFeaturesConfig(
        enabled=fourier_freqs > 0, num_frequencies=fourier_freqs, sigma=fourier_sigma
    )
    ff = FourierFeatures(ff_cfg, input_dim=7) if fourier_freqs > 0 else None

    model = RealDataPINN(hidden_dim=hidden_dim, depth=depth, fourier_features=ff).to(dev)

    print(f"\nModel: {depth} layers × {hidden_dim} neurons")
    print(f"Fourier features: {fourier_freqs} frequencies, σ={fourier_sigma}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    best_val_loss = float("inf")

    loop = trange(epochs, desc="Training PINN on real data")
    for epoch in loop:
        # Sample mini-batch
        indices = torch.randperm(train_in.shape[0])[:batch_size]
        batch_in = train_in[indices]
        batch_out = train_out[indices]

        # Forward pass
        preds = model(batch_in)

        # Data fitting loss
        loss_data = F.mse_loss(preds, batch_out)

        # Physics loss (wave equation)
        # Note: We pass the normalizers to compute derivatives correctly
        loss_pde = compute_physics_loss(model, batch_in, in_norm, out_norm, gamma=gamma)

        # Total loss
        total_loss = lambda_data * loss_data + lambda_pde * loss_pde

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Validation
        if epoch % 100 == 0:
            with torch.no_grad():
                val_preds = model(val_in)
                val_loss = F.mse_loss(val_preds, val_out)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "epoch": epoch,
                            "val_loss": val_loss.item(),
                            "metadata": metadata,
                            # Save normalizers for inference
                            "input_min": in_norm.min,
                            "input_scale": in_norm.scale,
                            "output_min": out_norm.min,
                            "output_scale": out_norm.scale,
                        },
                        checkpoint_path,
                    )

                loop.set_postfix(
                    {
                        "data": loss_data.item(),
                        "pde": loss_pde.item(),
                        "val": val_loss.item(),
                    }
                )

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoint saved to: {checkpoint_path}")

    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PINN on real earthquake wavefield data")
    parser.add_argument(
        "--data",
        type=str,
        default="data/real_waveforms/mindanao_2019_processed.pt",
        help="Path to wavefield snapshot data",
    )
    parser.add_argument("--epochs", type=int, default=5000, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden layer width")
    parser.add_argument("--depth", type=int, default=8, help="Number of hidden layers")
    parser.add_argument(
        "--fourier-freqs", type=int, default=128, help="Fourier feature frequencies"
    )
    parser.add_argument("--fourier-sigma", type=float, default=1.0, help="Fourier feature sigma")
    parser.add_argument(
        "--lambda-data", type=float, default=100000.0, help="Weight for data fitting loss"
    )
    parser.add_argument("--lambda-pde", type=float, default=1.0, help="Weight for PDE physics loss")
    parser.add_argument("--gamma", type=float, default=0.01, help="Damping coefficient")
    parser.add_argument(
        "--checkpoint", type=str, default="artifacts/pinn_real_data.pt", help="Checkpoint path"
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda/mps)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_real_data_pinn(
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        fourier_freqs=args.fourier_freqs,
        fourier_sigma=args.fourier_sigma,
        lambda_data=args.lambda_data,
        lambda_pde=args.lambda_pde,
        gamma=args.gamma,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )


if __name__ == "__main__":
    main()

"""Plotting helpers for manuscript-quality figures."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import torch

from .config import PhysicsConfig
from .experiments import ExperimentResult
from .physics import make_inputs, synthetic_wave_field
from .training import LossBreakdown


def plot_waveforms(
    model,
    physics: PhysicsConfig,
    locations: Sequence[float],
    save_path: str | Path,
    time_steps: int = 600,
    uncertainty_samples: int = 0,
    noise_std: float = 0.0,
) -> None:
    """Overlay reference and PINN-predicted waveforms at several locations."""

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    t = torch.linspace(*physics.domain_t, time_steps, device=device).unsqueeze(1)
    fig, axes = plt.subplots(len(locations), 1, figsize=(6, 3 * len(locations)), sharex=True)
    if len(locations) == 1:
        axes = [axes]
    for ax, loc in zip(axes, locations):
        x = torch.full_like(t, loc)
        truth = synthetic_wave_field(x, t, physics).cpu()
        preds, std, interval = _predict_series(
            model, x, t, samples=uncertainty_samples, noise_std=noise_std
        )
        time_axis = t[:, 0].cpu().numpy()
        ax.plot(time_axis, truth[:, 0].numpy(), label="P true", color="C0", linewidth=2)
        ax.plot(time_axis, preds[:, 0].numpy(), label="P PINN", color="C0", linestyle="--")
        if interval is not None:
            lower, upper = interval
            ax.fill_between(
                time_axis, lower[:, 0].numpy(), upper[:, 0].numpy(), color="C0", alpha=0.15
            )
        ax.plot(time_axis, truth[:, 1].numpy(), label="S true", color="C1", linewidth=2)
        ax.plot(time_axis, preds[:, 1].numpy(), label="S PINN", color="C1", linestyle="--")
        if interval is not None:
            lower, upper = interval
            ax.fill_between(
                time_axis, lower[:, 1].numpy(), upper[:, 1].numpy(), color="C1", alpha=0.15
            )
        ax.set_ylabel(f"u(x={loc:.1f} km)")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    axes[0].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_loss_history(history: Iterable[LossBreakdown], save_path: str | Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [h.pde for h in history], label="PDE loss")
    ax.plot(epochs, [h.ic for h in history], label="IC loss")
    ax.plot(epochs, [h.bc for h in history], label="BC loss")
    ax.plot(epochs, [h.sensor for h in history], label="Sensor loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_lead_time(results: Sequence[ExperimentResult | dict], save_path: str | Path) -> None:
    """Scatter plot of warning lead time vs sensor offset for a suite."""

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    offsets = []
    leads = []
    for res in results:
        if isinstance(res, ExperimentResult):
            sensor = res.config.warning.sensor_location
            city = res.config.warning.city_location
            lead = res.warning.lead_time
        else:
            sensor = res["warning_config"]["sensor_location"]
            city = res["warning_config"]["city_location"]
            lead = res["warning"]["lead_time"]
        offsets.append(city - sensor)
        leads.append(lead)
    ax.scatter(offsets, leads, c="C2", s=40)
    ax.set_xlabel("City - Sensor Offset (km)")
    ax.set_ylabel("Lead Time (s)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def _predict_series(
    model,
    x: torch.Tensor,
    t: torch.Tensor,
    samples: int = 0,
    noise_std: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
    """Return mean, std, and percentile interval predictions over samples."""

    if samples and samples > 1:
        preds = []
        for _ in range(samples):
            model.train()
            with torch.no_grad():
                preds.append(model(make_inputs(x, t)))
        stack = torch.stack(preds).cpu()
        if noise_std > 0:
            stack += noise_std * torch.randn_like(stack)
        mean = stack.mean(dim=0)
        std = stack.std(dim=0, unbiased=False)
        lower = torch.quantile(stack, 0.05, dim=0)
        upper = torch.quantile(stack, 0.95, dim=0)
        model.eval()
        return mean, std, (lower, upper)
    model.eval()
    with torch.no_grad():
        preds = model(make_inputs(x, t)).cpu()
    return preds, None, None

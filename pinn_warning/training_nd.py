"""Generalized trainer for N-dimensional PINN experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F  # noqa: N812
from tqdm import trange

from .adaptive import AdaptiveCollocationSampler
from .config import TrainingConfig
from .data_nd import TrainingBatchND, assemble_dataset_nd, build_batch_nd, sample_collocation_nd
from .physics_nd import PhysicsNDConfig, wave_equation_residual_nd


@dataclass
class LossBreakdownND:
    pde: float
    ic: float
    bc: float
    sensor: float


class TrainerND:
    def __init__(
        self,
        model,
        physics: PhysicsNDConfig,
        config: TrainingConfig,
        sensor_location: Tuple[float, ...],
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.physics = physics
        self.config = config
        self.sensor_location = sensor_location
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.training_data = assemble_dataset_nd(physics, config, sensor_location, self.device)
        self.history: List[LossBreakdownND] = []
        self.adaptive_sampler = None
        self._adaptive_last_refresh = -999
        self._adaptive_log_path = (
            Path(config.adaptive_log_path) if config.adaptive_log_path else None
        )
        if self._adaptive_log_path:
            self._adaptive_log_path.parent.mkdir(parents=True, exist_ok=True)
        if getattr(config, "adaptive", None) and config.adaptive.enabled:
            self.adaptive_sampler = AdaptiveCollocationSampler(
                physics,
                config,
                config.adaptive,
                self.device,
                sampler_fn=lambda n, phys, dev: sample_collocation_nd(n, phys, dev),
                residual_fn=lambda model, batch, phys: wave_equation_residual_nd(
                    model, batch["coords"], batch["t"], phys, detach=True
                ),
            )

    def _loss_pde(self, batch: TrainingBatchND) -> torch.Tensor:
        residual = wave_equation_residual_nd(
            self.model, batch.coords["coords"], batch.coords["t"], self.physics
        )
        zero = torch.zeros_like(residual["p"])
        return F.mse_loss(residual["p"], zero) + F.mse_loss(residual["s"], zero)

    def _loss_bc(self, batch: TrainingBatchND) -> torch.Tensor:
        coords = batch.boundary["coords"]
        t = batch.boundary["t"]
        preds = self.model(torch.cat([coords, t], dim=1))
        return F.mse_loss(preds, batch.boundary["target"])

    def _loss_ic(self, batch: TrainingBatchND) -> torch.Tensor:
        coords = batch.initial["coords"]
        t = batch.initial["t"]
        preds = self.model(torch.cat([coords, t], dim=1))
        return F.mse_loss(preds, batch.initial["target"])

    def _loss_sensor(self, batch: TrainingBatchND) -> torch.Tensor:
        coords = batch.sensors["coords"]
        t = batch.sensors["t"]
        preds = self.model(torch.cat([coords, t], dim=1))
        return F.mse_loss(preds, batch.sensors["target"])

    def train(self) -> LossBreakdownND:
        loop = trange(self.config.epochs, desc="TrainingND", unit="epoch")
        final = None
        for epoch in loop:
            self._maybe_refresh(epoch)
            batch = build_batch_nd(self.training_data, self.config.batch_size)
            t_limit = self._curriculum_limit(epoch)
            if t_limit is not None:
                batch = self._apply_curriculum(batch, t_limit)
            losses = {
                "pde": self._loss_pde(batch),
                "ic": self._loss_ic(batch),
                "bc": self._loss_bc(batch),
                "sensor": self._loss_sensor(batch),
            }
            total = (
                self.config.lambda_pde * losses["pde"]
                + self.config.lambda_ic * losses["ic"]
                + self.config.lambda_bc * losses["bc"]
                + self.config.lambda_sensor * losses["sensor"]
            )
            self.optimizer.zero_grad()
            total.backward()
            self.optimizer.step()
            final = LossBreakdownND(
                pde=losses["pde"].item(),
                ic=losses["ic"].item(),
                bc=losses["bc"].item(),
                sensor=losses["sensor"].item(),
            )
            self.history.append(final)
            loop.set_postfix({"loss": total.item()})
        self.save_checkpoint(self.config.checkpoint_path)
        history_path = Path(self.config.checkpoint_path).with_suffix(".nd.history.json")
        with history_path.open("w", encoding="utf-8") as handle:
            json.dump([asdict(item) for item in self.history], handle, indent=2)
        return final or LossBreakdownND(0.0, 0.0, 0.0, 0.0)

    def _maybe_refresh(self, epoch: int) -> None:
        if not self.adaptive_sampler:
            return
        cfg = self.config.adaptive
        if epoch < cfg.warmup_epochs:
            return
        if epoch - self._adaptive_last_refresh < cfg.refresh_interval:
            return
        new_points = self.adaptive_sampler.refresh(self.model)
        self.training_data = replace(self.training_data, coords=new_points)
        self._log_adaptive_points(epoch, new_points)
        self._adaptive_last_refresh = epoch

    def save_checkpoint(self, path: str | None = None) -> None:
        dest = path or self.config.checkpoint_path
        payload = {"model_state": self.model.state_dict(), "config": self.config.__dict__}
        ff = getattr(self.model, "ff", None)
        basis = getattr(ff, "get_basis", lambda: None)() if ff else None
        if basis is not None:
            payload["fourier_basis"] = basis.detach().cpu()
        torch.save(payload, dest)

    def _curriculum_limit(self, epoch: int) -> float | None:
        if not getattr(self.config, "curriculum_steps", 0):
            return None
        steps = max(1, self.config.curriculum_steps)
        frac = min(1.0, (epoch + 1) / steps)
        t0, t1 = self.physics.domain_t
        return t0 + frac * (t1 - t0)

    def _apply_curriculum(self, batch: TrainingBatchND, t_limit: float) -> TrainingBatchND:
        mask = batch.coords["t"].squeeze(-1) <= t_limit
        if mask.sum() == 0:
            return batch
        batch.coords = {k: v[mask] for k, v in batch.coords.items()}
        return batch

    def _log_adaptive_points(self, epoch: int, points: Dict[str, torch.Tensor]) -> None:
        if not self._adaptive_log_path:
            return
        entry = {"epoch": epoch}
        for key, value in points.items():
            tensor = value.detach().cpu()
            entry[f"{key}_min"] = float(tensor.min().item())
            entry[f"{key}_max"] = float(tensor.max().item())
            entry[f"{key}_mean"] = float(tensor.mean().item())
        with self._adaptive_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

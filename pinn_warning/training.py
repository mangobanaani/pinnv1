"""Training loop for the wave-equation PINN."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F  # noqa: N812
from tqdm import trange

from .adaptive import AdaptiveCollocationSampler
from .config import PhysicsConfig, TrainingConfig
from .data import TrainingBatch, assemble_training_data, build_training_batch
from .physics import make_inputs, wave_equation_residual
from .relobralo import ReLoBRaLo


@dataclass
class LossBreakdown:
    pde: float
    ic: float
    bc: float
    sensor: float


class Trainer:
    def __init__(
        self,
        model,
        physics: PhysicsConfig,
        config: TrainingConfig,
        device: str | torch.device | None = None,
    ):
        if device:
            self.device = torch.device(device)
        else:
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        self.model = model.to(self.device)
        self.physics = physics
        self.config = config
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.training_data = assemble_training_data(physics, config, self.device)
        self.history: List[LossBreakdown] = []
        self.adaptive_sampler = None
        self._adaptive_last_refresh = -999
        self._adaptive_log_path = (
            Path(config.adaptive_log_path) if config.adaptive_log_path else None
        )
        if self._adaptive_log_path:
            self._adaptive_log_path.parent.mkdir(parents=True, exist_ok=True)
        if getattr(config, "adaptive", None) and config.adaptive.enabled:
            self.adaptive_sampler = AdaptiveCollocationSampler(
                physics, config, config.adaptive, self.device
            )

        # Initialize ReLoBRaLo adaptive loss balancing
        self.relobralo = None
        if getattr(config, "relobralo", None) and config.relobralo.enabled:
            loss_names = ["pde", "ic", "bc", "sensor"]
            self.relobralo = ReLoBRaLo(config.relobralo, loss_names)

    def _loss_collocation(self, batch: TrainingBatch) -> torch.Tensor:
        coll = batch.collocation
        residuals = wave_equation_residual(self.model, coll["x"], coll["t"], self.physics)
        target = torch.zeros_like(residuals["p"])
        loss_p = F.mse_loss(residuals["p"], target)
        loss_s = F.mse_loss(residuals["s"], target)
        return loss_p + loss_s

    def _loss_bc(self, batch: TrainingBatch) -> torch.Tensor:
        bc = batch.boundary
        preds = self.model(make_inputs(bc["x"], bc["t"]))
        return F.mse_loss(preds, bc["target"])

    def _loss_ic(self, batch: TrainingBatch) -> torch.Tensor:
        ic = batch.initial
        preds = self.model(make_inputs(ic["x"], ic["t"]))
        return F.mse_loss(preds, ic["target"])

    def _loss_sensor(self, batch: TrainingBatch) -> torch.Tensor:
        sensors = batch.sensors
        preds = self.model(make_inputs(sensors["x"], sensors["t"]))
        return F.mse_loss(preds, sensors["target"])

    def train(self) -> LossBreakdown:
        loop = trange(self.config.epochs, desc="Training", unit="epoch")
        final_breakdown: LossBreakdown | None = None
        for epoch in loop:
            self._maybe_refresh_collocation(epoch)
            mini_batch = build_training_batch(self.training_data, self.config.batch_size)
            t_limit = self._curriculum_limit(epoch)
            if t_limit is not None:
                mini_batch = self._apply_curriculum(mini_batch, t_limit)
            losses = {
                "pde": self._loss_collocation(mini_batch),
                "ic": self._loss_ic(mini_batch),
                "bc": self._loss_bc(mini_batch),
                "sensor": self._loss_sensor(mini_batch),
            }

            # Use ReLoBRaLo adaptive weights if enabled, otherwise use fixed lambdas
            if self.relobralo:
                loss_dict = {k: v.item() for k, v in losses.items()}
                weights = self.relobralo.update(loss_dict)
                total_loss = (
                    weights["pde"] * losses["pde"]
                    + weights["ic"] * losses["ic"]
                    + weights["bc"] * losses["bc"]
                    + weights["sensor"] * losses["sensor"]
                )
            else:
                total_loss = (
                    self.config.lambda_pde * losses["pde"]
                    + self.config.lambda_ic * losses["ic"]
                    + self.config.lambda_bc * losses["bc"]
                    + self.config.lambda_sensor * losses["sensor"]
                )
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            breakdown = LossBreakdown(
                pde=losses["pde"].item(),
                ic=losses["ic"].item(),
                bc=losses["bc"].item(),
                sensor=losses["sensor"].item(),
            )
            self.history.append(breakdown)
            final_breakdown = breakdown
            loop.set_postfix({"loss": total_loss.item()})

        self.save_checkpoint(self.config.checkpoint_path)
        history_path = Path(self.config.checkpoint_path).with_suffix(".history.json")
        with history_path.open("w", encoding="utf-8") as handle:
            json.dump([asdict(item) for item in self.history], handle, indent=2)
        if final_breakdown is None:
            final_breakdown = LossBreakdown(0.0, 0.0, 0.0, 0.0)
        return final_breakdown

    def _maybe_refresh_collocation(self, epoch: int) -> None:
        if not self.adaptive_sampler:
            return
        cfg = self.config.adaptive
        if epoch < cfg.warmup_epochs:
            return
        if epoch - self._adaptive_last_refresh < cfg.refresh_interval:
            return
        new_points = self.adaptive_sampler.refresh(self.model)
        self.training_data = replace(self.training_data, collocation=new_points)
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

    def load_checkpoint(self, path: str | None = None) -> None:
        dest = path or self.config.checkpoint_path
        payload = torch.load(dest, map_location=self.device)
        self.model.load_state_dict(payload["model_state"])
        ff = getattr(self.model, "ff", None)
        basis = payload.get("fourier_basis")
        if ff and basis is not None and hasattr(ff, "set_basis"):
            ff.set_basis(basis)

    def _curriculum_limit(self, epoch: int) -> float | None:
        if not getattr(self.config, "curriculum_steps", 0):
            return None
        steps = max(1, self.config.curriculum_steps)
        frac = min(1.0, (epoch + 1) / steps)
        t0, t1 = self.physics.domain_t
        return t0 + frac * (t1 - t0)

    def _apply_curriculum(self, batch: TrainingBatch, t_limit: float) -> TrainingBatch:
        mask = batch.collocation["t"].squeeze(-1) <= t_limit
        if mask.sum() == 0:
            return batch
        batch.collocation = {k: v[mask] for k, v in batch.collocation.items()}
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

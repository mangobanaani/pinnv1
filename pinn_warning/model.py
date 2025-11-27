"""Neural network backbone used for the wave PINN."""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


class Sin(nn.Module):
    def forward(self, x):  # pragma: no cover - trivial
        return torch.sin(x)


class WavePINN(nn.Module):
    """Lightweight fully-connected network with sinusoidal first layer."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 128,
        depth: int = 6,
        min_hidden_dim: int | None = None,
        min_depth: int | None = None,
        dropout: float = 0.0,
        fourier_features=None,  # type: FourierFeatures | None  # noqa: F821
    ):
        super().__init__()
        self.dropout_p = dropout
        self.ff = fourier_features
        effective_input_dim = input_dim
        if self.ff and self.ff.config.enabled:
            effective_input_dim = input_dim + 2 * self.ff.config.num_frequencies
        target_hidden = max(hidden_dim, min_hidden_dim or hidden_dim)
        target_depth = max(depth, min_depth or depth)
        layers = [nn.Linear(effective_input_dim, target_hidden), Sin()]
        for _ in range(target_depth - 1):
            layers += [nn.Linear(target_hidden, target_hidden), nn.Tanh()]
        layers.append(nn.Linear(target_hidden, 2))  # P and S components
        self.net = nn.Sequential(*layers)
        self.dropout_layers = nn.ModuleList()
        if self.dropout_p > 0:
            self._register_dropout_hooks()
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.ff and self.ff.config.enabled:
            inputs = self.ff.encode(inputs)
        return self.net(inputs)

    def gradients(
        self, inputs: torch.Tensor
    ) -> Iterable[torch.Tensor]:  # pragma: no cover - helper
        inputs.requires_grad_(True)
        outputs = self.forward(inputs)
        grads = torch.autograd.grad(outputs, inputs, torch.ones_like(outputs), create_graph=True)[0]
        return grads

    def _register_dropout_hooks(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Tanh):
                dropout_layer = nn.Dropout(self.dropout_p)
                self.dropout_layers.append(dropout_layer)

                def _hook(_module, _input, output, layer=dropout_layer):
                    return layer(output)

                module.register_forward_hook(_hook)

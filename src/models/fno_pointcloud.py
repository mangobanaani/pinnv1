"""FNO for Point Cloud Data (Irregular Grids).

Proper implementation that interpolates between point clouds and regular grids.
This is the standard approach for applying FNO to seismic data with irregular sensors.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Fourier convolution layer - same as before."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, 2)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, 2)
        )

    def compl_mul2d(self, input: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Complex multiplication."""
        op = torch.einsum("bixy,ioxy->boxy", input[..., 0], weights[..., 0]) - torch.einsum(
            "bixy,ioxy->boxy", input[..., 1], weights[..., 1]
        )
        op_imag = torch.einsum("bixy,ioxy->boxy", input[..., 0], weights[..., 1]) + torch.einsum(
            "bixy,ioxy->boxy", input[..., 1], weights[..., 0]
        )
        return torch.stack([op, op_imag], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, height, width)"""
        batchsize, _, size1, size2 = x.shape

        # FFT
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        x_ft = torch.stack([x_ft.real, x_ft.imag], dim=-1)

        # Multiply modes
        out_ft = torch.zeros(
            batchsize, self.out_channels, size1, x_ft.shape[3], 2,
            dtype=torch.float32, device=x.device
        )

        out_ft[:, :, : self.modes1, : self.modes2, :] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2, :], self.weights1
        )
        out_ft[:, :, -self.modes1 :, : self.modes2, :] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2, :], self.weights2
        )

        # iFFT
        out_ft_complex = torch.complex(out_ft[..., 0], out_ft[..., 1])
        x_out = torch.fft.irfft2(out_ft_complex, s=(size1, size2), dim=(-2, -1))

        return x_out


class PointCloudFNO2d(nn.Module):
    """FNO that handles point cloud input/output via interpolation.

    Architecture:
        Point Cloud → Interpolate to Grid → FNO Layers → Interpolate to Points
    """

    def __init__(
        self,
        modes1: int = 12,
        modes2: int = 12,
        width: int = 32,
        num_layers: int = 4,
        input_channels: int = 3,
        output_channels: int = 2,
        grid_size: int = 64,
    ):
        super().__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.num_layers = num_layers
        self.grid_size = grid_size

        # Lifting
        self.fc0 = nn.Linear(input_channels, self.width)

        # Fourier layers
        self.conv_layers = nn.ModuleList(
            [SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
             for _ in range(num_layers)]
        )
        self.w_layers = nn.ModuleList(
            [nn.Conv2d(self.width, self.width, 1) for _ in range(num_layers)]
        )

        # Projection
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, output_channels)

    def points_to_grid(
        self, points: torch.Tensor, values: torch.Tensor, grid_size: int
    ) -> torch.Tensor:
        """Interpolate point cloud to regular grid.

        Args:
            points: (batch, n_points, 2) - xy coordinates normalized to [0, 1]
            values: (batch, n_points, channels)
            grid_size: Grid resolution

        Returns:
            (batch, channels, grid_size, grid_size)
        """
        batch_size = points.shape[0]
        n_channels = values.shape[2]
        device = points.device

        # Create regular grid
        grid_x = torch.linspace(0, 1, grid_size, device=device)
        grid_y = torch.linspace(0, 1, grid_size, device=device)
        grid = torch.stack(torch.meshgrid(grid_x, grid_y, indexing="ij"), dim=-1)  # (grid, grid, 2)

        # Interpolate using inverse distance weighting (simple but effective)
        grid_values = torch.zeros(batch_size, grid_size, grid_size, n_channels, device=device)

        for b in range(batch_size):
            pts = points[b]  # (n_points, 2)
            vals = values[b]  # (n_points, channels)

            # Compute distances: (grid, grid, n_points)
            dist = torch.cdist(grid.reshape(-1, 2), pts).reshape(grid_size, grid_size, -1)

            # Inverse distance weighting
            eps = 1e-8
            weights = 1.0 / (dist + eps)  # (grid, grid, n_points)
            weights = weights / weights.sum(dim=-1, keepdim=True)

            # Weighted average
            grid_values[b] = torch.einsum("ijn,nc->ijc", weights, vals)

        return grid_values.permute(0, 3, 1, 2)  # (batch, channels, grid, grid)

    def grid_to_points(
        self, grid: torch.Tensor, points: torch.Tensor
    ) -> torch.Tensor:
        """Interpolate grid to point cloud using bilinear interpolation.

        Args:
            grid: (batch, channels, grid_size, grid_size)
            points: (batch, n_points, 2) - xy coordinates normalized to [0, 1]

        Returns:
            (batch, n_points, channels)
        """
        batch_size, n_channels, grid_h, grid_w = grid.shape
        n_points = points.shape[1]

        # MANUAL BILINEAR INTERPOLATION (avoids grid_sampler_2d_backward for PINN)
        # Convert normalized [0,1] coordinates to grid indices
        x_idx = points[:, :, 0] * (grid_w - 1)  # (batch, n_points)
        y_idx = points[:, :, 1] * (grid_h - 1)

        # Clamp to valid range
        x_idx = x_idx.clamp(0, grid_w - 1)
        y_idx = y_idx.clamp(0, grid_h - 1)

        # Get floor and ceil indices
        x0 = torch.floor(x_idx).long()
        x1 = (x0 + 1).clamp(max=grid_w - 1)
        y0 = torch.floor(y_idx).long()
        y1 = (y0 + 1).clamp(max=grid_h - 1)

        # Interpolation weights
        wx = x_idx - x0.float()
        wy = y_idx - y0.float()

        # Manual bilinear interpolation
        values = torch.zeros(batch_size, n_points, n_channels, device=grid.device, dtype=grid.dtype)

        for b in range(batch_size):
            for c in range(n_channels):
                # Get corner values
                q00 = grid[b, c, y0[b], x0[b]]  # (n_points,)
                q01 = grid[b, c, y1[b], x0[b]]
                q10 = grid[b, c, y0[b], x1[b]]
                q11 = grid[b, c, y1[b], x1[b]]

                # Bilinear interpolation
                values[b, :, c] = (1 - wx[b]) * (1 - wy[b]) * q00 + \
                                  (1 - wx[b]) * wy[b] * q01 + \
                                  wx[b] * (1 - wy[b]) * q10 + \
                                  wx[b] * wy[b] * q11

        return values  # (batch, n_points, channels)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyt: (batch, n_points, 3) or (n_points, 3) - coordinates

        Returns:
            (batch, n_points, 2) or (n_points, 2) - displacement
        """
        if xyt.ndim == 2:
            xyt = xyt.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        batch_size, n_points, _ = xyt.shape

        # Normalize spatial coordinates to [0, 1]
        xy = xyt[:, :, :2].clone()
        t = xyt[:, :, 2:3]

        x_min, x_max = xy[:, :, 0].min(), xy[:, :, 0].max()
        y_min, y_max = xy[:, :, 1].min(), xy[:, :, 1].max()

        xy_norm = torch.zeros_like(xy)
        xy_norm[:, :, 0] = (xy[:, :, 0] - x_min) / (x_max - x_min + 1e-8)
        xy_norm[:, :, 1] = (xy[:, :, 1] - y_min) / (y_max - y_min + 1e-8)

        # Lifting
        x_lifted = self.fc0(xyt)  # (batch, n_points, width)

        # Interpolate to grid
        x_grid = self.points_to_grid(xy_norm, x_lifted, self.grid_size)

        # FNO layers
        for conv, w in zip(self.conv_layers, self.w_layers):
            x1 = conv(x_grid)
            x2 = w(x_grid)
            x_grid = x1 + x2
            x_grid = F.gelu(x_grid)

        # Interpolate back to points
        x_out = self.grid_to_points(x_grid, xy_norm)

        # Projection
        x_out = self.fc1(x_out)
        x_out = F.gelu(x_out)
        x_out = self.fc2(x_out)

        if squeeze_output:
            x_out = x_out.squeeze(0)

        return x_out


if __name__ == "__main__":
    # Test
    print("Testing Point Cloud FNO...")

    device = torch.device("cpu")

    model = PointCloudFNO2d(
        modes1=12,
        modes2=12,
        width=32,
        num_layers=4,
        input_channels=3,
        output_channels=2,
        grid_size=32,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Test with irregular points
    batch_size = 2
    n_points = 500
    xyt = torch.rand(batch_size, n_points, 3, device=device) * 100

    u = model(xyt)

    print(f"Input: {xyt.shape}")
    print(f"Output: {u.shape}")
    print("✓ Test passed")

"""2.5D Velocity Neural Network for borehole-enhanced inversion.

This extends the 2D VNN to handle depth coordinate z for borehole observations.
Input: (x, y, z) -> Output: (c_P, c_S)

The "2.5D" approach means:
- The physics (wave equation) remains 2D (surface propagation)
- The velocity model can vary with depth
- Borehole observations provide vertical constraints
"""

import torch
import torch.nn as nn


class VelocityNN3D(nn.Module):
    """Sub-network for velocity inversion with depth: (x, y, z) -> (c_P, c_S).

    This allows the velocity model to vary with depth, enabling boreholes to
    constrain subsurface heterogeneity.

    Output is constrained to physical ranges with depth-dependent bounds:
    - Shallow: slower velocities (sediments, weathered rock)
    - Deep: faster velocities (consolidated rock)
    """

    def __init__(
        self,
        input_dim: int = 3,  # (x, y, z)
        output_dim: int = 2,  # (c_P, c_S)
        hidden_dim: int = 64,  # Increased from 32 for 3D input
        num_layers: int = 4,  # Increased from 3 for added complexity
        depth_dependent_bounds: bool = True,
    ):
        """Initialize 3D Velocity Network.

        Args:
            input_dim: Input dimension (3 for x, y, z)
            output_dim: Output dimension (2 for c_P, c_S)
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            depth_dependent_bounds: If True, velocity bounds vary with depth
        """
        super().__init__()

        # Build MLP
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Velocity bounds (depth-dependent)
        self.depth_dependent_bounds = depth_dependent_bounds

        # Surface bounds (z=0)
        self.c_min_p_surface = 3.5  # km/s
        self.c_range_p_surface = 3.0  # max = 6.5 km/s

        self.c_min_s_surface = 1.5  # km/s
        self.c_range_s_surface = 2.5  # max = 4.0 km/s

        # Deep bounds (z=5km)
        self.c_min_p_deep = 4.0  # km/s (faster at depth)
        self.c_range_p_deep = 3.5  # max = 7.5 km/s

        self.c_min_s_deep = 2.0  # km/s
        self.c_range_s_deep = 3.0  # max = 5.0 km/s

        # Reference depth for interpolation
        self.z_ref = 5.0  # km

    def get_depth_dependent_bounds(self, z: torch.Tensor) -> tuple:
        """Calculate velocity bounds as function of depth.

        Velocities generally increase with depth due to:
        1. Increased pressure/lithification
        2. Transition from sediments to bedrock
        3. Higher grade metamorphism

        Args:
            z: Depth tensor in km

        Returns:
            c_min_p, c_range_p, c_min_s, c_range_s
        """
        if not self.depth_dependent_bounds:
            # Use surface bounds everywhere
            return (
                self.c_min_p_surface,
                self.c_range_p_surface,
                self.c_min_s_surface,
                self.c_range_s_surface,
            )

        # Linear interpolation between surface and deep bounds
        # f(z) = surface + (deep - surface) * (z / z_ref)
        alpha = torch.clamp(z / self.z_ref, 0, 1)  # Saturate at z_ref

        c_min_p = self.c_min_p_surface + (self.c_min_p_deep - self.c_min_p_surface) * alpha
        c_range_p = self.c_range_p_surface + (
            self.c_range_p_deep - self.c_range_p_surface
        ) * alpha

        c_min_s = self.c_min_s_surface + (self.c_min_s_deep - self.c_min_s_surface) * alpha
        c_range_s = self.c_range_s_surface + (
            self.c_range_s_deep - self.c_range_s_surface
        ) * alpha

        return c_min_p, c_range_p, c_min_s, c_range_s

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """Forward pass: (x, y, z) -> (c_P, c_S).

        Args:
            xyz: Input tensor of shape (N, 3) with columns (x, y, z)

        Returns:
            Velocity predictions of shape (N, 2) with columns (c_P, c_S)
        """
        # Extract depth
        z = xyz[:, 2:3]  # (N, 1)

        # Get depth-dependent bounds
        c_min_p, c_range_p, c_min_s, c_range_s = self.get_depth_dependent_bounds(z)

        # Network prediction
        raw_output = self.network(xyz)  # (N, 2)

        # Scale using sigmoid to enforce bounds
        c_p = c_min_p + c_range_p * torch.sigmoid(raw_output[:, 0:1])
        c_s = c_min_s + c_range_s * torch.sigmoid(raw_output[:, 1:2])

        return torch.cat([c_p, c_s], dim=1)

    def forward_2d(self, xy: torch.Tensor, z: float = 0.0) -> torch.Tensor:
        """Convenience method for 2D input at fixed depth.

        Args:
            xy: Input tensor of shape (N, 2) with columns (x, y)
            z: Fixed depth in km (default: 0 for surface)

        Returns:
            Velocity predictions of shape (N, 2) with columns (c_P, c_S)
        """
        # Add depth column
        z_col = torch.full((xy.shape[0], 1), z, dtype=xy.dtype, device=xy.device)
        xyz = torch.cat([xy, z_col], dim=1)

        return self.forward(xyz)


class VelocityNN2D_Wrapper(nn.Module):
    """Wrapper to use 3D VNN with 2D interface for backward compatibility.

    This allows using VelocityNN3D in places that expect 2D interface (x, y) -> (c_P, c_S)
    by fixing z=0 (surface observations).
    """

    def __init__(self, vnn_3d: VelocityNN3D):
        super().__init__()
        self.vnn_3d = vnn_3d

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """Forward pass: (x, y) -> (c_P, c_S) at surface (z=0)."""
        return self.vnn_3d.forward_2d(xy, z=0.0)


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Testing 2.5D Velocity Neural Network")
    print("=" * 60)

    # Create model
    vnn_3d = VelocityNN3D(
        input_dim=3,
        output_dim=2,
        hidden_dim=64,
        num_layers=4,
        depth_dependent_bounds=True,
    )

    print("\nModel architecture:")
    print(vnn_3d)
    print(f"\nTotal parameters: {sum(p.numel() for p in vnn_3d.parameters()):,}")

    # Test with sample inputs
    batch_size = 10
    x = torch.rand(batch_size, 1) * 100  # 0-100 km
    y = torch.rand(batch_size, 1) * 100
    z = torch.rand(batch_size, 1) * 5  # 0-5 km depth

    xyz = torch.cat([x, y, z], dim=1)

    print(f"\nInput shape: {xyz.shape}")
    print("Sample input (first 3 rows):")
    print(xyz[:3])

    # Forward pass
    velocities = vnn_3d(xyz)

    print(f"\nOutput shape: {velocities.shape}")
    print("Sample output (first 3 rows):")
    print(velocities[:3])

    print("\nVelocity ranges:")
    print(f"  c_P: [{velocities[:, 0].min():.3f}, {velocities[:, 0].max():.3f}] km/s")
    print(f"  c_S: [{velocities[:, 1].min():.3f}, {velocities[:, 1].max():.3f}] km/s")

    # Test depth dependence
    print("\n" + "=" * 60)
    print("Testing depth-dependent velocity bounds")
    print("=" * 60)

    x_fixed = torch.tensor([[50.0]])  # Fixed location
    y_fixed = torch.tensor([[50.0]])
    depths = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])  # km

    print(f"\nFixed location: x={x_fixed.item():.1f} km, y={y_fixed.item():.1f} km")
    print("\nDepth (km) | c_P (km/s) | c_S (km/s)")
    print("-" * 40)

    for i, z_val in enumerate(depths):
        xyz_test = torch.cat([x_fixed, y_fixed, z_val.unsqueeze(0)], dim=1)
        vel = vnn_3d(xyz_test)
        print(f"  {z_val.item():.1f}      |   {vel[0, 0].item():.3f}    |   {vel[0, 1].item():.3f}")

    # Test 2D wrapper
    print("\n" + "=" * 60)
    print("Testing 2D wrapper (backward compatibility)")
    print("=" * 60)

    vnn_2d = VelocityNN2D_Wrapper(vnn_3d)
    xy_test = torch.rand(5, 2) * 100
    vel_2d = vnn_2d(xy_test)

    print(f"Input shape (2D): {xy_test.shape}")
    print(f"Output shape: {vel_2d.shape}")
    print("Sample velocities at surface (z=0):")
    print(vel_2d[:3])

    print("\n" + "=" * 60)
    print("Testing complete!")
    print("=" * 60)

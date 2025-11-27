"""Rayleigh wave dispersion calculator for PINN integration.

This module computes Rayleigh wave phase velocities from the VNN-predicted
S-wave velocity field using a simplified empirical relationship:

    c_Rayleigh ≈ 0.92 × c_S_path_avg

where c_S_path_avg is the path-averaged S-wave velocity between station pairs.

For a more accurate treatment, one would solve the Rayleigh wave eigenvalue
problem (Haskell matrix propagation), but the empirical approach is sufficient
for this synthetic checkerboard test and is computationally much faster.
"""

import torch


def compute_path_averaged_velocity(
    model,
    station1: torch.Tensor,
    station2: torch.Tensor,
    n_points: int = 50,
    z_surface: float = 0.0,
) -> torch.Tensor:
    """Compute path-averaged S-wave velocity between two stations.

    This function samples the velocity field at n_points along the great circle
    path between two stations and computes the harmonic mean (appropriate for
    wave propagation).

    Args:
        model: VNN model that maps (x, y, z) -> (c_P, c_S)
        station1: (2,) tensor with (x1, y1) coordinates
        station2: (2,) tensor with (x2, y2) coordinates
        n_points: Number of points to sample along path
        z_surface: Depth coordinate (km), default 0 for surface

    Returns:
        Scalar tensor with path-averaged S-wave velocity (km/s)
    """
    # Create path from station 1 to station 2
    t = torch.linspace(0, 1, n_points, device=station1.device)
    x_path = station1[0] + t * (station2[0] - station1[0])
    y_path = station1[1] + t * (station2[1] - station1[1])

    # Prepare input for VNN: (n_points, 3) with columns (x, y, z)
    x_path = x_path.unsqueeze(1)  # (n_points, 1)
    y_path = y_path.unsqueeze(1)
    z_path = torch.full_like(x_path, z_surface)
    xyz = torch.cat([x_path, y_path, z_path], dim=1)  # (n_points, 3)

    # Get velocities along path
    velocities = model(xyz)  # VelocityNN3D.forward(xyz)
    c_S_path = velocities[:, 1]  # Extract S-wave velocities

    # Harmonic mean (appropriate for wave propagation)
    # c_avg = N / sum(1/c_i)
    c_S_avg = n_points / torch.sum(1.0 / c_S_path)

    return c_S_avg


def compute_rayleigh_velocity_empirical(c_S_avg: torch.Tensor) -> torch.Tensor:
    """Convert path-averaged S-wave velocity to Rayleigh wave velocity.

    Uses empirical relationship for Poisson solid (ν ≈ 0.25):
        c_Rayleigh ≈ 0.92 × c_S

    Args:
        c_S_avg: Path-averaged S-wave velocity (km/s)

    Returns:
        Rayleigh wave phase velocity (km/s)
    """
    return 0.92 * c_S_avg


def compute_dispersion_curves(
    model,
    stations: torch.Tensor,
    pairs: torch.Tensor,
    n_points: int = 50,
) -> torch.Tensor:
    """Compute Rayleigh wave velocities for all station pairs.

    Args:
        model: VNN model
        stations: (N_stations, 2) tensor with (x, y) coordinates
        pairs: (N_pairs, 2) tensor with station indices (i, j)
        n_points: Number of points for path averaging

    Returns:
        (N_pairs,) tensor with predicted Rayleigh velocities
    """
    n_pairs = len(pairs)
    c_rayleigh_pred = torch.zeros(n_pairs, device=stations.device)

    for k in range(n_pairs):
        i, j = pairs[k]
        station1 = stations[i]
        station2 = stations[j]

        # Compute path-averaged S-wave velocity
        c_S_avg = compute_path_averaged_velocity(
            model, station1, station2, n_points=n_points
        )

        # Convert to Rayleigh velocity
        c_rayleigh_pred[k] = compute_rayleigh_velocity_empirical(c_S_avg)

    return c_rayleigh_pred


def compute_dispersion_loss(
    model,
    stations: torch.Tensor,
    pairs: torch.Tensor,
    c_rayleigh_obs: torch.Tensor,
    n_points: int = 50,
) -> torch.Tensor:
    """Compute MSE loss between predicted and observed dispersion curves.

    Args:
        model: VNN model
        stations: (N_stations, 2) tensor with station coordinates
        pairs: (N_pairs, 2) tensor with station pair indices
        c_rayleigh_obs: (N_pairs,) tensor with observed Rayleigh velocities
        n_points: Number of points for path averaging

    Returns:
        Scalar tensor with MSE loss
    """
    c_rayleigh_pred = compute_dispersion_curves(model, stations, pairs, n_points)
    loss = torch.mean((c_rayleigh_pred - c_rayleigh_obs) ** 2)
    return loss


# Testing and example usage
if __name__ == "__main__":
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    print("=" * 70)
    print("Testing Rayleigh Wave Dispersion Calculator")
    print("=" * 70)

    # Create a simple test velocity model
    from src.models.velocity_network_3d import VelocityNN3D

    vnn = VelocityNN3D(input_dim=3, output_dim=2, hidden_dim=32, num_layers=2)

    # Test stations
    station1 = torch.tensor([10.0, 10.0])
    station2 = torch.tensor([50.0, 50.0])

    print(f"\nStation 1: ({station1[0]:.1f}, {station1[1]:.1f}) km")
    print(f"Station 2: ({station2[0]:.1f}, {station2[1]:.1f}) km")

    # Compute path-averaged velocity
    c_S_avg = compute_path_averaged_velocity(vnn, station1, station2, n_points=50)
    print(f"\nPath-averaged c_S: {c_S_avg.item():.3f} km/s")

    # Convert to Rayleigh velocity
    c_R = compute_rayleigh_velocity_empirical(c_S_avg)
    print(f"Rayleigh velocity: {c_R.item():.3f} km/s")

    # Test with multiple pairs
    print("\n" + "=" * 70)
    print("Testing multiple station pairs")
    print("=" * 70)

    stations = torch.tensor([[10, 10], [30, 30], [50, 50], [70, 70]], dtype=torch.float32)
    pairs = torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3]], dtype=torch.long)

    c_rayleigh_pred = compute_dispersion_curves(vnn, stations, pairs, n_points=50)

    print("\nStation pairs and predicted Rayleigh velocities:")
    for k, (i, j) in enumerate(pairs):
        print(f"  Pair {k}: ({i},{j}) -> c_R = {c_rayleigh_pred[k].item():.3f} km/s")

    print("\n" + "=" * 70)
    print("Test complete!")
    print("=" * 70)

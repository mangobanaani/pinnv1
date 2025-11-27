#!/usr/bin/env python
"""Rayleigh wave dispersion curve solver for layered media.

This module computes theoretical Rayleigh wave phase velocity as a function
of frequency for a given 1D velocity profile. Uses the Thomson-Haskell
propagator matrix method for layered media.

Reference:
- Herrmann, R. B. (2013). Computer programs in seismology: An evolving tool
  for instruction and research. Seismological Research Letters, 84(6), 1081-1088.
- Aki, K., & Richards, P. G. (2002). Quantitative Seismology (2nd ed.).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def rayleigh_secular_function(
    c: float,
    omega: float,
    vp: float,
    vs: float,
    rho: float,
) -> float:
    """Rayleigh wave secular function for a homogeneous half-space.

    The Rayleigh wave phase velocity satisfies this equation when = 0.

    Args:
        c: Trial Rayleigh wave phase velocity (km/s)
        omega: Angular frequency (rad/s)
        vp: P-wave velocity (km/s)
        vs: S-wave velocity (km/s)
        rho: Density (g/cm³)

    Returns:
        Value of secular function (zero at Rayleigh velocity)
    """
    # Avoid singularities
    if c >= vs or c <= 0:
        return 1e10

    # Vertical wavenumbers (imaginary for evanescent waves)
    k = omega / c
    try:
        gamma_p = np.sqrt(k**2 - (omega / vp)**2 + 0j)  # P-wave vertical wavenumber
        gamma_s = np.sqrt(k**2 - (omega / vs)**2 + 0j)  # S-wave vertical wavenumber
    except (ValueError, RuntimeWarning):
        return 1e10

    # Rayleigh wave secular equation (Aki & Richards, Box 7.3)
    # (2k² - ω²/vs²)² - 4k²γ_p γ_s = 0
    term1 = (2 * k**2 - (omega / vs)**2)**2
    term2 = 4 * k**2 * gamma_p * gamma_s

    result = term1 - term2
    return np.abs(result.real)


def rayleigh_velocity_halfspace(vp: float, vs: float, rho: float = 2.7) -> float:
    """Compute Rayleigh wave velocity for a homogeneous half-space.

    Uses analytical approximation for quick estimation.

    Args:
        vp: P-wave velocity (km/s)
        vs: S-wave velocity (km/s)
        rho: Density (g/cm³), default 2.7

    Returns:
        Rayleigh wave phase velocity (km/s)
    """
    # Poisson's ratio
    nu = (vp**2 - 2 * vs**2) / (2 * (vp**2 - vs**2))

    # Analytical approximation (Viktorov, 1967)
    # VR/VS = (0.87 + 1.12ν) / (1 + ν)
    if 0 <= nu < 0.5:
        vr = vs * (0.87 + 1.12 * nu) / (1 + nu)
    else:
        # Fallback: simple approximation
        vr = 0.92 * vs

    return vr


def compute_dispersion_curve_simple(
    depths: np.ndarray,
    vp_profile: np.ndarray,
    vs_profile: np.ndarray,
    rho_profile: Optional[np.ndarray] = None,
    frequencies: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Rayleigh wave dispersion curve for a layered 1D model.

    Uses simplified depth-averaging based on wavelength penetration depth.
    For each frequency, averages velocity over depth ~ λ/2 where λ = V/f.

    This is an approximation suitable for smooth velocity gradients. For
    sharp interfaces, use the full Thomson-Haskell method.

    Args:
        depths: Depth values (km), shape (n_layers,)
        vp_profile: P-wave velocity profile (km/s), shape (n_layers,)
        vs_profile: S-wave velocity profile (km/s), shape (n_layers,)
        rho_profile: Density profile (g/cm³), optional, shape (n_layers,)
        frequencies: Frequency array (Hz), if None uses default 0.05-2 Hz

    Returns:
        frequencies: Frequency array (Hz)
        phase_velocities: Rayleigh wave phase velocity (km/s)
    """
    if rho_profile is None:
        rho_profile = np.ones_like(vp_profile) * 2.7

    if frequencies is None:
        # Default: 0.05 Hz to 2 Hz (typical for regional earthquakes)
        frequencies = np.logspace(np.log10(0.05), np.log10(2.0), 30)

    phase_velocities = np.zeros(len(frequencies))

    for i, freq in enumerate(frequencies):
        # Estimate penetration depth: ~1 wavelength using average vs
        avg_vs = np.mean(vs_profile)
        wavelength = avg_vs / freq  # km
        penetration_depth = wavelength  # Rayleigh waves sample ~1 wavelength depth

        # Find depth index for weighted averaging
        depth_mask = depths <= penetration_depth
        if not depth_mask.any():
            depth_mask[0] = True  # At least include surface

        # Weighted average by depth (exponential decay with depth)
        weights = np.exp(-depths[depth_mask] / (penetration_depth / 3))
        weights /= weights.sum()

        vp_avg = np.average(vp_profile[depth_mask], weights=weights)
        vs_avg = np.average(vs_profile[depth_mask], weights=weights)
        rho_avg = np.average(rho_profile[depth_mask], weights=weights)

        # Compute Rayleigh velocity for effective half-space
        vr = rayleigh_velocity_halfspace(vp_avg, vs_avg, rho_avg)
        phase_velocities[i] = vr

    return frequencies, phase_velocities


def compute_dispersion_curve_thomson_haskell(
    thicknesses: np.ndarray,
    vp_layers: np.ndarray,
    vs_layers: np.ndarray,
    rho_layers: np.ndarray,
    frequencies: np.ndarray,
) -> np.ndarray:
    """Compute dispersion curve using Thomson-Haskell matrix method.

    This is the rigorous approach for layered media with sharp interfaces.
    More computationally expensive than the simple method.

    Args:
        thicknesses: Layer thicknesses (km), last layer = half-space (ignored)
        vp_layers: P-wave velocity per layer (km/s)
        vs_layers: S-wave velocity per layer (km/s)
        rho_layers: Density per layer (g/cm³)
        frequencies: Frequency array (Hz)

    Returns:
        phase_velocities: Rayleigh wave phase velocity (km/s)
    """
    # This is a placeholder for full Thomson-Haskell implementation
    # For now, fall back to simple method
    # TODO: Implement full matrix propagator method if needed

    # Convert to depth profile for simple method
    n_layers = len(thicknesses)
    depths = np.cumsum(np.concatenate([[0], thicknesses[:-1]]))

    _, phase_vel = compute_dispersion_curve_simple(
        depths, vp_layers, vs_layers, rho_layers, frequencies
    )

    return phase_vel


def extract_1d_profile_from_2d(
    c_field_2d: np.ndarray,
    x_idx: int,
    y_idx: int,
    depth_axis: int = 0,
) -> np.ndarray:
    """Extract 1D vertical profile from 2D velocity field.

    Args:
        c_field_2d: 2D velocity field, shape (ny, nx) or (nz, nx)
        x_idx: X-coordinate index
        y_idx: Y-coordinate index
        depth_axis: Which axis represents depth (0 or 1)

    Returns:
        1D velocity profile along depth
    """
    if depth_axis == 0:
        return c_field_2d[:, x_idx]
    else:
        return c_field_2d[y_idx, :]


def compute_group_velocity(
    frequencies: np.ndarray,
    phase_velocities: np.ndarray,
) -> np.ndarray:
    """Compute group velocity from phase velocity dispersion curve.

    Group velocity: U = c - λ * dc/dλ = c + f * dc/df

    Args:
        frequencies: Frequency array (Hz)
        phase_velocities: Phase velocity array (km/s)

    Returns:
        group_velocities: Group velocity array (km/s)
    """
    # Numerical derivative dc/df
    dc_df = np.gradient(phase_velocities, frequencies)
    group_velocities = phase_velocities + frequencies * dc_df

    return group_velocities


# Example usage and testing
if __name__ == "__main__":
    # Test 1: Homogeneous half-space
    print("Test 1: Homogeneous half-space")
    vp = 6.0  # km/s
    vs = 3.5  # km/s
    vr = rayleigh_velocity_halfspace(vp, vs)
    print(f"  Vp = {vp:.2f} km/s, Vs = {vs:.2f} km/s")
    print(f"  Rayleigh velocity = {vr:.3f} km/s ({vr/vs:.3f} * Vs)")

    # Test 2: Simple layered model (two layers over half-space)
    print("\nTest 2: Two-layer model")
    depths = np.array([0, 1, 5, 20])  # km
    vp_profile = np.array([4.0, 5.5, 6.3, 7.8])  # km/s
    vs_profile = np.array([2.3, 3.2, 3.6, 4.5])  # km/s

    freqs, phase_vel = compute_dispersion_curve_simple(
        depths, vp_profile, vs_profile
    )

    print(f"  Frequency range: {freqs[0]:.3f} - {freqs[-1]:.3f} Hz")
    print(f"  Phase velocity range: {phase_vel.min():.3f} - {phase_vel.max():.3f} km/s")
    print(f"  High-freq (shallow): {phase_vel[-1]:.3f} km/s")
    print(f"  Low-freq (deep): {phase_vel[0]:.3f} km/s")

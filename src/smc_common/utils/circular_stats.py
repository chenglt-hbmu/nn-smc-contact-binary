"""
Circular statistics for weighted parameters with periodic topology.

In contact binary star parameter estimation, some parameters (e.g., Spot_lon)
are circular (0–360°), meaning 360° ≡ 0°. Arithmetic statistics (mean, median,
quartiles) fail for circular data because they don't account for wraparound.

Example: Particles at 350° and 10° → arithmetic median = 180° (wrong),
         correct circular median ≈ 0° (or 360°).

All functions use numpy only. Angles are in radians or degrees depending on
the `period` parameter, which defines the full circle (typically 360 for degrees,
2π for radians).
"""

import numpy as np


def is_circular_parameter(period: float) -> bool:
    """Check if a parameter has circular (wrapped) topology.

    Parameters with period < 1e10 are treated as circular. Linear parameters
    use period=1e18: the sentinel doubles as the "NOT circular" classification
    flag AND keeps _wrap_proposals' modulo a no-op in exact arithmetic.

    WHY the vector (unit-circle) representation of a parameter must NEVER be
    used on pseudo-circular columns - the quantitative reason the mask is
    load-bearing, not ceremonial. For angular spread sigma_theta << 1 rad the
    resultant length satisfies 1 - R ≈ sigma_theta^2 / 2, so the ENTIRE spread
    signal lives in that tiny deficit from 1. In float32 (eps ≈ 1.2e-7) the
    deficit is representable only for sigma_theta >~ sqrt(2*eps) ≈ 5e-4 rad
    (~0.03 deg, hard floor), and sigma recovery from sigma = sqrt(-2 ln R)
    stays under ~1% relative error only for sigma_theta >~ 3.5e-3 rad
    (~0.2 deg). A linear column dressed with period=1e18 has
    sigma_theta = 2*pi*sigma_x/1e18 ~ 1e-17 rad - ~14 ORDERS below the floor:
    R rounds to exactly 1.0 in BOTH float32 and float64, sigma_theta returns
    exactly 0 (measured). Hence every circular computation is run on all
    columns branchlessly and DISCARDED for masked-out columns via
    torch.where (the _mixing_moments pattern) - never consumed.

    Conversely the 1e10 line is only a SAFE upper classifier if declared
    periods are PHYSICAL circles (1, 360, ...): a real period in
    (1e6, 1e10) passes this predicate yet may still sit below the sigma_theta
    survival floor for narrow posteriors - Parameter.__post_init__ warns there.
    The floor translates to period <~ 4e3 * sigma_x, three-plus orders below
    the 1e10 line, so any genuine sky-circle passes with huge margin.

    Args:
        period: The period of the parameter. Values < 1e10 indicate circular.

    Returns:
        True if the parameter is circular (period < 1e10).
    """
    return period < 1e10


def weighted_circular_mean(angles: np.ndarray, weights: np.ndarray, period: float) -> float:
    """Compute the weighted circular mean using atan2.

    The circular mean is the angle of the resultant vector:
        θ̄ = atan2(Σ wᵢ sin θᵢ, Σ wᵢ cos θᵢ)

    where θᵢ are angles scaled to [0, period).

    Args:
        angles: Array of angles in [0, period).
        weights: Array of weights (non-negative, same length as angles).
        period: The full circle period (e.g., 360 for degrees).

    Returns:
        Circular mean in [0, period).

    Raises:
        ValueError: If angles and weights have different lengths.
    """
    angles = np.asarray(angles, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    if len(angles) != len(weights):
        raise ValueError(f"angles and weights must have same length, got {len(angles)} and {len(weights)}")

    if len(angles) == 0:
        return 0.0

    # Scale angles to [0, period)
    angles = angles % period

    # Convert to radians for trigonometric functions
    theta = 2.0 * np.pi * angles / period

    # Weighted sum of sin and cos
    sin_sum = np.sum(weights * np.sin(theta))
    cos_sum = np.sum(weights * np.cos(theta))

    # atan2 gives angle in [-π, π], convert to [0, 2π), then scale back
    mean_theta = np.arctan2(sin_sum, cos_sum)  # [-π, π]
    if mean_theta < 0:
        mean_theta += 2.0 * np.pi

    # Scale back to [0, period)
    return (mean_theta * period / (2.0 * np.pi)) % period


def weighted_circular_resultant_length(angles: np.ndarray, weights: np.ndarray, period: float) -> float:
    """Compute the weighted resultant length R̄.

    The resultant length measures concentration of circular data:
        R̄ = √[(Σ wᵢ sin θᵢ)² + (Σ wᵢ cos θᵢ)²] / Σ wᵢ

    R̄ = 1 when all angles are identical (perfect concentration).
    R̄ → 0 when angles are uniformly distributed (maximum dispersion).

    Args:
        angles: Array of angles in [0, period).
        weights: Array of weights (non-negative, same length as angles).
        period: The full circle period.

    Returns:
        Resultant length R̄ in [0, 1].
    """
    angles = np.asarray(angles, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    if len(angles) == 0:
        return 0.0

    total_weight = np.sum(weights)
    if total_weight == 0:
        return 0.0

    # Scale to [0, period)
    angles = angles % period

    # Convert to radians
    theta = 2.0 * np.pi * angles / period

    # Resultant length (normalized by total weight)
    sin_sum = np.sum(weights * np.sin(theta))
    cos_sum = np.sum(weights * np.cos(theta))

    R = np.sqrt(sin_sum**2 + cos_sum**2) / total_weight

    # Clamp to [0, 1] to handle floating point issues
    return min(R, 1.0)


def weighted_circular_std(angles: np.ndarray, weights: np.ndarray, period: float) -> float:
    """Compute the weighted circular standard deviation.

    Uses the formula:
        SD = period / (2π) × √(-2 ln R̄)

    where R̄ is the resultant length. For R̄ = 0 (maximum dispersion),
    SD is set to period / √12 (the standard deviation of uniform distribution).

    For R̄ = 1 (no dispersion), SD = 0.

    Args:
        angles: Array of angles in [0, period).
        weights: Array of weights (non-negative, same length as angles).
        period: The full circle period.

    Returns:
        Circular standard deviation in the same units as period.
    """
    R_bar = weighted_circular_resultant_length(angles, weights, period)

    # Edge cases
    if R_bar >= 1.0 or np.isclose(R_bar, 1.0, atol=1e-12):
        return 0.0
    if R_bar <= 0.0:
        # Maximum dispersion: uniform distribution on circle
        return period / np.sqrt(12.0)

    # SD = period / (2π) × √(-2 ln R̄)
    return (period / (2.0 * np.pi)) * np.sqrt(-2.0 * np.log(R_bar))


def weighted_circular_median(angles: np.ndarray, weights: np.ndarray, period: float) -> float:
    """Compute the weighted circular median via resultant vector angle.

    The circular median minimizes the weighted circular distance:
        θ_median = argmin_θ Σ wᵢ (1 - cos(θᵢ - θ))

    This is an analytical identity: the minimizer is exactly the angle of the
    resultant vector, i.e. the circular mean:
        θ_median = atan2(Σ wᵢ sin θᵢ, Σ wᵢ cos θᵢ)

    Proof: Σ wᵢ cos(θᵢ - θ) = R cos(θ - θ̄) where θ̄ = atan2(B, A),
    A = Σ wᵢ cos θᵢ, B = Σ wᵢ sin θᵢ, R = √(A² + B²).
    Maximizing this gives θ = θ̄.

    The computation is fully vectorized — O(N) with no Python loop.

    Args:
        angles: Array of angles in [0, period).
        weights: Array of weights (non-negative, same length as angles).
        period: The full circle period.

    Returns:
        Circular median in [0, period).

    Raises:
        ValueError: If angles and weights have different lengths.
    """
    angles = np.asarray(angles, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    if len(angles) != len(weights):
        raise ValueError(f"angles and weights must have same length, got {len(angles)} and {len(weights)}")

    if len(angles) == 0:
        return 0.0

    if len(angles) == 1:
        return float(angles[0] % period)

    # Scale to [0, period)
    angles = angles % period

    # Convert to radians for trigonometric functions
    theta = 2.0 * np.pi * angles / period

    sin_sum = np.sum(weights * np.sin(theta))
    cos_sum = np.sum(weights * np.cos(theta))

    # atan2 gives angle in [-π, π], convert to [0, 2π), then scale back
    mean_theta = np.arctan2(sin_sum, cos_sum)
    if mean_theta < 0:
        mean_theta += 2.0 * np.pi

    # Scale back to [0, period)
    return float((mean_theta * period / (2.0 * np.pi)) % period)


def weighted_circular_quantile(angles: np.ndarray, weights: np.ndarray, q: float, period: float) -> float:
    """Compute a weighted circular quantile using the rotate-around-median approach.

    Method:
    1. Compute the circular median.
    2. Rotate all angles so the median is at 0.
    3. Compute the weighted arithmetic quantile on the rotated angles.
    4. Rotate back by adding the median.

    The rotation uses circular distance to handle wraparound correctly.

    Args:
        angles: Array of angles in [0, period).
        weights: Array of weights (non-negative, same length as angles).
        q: Quantile to compute (0 ≤ q ≤ 1). q=0.5 gives the median.
        period: The full circle period.

    Returns:
        Circular quantile in [0, period).

    Raises:
        ValueError: If q is outside [0, 1].
    """
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")

    angles = np.asarray(angles, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    if len(angles) == 0:
        return 0.0

    if len(angles) == 1:
        return float(angles[0] % period)

    # Compute circular median
    median = weighted_circular_median(angles, weights, period)

    # Rotate angles so that median is at 0
    # Use circular difference: rotated = (angle - median) mod period
    rotated = (angles - median) % period

    # For quantile computation, we need to handle the wraparound:
    # angles close to median (near 0 after rotation) are clustered around 0
    # We need to "unwrap" to get a proper ordering

    # Shift rotated angles to [-period/2, period/2) for ordering
    shifted = rotated.copy()
    shifted[shifted >= period / 2] -= period

    # Now shifted angles are in [-period/2, period/2)
    # Sort by shifted value
    sort_idx = np.argsort(shifted)
    sorted_shifted = shifted[sort_idx]
    sorted_weights = weights[sort_idx]

    # Compute weighted cumulative distribution
    total_weight = np.sum(sorted_weights)
    cum_weights = np.cumsum(sorted_weights) / total_weight

    # Find the quantile: first index where cumulative weight >= q
    idx = np.searchsorted(cum_weights, q, side="right")
    idx = min(idx, len(sorted_shifted) - 1)

    # When q falls exactly on a cumulative weight boundary, interpolate
    # between the current and previous value to avoid cliff-edge bias.
    # This ensures q=0.5 reproduces the circular median for bimodal data.
    if idx > 0 and np.isclose(cum_weights[idx - 1], q, rtol=0.0, atol=1e-12):
        quantile_shifted = (sorted_shifted[idx - 1] + sorted_shifted[idx]) / 2.0
    else:
        quantile_shifted = sorted_shifted[idx]

    # Rotate back: add median and mod period
    result = (quantile_shifted + median) % period
    return float(result)


def estimate_circular_parameter(
    values: np.ndarray,
    weights: np.ndarray,
    period: float
) -> dict:
    """Estimate all circular statistics for a parameter.

    Computes median, mean, standard deviation, variance, resultant length,
    and quantiles (q16, q84) for a circular parameter.

    Args:
        values: Array of parameter values (particles) in [0, period).
        weights: Array of weights (non-negative, same length as values).
        period: The full circle period.

    Returns:
        Dictionary with keys:
            - 'median': Circular median
            - 'mean': Circular mean
            - 'std': Circular standard deviation
            - 'variance': Circular variance (std²)
            - 'resultant_length': Resultant length R̄
            - 'q16': 16th percentile (lower bound)
            - 'q84': 84th percentile (upper bound)
            - 'is_circular': True (always, for this function)
            - 'period': The period value

    Raises:
        ValueError: If values and weights have different lengths.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    if len(values) != len(weights):
        raise ValueError(f"values and weights must have same length, got {len(values)} and {len(weights)}")

    if len(values) == 0:
        return {
            'median': 0.0,
            'mean': 0.0,
            'std': 0.0,
            'variance': 0.0,
            'resultant_length': 0.0,
            'q16': 0.0,
            'q84': 0.0,
            'is_circular': True,
            'period': period,
        }

    median = weighted_circular_median(values, weights, period)
    mean = weighted_circular_mean(values, weights, period)
    std = weighted_circular_std(values, weights, period)
    variance = std ** 2
    R_bar = weighted_circular_resultant_length(values, weights, period)
    q16 = weighted_circular_quantile(values, weights, 0.16, period)
    q84 = weighted_circular_quantile(values, weights, 0.84, period)

    return {
        'median': median,
        'mean': mean,
        'std': std,
        'variance': variance,
        'resultant_length': R_bar,
        'q16': q16,
        'q84': q84,
        'is_circular': True,
        'period': period,
    }

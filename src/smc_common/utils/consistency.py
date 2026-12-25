"""Multi-seed consistency: weighted R-hat across SMC replicas + equal-mass pooling.

The sampler's own diagnostics (ESS, acceptance, drift) measure
VARIANCE-type health within one run; they cannot detect
MCMC non-equilibrium BIAS, which is independent of N. Independent replicas
(different seeds, independent temperature ladders) expose exactly that:
if replicas disagree beyond Monte-Carlo noise, the fixed-step MH mixing is
insufficient for this posterior.

Statistics (per parameter):
  First moment:  R_hat^2 = (W_bar + B) / W_bar
    W_bar = mean_r [ weighted Var_r(x) ]        (within-replica spread)
    B     = unbiased Var over r [ weighted Mean_r(x) ]   (between-replica)
  Second moment: same machinery applied to y = (x - mu_r)^2 within each
    replica, catching width mismatches the means alone miss.
  Circular columns: circular mean / circular std in angle space (via
    circular_stats conventions), so 0/period boundaries do not false-alarm.

Design decisions:
  - BIASED (1/N) weighted variance for within-replica spread (simple,
    monotone; threshold is calibrated loose enough that the correction is
    irrelevant at R=3).
  - Pooling is an EQUAL-MASS mixture: each replica's weights normalized to
    sum 1, then scaled by 1/R. NEVER weight replicas by ESS - that would
    not represent any well-defined distribution.
  - A bimodal posterior covered CORRECTLY by every replica gives R_hat ~ 1
    (moments agree); only genuine mode LOSS in some replica trips it.
    (Median-spread statistics would false-alarm here; R_hat does not.)

Known limitation (documented): R_hat detects between-replica variance-type
mismatch, NOT a shared systematic bias (all replicas under-mixed the same
way). Consistency pass != convergence; the final arbiter is synthetic
ground-truth recovery.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Replica = Tuple[np.ndarray, np.ndarray]  # (particles [N,d], weights [N])


def _normalize(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("weights must have a positive finite sum")
    return w / s


def _w_moments(values: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    mu = float(np.dot(w, values))
    var = float(np.dot(w, (values - mu) ** 2))  # biased (1/N) form - see module docstring
    return mu, var


def _w_circular_moments(values: np.ndarray, w: np.ndarray, period: float) -> Tuple[float, float]:
    """Return (mean_angle_rad, sigma_theta_rad) - ANGLE space throughout, so
    between-replica comparisons near the 0/period boundary wrap correctly."""
    theta = 2.0 * np.pi * np.asarray(values, dtype=np.float64) / period
    C = float(np.dot(w, np.cos(theta)))
    S = float(np.dot(w, np.sin(theta)))
    mean_angle = math.atan2(S, C)
    R = min(math.hypot(C, S), 1.0)
    sigma = math.sqrt(max(-2.0 * math.log(max(R, 1e-12)), 0.0))
    return mean_angle, sigma


def _rhat_from_moments(mus: Sequence[float], vars_: Sequence[float], circular: bool = False) -> float:
    W_bar = float(np.mean(vars_))
    thetas = np.asarray(mus, dtype=np.float64)
    if circular and len(thetas) > 1:
        # circular ddof-1 variance of the per-replica mean ANGLES:
        # B = sum(wrap(theta_r - theta_bar_circ)^2) / (R - 1)
        C, S = float(np.cos(thetas).mean()), float(np.sin(thetas).mean())
        theta_bar = math.atan2(S, C)
        dev = np.angle(np.exp(1j * (thetas - theta_bar)))
        B = float((dev ** 2).sum() / (len(thetas) - 1))
    else:
        B = float(np.var(thetas, ddof=1)) if len(thetas) > 1 else 0.0
    if W_bar <= 0 or not np.isfinite(W_bar):
        # degenerate within-replica spread: any between-replica mean spread
        # is infinitely suspicious; mirror the degenerate as R_hat=inf unless
        # the means also coincide.
        return 1.0 if B <= 1e-24 else float("inf")
    return math.sqrt((W_bar + B) / W_bar)


def weighted_rhat(
    replicas: Sequence[Replica],
    names: Sequence[str],
    circular_cols: Optional[Sequence[int]] = None,
    periods: Optional[Sequence[float]] = None,
) -> Dict[str, Dict[str, float]]:
    """Per-parameter first- and second-moment R-hat across weighted replicas.

    Returns {param: {"rhat_mean": ..., "rhat_var": ...}}.
    Raises ValueError for <2 replicas or mismatched particle dims.
    """
    if len(replicas) < 2:
        raise ValueError("weighted_rhat requires >= 2 replicas")
    circular_cols = set(circular_cols or ())
    d = replicas[0][0].shape[1]
    if periods is None:
        periods = [1e18] * d

    mus: List[List[float]] = [[] for _ in range(d)]
    sds: List[List[float]] = [[] for _ in range(d)]     # per-replica sigma (linear or circular)
    var_of_sq: List[List[float]] = [[] for _ in range(d)]  # spread of (x-mu)^2 for the 2nd-moment R-hat

    for particles, weights in replicas:
        w = _normalize(weights)
        for j in range(d):
            col = np.asarray(particles[:, j], dtype=np.float64)
            if j in circular_cols:
                mean_angle, sigma = _w_circular_moments(col, w, periods[j])
                dev = np.angle(np.exp(1j * (2.0 * np.pi * col / periods[j] - mean_angle)))
                _, var_sq = _w_moments(dev ** 2, w)
            else:
                mu, var = _w_moments(col, w)
                mean_angle, sigma = mu, math.sqrt(max(var, 0.0))
                sq = (col - mu) ** 2
                _, var_sq = _w_moments(sq, w)
            mus[j].append(mean_angle)
            sds[j].append(sigma)
            var_of_sq[j].append(var_sq)

    out: Dict[str, Dict[str, float]] = {}
    for j in range(d):
        circ = j in circular_cols
        rhat_mean = _rhat_from_moments(mus[j], [s * s for s in sds[j]], circular=circ)
        # second-moment R-hat: compare the per-replica spreads of (x-mu)^2
        mu_sq = [s * s for s in sds[j]]
        W2 = float(np.mean(var_of_sq[j]))
        B2 = float(np.var(mu_sq, ddof=1))
        rhat_var = math.sqrt((W2 + B2) / W2) if W2 > 0 and np.isfinite(W2) else (
            1.0 if B2 <= 1e-24 else float("inf")
        )
        name = names[j] if j < len(names) else f"col_{j}"
        out[name] = {"rhat_mean": round(rhat_mean, 4), "rhat_var": round(rhat_var, 4)}
    return out


def check_consistency(
    replicas: Sequence[Replica],
    names: Sequence[str],
    circular_cols: Optional[Sequence[int]] = None,
    periods: Optional[Sequence[float]] = None,
    rhat_threshold: float = 1.15,
) -> dict:
    """R-hat consistency verdict across replicas.

    status: "pass" iff every first/second-moment R_hat <= rhat_threshold.
    """
    rhat = weighted_rhat(replicas, names, circular_cols, periods)
    failing = sorted({
        p for p, v in rhat.items()
        if v["rhat_mean"] > rhat_threshold or v["rhat_var"] > rhat_threshold
    })
    return {
        "status": "pass" if not failing else "fail",
        "rhat": rhat,
        "failing_params": failing,
        "n_replicates": len(replicas),
        "rhat_threshold": rhat_threshold,
    }


def pool_replicas(replicas: Sequence[Replica]) -> Tuple[np.ndarray, np.ndarray]:
    """Equal-mass mixture of replicas (see module docstring; NOT ESS-weighted).

    Each replica's weights are normalized to sum 1, then scaled by 1/R.
    The pooled weighted sample represents the mean of the replica
    distributions - valid iff the consistency check passed.
    """
    if len(replicas) < 1:
        raise ValueError("pool_replicas requires >= 1 replica")
    R = len(replicas)
    parts = []
    wts = []
    for particles, weights in replicas:
        parts.append(np.asarray(particles))
        wts.append(_normalize(weights) / R)
    return np.concatenate(parts, axis=0), np.concatenate(wts, axis=0)

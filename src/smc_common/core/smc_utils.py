"""
SMC (Sequential Monte Carlo) Utility Functions.

Essential utilities for SMC samplers:
- Effective Sample Size (ESS) computation
- Temperature scheduling for tempered SMC
- Systematic resampling
- Multi-modality diagnostic
- Results analysis
"""

from typing import Tuple, Optional, List
import numpy as np


def log_sum_exp(log_weights: np.ndarray) -> float:
    """Compute log(sum(exp(log_weights))) with numerical stability."""
    if not np.isfinite(log_weights).any():
        if np.isposinf(log_weights).any():
            return np.inf
        return -np.inf

    max_log = np.nanmax(log_weights)
    if np.isinf(max_log):
        return -np.inf if max_log == -np.inf else np.inf

    EPS = 1e-300
    return max_log + np.log(np.sum(np.exp(log_weights - max_log)) + EPS)


def compute_ess(log_weights: np.ndarray) -> float:
    """Compute Effective Sample Size (ESS) in log-space for numerical stability.

    ESS = 1 / sum(w_i^2) where w_i are normalized weights.
    """
    if log_weights is None or len(log_weights) == 0:
        return 0.0

    if not np.isfinite(log_weights).any():
        return 0.0

    log_weights_clean = np.nan_to_num(log_weights, nan=0.0, posinf=1000.0, neginf=-1000.0)
    log_normalizer = log_sum_exp(log_weights_clean)

    if np.isinf(log_normalizer) and log_normalizer == -np.inf:
        return 0.0

    log_weights_clamped = np.clip(log_weights_clean, -1000, 1000)
    log_weights_squared = 2.0 * log_weights_clamped
    log_sum_sq = log_sum_exp(log_weights_squared)

    if np.isinf(log_sum_sq) or np.isinf(log_normalizer):
        return 0.0

    log_ess = -log_sum_sq + 2 * log_normalizer

    n = len(log_weights)
    if log_ess > 700:
        ess = float(n)
    else:
        ess = np.exp(log_ess)
    ess = float(np.clip(ess, 0.0, n))

    return ess


def systematic_resample(log_weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Perform systematic resampling with low variance.

    Returns:
        indices: Resampled particle indices
        log_weights_out: Log weights after resampling (uniform)
    """
    n = len(log_weights)

    if n == 0:
        return np.array([], dtype=int), np.array([])

    if not np.isfinite(log_weights).any():
        indices = np.arange(n)
        log_weights_out = np.full(n, -np.log(n))
        return indices, log_weights_out

    log_normalizer = log_sum_exp(log_weights)
    log_normalized = log_weights - log_normalizer
    log_normalized = np.clip(log_normalized, -700, 0)
    weights = np.exp(log_normalized)

    if not np.isfinite(weights).any() or np.sum(weights) == 0:
        indices = np.arange(n)
        log_weights_out = np.full(n, -np.log(n))
        return indices, log_weights_out

    weight_sum = np.sum(weights)
    if weight_sum < 1e-300:
        indices = np.arange(n)
        log_weights_out = np.full(n, -np.log(n))
        return indices, log_weights_out
    weights = weights / weight_sum

    cumsum = np.cumsum(weights)
    if cumsum[-1] != 1.0 and cumsum[-1] > 1e-300:
        cumsum = cumsum / cumsum[-1]

    u = np.random.random() / n
    positions = (u + np.arange(n)) / n
    indices = np.searchsorted(cumsum, positions)
    indices = np.clip(indices, 0, n - 1)
    log_weights_out = np.full(n, -np.log(n))

    return indices, log_weights_out





# =============================================================================
# TORCH-BASED FUNCTIONS (ported from sampler.py fallback)
# =============================================================================
import torch

def compute_ess_torch(log_weights: torch.Tensor) -> float:
    """Compute Effective Sample Size from log weights."""
    max_log = torch.max(log_weights)
    weights = torch.exp(log_weights - max_log)
    weights = weights / weights.sum()
    return 1.0 / torch.sum(weights ** 2).item()

def find_next_temperature(current_beta: float, log_likelihoods: np.ndarray,
                          target_ess_ratio: float, n_particles: int,
                          max_beta_step: float = 0.5, max_iterations: int = 50,
                          tolerance: float = 0.01,
                          log_weights_old: Optional[np.ndarray] = None) -> Tuple[float, float, int, float, bool]:
    """Binary search for next temperature that achieves target ESS.

    When log_weights_old is None (default, backward compatible):
        log_w = (beta - current_beta) * log_likelihoods
    When log_weights_old is provided (conditional resampling):
        log_w = log_weights_old + (beta - current_beta) * log_likelihoods

    Returns:
        (next_beta, ess_ratio, n_iterations, ess, found)
        found: True if target ESS was achieved within tolerance.
    """
    log_likelihoods = np.array(log_likelihoods)
    target_ess = target_ess_ratio * n_particles

    def compute_ess_given_beta(beta):
        delta = beta - current_beta
        if log_weights_old is not None:
            # Saturate the beta scaling so `0 * (-inf)` cannot yield NaN.
            # delta == 0 means no reweighting has occurred yet, so the scaled
            # contribution is EXACTLY 0 and log_w == log_weights_old (whose ESS
            # may legitimately be degraded). delta > 0 keeps a -inf entry -inf,
            # since exp(-inf) == 0 is the correct zero weight.
            ll_safe = np.where(np.isfinite(log_likelihoods), log_likelihoods, 0.0)
            neginf = ~np.isfinite(log_likelihoods)
            scaled = np.where(
                delta > 0,
                delta * ll_safe + np.where(neginf, -np.inf, 0.0),
                0.0,
            )
            log_w = log_weights_old + scaled
        else:
            # NOTE: this branch's `0 * (-inf) == NaN` is INTENTIONAL. It is
            # converted to ess == 0.0 by the entry guard below; "fixing" it here
            # would leak NaN into history['ess'] instead of the zeroed sentinel.
            # The no-non-finite-ESS requirement is scoped to the branch above,
            # which is the default path used by the sampler (sampler passes
            # log_weights_old).
            log_w = (beta - current_beta) * log_likelihoods
        log_w = log_w - np.max(log_w)
        weights = np.exp(log_w)
        weights = weights / np.sum(weights)
        return 1.0 / np.sum(weights ** 2)

    # Root-cause guard: non-finite/zero ESS is zeroed (never NaN passthrough) and
    # found=False, with beta advanced by the step cap so the loop still terminates.
    ess_at_current = compute_ess_given_beta(current_beta)
    if not np.isfinite(ess_at_current) or ess_at_current <= 0.0:
        next_beta = min(current_beta + max_beta_step, 1.0)
        return next_beta, 0.0, 0, 0.0, False

    # Defensive guard: if accumulated ESS at current_beta already <= target, skip bisection
    if ess_at_current <= target_ess:
        next_beta = min(current_beta + 1e-6, 1.0)
        return next_beta, ess_at_current / n_particles, 0, ess_at_current, True

    beta_low = current_beta
    beta_high = min(current_beta + max_beta_step, 1.0)

    # Reachability check: can ESS be driven down to target within the step cap?
    ess_at_high = compute_ess_given_beta(beta_high)
    found = (ess_at_high <= target_ess)

    if found:
        # Binary search: find beta where ESS ≈ target_ess
        # Library-boundary guard: max_iterations==0 is rejected by the YAML
        # loader (loader.py validate), but direct SMCConfig construction
        # (library use, tests) can still reach it. Without pre-initialization
        # BOTH `beta_mid` below and the loop counter in the return would raise
        # NameError; with it, zero iterations degrades to a minimum-step
        # advance (n_iter=0, beta_mid stays at beta_low -> the enforcement
        # below bumps beta by 1e-6).
        beta_mid = beta_low
        n_iter = 0
        for i in range(max_iterations):
            beta_mid = (beta_low + beta_high) / 2
            ess = compute_ess_given_beta(beta_mid)
            n_iter = i + 1

            if ess < target_ess:
                beta_high = beta_mid   # too concentrated -> decrease step size
            else:
                beta_low = beta_mid    # not concentrated enough -> increase step size

            if abs(ess - target_ess) / target_ess < tolerance:
                break

        # Minimum step enforcement: beta must advance even if bisection stalls
        if beta_mid <= current_beta:
            beta_mid = min(current_beta + 1e-6, 1.0)

        # Clamp to target temperature (1.0) when close
        beta_mid = min(beta_mid, 1.0)
        # Recompute ESS with clamped beta so returned values are consistent
        ess = compute_ess_given_beta(beta_mid)
        # No non-finite ESS may escape to the caller; an all-negative-infinity
        # weighted state makes `log_w - max` NaN, so guard the bisection return.
        if not np.isfinite(ess) or ess <= 0.0:
            return beta_high, 0.0, 0, 0.0, False
        return beta_mid, ess / n_particles, n_iter, ess, found
    else:
        # Cap binds: return the max allowed step with its ESS
        beta_high = min(beta_high, 1.0)
        # Same guard for the cap/else return (ess_at_high).
        if not np.isfinite(ess_at_high) or ess_at_high <= 0.0:
            return beta_high, 0.0, 0, 0.0, False
        return beta_high, ess_at_high / n_particles, 0, ess_at_high, found

def check_temperature_monotonicity(betas: List[float]) -> Tuple[bool, List[int]]:
    """Check if temperature sequence is monotonic."""
    # Non-strict: equal values are violations
    violations = [i for i in range(1, len(betas)) if betas[i] <= betas[i-1]]
    return len(violations) == 0, violations


def diagnose_multimodality(
    betas: List[float],
    max_steps: int = 50,
) -> dict:
    """Diagnose multi-modality risk from the temperature step sequence.

    In a controlled-ESS SMC framework, ESS is held constant (~0.5N) at each
    temperature step by the binary search in find_next_temperature.  When the
    posterior is multi-modal, the binary search must take very small delta_beta
    steps to prevent one mode from dominating the weights.  This function
    detects that pattern.

    Parameters
    ----------
    betas : list of float
        Temperature values at each step (e.g. results["betas"]).
    max_steps : int
        Maximum number of temperature steps configured for the sampler.

    Returns
    -------
    dict with keys:
        risk_score : float (0.0 - 1.0)
            Composite multi-modality risk score.
        risk_level : str ("low" / "medium" / "high")
            Human-readable risk level.
        small_step_ratio : float
            Fraction of delta_beta values below the threshold.
        step_cv : float
            Coefficient of variation of delta_beta.
        total_steps : int
            Number of temperature steps used.
        messages : list of str
            Human-readable diagnostic messages.
    """
    if len(betas) < 2:
        return {
            "risk_score": 0.0,
            "risk_level": "low",
            "small_step_ratio": 0.0,
            "step_cv": 0.0,
            "total_steps": len(betas),
            "messages": ["Too few temperature steps to diagnose."],
        }

    deltas = np.diff(betas)
    mean_delta = float(np.mean(deltas))
    std_delta = float(np.std(deltas))
    cv = std_delta / (mean_delta + 1e-10)

    # Threshold: steps smaller than 25% of the mean are considered "small"
    small_threshold = mean_delta * 0.25
    small_step_ratio = float(np.mean(deltas < small_threshold))

    # Step pressure: how close to max_steps
    total_steps = len(betas)
    step_pressure = total_steps / max_steps if max_steps > 0 else 0.0

    # Composite risk score
    risk_score = 0.0
    messages = []

    # Factor 1: small step ratio (weight 0.5)
    if small_step_ratio > 0.5:
        risk_score += 0.5
        messages.append(
            f"High small-step ratio ({small_step_ratio:.0%}) — "
            f"binary search needed many tiny beta steps, indicating complex likelihood surface."
        )
    elif small_step_ratio > 0.3:
        risk_score += 0.3 * (small_step_ratio - 0.3) / 0.2
        messages.append(
            f"Moderate small-step ratio ({small_step_ratio:.0%})."
        )

    # Factor 2: step CV (weight 0.3)
    if cv > 1.0:
        risk_score += 0.3
        messages.append(
            f"High step-size variability (CV={cv:.2f}) — "
            f"delta_beta fluctuates significantly across temperature steps."
        )
    elif cv > 0.5:
        risk_score += 0.15 * (cv - 0.5) / 0.5

    # Factor 3: step pressure (weight 0.2)
    if step_pressure > 0.8:
        risk_score += 0.2
        messages.append(
            f"Step pressure ({step_pressure:.0%}) — "
            f"used {total_steps}/{max_steps} steps, posterior may be complex."
        )
    elif step_pressure > 0.5:
        risk_score += 0.1 * (step_pressure - 0.5) / 0.3

    risk_score = min(risk_score, 1.0)

    if risk_score >= 0.6:
        risk_level = "high"
    elif risk_score >= 0.3:
        risk_level = "medium"
    else:
        risk_level = "low"
        messages.append("No significant multi-modality indicators detected.")

    return {
        "risk_score": round(risk_score, 3),
        "risk_level": risk_level,
        "small_step_ratio": round(small_step_ratio, 3),
        "step_cv": round(cv, 3),
        "total_steps": total_steps,
        "messages": messages,
    }


def analyze_results(results_path: str, target_beta: float = 1.0) -> dict:
    """Analyze convergence and multi-modality from a results.jsonl file.

    Reads each line of the JSONL file and computes per-object diagnostics,
    then returns a summary.

    Parameters
    ----------
    results_path : str
        Path to the results.jsonl file.
    target_beta : float
        Target temperature for convergence (default 1.0).

    Returns
    -------
    dict with keys:
        total_objects : int
        converged_count : int
        not_converged_count : int
        high_risk_count : int
        medium_risk_count : int
        low_risk_count : int
        objects : list of dict
            Per-object summary with object_id, converged, final_beta,
            n_steps, multimodality_risk_level, multimodality_risk_score.
    """
    import json

    objects = []
    with open(results_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            objects.append(json.loads(line))

    results = {
        "total_objects": len(objects),
        "converged_count": 0,
        "not_converged_count": 0,
        "high_risk_count": 0,
        "medium_risk_count": 0,
        "low_risk_count": 0,
        "objects": [],
    }

    for obj in objects:
        betas = obj.get("betas", [])
        converged = obj.get("converged", False)
        final_beta = obj.get("final_beta", 0.0)
        mm = obj.get("multimodality_diagnostic", {})

        if converged:
            results["converged_count"] += 1
        else:
            results["not_converged_count"] += 1

        risk_level = mm.get("risk_level", "low")
        if risk_level == "high":
            results["high_risk_count"] += 1
        elif risk_level == "medium":
            results["medium_risk_count"] += 1
        else:
            results["low_risk_count"] += 1

        results["objects"].append({
            "object_id": obj.get("object_id", "unknown"),
            "converged": converged,
            "final_beta": final_beta,
            "n_steps": len(betas),
            "multimodality_risk_level": risk_level,
            "multimodality_risk_score": mm.get("risk_score", 0.0),
        })

    return results


def print_results_summary(analysis: dict) -> None:
    """Print a human-readable summary of results analysis.

    Parameters
    ----------
    analysis : dict
        Output of analyze_results().
    """
    print("\n" + "=" * 60)
    print("📊 Results Analysis Summary")
    print("=" * 60)
    print(f"  Total objects:    {analysis['total_objects']}")
    print(f"  Converged:        {analysis['converged_count']} "
          f"({analysis['converged_count']/max(analysis['total_objects'],1)*100:.0f}%)")
    print(f"  Not converged:    {analysis['not_converged_count']}")
    print(f"  High MM risk:     {analysis['high_risk_count']}")
    print(f"  Medium MM risk:   {analysis['medium_risk_count']}")
    print(f"  Low MM risk:      {analysis['low_risk_count']}")
    print("-" * 60)

    problems = [o for o in analysis["objects"]
                if not o["converged"] or o["multimodality_risk_level"] != "low"]
    if problems:
        print("  ⚠️  Objects requiring attention:")
        for o in problems:
            flags = []
            if not o["converged"]:
                flags.append(f"NOT CONVERGED (beta={o['final_beta']:.4f})")
            if o["multimodality_risk_level"] != "low":
                flags.append(f"MM risk={o['multimodality_risk_level']} ({o['multimodality_risk_score']:.2f})")
            print(f"    - {o['object_id']}: {', '.join(flags)}")
    else:
        print("  ✅ All objects converged with low multi-modality risk.")

    print("=" * 60 + "\n")


def save_results_analysis(analysis: dict, output_path: str) -> None:
    """Save results analysis to a JSON file.

    Parameters
    ----------
    analysis : dict
        Output of analyze_results().
    output_path : str
        Path to write the JSON file (e.g. 'results_analysis.json').
    """
    import json

    # Make a copy to avoid mutating the original
    data = {k: v for k, v in analysis.items() if k != "objects"}
    data["objects"] = analysis.get("objects", [])

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"  📄 Analysis saved to {output_path}")
"""Single source of truth for the MH mixing-policy selector and cap control.

Shared by ``core.sampler`` and ``config.loader`` so the two dataclasses cannot
drift on policy semantics.

Four policies, defined by two orthogonal primitives:

=============  =========  ==============  ==========================================
policy         adaptive   cap adapts?    behaviour
=============  =========  ==============  ==========================================
fixed          False      False           exactly ``mh_steps_per_temp`` MH
                                          substeps per temperature step
adaptive_stop  True       False           scheme A: substeps vary 5..max_steps,
                                          drift-based early stop (APPROXIMATION
                                          of pi^beta invariance; single-peak only)
cap_adapt      False      True            scheme B: MH substeps fixed (EXACT
                                          pi^beta invariance); the NEXT step's
                                          beta cap shrinks on excess drift
hybrid         True       True            A and B simultaneously (UNVALIDATED:
                                          inherits A's selection bias, and the
                                          two controllers use different
                                          thresholds)
=============  =========  ==============  ==========================================

``policy`` defaults to ``None``, meaning the policy is derived from the
primitives.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

MH_POLICIES: Tuple[str, ...] = ("fixed", "adaptive_stop", "cap_adapt", "hybrid")

# policy -> (adaptive, cap adaptation active)
_POLICY_SPEC = {
    "fixed": (False, False),
    "adaptive_stop": (True, False),
    "cap_adapt": (False, True),
    "hybrid": (True, True),
}

# Default controller gains used when a policy is selected in YAML.
DEFAULT_CAP_SHRINK_FACTOR = 2.0
DEFAULT_CAP_GROWTH_FACTOR = 2.0
DEFAULT_CAP_GROWTH_PATIENCE = 1


def resolved_policy_name(adaptive: bool, cap_floor: float) -> str:
    """The policy implied by the two primitives (no YAML selector involved)."""
    if adaptive and cap_floor > 0.0:
        return "hybrid"
    if adaptive:
        return "adaptive_stop"
    if cap_floor > 0.0:
        return "cap_adapt"
    return "fixed"


def policy_errors(
    policy: Optional[str], adaptive: bool, cap_floor: float
) -> List[str]:
    """Validate `policy` against the primitives. Returns human-readable errors.

    Deliberately reports BOTH contradictions instead of silently overriding a
    primitive: a config that says `policy: fixed` while setting a scheme B
    floor is exactly the class of silent-mismatch bug this selector exists to
    prevent.
    """
    if policy is None:
        return []
    if not isinstance(policy, str):
        return [f"sampler.mh.policy must be a string or null, got {policy!r}"]
    if policy not in _POLICY_SPEC:
        return [
            f"sampler.mh.policy must be one of {list(MH_POLICIES)}, got '{policy}'"
        ]
    want_adaptive, want_cap = _POLICY_SPEC[policy]
    errors: List[str] = []
    if adaptive != want_adaptive:
        errors.append(
            f"sampler.mh.policy '{policy}' requires mh.adaptive={want_adaptive} "
            f"but got {adaptive}"
        )
    if want_cap and cap_floor <= 0.0:
        errors.append(
            f"sampler.mh.policy '{policy}' requires sampler.mh.mixing_beta_cap_floor > 0 "
            f"(and < temperature.max_beta_step); got {cap_floor}"
        )
    if not want_cap and cap_floor > 0.0:
        errors.append(
            f"sampler.mh.policy '{policy}' requires sampler.mh.mixing_beta_cap_floor == 0 "
            f"(cap adaptation off), but got {cap_floor}"
        )
    return errors


def cap_control_errors(
    shrink_factor: float, growth_factor: float, growth_patience: int
) -> List[str]:
    """Range checks for the scheme B cap controller.

    shrink <= 1 could never slow the ladder (silently disables scheme B);
    growth < 1 would shrink the cap on a PASSING drift check (the exact
    inversion the controller exists to prevent); patience < 1 is meaningless.
    """
    errors: List[str] = []
    if not shrink_factor > 1.0:
        errors.append(
            f"sampler.mh.cap_shrink_factor must be > 1, got {shrink_factor}"
        )
    if not growth_factor >= 1.0:
        errors.append(
            f"sampler.mh.cap_growth_factor must be >= 1 (1.0 = never recover), "
            f"got {growth_factor}"
        )
    if growth_patience < 1:
        errors.append(
            f"sampler.mh.cap_growth_patience must be >= 1, got {growth_patience}"
        )
    return errors


def next_beta_cap(
    tol_mix: float,
    cap_floor: float,
    shrink_factor: float,
    growth_factor: float,
    growth_patience: int,
    current_cap: float,
    drift: float,
    max_beta_step: float,
    passing_run: int,
) -> Tuple[float, int]:
    """Scheme B beta-cap controller. Pure function -> (new_cap, new_passing_run).

    AIMD by construction: any drift exceedance shrinks immediately and resets
    the passing counter; recovery needs `growth_patience` consecutive passing
    steps; growth_factor == 1.0 makes the cap monotone non-increasing (it never
    recovers). Defaults (2.0 / 2.0 / 1) reproduce the historical symmetric
    halving with immediate recovery, bit-for-bit.

    Lives here (not on the dataclasses) so the core and loader mirrors cannot
    diverge in controller behaviour.
    """
    if drift > tol_mix:
        return max(cap_floor, current_cap / shrink_factor), 0
    passing_run += 1
    if passing_run >= growth_patience:
        return min(max_beta_step, current_cap * growth_factor), 0
    return current_cap, passing_run


def validate_or_raise(
    policy: Optional[str],
    adaptive: bool,
    cap_floor: float,
    shrink_factor: float,
    growth_factor: float,
    growth_patience: int,
) -> None:
    """Raise ValueError on any policy / cap-control inconsistency (core path)."""
    errors = policy_errors(policy, adaptive, cap_floor) + cap_control_errors(
        shrink_factor, growth_factor, growth_patience
    )
    if errors:
        raise ValueError("Invalid MH mixing policy: " + "; ".join(errors))
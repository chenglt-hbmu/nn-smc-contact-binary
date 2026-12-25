from dataclasses import dataclass, field, replace
from enum import Enum
from typing import List, Optional
import logging
import torch

logger = logging.getLogger(__name__)


class PriorType(Enum):
    UNIFORM = "uniform"
    NORMAL = "normal"
    LOG_UNIFORM = "log_uniform"


@dataclass
class BoxConstraint:
    """A box constraint that clamps a parameter's range to [observed - tol, observed + tol].

    The observed_value must lie within the parameter's original [low, high] range
    (otherwise with_box_constraint raises ValueError).
    """
    param: str
    observed_value: float
    tolerance: float


@dataclass
class Parameter:
    name: str
    low: float
    high: float
    prior_type: PriorType = PriorType.UNIFORM
    prior_params: dict = field(default_factory=dict)
    period: float = 1e18  # Parameter period for circular topology wrapping

    def __post_init__(self):
        if self.low >= self.high:
            raise ValueError(f"Parameter {self.name}: low ({self.low}) must be less than high ({self.high})")
        if self.prior_type == PriorType.LOG_UNIFORM and self.low <= 0:
            raise ValueError(
                f"Parameter '{self.name}': LOG_UNIFORM prior requires low > 0, "
                f"got range=[{self.low}, {self.high}]. "
                f"Log-uniform is undefined for non-positive values."
            )
        # Degenerate-topology band: passes is_circular_parameter (period <
        # 1e10) but the unit-circle representation may be numerically DEAD
        # there - the spread signal 1-R ~ sigma_theta^2/2 sinks toward the
        # float eps as period grows (derivation in circular_stats
        # .is_circular_parameter). Genuine sky-circles (1, 360, 2*pi) sit
        # three-plus orders below this band; a declared period inside it is
        # almost certainly a mistake. WARN, never raise: unknown-but-legal
        # usages must not be broken by a heuristic line.
        if 1e6 < self.period < 1e10:
            sigma_x_floor = 3.5e-3 * self.period / (2.0 * 3.141592653589793)
            logger.warning(
                f"Parameter '{self.name}': period={self.period:.3g} falls in "
                f"(1e6, 1e10) - classified circular, but vector (unit-circle) "
                f"statistics need angular spread >~ 3.5e-3 rad to recover "
                f"widths below 1% error; with this period that requires "
                f"sigma_x >~ {sigma_x_floor:.3g}. If this is not a genuine "
                f"physical circle, prefer the linear sentinel period=1e18."
            )

    def sample_prior(self, n: int, rng: torch.Generator) -> torch.Tensor:
        """Sample from the prior distribution.

        NOTE: Uniform priors are the standard configuration and particle
        initialization uses LHS (latin_hypercube_sample) via
        ParameterSpace.sample_initial_particles(), so this method is not
        called in the normal SMC pipeline. It exists for completeness and
        may be used with non-uniform priors.
        """
        if self.prior_type == PriorType.UNIFORM:
            return torch.rand(n, generator=rng) * (self.high - self.low) + self.low
        elif self.prior_type == PriorType.NORMAL:
            mean = self.prior_params.get('mean', (self.high + self.low) / 2)
            std = self.prior_params.get('std', (self.high - self.low) / 6)
            samples = torch.randn(n, generator=rng) * std + mean
            return torch.clamp(samples, self.low, self.high)
        elif self.prior_type == PriorType.LOG_UNIFORM:
            log_low = torch.log(torch.tensor(self.low)) if self.low > 0 else float('-inf')
            log_high = torch.log(torch.tensor(self.high)) if self.high > 0 else float('inf')
            log_samples = torch.rand(n, generator=rng) * (log_high - log_low) + log_low
            return torch.exp(log_samples).clamp(self.low, self.high)
        raise NotImplementedError(f"Prior type {self.prior_type} not implemented")


def latin_hypercube_sample(n: int, dim: int, rng: torch.Generator) -> torch.Tensor:
    points = torch.zeros(n, dim)
    # All draws use the caller's generator exclusively. The historical
    # torch.manual_seed(rng.initial_seed()) here re-seeded the GLOBAL default
    # generator (a no-op when the caller already seeded it with the same value,
    # but RNG pollution when rng is unseeded). Do not reintroduce it.
    for d in range(dim):
        intervals = torch.linspace(0, 1, n + 1)
        lower = intervals[:-1]
        upper = intervals[1:]
        points[:, d] = torch.rand(n, generator=rng) * (upper - lower) + lower
        points[:, d] = points[torch.randperm(n, generator=rng), d]
    return points


@dataclass
class ParameterSpace:
    parameters: list[Parameter]

    @property
    def dim(self) -> int:
        return len(self.parameters)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.parameters]

    def get_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([p.low for p in self.parameters]),
            torch.tensor([p.high for p in self.parameters])
        )

    def sample_initial_particles(self, n: int, rng: torch.Generator, use_lhs: bool = True) -> torch.Tensor:
        if use_lhs:
            lhs = latin_hypercube_sample(n, self.dim, rng)
            low, high = self.get_bounds()
            samples = lhs * (high - low) + low
            return samples
        else:
            return torch.stack([p.sample_prior(n, rng) for p in self.parameters], dim=1)

    def validate(self, params: torch.Tensor) -> torch.Tensor:
        low, high = self.get_bounds()
        low = low.view(*([1] * (params.dim() - 1)), -1)
        high = high.view(*([1] * (params.dim() - 1)), -1)
        return (params >= low) & (params <= high)

    def _find_param_idx(self, param: str) -> Optional[int]:
        """Return the index of parameter `param` in this space, or None if not found.

        Lookup is case-sensitive.
        """
        for i, p in enumerate(self.parameters):
            if p.name == param:
                return i
        return None

    def with_box_constraint(self, param: str, observed_value: float, tolerance: float) -> "ParameterSpace":
        """Return a new ParameterSpace with `param`'s [low, high] clamped to
        [observed - tol, observed + tol] (intersected with the original bounds).

        Raises:
            KeyError: If `param` is not found in the parameter space.
            ValueError: If `observed_value` lies outside the original [low, high] range.
        """
        idx = self._find_param_idx(param)
        if idx is None:
            raise KeyError(
                f"Parameter '{param}' not found in ParameterSpace. "
                f"Available parameters: {self.names}"
            )

        orig = self.parameters[idx]
        if observed_value < orig.low or observed_value > orig.high:
            raise ValueError(
                f"Box constraint violated for parameter '{param}':\n"
                f"  Observed value:    {observed_value}\n"
                f"  Configured range:  [{orig.low}, {orig.high}] (from YAML parameter_space)\n"
                f"  Constraint tol:    {tolerance}\n"
                f"\n"
                f"Possible causes:\n"
                f"  1. Observation data has noise/outliers — check source data quality\n"
                f"  2. Normalization mismatch — verify the loader correctly normalizes the raw value\n"
                f"  3. YAML parameter range too narrow — widen the 'range' in parameter_space\n"
                f"  4. Wrong constraint tolerance — increase 'tolerance' if observation is plausibly correct\n"
                f"\n"
                f"Object will be SKIPPED (see main.py batch failure handling)."
            )

        new_low = max(observed_value - tolerance, orig.low)
        new_high = min(observed_value + tolerance, orig.high)
        if new_low >= new_high:
            new_low = new_high - 1e-6

        new_params = [
            replace(p, low=new_low, high=new_high) if i == idx else replace(p)
            for i, p in enumerate(self.parameters)
        ]
        return ParameterSpace(parameters=new_params)

    def with_box_constraints(self, constraints: List[BoxConstraint]) -> "ParameterSpace":
        """Apply a sequence of BoxConstraints sequentially. Later constraints win
        on the same parameter.
        """
        space: "ParameterSpace" = self
        for bc in constraints:
            space = space.with_box_constraint(bc.param, bc.observed_value, bc.tolerance)
        return space

    def __len__(self) -> int:
        return len(self.parameters)
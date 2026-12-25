from __future__ import annotations

import logging
logger = logging.getLogger(__name__)

"""
GPU-Accelerated Tempered Sequential Monte Carlo (SMC) Sampler.

This sampler uses generic interfaces (ParameterSpaceProto, ForwardModelProto,
ObservationDataProto) and GPU acceleration for efficient parameter estimation.

Core components:
1. Particle initialization from the prior (ParameterSpaceProto)
2. Importance weights based on the likelihood
3. GPU-accelerated systematic resampling
4. Metropolis-Hastings move kernel with adaptive covariance
5. Adaptive temperature scheduling based on ESS
"""

import math
import torch
import numpy as np
import time
from typing import Optional, Dict, Any, List, Tuple, Protocol, runtime_checkable
from dataclasses import dataclass, field
from tqdm import tqdm

from smc_common.core.smc_utils import compute_ess, compute_ess_torch, find_next_temperature, check_temperature_monotonicity
from smc_common.utils import mh_policy


@dataclass
class TemperatureConfig:
    """Nested temperature configuration for sampler."""
    target: float = 1.0
    max_steps: int = 50
    target_ess_ratio: float = 0.5
    max_beta_step: float = 0.5
    tolerance: float = 0.01
    max_iterations: int = 50

    @classmethod
    def from_dict(cls, data: dict) -> "TemperatureConfig":
        return cls(
            target=data.get("target", 1.0),
            max_steps=data.get("max_steps", 50),
            target_ess_ratio=data.get("target_ess_ratio", 0.5),
            max_beta_step=data.get("max_beta_step", 0.5),
            tolerance=data.get("tolerance", 0.01),
            max_iterations=data.get("max_iterations", 50),
        )


# GPU optimization config
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

@dataclass
class MHAdaptConfig:
    """Adaptive MH move-kernel stopping and beta-cap configuration.

    adaptive=False uses a fixed number of MH steps per temperature. A
    data-dependent stopping time makes the per-temperature kernel only
    approximately pi^beta-invariant; the guards below prevent early stopping
    of an unmixed cloud. Scheme B keeps the MH step count fixed and shrinks
    the next temperature step when the drift exceeds tol_mix.
    """
    adaptive: bool = False
    min_steps: int = 5
    max_steps: int = 60
    mixing_tol: float = 0.02          # sigma-normalized drift threshold
    patience: int = 3                 # consecutive qualifying substeps
    acc_min: float = 0.05             # below this acceptance, never early-stop
    ess_min_ratio: float = 0.1        # weighted-ESS guard for cap_bound clouds
    eps_stable_delta: float = 0.1     # |Delta log_eps| per substep stability gate
    # Scheme B: MH steps stay fixed (exact pi^beta invariance); if the
    # end-of-step drift exceeds tol_mix, the next temperature step's
    # max_beta_step is reduced (down to mixing_beta_cap_floor).
    mixing_beta_cap_floor: float = 0.0
    tol_mix: float = 0.02             # scheme B drift threshold (same units)
    # Diagnostic guard: if the cap sits at the floor for this many consecutive
    # steps, record a stuck-cap diagnostic.
    cap_floor_patience: int = 5

    # User-facing policy selector. None derives the policy from the two
    # primitives above. Allowed values:
    #   fixed        -> adaptive=False, floor=0
    #   adaptive_stop-> data-dependent early stopping (scheme A)
    #   cap_adapt    -> fixed MH steps with beta-step cap (scheme B)
    #   hybrid       -> adaptive early stopping and beta-step cap together
    # A policy that contradicts the primitives is a hard error.
    policy: Optional[str] = None

    # Beta-step cap controller gains: cap_shrink_factor divides the cap on
    # excess drift (>1); cap_growth_factor multiplies it after drift passes
    # (>=1; 1.0 = monotone non-increasing); cap_growth_patience is the number
    # of consecutive passing steps required before recovery.
    cap_shrink_factor: float = 2.0
    cap_growth_factor: float = 2.0
    cap_growth_patience: int = 1

    # Circular-aware proposal covariance. True uses circular moments for
    # periodic columns; False uses linear moments.
    circular_covariance: bool = True

    def __post_init__(self) -> None:
        mh_policy.validate_or_raise(
            self.policy, self.adaptive, self.mixing_beta_cap_floor,
            self.cap_shrink_factor, self.cap_growth_factor, self.cap_growth_patience,
        )

    @property
    def resolved_policy(self) -> str:
        """Effective policy name implied by the two primitives."""
        return mh_policy.resolved_policy_name(self.adaptive, self.mixing_beta_cap_floor)

    def next_beta_cap(
        self, current_cap: float, drift: float, max_beta_step: float, passing_run: int
    ) -> Tuple[float, int]:
        """Scheme B beta-cap controller. Pure function -> (new_cap, new_passing_run).

        AIMD by construction: any drift exceedance shrinks immediately and
        resets the passing counter; recovery needs `cap_growth_patience`
        consecutive passing steps, and `cap_growth_factor == 1.0` makes the cap
        monotone non-increasing (never recovers). Defaults (2.0 / 2.0 / 1)
        reproduce the historical symmetric /2, x2 with immediate recovery.
        Implementation lives in smc_common.utils.mh_policy (shared with the
        loader mirror so the two cannot drift).
        """
        return mh_policy.next_beta_cap(
            self.tol_mix, self.mixing_beta_cap_floor,
            self.cap_shrink_factor, self.cap_growth_factor, self.cap_growth_patience,
            current_cap, drift, max_beta_step, passing_run,
        )

    @classmethod
    def from_dict(cls, data: dict) -> "MHAdaptConfig":
        return cls(
            adaptive=data.get("adaptive", False),
            min_steps=data.get("min_steps", 5),
            max_steps=data.get("max_steps", 60),
            mixing_tol=data.get("mixing_tol", 0.02),
            patience=data.get("patience", 3),
            acc_min=data.get("acc_min", 0.05),
            ess_min_ratio=data.get("ess_min_ratio", 0.1),
            eps_stable_delta=data.get("eps_stable_delta", 0.1),
            mixing_beta_cap_floor=data.get("mixing_beta_cap_floor", 0.0),
            tol_mix=data.get("tol_mix", 0.02),
            cap_floor_patience=data.get("cap_floor_patience", 5),
            policy=data.get("policy"),
            cap_shrink_factor=data.get("cap_shrink_factor", 2.0),
            cap_growth_factor=data.get("cap_growth_factor", 2.0),
            cap_growth_patience=data.get("cap_growth_patience", 1),
            circular_covariance=bool(data.get("circular_covariance", True)),
        )


@dataclass
class SMCConfig:
    """SMC Sampler Configuration"""
    n_particles: int = 1000
    random_seed: Optional[int] = None
    temperature: TemperatureConfig = field(default_factory=TemperatureConfig)
    mh_steps_per_temp: int = 5
    # CUDA AMP (fp16) for the forward pass - default ON. It is safe because
    # in-bounds parameters keep |norm| = |(star - para_mean) / para_std| <= ~1.8,
    # ~7000x below the fp16 overflow threshold (~1.2e4), and the model output is
    # a normalized order-1 light curve. Disable only to debug / for strict
    # bit-reproducibility; see predict_light_curves_tensor for the full rationale.
    enable_amp: bool = True
    verbose: bool = True
    resample_method: str = "systematic"
    # Compute the O(N log N) uniqueness diagnostics (torch.unique etc.) only
    # every `diagnostics_every` temperature steps; other steps record None.
    # Default 1 = every step (legacy behaviour).
    diagnostics_every: int = 1
    # Particle initialization: 'lhs' (Latin hypercube, default) or 'uniform'.
    init_method: str = "lhs"
    # Adaptive MH stopping (scheme A). Default off uses fixed steps.
    mh: MHAdaptConfig = field(default_factory=MHAdaptConfig)
    #
    # INTENTIONALLY NOT CONFIGURABLE (theoretical defaults; exposing them
    # invites misuse that silently breaks the pi^beta-invariance argument):
    #   - target acceptance rate 0.234 (Roberts & Rosenthal 1998 optimal RWM)
    #   - covariance scale 2.38^2/d (same optimal-scaling result)
    #   - Robbins-Monro dual-averaging schedule eta_t=0.5/(t+1)^0.6
    #   - proposal covariance EMA gain alpha_t=min(0.1,1/(t+1))
    #   - eps clamp [1e-5, 10] and jitter floor
    # These live as named constants in TemperedSMCSampler.__init__.

    @classmethod
    def from_dict(cls, data: dict) -> "SMCConfig":
        return cls(
            n_particles=data.get("n_particles", 1000),
            random_seed=data.get("random_seed"),
            temperature=TemperatureConfig.from_dict(data.get("temperature", {})),
            mh_steps_per_temp=data.get("mh_steps_per_temp", 5),
            enable_amp=data.get("enable_amp", True),
            verbose=data.get("verbose", True),
            resample_method=data.get("resample_method", "systematic"),
            diagnostics_every=data.get("diagnostics_every", 1),
            init_method=data.get("init_method", "lhs"),
            mh=MHAdaptConfig.from_dict(data.get("mh", {})),
        )


@runtime_checkable
class ParameterSpaceProto(Protocol):
    """Protocol for parameter space definition."""
    @property
    def dim(self) -> int: ...
    @property
    def names(self) -> list[str]: ...
    def get_bounds(self) -> tuple[torch.Tensor, torch.Tensor]: ...
    def sample_initial_particles(self, n: int, rng: torch.Generator) -> torch.Tensor: ...
    def validate(self, params: torch.Tensor) -> torch.Tensor: ...


@runtime_checkable
class ForwardModelProto(Protocol):
    """Protocol for forward model."""
    @property
    def input_dim(self) -> int: ...
    @property
    def output_dim(self) -> int: ...
    def forward(self, params: torch.Tensor) -> torch.Tensor: ...
    def predict(self, params: Any) -> Any: ...


@runtime_checkable
class ObservationDataProto(Protocol):
    """Protocol for observation data."""
    @property
    def bands(self) -> list[str]: ...
    def n_observations(self, band: Optional[str] = None) -> int: ...
    def get_band(self, band: str) -> Any: ...


class TemperedSMCSampler:
    """
    GPU-Accelerated Tempered SMC Sampler with Protocol interfaces.

    Uses adaptive temperature scheduling, MH move kernel with adaptive covariance,
    and GPU-accelerated systematic resampling.

    Attributes:
        parameter_space: Parameter space definition
        forward_model: DNN forward model for light curve prediction
        observations: Observation data
        config: SMC configuration
    """

    @staticmethod
    def build_extended_phase_and_indices(
        phase_arr: np.ndarray, x_bias_range: Tuple[float, float]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build extended phase and index arrays from the model phase grid.

        Args:
            phase_arr: phase grid returned by load_model(); must include both
                endpoints 0.0 and 1.0, e.g. np.linspace(0, 1, 101).
            x_bias_range: range of x_bias, e.g. (-0.5, 0.5), used to set
                wrap_margin = max(|low|, |high|).

        Returns:
            extended_phase: strictly increasing extended phase array.
            extended_indices: corresponding index array (duplicates allowed).

        The grid must include the 1.0 endpoint (enforced at startup by
        _validate_extended_grid). With both endpoints present, the periodic
        extension is continuous at the phase 0/1 seam; a grid excluding the
        endpoint would create a chord across a missing vertex and bias the
        interpolated light curve.
        """
        phase = torch.as_tensor(phase_arr, dtype=torch.float32)
        wrap_margin = max(abs(x_bias_range[0]), abs(x_bias_range[1]))

        # Partition indices
        left_indices = [i for i, p in enumerate(phase) if p >= 1 - wrap_margin]
        right_indices = [i for i, p in enumerate(phase) if p <= wrap_margin]
        mid_indices = list(range(len(phase))[1:-1])

        # Extended phase: strictly increasing
        extended_phase = torch.cat([
            phase[left_indices] - 1,      # shift left by 1
            phase[mid_indices],           # unchanged
            phase[right_indices] + 1      # shift right by 1
        ])

        # Extended indices: duplicates allowed
        extended_indices = torch.tensor(left_indices + mid_indices + right_indices)

        return extended_phase, extended_indices

    @staticmethod
    def _validate_extended_grid(extended_phase: torch.Tensor) -> None:
        """Start-up gate for the extended-phase contract documented in
        build_extended_phase_and_indices: the periodic curve must be
        interpolated through its OWN vertices - no segment may chord across a
        missing one.

        An endpoint-excluded model grid hands index 0 and index n-1 to the
        ±1 shifts, leaving two chords of exactly 2x the nominal spacing around
        the phase 0/1 seam. Non-uniform grids are checked locally: an interior
        segment may not exceed 1.5x the mean of its two neighbours. Float64 on
        the (tiny, once-per-object) grid - the .item() host syncs here are at
        init, never on the likelihood path.
        """
        p = extended_phase.detach().reshape(-1).to(torch.float64)
        if p.numel() < 3:
            raise ValueError(
                "extended phase grid has fewer than 3 points; the model phase "
                "array must include both endpoints 0.0 and 1.0 "
                "(e.g. np.linspace(0, 1, 101))."
            )
        d = torch.diff(p)
        if bool((d <= 0).any()):
            k = int((d <= 0).nonzero()[0].item())
            raise ValueError(
                f"extended phase grid not strictly increasing at position {k} "
                f"({float(p[k]):.6g} -> {float(p[k + 1]):.6g}); check the phase "
                "array / x_bias range handed to build_extended_phase_and_indices."
            )
        neigh = 0.5 * (d[:-2] + d[2:])
        ratio = d[1:-1] / neigh.clamp_min(1e-300)
        j = int(torch.argmax(ratio).item())
        if float(ratio[j]) > 1.5:
            k = j + 1
            raise ValueError(
                f"extended phase grid skips a vertex: the segment "
                f"{float(p[k]):.6g} -> {float(p[k + 1]):.6g} is "
                f"{float(ratio[j]):.2f}x the adjacent spacing. The model phase "
                "array must include BOTH endpoints 0.0 and 1.0 "
                "(e.g. np.linspace(0, 1, 101)); an endpoint-excluded grid "
                "(np.arange(0, 1, h)) loses the wrap-seam vertices and "
                "silently degrades the likelihood near phase 0/1."
            )

    def __init__(
        self,
        parameter_space: ParameterSpaceProto,
        forward_model: ForwardModelProto,
        observations: ObservationDataProto,
        config: Optional[SMCConfig] = None,
        extended_phase: Optional[torch.Tensor] = None,
        extended_indices: Optional[torch.Tensor] = None,
    ) -> None:
        # Validate Protocol interfaces
        if not isinstance(parameter_space, ParameterSpaceProto):
            raise TypeError("parameter_space must implement ParameterSpaceProto")
        if not isinstance(forward_model, ForwardModelProto):
            raise TypeError("forward_model must implement ForwardModelProto")
        if not isinstance(observations, ObservationDataProto):
            raise TypeError("observations must implement ObservationDataProto")

        self.parameter_space = parameter_space
        self.forward_model = forward_model
        self.observations = observations
        self.config = config or SMCConfig()

        # Device detection
        self.device = getattr(forward_model, 'device', torch.device('cpu'))
        if isinstance(self.device, str):
            self.device = torch.device(self.device)

        self.n_particles = self.config.n_particles
        self.random_seed = self.config.random_seed
        self.mh_steps_per_temp = self.config.mh_steps_per_temp
        self.enable_amp = self.config.enable_amp
        self.verbose = self.config.verbose
        self.resample_method = self.config.resample_method
        self.diagnostics_every = max(1, int(self.config.diagnostics_every))
        self.mh_adapt = getattr(self.config, "mh", None) or MHAdaptConfig()

        # Consumption-boundary guard: the loader reports a policy/primitive
        # contradiction in validate(), but a caller may hand us a parsed config
        # without ever calling it. Re-check HERE so a declared `policy` can
        # never be silently ignored in favour of the primitives. (A loader-
        # mirrored MHAdaptConfig has no __post_init__, hence this duplication is
        # load-bearing, not defensive noise.)
        _policy_errors = mh_policy.policy_errors(
            getattr(self.mh_adapt, "policy", None),
            self.mh_adapt.adaptive,
            self.mh_adapt.mixing_beta_cap_floor,
        )
        if _policy_errors:
            raise ValueError(
                "Invalid MH mixing policy: " + "; ".join(_policy_errors)
            )

        # Scheme B sanity (mirrors the loader-level validation for direct
        # core-config users): a floor at/above the configured cap makes the
        # adaptation a silent no-op. Read from config directly - the
        # self.max_beta_step attribute is assigned later in __init__.
        _mb_step = self.config.temperature.max_beta_step
        if self.mh_adapt.mixing_beta_cap_floor > 0.0 and \
                self.mh_adapt.mixing_beta_cap_floor >= _mb_step:
            raise ValueError(
                f"mh.mixing_beta_cap_floor ({self.mh_adapt.mixing_beta_cap_floor}) must be < "
                f"temperature.max_beta_step ({_mb_step}) for scheme B to have room to shrink"
            )

        self.temperature_target = self.config.temperature.target
        self.max_steps = self.config.temperature.max_steps
        self.target_ess_ratio = self.config.temperature.target_ess_ratio
        self.max_beta_step = self.config.temperature.max_beta_step
        self.tolerance = self.config.temperature.tolerance
        self.max_iterations = self.config.temperature.max_iterations

        self.n_params = parameter_space.dim

        # Automatically detect bias parameters from parameter names
        param_names_lower = [p.lower() for p in parameter_space.names]
        self._bias_indices = [i for i, n in enumerate(param_names_lower) if 'bias' in n]
        self._n_bias_params = len(self._bias_indices)

        # Bias layout contract: the likelihood path extracts exactly two bias
        # columns at the end (x_bias then y_bias). Reject other layouts at
        # startup instead of silently reading wrong columns.
        if self._n_bias_params not in (0, 2):
            raise ValueError(
                f"Detected {self._n_bias_params} bias parameters "
                f"({[parameter_space.names[i] for i in self._bias_indices]}); "
                "the sampler supports exactly 0 or 2 bias parameters."
            )
        if self._n_bias_params == 2 and self._bias_indices != [self.n_params - 2, self.n_params - 1]:
            raise ValueError(
                f"Bias parameters must occupy the LAST two columns of parameter_space "
                f"(found at indices {self._bias_indices} of {self.n_params}); "
                "reorder so x_bias, y_bias are last."
            )

        # Stellar parameter count = total - bias count
        self.n_stellar_params = self.n_params - self._n_bias_params

        # Bias parameter start index (first bias parameter's position)
        self._bias_start_idx = self.n_stellar_params

        # Read parameter periods for proposal wrapping (circular topology)
        # Linear parameters get period=1e18 (modulo is no-op), circular get their actual period.
        if hasattr(parameter_space, 'parameters'):
            self._periods = torch.tensor(
                [p.period for p in parameter_space.parameters],
                device=self.device, dtype=torch.float32
            )
        else:
            self._periods = torch.full(
                (self.n_params,), 1e18, device=self.device, dtype=torch.float32
            )

        # Circularity mask for proposal wrapping (built once). Matches
        # utils.circular_stats.is_circular_parameter: period < 1e10 is circular.
        # Non-circular proposals are left RAW so a below-lower-bound step is not
        # folded to ~1e18 by the fictitious 1e18 period.
        self._is_circular_params = self._periods < 1e10

        # Read parameter lower bounds for correct circular wrapping
        bounds_min, bounds_max = parameter_space.get_bounds()
        self._param_bounds_min = bounds_min.to(self.device).float()
        self._param_bounds_range = (bounds_max - bounds_min).to(self.device).float()

        # Verify consistency with forward model's stellar_input_dim
        model_stellar_dim = getattr(self.forward_model, 'stellar_input_dim', None)
        if model_stellar_dim is not None and model_stellar_dim != self.n_stellar_params:
            raise ValueError(
                f"Parameter mismatch: config declares {self.n_stellar_params} stellar parameters, "
                f"but model expects {model_stellar_dim}. Check your parameter_space configuration."
            )

        # Band and observation setup
        self.band = self.observations.bands[0] if self.observations.bands else None
        obs_data = self.observations.get_band(self.band) if self.band else None

        if obs_data is not None:
            self.observation = getattr(obs_data, 'observation').float().to(self.device)
            self.uncertainty = getattr(obs_data, 'uncertainty').float().to(self.device)
            self.obs_phase = getattr(obs_data, 'phase').float().to(self.device)
            self.n_obs_points = len(self.obs_phase)
        else:
            raise RuntimeError(
                f"No observation data available for band '{self.band}'. "
                f"Cannot initialize SMC sampler."
            )

        # Dynamically detect n_points from model output via test forward pass.
        # This one-shot shape probe is the single sanctioned exception to the
        # "never pass an out-of-bounds row to the model" rule: it runs BEFORE
        # sampling, is not on the likelihood path, and bypasses forward_calls.
        probe_dim = getattr(self.forward_model, 'stellar_input_dim', self.forward_model.input_dim)
        test_params = torch.zeros(1, probe_dim, device=self.device)
        with torch.no_grad():
            test_output = self.forward_model.forward(test_params)
        self.n_points = test_output.shape[1]

        # Precompute extended phase grid for interpolation
        if extended_phase is None or extended_indices is None:
            raise ValueError("extended_phase and extended_indices are required")
        self._extended_phase = extended_phase.to(self.device)
        self._extended_indices = extended_indices.to(self.device)
        # Contract gate (see build_extended_phase_and_indices): an
        # endpoint-excluded model grid must fail HERE, not degrade the
        # likelihood silently near the phase 0/1 seam.
        self._validate_extended_grid(self._extended_phase)


        # Parameter names (11D = 9 stellar + x_bias + y_bias)
        self.param_names = parameter_space.names if hasattr(parameter_space, 'names') else [
            "Fillout_factor", "Mass_ratio", "Inclination", "T_secondary", "T_primary",
            "Spot_latitude", "Spot_longitude", "Spot_radius", "Spot_temp_factor",
            "x_bias", "y_bias"
        ]

        # Particle state
        self.particles: Optional[torch.Tensor] = None
        self.weights: Optional[torch.Tensor] = None
        self.log_weights: Optional[torch.Tensor] = None

        # History
        self.history = {
            "temperatures": [],
            "ess": [],
            "acceptance_rates": [],
            "resampled": [],
            "resampling_reason": [],
            "ess_ratio": [],
            "eps": [],
            "n_unique": [],
            "n_repaired": [],
            "n_unique_tol": [],
            "n_unique_post_move": [],
            "forward_calls": [],
            "mh_steps_used": [],
            "mixing_drift": [],
            "beta_cap_used": [],
            "n_nonfinite_weight_fixes": 0,
        }

        # MH move kernel parameters
        self._target_acceptance: float = 0.234  # target for RWM (Hastings 1970)
        self._acceptance_history: List[float] = []
        self._param_scales: Optional[torch.Tensor] = None
        self._base_proposal_std: Optional[torch.Tensor] = None
        self._covariance: Optional[torch.Tensor] = None
        self._covariance_scale: float = (2.38 ** 2) / self.n_params
        self._use_adaptive_covariance: bool = True
        self._covariance_scaled: Optional[torch.Tensor] = None
        self._temperature_step: int = 0  # temperature step counter for EMA gain

        # _eps / _log_eps: MH step-size state. SOURCE OF TRUTH is
        # _log_eps_t: a 0-dim float64 tensor on self.device, so the
        # per-substep Robbins-Monro update runs entirely on-device with NO
        # host sync (the historical .item() per substep broke the GPU
        # pipeline). float64 keeps the log-space accumulator at the same
        # precision as the old Python-float implementation. The _log_eps and
        # _eps properties expose float views for diagnostics/tests; ALWAYS
        # cast to float32 at proposal-construction sites (never let the
        # float64 scalar promote the Cholesky input).
        self._log_eps_t = torch.zeros((), dtype=torch.float64, device=self.device)
        # _global_mh_step: total MH substeps executed across all temperature steps
        # (for diminishing-gain schedule in within-step adaptation)
        self._global_mh_step: int = 0
        # _n_repaired: count of invalid particles repaired in the current mh_move_kernel call
        self._n_repaired: int = 0
        # _n_nonfinite_weight_fixes: per-OBJECT count of NaN/+inf weight entries
        # repaired by _normalize_log_weights. A scalar (not a per-step list) so
        # direct mh_move_kernel tests cannot AttributeError.
        self._n_nonfinite_weight_fixes: int = 0
        # _n_oob_accepted: proposals that failed _valid_mask YET landed in
        # accept_mask (must be exactly 0 with the proposal-validity gate).
        # Accumulated on-device (no per-step host sync); exported as a plain int.
        self._n_oob_accepted = torch.zeros((), device=self.device, dtype=torch.long)

        # Invocations of the single forward convergence point
        # predict_light_curves_tensor; reset at run_smc entry, exposed in results.
        # The direct __init__ forward check above deliberately bypasses this.
        self._forward_calls: int = 0

        # Raw (beta=1) log-likelihood cache, row-aligned with self.particles.
        # Lets mh_move_kernel reuse the top-of-loop likelihood instead of
        # re-running the model on the same particles (1 fewer forward per
        # temperature step). Validity is flagged explicitly: external/direct
        # mh_move_kernel calls (tests, public API) take the recompute path.
        self._cached_raw_ll: Optional[torch.Tensor] = None
        self._cache_valid: bool = False

        if self.verbose:
            logger.info(f"✅ TemperedSMCSampler initialized (GPU mode)")
            logger.info(f"   Particles: {self.n_particles}, Params: {self.n_params}")
            logger.info(f"   Device: {self.device}")
            logger.info(f"   Observations: {self.n_obs_points} points in band '{self.band}' (raw obs_phase)")
            logger.info(f"   Model output: {self.n_points} points")

    @staticmethod
    def batch_interpolate(
        target_phase: torch.Tensor,
        phase_grid: torch.Tensor,
        extended_values: torch.Tensor,
    ) -> torch.Tensor:
        indices = torch.searchsorted(phase_grid, target_phase, right=True)
        indices = torch.clamp(indices, 1, len(phase_grid) - 1)
        idx0 = indices - 1
        idx1 = indices
        x0 = phase_grid[idx0]
        x1 = phase_grid[idx1]
        y0 = torch.gather(extended_values, 1, idx0)
        y1 = torch.gather(extended_values, 1, idx1)
        weight = (target_phase - x0) / (x1 - x0 + 1e-10)
        return y0 + weight * (y1 - y0)

    @property
    def extended_phase(self) -> torch.Tensor:
        return self._extended_phase

    @property
    def _eps(self) -> float:
        """Float view of exp(_log_eps_t), clipped to [1e-5, 10]."""
        return float(self._log_eps_t.exp().clamp(1e-5, 10.0).item())

    @_eps.setter
    def _eps(self, value: float) -> None:
        v = max(1e-5, min(10.0, float(value)))
        self._log_eps_t = torch.tensor(math.log(v), dtype=torch.float64, device=self.device)

    @property
    def _log_eps(self) -> float:
        return float(self._log_eps_t.item())

    @_log_eps.setter
    def _log_eps(self, value: float) -> None:
        self._log_eps_t = torch.tensor(float(value), dtype=torch.float64, device=self.device)

    def _eps_f32(self) -> torch.Tensor:
        """Device-side float32 eps for proposal construction (NO host sync).
        Clamped in log-space by the adaptors, so exp() stays in [1e-5, 10]."""
        return self._log_eps_t.exp().to(torch.float32)

    @property
    def extended_indices(self) -> torch.Tensor:
        return self._extended_indices

    def clear_gpu_cache(self) -> None:
        """Clear GPU cache to free memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def initialize_particles(self, random_seed: Optional[int] = None, method: str = 'lhs') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize particles from prior distribution.

        Args:
            random_seed: Random seed for reproducibility
            method: Initialization method ('lhs', 'uniform')

        LHS note: Latin-hypercube initialization is STRATIFIED, not iid from
        the prior - per-dimension marginals are exact, the joint carries a
        mild negative dependence. SMC importance-weight theory assumes iid
        draws; the deviation is asymptotically harmless (O(1/N) mixed terms)
        and is accepted here as a variance-reduction measure for the initial
        cloud, consistent with common SMC practice.

        Returns:
            particles: Initialized particles
            log_weights: Initial log weights (zeros)
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)

        # The cache is aligned with the previous particle cloud; re-initializing
        # replaces the cloud, so the cache MUST be invalidated (otherwise a
        # direct mh_move_kernel call would silently reuse stale likelihoods).
        self._cache_valid = False
        self._cached_raw_ll = None

        if self.verbose:
            logger.info(f"\n🚀 Initializing {self.n_particles} particles (method: {method})...")

        # `is not None`, NOT truthiness: seed 0 is a legal seed; the old
        # `if random_seed` silently routed it to an UNSHARED, UNSEEDED
        # generator while np/torch global seeding below (correctly) accepted
        # 0 - a half-seeded run whose initial LHS cloud was not reproducible.
        rng = (torch.Generator().manual_seed(random_seed)
               if random_seed is not None else torch.Generator())

        # Get bounds from parameter space
        bounds_min, bounds_max = self.parameter_space.get_bounds()
        bounds_min = bounds_min.to(self.device)
        bounds_max = bounds_max.to(self.device)


        if method == 'lhs':
            from smc_common.core.parameter_space import latin_hypercube_sample
            lhs = latin_hypercube_sample(self.n_particles, self.n_params, rng)
            low = bounds_min.unsqueeze(0)
            high = bounds_max.unsqueeze(0)
            particles = lhs.to(self.device) * (high - low) + low
            self.particles = particles.to(self.device)
            self.log_weights = torch.zeros(self.n_particles, device=self.device)
            self.weights = torch.ones(self.n_particles, device=self.device) / self.n_particles

            if self.verbose:
                logger.info(f"   Particles shape: {self.particles.shape}")
                logger.info(f"✅ Particle initialization complete")

            return self.particles, self.log_weights
        else:
            particles_np = np.random.uniform(
                bounds_min.cpu().numpy(), bounds_max.cpu().numpy(),
                size=(self.n_particles, self.n_params)
            ).astype(np.float32)

        self.particles = torch.tensor(particles_np, dtype=torch.float32, device=self.device)
        self.log_weights = torch.zeros(self.n_particles, device=self.device)
        self.weights = torch.ones(self.n_particles, device=self.device) / self.n_particles

        if self.verbose:
            logger.info(f"   Particles shape: {self.particles.shape}")
            logger.info(f"✅ Particle initialization complete")

        return self.particles, self.log_weights

    def predict_light_curves_tensor(self, params: torch.Tensor) -> torch.Tensor:
        """
        Predict light curves using forward model (GPU-accelerated).

        Args:
            params: Parameter tensor, shape (batch_size, n_params)
                   First 9 dims are stellar params, last 2 are bias params (not used)

        Returns:
            Predicted light curves in magnitude space, shape (batch_size, n_points)
        """
        self._forward_calls += 1
        star_params = params[:, :self.n_stellar_params]

        # Forward pass with optional AMP (CUDA autocast defaults to fp16).
        #
        # WHY THIS IS SAFE (fp16 ON by default via `enable_amp=True`): the guard
        # is the BOUNDED INPUT plus the structural gating in
        # `_safe_log_likelihoods`, NOT the normalized output.
        #
        #   * The output is NOT the guard. The forward model emits a normalized
        #     order-1 light curve (`raw * curve_std + curve_mean`, `curve_std`
        #     ~0.04-0.30), so for in-bounds inputs it stays at order ~1 and
        #     cannot overflow. That follows FROM bounded inputs; it is not the
        #     reason they are safe.
        #   * The only observed fp16 overflow site is INTERNAL: the 1000->101
        #     `last1_fc_concat` accumulation crossing the fp16 ceiling (65504).
        #     Reaching it needs a normalized input |norm| ~= 1.2e4 (the measured
        #     first overflow is ~1.17e4 in the worst-case all-ones corner
        #     direction, at x = 1.0).
        #   * In-bounds parameters stay far below that: |norm| =
        #     |(star - para_mean) / para_std| <= ~1.80, since each `para_std` is
        #     ~range/(2*1.732). That is a ~7000x input margin and a ~3000x
        #     activation margin (max measured activation ~18-20 vs the 65504
        #     fp16 ceiling).
        #   * Measured: 1,000,000 in-bounds points + 512 corners + 18,009 grid
        #     points -> 0 non-finite under fp16/AMP.
        # This REQUIRES that no out-of-bounds value reaches this call;
        # `_safe_log_likelihoods` enforces that structurally (invalid rows are
        # substituted with the current-bounds midpoint before the forward pass).
        #
        # `enable_amp=False` runs this pass in fp32 and is a debugging /
        # bit-reproducibility lever ONLY - never a numerical fix.
        with torch.no_grad():
            if torch.cuda.is_available() and self.enable_amp:
                with torch.amp.autocast('cuda'):
                    predictions = self.forward_model.forward(star_params)
            else:
                predictions = self.forward_model.forward(star_params)

        if not isinstance(predictions, torch.Tensor):
            predictions = torch.from_numpy(predictions).float()
        predictions = predictions.to(self.device)

        return predictions

    def compute_log_likelihood_tensor(
        self,
        predictions: torch.Tensor,
        x_bias: torch.Tensor,
        y_bias: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute temperature-adjusted log-likelihood with bias parameters.

        Args:
            predictions: Predicted light curves, shape (batch_size, n_points)
            x_bias: Phase offset, shape (batch_size,)
            y_bias: Magnitude offset, shape (batch_size,)
            temperature: Temperature parameter (1.0 = standard likelihood)

        Returns:
            Log likelihoods, shape (batch_size,)
        """
        # Extend predictions using precomputed indices
        extended_predictions = predictions[:, self._extended_indices]

        # Calculate target phase for each particle
        target_phase = self.obs_phase + x_bias.unsqueeze(1)

        # Interpolate predictions to observation phases
        interpolated = TemperedSMCSampler.batch_interpolate(
            target_phase,
            self._extended_phase,
            extended_predictions,
        )

        pred_final = interpolated + y_bias.unsqueeze(1)

        obs_batch = self.observation.unsqueeze(0)
        residuals = obs_batch - pred_final

        chi2 = torch.sum((residuals / self.uncertainty.unsqueeze(0)) ** 2, dim=1)

        n_obs = residuals.shape[1]
        constant = -0.5 * n_obs * torch.log(2 * torch.tensor(np.pi, dtype=torch.float32, device=self.device))
        constant = constant - 0.5 * torch.sum(torch.log(self.uncertainty**2))

        log_lik = temperature * (constant - 0.5 * chi2)

        return log_lik

    def _normalize_log_weights(
        self, log_w: torch.Tensor, *, allow_uniform_fallback: bool
    ) -> Tuple[torch.Tensor, int]:
        """NaN-proof conversion of log-weights to normalized weights.

        A single NaN or ``+inf`` is contagious through ``torch.max`` and
        poisons the whole vector, so every non-finite entry is mapped to
        ``-inf`` (a valid zero weight) before the max/exp/normalize steps.
        The max is made safe even when EVERY entry is non-finite by
        substituting a finite ``0``.

        Returns ``(weights, n_repaired)``; ``n_repaired`` counts entries that
        were **NaN or +inf** (a legitimate ``-inf`` is a zero weight, not a
        corruption).

        When the whole vector is non-finite the normalized sum is zero and the
        fallback is chosen by ``allow_uniform_fallback``: ``True`` returns a
        finite uniform vector for INTERNAL working estimates, ``False``
        returns a NON-FINITE vector so any site that feeds the EXPORTED
        ``self.weights`` keeps a poisoned object visibly poisoned (``main.py``
        then skips it instead of recording a false success).
        """
        neg_inf = torch.full_like(log_w, float("-inf"))
        sanitized = torch.where(torch.isfinite(log_w), log_w, neg_inf)
        n_repaired = int((torch.isnan(log_w) | torch.isposinf(log_w)).sum().item())

        max_log_w = torch.max(sanitized)
        max_log_w = torch.where(
            torch.isfinite(max_log_w), max_log_w, torch.zeros_like(max_log_w)
        )

        weights_unnorm = torch.exp(sanitized - max_log_w)
        weights_sum = weights_unnorm.sum()
        has_mass = weights_sum > 0
        weights_unnorm = weights_unnorm / torch.where(
            has_mass, weights_sum, torch.ones_like(weights_sum)
        )

        if allow_uniform_fallback:
            fallback = torch.full_like(log_w, 1.0 / log_w.numel())
        else:
            fallback = torch.full_like(log_w, float("nan"))
        weights = torch.where(has_mass, weights_unnorm, fallback)
        return weights, n_repaired

    def resample_particles_gpu(
        self,
        log_w_critical: torch.Tensor,
        method: str = "systematic",
    ) -> torch.Tensor:
        """
        GPU-accelerated systematic resampling.

        Args:
            log_w_critical: Critical log weights for resampling
            method: Resampling method ('systematic', 'multinomial')

        Returns:
            Resampled particles with uniform weights
        """
        n_particles = self.particles.shape[0]
        device = self.particles.device

        # This method writes the EXPORTED self.weights, so a wholly-poisoned
        # vector must not uniform-fallback into a false success.
        weights, n_repaired = self._normalize_log_weights(
            log_w_critical, allow_uniform_fallback=False
        )
        self._n_nonfinite_weight_fixes += n_repaired

        poisoned = ~torch.isfinite(weights).any()
        if poisoned:
            indices = torch.arange(n_particles, device=device)
        elif method == "systematic":
            # Systematic resampling
            cumsum = torch.cumsum(weights, dim=0)
            if abs(cumsum[-1] - 1.0) > 1e-9:
                cumsum = cumsum / cumsum[-1]

            u0 = torch.rand(1, device=device) / n_particles
            u = u0 + torch.arange(n_particles, device=device, dtype=torch.float32) / n_particles

            indices = torch.searchsorted(cumsum, u, right=True)
            indices = torch.clamp(indices, 0, n_particles - 1)

        elif method == "multinomial":
            indices = torch.multinomial(weights, n_particles, replacement=True)
        else:
            raise ValueError(f"Unknown resampling method: {method}")

        # Resample particles
        self.particles = self.particles[indices]

        # Keep the raw-log-likelihood cache row-aligned with the particle cloud
        # (the poisoned branch uses the identity permutation - a no-op).
        if self._cache_valid and self._cached_raw_ll is not None:
            self._cached_raw_ll = self._cached_raw_ll[indices]

        # Reset log-weights; a poisoned object keeps a NON-FINITE exported
        # weight vector so results["weights"] stays non-finite and the object
        # is skipped downstream.
        self.log_weights = torch.zeros(n_particles, device=device)
        if poisoned:
            self.weights = torch.full((n_particles,), float("nan"), device=device)
        else:
            self.weights = torch.ones(n_particles, device=device) / n_particles

        return self.particles

    def _init_mh_parameters(self) -> None:
        """Initialize MH move kernel parameters with adaptive covariance."""
        if self._param_scales is not None:
            return

        self._param_scales = torch.ones(self.n_params, device=self.device)

        n_stellar = self.n_stellar_params

        if n_stellar > 0:
            self._param_scales[:n_stellar] = 0.05

        if self._n_bias_params > 0:
            self._param_scales[self._bias_start_idx:] = 0.1

        bounds_min, bounds_max = self.parameter_space.get_bounds()
        bounds_min = bounds_min.to(self.device).float()
        bounds_max = bounds_max.to(self.device).float()

        param_std = (bounds_max - bounds_min) / 4.0
        self._base_proposal_std = param_std * self._param_scales

        # Adaptive covariance matrix (diagonal initially)
        self._covariance = torch.diag(self._base_proposal_std ** 2)

    def _update_covariance(self, particles: torch.Tensor, log_weights: torch.Tensor) -> None:
        """Update adaptive covariance from the weighted PRE-resample particle cloud.

        Called exactly once per temperature step, after weight accumulation and
        before the resampling gate.  Uses the JUST-UPDATED accumulated log-weights
        (not the stale/resampled self.weights).

        HOT-PATH CONSTRAINT (structural, not stylistic): every [N,d] reduction -
        weighted moments, unit-circle embeddings, _mixing_moments - belongs at
        temperature-step granularity and must NEVER move into the MH substep
        loop. Measured on-device: one _mixing_moments pass ~0.095 ms vs the
        per-substep model forward ~1.27 ms x 60 substeps/step (N=1e4, AMP fp16):
        the statistics budget per temperature step is ~0.2%; relocating it
        per-substep multiplies that by the substep count for ZERO mixing
        benefit - the proposal consumes cached _covariance_scaled + eps only.

        Args:
            particles: Current particle cloud, shape (n_particles, n_params).
            log_weights: Just-updated accumulated log-weights, shape (n_particles,).
        """
        if not self._use_adaptive_covariance:
            return

        # Ensure MH parameters are initialized (idempotent)
        self._init_mh_parameters()

        d = particles.shape[1]

        # Normalized weights from the accumulated log-weights. The helper is
        # required unconditionally: torch.softmax of an all-(-inf) vector is
        # NaN, which would re-open the poison. allow_uniform_fallback=True is
        # correct here because this covariance is an INTERNAL working estimate,
        # not the exported result.
        w, n_repaired = self._normalize_log_weights(
            log_weights.detach().float(), allow_uniform_fallback=True
        )
        self._n_nonfinite_weight_fixes += n_repaired

        # Batched weighted covariance in one matmul
        mean = (particles * w[:, None]).sum(dim=0)
        if self.mh_adapt.circular_covariance and bool(self._is_circular_params.any()):
            # Circular-aware mean (mh.circular_covariance=True ONLY).
            # _mixing_moments returns circular mu in RADIANS (angle space);
            # inverting the embedding (bounds_min + theta_hat*period/2pi) is
            # load-bearing: subtracting the radian mean from degree particles
            # would mix units and corrupt dev just as badly as the legacy
            # arithmetic mean does at the seam.
            mu_ang, _ = self._mixing_moments(particles, w)
            mu_raw = self._param_bounds_min + mu_ang * self._periods / (2.0 * math.pi)
            mean = torch.where(self._is_circular_params, mu_raw, mean)

        dev = particles - mean
        if self.mh_adapt.circular_covariance and bool(self._is_circular_params.any()):
            # Wrapped deviation for circular columns. Linear columns MUST be
            # excluded by the mask, not trusted to the modulo: with
            # period=1e18 in float32, dev + 5e17 rounds to 5e17 and the wrap
            # silently returns 0 (the same eps-death documented in
            # circular_stats.is_circular_parameter).
            half = 0.5 * self._periods
            dev_wrapped = (dev + half) % self._periods - half
            dev = torch.where(self._is_circular_params, dev_wrapped, dev)
        c = dev
        Sigma = (c * w[:, None]).T @ c

        # Jitter for positive-definiteness
        cov = Sigma + 1e-6 * torch.eye(d, device=self.device, dtype=torch.float32)

        # EMA update with diminishing gain (Andrieu & Thoms 2008 diminishing adaptation)
        t = self._temperature_step
        alpha = min(0.1, 1.0 / (t + 1))
        self._covariance = (1 - alpha) * self._covariance + alpha * cov

        # Set the scaled covariance consumed by mh_move_kernel
        self._covariance_scaled = self._covariance_scale * self._covariance

    def _valid_mask(self, params: torch.Tensor) -> torch.Tensor:
        """Row-wise validity: every dim finite AND within the CURRENT inclusive bounds.

        Bounds come from ``parameter_space.get_bounds()`` - the same source as
        ``compute_log_prior_tensor`` - so validity and the prior cannot drift
        apart. Equality at a bound is VALID, and a NaN entry is INVALID
        (``torch.isfinite`` is False for NaN).
        """
        bounds_min, bounds_max = self.parameter_space.get_bounds()
        bounds_min = bounds_min.to(self.device).float()
        bounds_max = bounds_max.to(self.device).float()

        finite = torch.isfinite(params)
        in_bounds = (params >= bounds_min) & (params <= bounds_max)
        return (finite & in_bounds).all(dim=1)

    def _safe_log_likelihoods(self, params: torch.Tensor, temperature: float) -> torch.Tensor:
        """Temperature-scaled log-likelihood with no invalid model input and no NaN output.

        Ordering is load-bearing:
          1. capture ``invalid`` on the ORIGINAL params (before any substitution);
          2. substitute invalid rows with the midpoint of the CURRENT bounds;
          3. call the model once on the FULL substituted batch (no dynamic shape,
             no host sync - so ``forward_calls`` accounting is unchanged);
          4. force the invalid rows to ``-inf`` AFTER temperature scaling;
          5. map any remaining non-finite value to ``-inf``, so this can never
             return NaN.

        ``x_bias``/``y_bias`` are taken from the SUBSTITUTED batch, so a
        non-finite bias on an invalid row cannot reach the likelihood either.
        A model with cross-row coupling is out of contract; the shipped
        ``ScaledModel`` has none, so substituting rows leaves valid rows' outputs
        bit-identical.
        """
        invalid = ~self._valid_mask(params)
        midpoint = self._param_bounds_min + 0.5 * self._param_bounds_range
        safe_params = torch.where(invalid.unsqueeze(1), midpoint, params)

        predictions = self.predict_light_curves_tensor(safe_params)
        if self._n_bias_params == 2:
            x_bias = safe_params[:, self._bias_start_idx]
            y_bias = safe_params[:, self._bias_start_idx + 1]
        else:
            # 0-bias space: neutral offsets (layout validated in __init__).
            x_bias = torch.zeros(params.shape[0], device=self.device, dtype=safe_params.dtype)
            y_bias = x_bias
        log_likelihoods = self.compute_log_likelihood_tensor(
            predictions, x_bias, y_bias, temperature=temperature
        )

        neg_inf = torch.tensor(-float("inf"), device=self.device, dtype=log_likelihoods.dtype)
        log_likelihoods = torch.where(
            torch.isfinite(log_likelihoods), log_likelihoods, neg_inf
        )
        return torch.where(invalid, neg_inf, log_likelihoods)

    def compute_log_prior_tensor(self, params: torch.Tensor) -> torch.Tensor:
        """Compute log prior (uniform within bounds)."""
        bounds_min, bounds_max = self.parameter_space.get_bounds()
        bounds_min = bounds_min.to(self.device).float()
        bounds_max = bounds_max.to(self.device).float()


        out_of_bounds = (params < bounds_min) | (params > bounds_max)
        log_priors = torch.zeros(params.shape[0], device=self.device, dtype=torch.float32)
        log_priors[out_of_bounds.any(dim=1)] = torch.tensor(-float('inf'), dtype=torch.float32, device=self.device)

        return log_priors

    def _beta_scaled_ll(self, raw_ll: torch.Tensor, beta: float) -> torch.Tensor:
        """beta * raw_ll with 0*(-inf) saturation and post-scaling non-finite map.

        Bit-identical to compute_log_likelihood_tensor(temperature=beta) for
        valid rows (same product, same order), and reproduces the -inf
        semantics for invalid rows via the prior.
        """
        if beta > 0:
            out = beta * raw_ll
            return torch.where(
                torch.isfinite(out), out, torch.full_like(out, float("-inf"))
            )
        return torch.zeros_like(raw_ll)

    def _compute_log_posterior_batch(self, params: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        """Compute log posterior for a batch of particles.

        The likelihood is routed through ``_safe_log_likelihoods`` so no
        out-of-bounds / non-finite row reaches the forward model. ``log_prior``
        keeps its ``-inf`` semantics for out-of-bounds rows.
        """
        log_prior = self.compute_log_prior_tensor(params)
        log_likelihood = self._safe_log_likelihoods(params, beta)
        return log_prior + log_likelihood

    def _wrap_proposals(self, proposals: torch.Tensor) -> torch.Tensor:
        """Wrap proposals modulo their period ONLY for circular parameters.

        Circular parameters (``period < 1e10``) keep the modular wrap so a step
        can cross the 0/period boundary. Non-circular parameters are left RAW:
        with the default 1e18 period the modulo would fold a below-lower-bound
        step to ~1e18 (the historical "teleport"), whereas the raw value stays
        out of bounds and is rejected by the prior.
        """
        wrapped = self._param_bounds_min + (proposals - self._param_bounds_min) % self._periods
        return torch.where(self._is_circular_params, wrapped, proposals)

    def _mixing_moments(self, particles: torch.Tensor, w: Optional[torch.Tensor]):
        """Weighted first/second moments for the MH drift stopping statistic.

        Linear columns: (mu, sigma) in raw units.
        Circular columns (period < 1e10): (theta_hat, sigma_theta) in ANGLE
        space (radians, scaled by 2*pi/period), so 0/period boundaries wrap
        correctly. Selection between the two representations is a fixed
        per-column mask - the particle VALUES are never touched. Pseudo-
        circular (period=1e18) columns have a DEAD vector embedding (R==1.0
        exactly; see circular_stats.is_circular_parameter for the eps-floor
        derivation) and are always masked back to raw units - the branchless
        compute-both-select-with-where shape is deliberate, its cost is the
        <1% measured in _update_covariance's HOT-PATH CONSTRAINT.

        CONSUMPTION CONTRACT: circular mu/sigma come back in RADIANS. A caller
        mixing them into a raw-unit vector MUST invert the embedding first:
        mu_raw = bounds_min + theta_hat * period / (2*pi). Subtracting a
        radian mean from degree particles silently produces garbage deviations
        (angle-space drift comparisons like _drift_from_moments are safe only
        because BOTH sides live in angle space).

        w=None means uniform weights (post-resample cloud).
        """
        if w is None:
            mu = particles.mean(dim=0)
            var = particles.var(unbiased=False, dim=0)
        else:
            mu = (particles * w[:, None]).sum(dim=0)
            c = particles - mu
            var = (w[:, None] * c * c).sum(dim=0)
        sig = var.clamp_min(0).sqrt()

        if bool(self._is_circular_params.any()):
            scale = (2.0 * math.pi) / self._periods
            theta = (particles - self._param_bounds_min) * scale
            cs = torch.cos(theta)
            sn = torch.sin(theta)
            if w is None:
                C = cs.mean(dim=0)
                S = sn.mean(dim=0)
            else:
                C = (w[:, None] * cs).sum(dim=0)
                S = (w[:, None] * sn).sum(dim=0)
            theta_hat = torch.atan2(S, C)
            R = torch.hypot(C, S).clamp_min(1e-12)
            sig_theta = torch.sqrt((-2.0 * torch.log(R)).clamp_min(0.0))
            circ = self._is_circular_params
            mu = torch.where(circ, theta_hat, mu)
            sig = torch.where(circ, sig_theta, sig)
        return mu, sig

    def _drift_from_moments(
        self,
        mu_prev: torch.Tensor, sig_prev: torch.Tensor,
        mu: torch.Tensor, sig: torch.Tensor,
    ) -> torch.Tensor:
        """sigma-normalized max-column drift between two consecutive substeps.

        Linear: |d mu| / max(sig, 1e-8*range); circular: wrapped |d theta| /
        max(sig_theta, 1e-6). The 0.5*|d sig| term catches width contraction
        (a contracting cloud is NOT yet mixed at the new beta).
        """
        dmu = (mu - mu_prev).abs()
        if bool(self._is_circular_params.any()):
            dmu = torch.where(
                self._is_circular_params,
                torch.remainder(dmu + math.pi, 2.0 * math.pi) - math.pi,
                dmu,
            ).abs()
        floor = torch.where(
            self._is_circular_params,
            torch.full_like(sig, 1e-6),
            1e-8 * self._param_bounds_range,
        )
        denom = torch.clamp(sig, min=1e-12)
        denom = torch.maximum(denom, floor)
        drift_mu = dmu / denom
        drift_sig = 0.5 * (sig - sig_prev).abs() / denom
        return torch.maximum(drift_mu, drift_sig).max()

    def mh_move_kernel(
        self,
        beta: float = 1.0,
        n_steps: int = 10,
        verbose: bool = False,
        adaptive: Optional[MHAdaptConfig] = None,
        cloud_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        """
        Metropolis-Hastings move kernel with adaptive covariance.

        Args:
            beta: Temperature parameter
            n_steps: Number of MH steps (ignored when adaptive is set;
                adaptive.max_steps bounds the loop instead)
            verbose: Print progress
            adaptive: MHAdaptConfig enabling drift-based early stopping.
                None (default) = fixed n_steps, bit-identical to legacy.
            cloud_weights: Normalized weights of the current cloud (None =
                uniform, i.e. post-resample). Used ONLY by the drift stopping
                statistic - NEVER by the acceptance ratio (I1: the kernel must
                stay pi^beta-invariant; weights ride along with particles).

        Returns:
            Updated particles, acceptance rate
        """
        self._init_mh_parameters()

        if self.particles is None:
            raise ValueError("Particles not initialized. Call initialize_particles() first.")

        particles = self.particles.clone()
        n_particles = particles.shape[0]

        # Current log posterior. When the run loop has just computed
        # the raw (beta=1) likelihoods for this exact particle cloud, reuse
        # the row-aligned cache instead of re-running the model (1 fewer
        # forward per temperature step). Direct/external calls take the
        # recompute path.
        use_cache = (
            self._cache_valid
            and self._cached_raw_ll is not None
            and self._cached_raw_ll.shape[0] == n_particles
        )
        if use_cache:
            current_log_posterior = (
                self.compute_log_prior_tensor(particles)
                + self._beta_scaled_ll(self._cached_raw_ll, beta)
            )
        else:
            current_log_posterior = self._compute_log_posterior_batch(particles, beta)

        # Handle invalid particles: batched systematic resample over valid particles
        valid_mask = torch.isfinite(current_log_posterior)
        self._n_repaired = 0
        if not valid_mask.all():
            invalid_indices = ~valid_mask
            n_invalid = int(invalid_indices.sum().item())
            valid_indices = torch.where(valid_mask)[0]
            if len(valid_indices) > 0:
                self._n_repaired = n_invalid
                valid_particles = particles[valid_indices]
                valid_log_w = current_log_posterior[valid_indices]
                valid_w = torch.softmax(valid_log_w.detach().float(), dim=0)
                valid_w_sum = valid_w.sum()
                if valid_w_sum > 0:
                    valid_w = valid_w / valid_w_sum
                else:
                    valid_w = torch.ones(len(valid_indices), device=self.device, dtype=torch.float32) / len(valid_indices)

                cumsum = torch.cumsum(valid_w, dim=0)
                if abs(cumsum[-1] - 1.0) > 1e-9 and cumsum[-1] > 1e-300:
                    cumsum = cumsum / cumsum[-1]

                u0 = torch.rand(1, device=self.device) / n_invalid
                u = u0 + torch.arange(n_invalid, device=self.device, dtype=torch.float32) / n_invalid
                repair_idx = torch.searchsorted(cumsum, u, right=True)
                repair_idx = torch.clamp(repair_idx, 0, len(valid_indices) - 1)

                particles[invalid_indices] = valid_particles[repair_idx]
                if use_cache:
                    # Repaired rows are EXACT copies of source particles:
                    # copy posterior + raw-ll cache rows (bit-identical to a
                    # recompute for a deterministic model, and saves a forward).
                    current_log_posterior[invalid_indices] = current_log_posterior[valid_indices][repair_idx]
                    self._cached_raw_ll[invalid_indices] = self._cached_raw_ll[valid_indices][repair_idx]
                else:
                    current_log_posterior[invalid_indices] = self._compute_log_posterior_batch(
                        particles[invalid_indices], beta
                    )
                valid_mask = torch.isfinite(current_log_posterior)
            else:
                # All particles invalid: reinitialize from prior
                bounds_min, bounds_max = self.parameter_space.get_bounds()
                bounds_min = bounds_min.to(self.device).float()
                bounds_max = bounds_max.to(self.device).float()
                particles = torch.rand(
                    n_particles, self.n_params, device=self.device, dtype=torch.float32
                ) * (bounds_max - bounds_min) + bounds_min
                new_raw = self._safe_log_likelihoods(particles, 1.0)
                current_log_posterior = (
                    self.compute_log_prior_tensor(particles)
                    + self._beta_scaled_ll(new_raw, beta)
                )
                if use_cache:
                    self._cached_raw_ll = new_raw
                valid_mask = torch.isfinite(current_log_posterior)

        total_accepted = torch.tensor(0, device=self.device, dtype=torch.long)
        total_proposals = 0

        # --- Adaptive stopping state (scheme A) ---
        max_sub = adaptive.max_steps if adaptive is not None else n_steps
        patience_hit = torch.zeros((), dtype=torch.long, device=self.device)
        final_drift = None
        steps_run = 0
        if adaptive is not None:
            mu_prev, sig_prev = self._mixing_moments(particles, cloud_weights)

        # total_accepted accumulates on-device; L hoisted so verbose reporting
        # is safe even for a degenerate n_steps=0 call (no substeps run).
        L = None
        for step in range(max_sub):
            # Recompute proposal scale from CURRENT eps (which may have changed
            # mid-loop). eps_f is a float32 DEVICE scalar: no host sync, and
            # the explicit downcast prevents the float64 accumulator from
            # promoting the Cholesky input to fp64.
            eps_f = self._eps_f32()
            cov_diag = torch.diag(self._covariance) if self._covariance is not None else self._base_proposal_std ** 2
            proposal_std = eps_f * (2.38 / math.sqrt(self.n_params)) * torch.sqrt(cov_diag)

            # Try adaptive covariance matrix
            L = None
            if self._use_adaptive_covariance and self._covariance_scaled is not None:
                try:
                    S = (eps_f * eps_f) * self._covariance_scaled
                    L = torch.linalg.cholesky(S + 1e-8 * torch.eye(self.n_params, device=self.device, dtype=torch.float32))
                except Exception:
                    L = None

            # Generate proposals
            if L is not None:
                z = torch.randn(n_particles, self.n_params, device=self.device, dtype=torch.float32)
                proposals = particles + z @ L.T
            else:
                proposals = particles + torch.randn_like(particles) * proposal_std.unsqueeze(0)

            proposals = self._wrap_proposals(proposals)

            # Evaluate proposals in the RAW (beta=1) domain, then scale.
            # Bit-identical to _compute_log_posterior_batch(proposals, beta)
            # (same product, same order) but the raw values feed the cache.
            proposal_raw_ll = self._safe_log_likelihoods(proposals, 1.0)
            proposal_log_posterior = (
                self.compute_log_prior_tensor(proposals)
                + self._beta_scaled_ll(proposal_raw_ll, beta)
            )

            log_acceptance = proposal_log_posterior - current_log_posterior
            # NaN -> -inf (a TRUE zero probability): exp(-100) is a non-zero
            # 3.78e-44 floor that a rand()==0.0 draw can clear. Clamp finite
            # entries only, so +inf still accepts via min(exp, 1) below.
            log_acceptance = torch.where(
                torch.isnan(log_acceptance),
                torch.full_like(log_acceptance, float('-inf')),
                log_acceptance,
            )
            log_acceptance = torch.where(
                torch.isfinite(log_acceptance),
                torch.clamp(log_acceptance, -100, 100),
                log_acceptance,
            )

            acceptance_probs = torch.exp(log_acceptance)
            acceptance_probs = torch.minimum(acceptance_probs, torch.ones_like(acceptance_probs))

            proposal_valid = self._valid_mask(proposals)
            random_uniform = torch.rand(n_particles, device=self.device)
            accept_mask = valid_mask & proposal_valid & (random_uniform < acceptance_probs)

            self._n_oob_accepted = self._n_oob_accepted + ((~proposal_valid) & accept_mask).sum()

            particles[accept_mask] = proposals[accept_mask].float()
            current_log_posterior[accept_mask] = proposal_log_posterior[accept_mask].float()
            if use_cache:
                self._cached_raw_ll[accept_mask] = proposal_raw_ll[accept_mask]

            total_accepted = total_accepted + accept_mask.sum()
            total_proposals += n_particles

            # --- Within-step eps adaptation ---
            # Compute per-substep acceptance as a scalar tensor (no .item() inside the loop body)
            substep_acc = accept_mask.sum().float() / n_particles
            log_eps_pre = self._log_eps_t
            self._adjust_step_size_within(substep_acc)
            steps_run = step + 1

            # --- Adaptive stopping check (scheme A; default off) ---
            if adaptive is not None:
                eps_delta = (self._log_eps_t - log_eps_pre).abs()
                mu, sig = self._mixing_moments(particles, cloud_weights)
                final_drift = self._drift_from_moments(mu_prev, sig_prev, mu, sig)
                mu_prev, sig_prev = mu, sig

                if cloud_weights is not None:
                    ess_w = 1.0 / (cloud_weights * cloud_weights).sum()
                    ess_ok = ess_w >= adaptive.ess_min_ratio * n_particles
                else:
                    ess_ok = torch.tensor(True, device=self.device)

                ok = (
                    (final_drift < adaptive.mixing_tol)
                    & (substep_acc.double() >= adaptive.acc_min)
                    & (eps_delta < adaptive.eps_stable_delta)
                    & ess_ok
                )
                patience_hit = torch.where(ok, patience_hit + 1, torch.zeros_like(patience_hit))

                # Single host sync per substep (replaces the historical eps
                # .item(); the stop decision is inherently control-flow).
                if steps_run >= adaptive.min_steps and int(patience_hit.item()) >= adaptive.patience:
                    break

        acceptance_rate = total_accepted.item() / total_proposals if total_proposals > 0 else 0.0

        self.particles = particles

        self._acceptance_history.append(acceptance_rate)
        # Legacy per-temperature-step update is now a no-op (adaptation happens within).
        # Kept for backward compat with tests that call _adjust_proposal_scale directly.
        self._adjust_proposal_scale()

        self.history["acceptance_rates"].append(acceptance_rate)
        self.history["mh_steps_used"].append(steps_run)
        self.history["mixing_drift"].append(
            float(final_drift.item()) if final_drift is not None else None
        )

        if verbose:
            cov_status = "adaptive" if L is not None else "diagonal"
            logger.info(f"   MH steps: {n_steps}, acceptance: {acceptance_rate:.3f}, "
                        f"eps: {self._eps:.4f}, covariance: {cov_status}")

        return particles, acceptance_rate

    def _adjust_step_size_within(self, substep_acceptance: torch.Tensor) -> None:
        """Within-substep Robbins-Monro update on log(eps) with fast-response guard.

        Uses a global substep counter for diminishing gain (Andrieu & Thoms 2008).
        When acceptance is very low (<0.05), applies an amplified gain to recover faster.
        Clamps log(eps) to [log(1e-5), log(10)] after each update.

        Fully device-resident: NO .item() host sync. The float64 scalar
        accumulator keeps host-float precision; consumption sites downcast to
        float32 explicitly.

        Args:
            substep_acceptance: scalar tensor with this substep's acceptance rate
        """
        self._global_mh_step += 1
        gs = self._global_mh_step

        # Base gain: eta = eta0 / (global_step + 1)^0.5 — diminishing overall
        eta0 = 1.0
        eta = eta0 / (gs + 1) ** 0.5

        acc = substep_acceptance.to(torch.float64)

        # Fast-response guard: amplify gain when acceptance is very low
        # (up to 3x; stronger when acceptance is closer to 0). torch.where
        # mirrors the historical `if acc_val < 0.05` branch exactly.
        amp = torch.where(
            acc < 0.05,
            1.0 + 2.0 * (1.0 - acc / 0.05),
            torch.ones_like(acc),
        )

        # Monotone update in log-space with absolute cap per substep
        raw_delta = (eta * amp) * (acc - self._target_acceptance)
        max_delta = 0.5  # cap per substep to prevent oscillation
        delta = torch.clamp(raw_delta, -max_delta, max_delta)

        self._log_eps_t = torch.clamp(
            self._log_eps_t + delta,
            math.log(1e-5), math.log(10.0),
        )

    def _adjust_proposal_scale(self) -> None:
        """Per-temperature-step Robbins-Monro update on log(eps).

        Uses the GLOBAL substep counter for diminishing gain so that
        within-step adaptations already consumed gain budget.
        """
        if not self._acceptance_history:
            return
        acceptance_rate = self._acceptance_history[-1]  # host float (already synced once per step)
        gs = self._global_mh_step
        eta_t = 0.5 / (gs + 1) ** 0.6
        delta = torch.tensor(eta_t * (acceptance_rate - self._target_acceptance),
                             dtype=torch.float64, device=self.device)
        self._log_eps_t = torch.clamp(
            self._log_eps_t + delta,
            math.log(1e-5), math.log(10.0),
        )

    def apply_move_kernel(
        self,
        kernel: str = "mh",
        beta: float = 1.0,
        n_steps: int = 10,
        verbose: bool = False,
        adaptive: Optional[MHAdaptConfig] = None,
        cloud_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Apply move kernel (MH)."""
        if kernel.lower() == "mh":
            return self.mh_move_kernel(
                beta=beta, n_steps=n_steps, verbose=verbose,
                adaptive=adaptive, cloud_weights=cloud_weights,
            )
        else:
            raise ValueError(f"Unknown move kernel: {kernel}")

    def run_smc(self, **override_kwargs: Any) -> Dict[str, Any]:
        """
        Run tempered SMC sampling.

        Args:
            **override_kwargs: Override config options (for backward compatibility)

        Returns:
            results: Dictionary with particles, weights, success, n_temperatures_used, ess_history, temperatures
        """
        self._forward_calls = 0
        verbose = override_kwargs.get('verbose', self.verbose)
        max_steps = override_kwargs.get('max_steps', self.max_steps)
        target_ess_ratio = override_kwargs.get('target_ess_ratio', self.target_ess_ratio)
        resample_method = override_kwargs.get('resample_method', self.resample_method)
        mh_steps_per_temp = override_kwargs.get('mh_steps_per_temp', self.mh_steps_per_temp)
        move_kernel = override_kwargs.get('move_kernel', 'mh')

        if verbose:
            logger.info("\n" + "=" * 80)
            logger.info("🔥 Starting GPU-Accelerated SMC Sampling")
            logger.info("=" * 80)
            logger.info(f"   Particles: {self.n_particles}")
            logger.info(f"   Max steps: {max_steps}")
            logger.info(f"   Target ESS ratio: {target_ess_ratio}")
            logger.info(f"   Resampling method: {resample_method}")
            logger.info(f"   Move kernel: {move_kernel}, {mh_steps_per_temp} steps per temperature")

        total_start_time = time.time()

        if self.particles is None:
            self.initialize_particles(override_kwargs.get('random_seed', self.random_seed),
                                      method=self.config.init_method)

        results = {
            "success": False,
            "particles": None,
            "weights": None,
            "n_temperatures_used": 0,
            "forward_calls": 0,
            "ess_history": [],
            "temperature_history": [],
            "betas": [],
            "total_time": 0.0,
            "final_beta": 0.0,
            "converged": False,
            "n_oob_accepted": 0,
        }

        try:
            current_beta = 0.0

            if verbose:
                logger.info("\n📊 Using adaptive temperature scheduling (ESS-based)")

            pbar = tqdm(range(max_steps), desc="SMC Sampling", disable=not verbose)

            self.log_weights = torch.zeros(self.n_particles, device=self.device)
            self._n_oob_accepted = torch.zeros((), device=self.device, dtype=torch.long)
            self._n_nonfinite_weight_fixes = 0
            self._cache_valid = False
            self._cached_raw_ll = None
            n_resamples = 0
            final_log_weights_snapshot = self.log_weights.detach().clone()

            # Tempered-SMC evidence estimator (telescoping incremental ratios):
            #   log Z = sum_k [ logsumexp(W_k) - logsumexp(W_{k-1}) ]
            # where W_k is the accumulated (unnormalized) log-weight vector and
            # W resets to 0 after each resample (logsumexp(0)=log N). Exact
            # telescoping for both the found and cap_bound branches.
            # Per-step asymptotic variance (large-N): Var(log gamma_k) ~
            # Var_{w'}(c_i)/N with c the log-increments and w' the post weights.
            # NOTE: the accumulated SE is a LOWER BOUND - it ignores step-to-
            # step likelihood correlation along the ladder (measured: GPU vs
            # CPU independent paths differ by ~1.3 nats at N=2000 while the
            # reported SE is ~0.09). For Bayes factors use larger N and treat
            # log_evidence_se as optimistic.
            # This is the log marginal likelihood under the UNIT prior density
            # (prior = 1/V on the box), i.e. usable directly for Bayes factors
            # between models sharing the same prior box.
            log_evidence = 0.0
            log_evidence_var = 0.0
            prev_lse = math.log(self.n_particles)  # logsumexp(zeros)

            # Scheme B state: drift-slowed ladder (fixed MH steps, exact
            # invariance). beta_cap adapts between steps; disabled when the
            # resolved policy has no cap adaptation (legacy constant cap).
            # Policy is resolved through the shared mh_policy helper so the
            # YAML selector and the two legacy primitives cannot disagree.
            resolved_policy = self.mh_adapt.resolved_policy
            scheme_b = resolved_policy in ("cap_adapt", "hybrid")
            beta_cap = self.max_beta_step
            cap_floor_run = 0      # consecutive steps whose USED cap sat at floor
            cap_passing_run = 0     # consecutive steps whose drift PASSED (hysteresis)
            n_cap_floor_steps = 0
            cap_floor_stuck = False

            try:
                for step in pbar:
                    with torch.no_grad():
                        log_likelihoods_full = self._safe_log_likelihoods(self.particles, 1.0)

                    # Publish the raw-ll cache for reuse by the MH entry; MH +
                    # resample maintain row alignment from here on.
                    self._cached_raw_ll = log_likelihoods_full.clone()
                    self._cache_valid = True

                    log_likelihoods_np = log_likelihoods_full.detach().cpu().numpy()
                    log_weights_np = self.log_weights.detach().cpu().numpy()

                    next_beta, ess_ratio, n_iter, ess, found = find_next_temperature(
                        current_beta=current_beta,
                        log_likelihoods=log_likelihoods_np,
                        target_ess_ratio=target_ess_ratio,
                        n_particles=self.n_particles,
                        max_beta_step=beta_cap,
                        max_iterations=self.max_iterations,
                        tolerance=self.tolerance,
                        log_weights_old=log_weights_np,
                    )

                    if verbose and step < 3:
                        tqdm.write(f"   Step {step}: β {current_beta:.4f} → {next_beta:.4f}, ESS {ess:.0f} ({ess_ratio:.2f})")

                    delta_beta = next_beta - current_beta
                    # Saturating scaling: map non-finite
                    # likelihoods to -inf first, then contribute EXACTLY 0 when
                    # delta_beta == 0 (so -inf does not become 0 * -inf = NaN)
                    # and keep -inf when delta_beta > 0. Do not rely on the
                    # delta_beta > 0 invariant of another function.
                    ll = torch.where(
                        torch.isfinite(log_likelihoods_full),
                        log_likelihoods_full,
                        torch.full_like(log_likelihoods_full, float("-inf")),
                    )
                    if delta_beta > 0:
                        contribution = delta_beta * ll
                    else:
                        contribution = torch.zeros_like(ll)
                    self.log_weights = self.log_weights + contribution

                    # --- evidence accumulation (pure observation; never
                    # alters the sampling path) ---
                    _lw_sanitized = torch.where(
                        torch.isfinite(self.log_weights), self.log_weights,
                        torch.full_like(self.log_weights, float("-inf")),
                    )
                    lse_new = torch.logsumexp(_lw_sanitized, dim=0)
                    if math.isnan(log_evidence) or not torch.isfinite(lse_new):
                        log_evidence = float("nan")
                        log_evidence_var = float("nan")
                    else:
                        log_evidence += float(lse_new.item()) - prev_lse
                        w_post, _ = self._normalize_log_weights(
                            self.log_weights, allow_uniform_fallback=False
                        )
                        mask = torch.isfinite(w_post) & (w_post > 0) & torch.isfinite(contribution)
                        if bool(mask.any()):
                            c_m = contribution[mask]
                            w_m = w_post[mask]
                            w_m = w_m / w_m.sum()
                            c_bar = (w_m * c_m).sum()
                            var_c = (w_m * (c_m - c_bar) ** 2).sum()
                            log_evidence_var += float(var_c.item()) / self.n_particles

                    # Snapshot BEFORE any resample reset so final_ess reflects
                    # the exported state (a poisoned object must not report a
                    # healthy-looking final_ess).
                    final_log_weights_snapshot = self.log_weights.detach().clone()

                    self._update_covariance(self.particles, self.log_weights)

                    if found:
                        self.resample_particles_gpu(self.log_weights, method=resample_method)
                        self.log_weights = torch.zeros(self.n_particles, device=self.device)
                        resampled = True
                        n_resamples += 1
                        prev_lse = math.log(self.n_particles)  # logsumexp(zeros)
                    else:
                        # RESULT-producing site: allow_uniform_fallback=False
                        # so a wholly-poisoned vector is NOT laundered into a
                        # healthy result that would hide a corrupted object.
                        self.weights, n_repaired = self._normalize_log_weights(
                            self.log_weights, allow_uniform_fallback=False
                        )
                        self._n_nonfinite_weight_fixes += n_repaired
                        resampled = False
                        prev_lse = float(lse_new.item()) if torch.isfinite(lse_new) else float("nan")

                    if n_iter == 0 and found:
                        reason = "entry_guard"
                    elif found:
                        reason = "found"
                    else:
                        reason = "cap_bound"

                    if step % self.diagnostics_every == 0:
                        n_unique = torch.unique(self.particles, dim=0).shape[0]
                    else:
                        n_unique = None

                    self.history["temperatures"].append(next_beta)
                    self.history["ess"].append(ess)
                    self.history["resampled"].append(resampled)
                    self.history["resampling_reason"].append(reason)
                    self.history["ess_ratio"].append(float(ess_ratio))
                    self.history["eps"].append(self._eps)
                    self.history["n_unique"].append(int(n_unique) if n_unique is not None else None)
                    self.history["n_repaired"].append(self._n_repaired)

                    # Tolerance-based uniqueness: normalise by prior range, round, then count unique rows
                    if step % self.diagnostics_every == 0:
                        with torch.no_grad():
                            normed = (self.particles - self._param_bounds_min) / self._param_bounds_range
                            normed = torch.clamp(normed, 0.0, 1.0)
                            n_unique_tol_step = {}
                            for _tol in (1e-1, 1e-2, 1e-3):
                                rounded = torch.round(normed / _tol) * _tol
                                n_unique_tol_step[_tol] = int(torch.unique(rounded, dim=0).shape[0])
                    else:
                        n_unique_tol_step = None
                    self.history["n_unique_tol"].append(n_unique_tol_step)
                    results["temperature_history"].append(next_beta)
                    results["ess_history"].append(ess)
                    results["betas"].append(next_beta)

                    # Adaptive MH (scheme A): when enabled, max_steps bounds the
                    # substep loop and the drift criterion may stop it early.
                    # cloud_weights feed ONLY the drift statistic (uniform =>
                    # None); cap_bound clouds pass their accumulated weights.
                    # Scheme A early-stopping is active for adaptive_stop and
                    # hybrid only; cap_adapt/fixed keep exactly
                    # mh_steps_per_temp substeps (exact pi^beta invariance).
                    mh_adaptive = (
                        self.mh_adapt
                        if resolved_policy in ("adaptive_stop", "hybrid")
                        else None
                    )
                    cloud_w = None
                    if (mh_adaptive is not None or scheme_b) and not resampled:
                        cloud_w, _ = self._normalize_log_weights(
                            self.log_weights, allow_uniform_fallback=True
                        )
                    if scheme_b:
                        mu_b0, sig_b0 = self._mixing_moments(self.particles, cloud_w)
                    self.apply_move_kernel(
                        kernel=move_kernel,
                        beta=next_beta,
                        n_steps=(mh_adaptive.max_steps if mh_adaptive else mh_steps_per_temp),
                        verbose=False,
                        adaptive=mh_adaptive,
                        cloud_weights=cloud_w,
                    )
                    if scheme_b:
                        # End-of-step drift: slow the NEXT ladder step instead
                        # of moving more (fixed MH steps keep exact pi^beta
                        # invariance of the kernel).
                        mu_b1, sig_b1 = self._mixing_moments(self.particles, cloud_w)
                        drift_b = float(self._drift_from_moments(mu_b0, sig_b0, mu_b1, sig_b1).item())
                        self.history["mixing_drift"][-1] = drift_b

                        # cap_floor_stuck diagnostic (pure observation; never
                        # alters the sampling path): the cap used for THIS
                        # step's bisection window sat at the floor.
                        floor = self.mh_adapt.mixing_beta_cap_floor
                        if beta_cap <= floor * (1.0 + 1e-9):
                            n_cap_floor_steps += 1
                            cap_floor_run += 1
                            if cap_floor_run >= self.mh_adapt.cap_floor_patience and not cap_floor_stuck:
                                cap_floor_stuck = True
                                if verbose:
                                    logger.warning(
                                        f"⚠️  scheme B cap pinned at floor ({floor}) for "
                                        f"{cap_floor_run} consecutive steps at β={current_beta:.3f} — "
                                        "either genuinely hard mixing or drift inflated by "
                                        "concentrated cap_bound weights (mechanisms dragging)."
                                    )
                        else:
                            cap_floor_run = 0

                        # AIMD-style controller (shrink fast, recover slow):
                        # shrink on excess drift; recover only after
                        # cap_growth_patience consecutive passing steps. Pure
                        # function -> unit-tested in test_mh_policy.py.
                        beta_cap, cap_passing_run = self.mh_adapt.next_beta_cap(
                            beta_cap, drift_b, self.max_beta_step, cap_passing_run
                        )
                    self.history["beta_cap_used"].append(beta_cap)

                    if step % self.diagnostics_every == 0:
                        n_unique_post_move = int(torch.unique(self.particles, dim=0).shape[0])
                    else:
                        n_unique_post_move = None
                    self.history["n_unique_post_move"].append(n_unique_post_move)
                    self.history["forward_calls"].append(self._forward_calls)

                    # NOTE: no per-step GPU cache clearing - tensor shapes are
                    # fixed within an object, so the caching allocator reuses
                    # blocks; empty_cache here would only force a device sync
                    # + re-malloc. Cache is cleared between objects (main.py).
                    current_beta = next_beta
                    self._temperature_step += 1
                    results["n_temperatures_used"] = step + 1

                    pbar.set_postfix({
                        "β": f"{current_beta:.4f}",
                        "ESS": f"{ess:.0f}",
                        "ratio": f"{ess_ratio:.2f}",
                    })

                    if current_beta >= self.temperature_target - 1e-6:
                        results["converged"] = True
                        break
            finally:
                pbar.close()

            # final_ess comes from the PRE-reset snapshot, so a poisoned object
            # never reports a healthy-looking ESS.
            final_log_w = final_log_weights_snapshot.detach().cpu().numpy()
            final_ess = compute_ess(final_log_w)

            results["final_beta"] = current_beta
            results["success"] = results["converged"]
            results["particles"] = self.particles.cpu().numpy()
            results["weights"] = self.weights.cpu().numpy()
            results["final_ess"] = final_ess
            results["n_resamples"] = n_resamples
            results["n_oob_accepted"] = int(self._n_oob_accepted.item())
            results["n_nonfinite_weight_fixes"] = self._n_nonfinite_weight_fixes
            steps_used = self.history["mh_steps_used"]
            results["total_mh_steps"] = int(sum(steps_used))
            results["cap_floor_stuck"] = bool(cap_floor_stuck)
            results["n_cap_floor_steps"] = int(n_cap_floor_steps)
            results["log_evidence"] = float(log_evidence)
            results["log_evidence_se"] = (
                float(math.sqrt(log_evidence_var)) if not math.isnan(log_evidence_var) else float("nan")
            )
            if self.mh_adapt.adaptive:
                results["n_early_stopped"] = int(
                    sum(1 for v in steps_used if v < self.mh_adapt.max_steps)
                )
            self.history["n_nonfinite_weight_fixes"] = self._n_nonfinite_weight_fixes

            # Check temperature monotonicity
            is_monotonic, violations = check_temperature_monotonicity(results["betas"])
            if not is_monotonic and verbose:
                logger.warning(f"⚠️  Temperature sequence non-monotonic at positions: {violations}")

        except Exception as e:
            if verbose:
                logger.error(f"\n❌ SMC sampling failed: {e}")
            results["error"] = str(e)
            import traceback
            traceback.print_exc()

        total_time = time.time() - total_start_time
        results["total_time"] = total_time
        results["forward_calls"] = self._forward_calls

        if verbose:
            logger.info("\n" + "=" * 80)
            logger.info("🔥 SMC Sampling Complete")
            logger.info("=" * 80)
            logger.info(f"   Total time: {total_time:.2f}s")
            logger.info(f"   Temperature steps used: {results['n_temperatures_used']}")
            logger.info(f"   Success: {results['success']}")

        return results
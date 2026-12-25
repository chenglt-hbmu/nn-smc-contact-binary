"""YAML configuration loader for Universal SMC Pipeline."""

from dataclasses import dataclass, field
from difflib import get_close_matches
from pathlib import Path
from typing import Optional, List, Union
import yaml

from smc_common.utils import mh_policy


# ---------------------------------------------------------------------------
# Strict key schema: every key the YAML schema is known to accept, per level.
# Unknown keys are COLLECTED at parse time and reported by validate() - a
# typo like `mh_steps` must never silently fall back to the default in a
# pipeline whose entire control surface is this file.
# ---------------------------------------------------------------------------
_KNOWN_TOP = {"name", "forward_model", "observations", "parameter_space",
              "sampler", "output", "box_constraints"}
_KNOWN_FORWARD_MODEL = {"script", "load_function", "checkpoint", "notes", "model_sigma"}
_KNOWN_OBSERVATIONS = {"script", "function_name", "path", "band", "sigma_floor", "notes"}
_KNOWN_PARAMETER_SPACE = {"parameters"}
_KNOWN_PARAMETER = {"range", "prior", "mean", "std", "label", "period"}
_KNOWN_SAMPLER = {"n_particles", "random_seed", "temperature", "mh_steps_per_temp",
                  "resample_method", "enable_amp", "diagnostics_every", "init_method",
                  "mh", "replicates", "consistency", "concurrency",
                  "strict_determinism"}
_KNOWN_TEMPERATURE = {"target", "max_steps", "target_ess_ratio", "max_beta_step",
                      "tolerance", "max_iterations"}
_KNOWN_MH = {"adaptive", "min_steps", "max_steps", "mixing_tol", "patience", "acc_min",
             "ess_min_ratio", "eps_stable_delta", "mixing_beta_cap_floor", "tol_mix",
             "cap_floor_patience", "policy", "cap_shrink_factor", "cap_growth_factor",
             "cap_growth_patience", "circular_covariance"}
_KNOWN_CONSISTENCY = {"rhat_threshold", "pool", "on_fail"}
# NOTE: `parallel_replicas` is deliberately not included; object-level
# concurrency is configured under `sampler.concurrency`. The strict schema
# prevents silently ignored configuration keys.
_KNOWN_CONCURRENCY = {"max_objects", "auto_scale_by_memory", "memory_fraction"}
_KNOWN_OUTPUT = {"dir", "checkpoint_interval", "plot_enabled"}
_KNOWN_BOX_CONSTRAINT = {"param", "tolerance", "enabled"}


def _collect_unknown(data: dict, known: set, prefix: str, out: List[str]) -> None:
    for key in data:
        if key not in known:
            hint = get_close_matches(str(key), sorted(known), n=1, cutoff=0.6)
            suffix = f" (did you mean '{hint[0]}'?)" if hint else ""
            out.append(f"unknown key '{prefix}{key}'{suffix}")


@dataclass
class ForwardModelConfig:
    """Configuration for forward model."""
    script: Optional[str] = None
    load_function: Optional[str] = None
    checkpoint: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    # Optional config-side override for the scalar DNN surrogate error (mags).
    # When set, it REPLACES the value the checkpoint provides (applied in
    # loaders/forward_model.py::load_forward_model). Use when the checkpoint
    # omits model error (model_sigma=0.0) but the surrogate error is known
    # from an external WD-vs-DNN comparison.
    model_sigma: Optional[float] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ForwardModelConfig":
        return cls(
            script=data.get("script"),
            load_function=data.get("load_function"),
            checkpoint=data.get("checkpoint"),
            notes=data.get("notes", []),
            model_sigma=data.get("model_sigma"),
        )

    def validate(self, base_dir: Optional[Path] = None) -> List[str]:
        errors = []
        if self.checkpoint:
            checkpoint_path = Path(self.checkpoint)
            if base_dir is not None and not checkpoint_path.is_absolute():
                checkpoint_path = Path(base_dir) / checkpoint_path
            if not checkpoint_path.exists():
                errors.append(
                    f"forward_model.checkpoint does not exist: {self.checkpoint}"
                    + (f" (resolved to {checkpoint_path})" if base_dir is not None else "")
                )
        if self.model_sigma is not None:
            if isinstance(self.model_sigma, bool) or not isinstance(self.model_sigma, (int, float)):
                errors.append(
                    f"forward_model.model_sigma must be a number or null, got {self.model_sigma!r}"
                )
            elif self.model_sigma < 0:
                errors.append(f"forward_model.model_sigma must be >= 0, got {self.model_sigma}")
        return errors


@dataclass
class ObservationsConfig:
    """Configuration for observation data."""
    script: Optional[str] = None
    function_name: Optional[str] = None
    path: Optional[str] = None
    band: str = "g"
    sigma_floor: float = 0.01
    notes: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "ObservationsConfig":
        return cls(
            script=data.get("script"),
            function_name=data.get("function_name"),
            path=data.get("path"),
            band=data.get("band", "g"),
            sigma_floor=data.get("sigma_floor", 0.01),
            notes=data.get("notes", []),
        )

    def validate(self) -> List[str]:
        errors = []
        if self.band not in ("g", "r", "i"):
            errors.append(f"observations.band must be 'g', 'r', or 'i', got '{self.band}'")
        # 0 is a VALID value (quadrature passthrough - see combine_uncertainties);
        # only negatives are rejected. main.py's runtime check and this validator
        # were once diverged (>0 vs >=0); aligned here.
        if self.sigma_floor < 0:
            errors.append(f"observations.sigma_floor must be >= 0, got {self.sigma_floor}")
        return errors


@dataclass
class ParameterConfig:
    """Configuration for a single parameter."""
    name: str
    range: List[float]
    prior: str = "uniform"
    mean: Optional[float] = None
    std: Optional[float] = None
    label: Optional[str] = None
    period: float = 1e18  # Parameter period for circular topology wrapping

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "ParameterConfig":
        return cls(
            name=name,
            range=data.get("range", [0.0, 1.0]),
            prior=data.get("prior", "uniform"),
            mean=data.get("mean"),
            std=data.get("std"),
            label=data.get("label"),
            period=data.get("period", 1e18),
        )

    def validate(self) -> List[str]:
        errors = []
        if not self.name:
            errors.append("parameter name cannot be empty")
        if len(self.range) != 2 or self.range[0] >= self.range[1]:
            errors.append(f"parameter '{self.name}': invalid range {self.range}")
        if self.prior not in ("uniform", "normal", "log_uniform"):
            errors.append(f"parameter '{self.name}': prior must be 'uniform', 'normal', or 'log_uniform', got '{self.prior}'")
        if self.prior == "normal":
            if self.mean is None or self.std is None:
                errors.append(f"parameter '{self.name}': normal prior requires mean and std")
        return errors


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

    def validate(self) -> List[str]:
        errors = []
        if self.target <= 0:
            errors.append(f"temperature.target must be positive, got {self.target}")
        if self.target_ess_ratio <= 0 or self.target_ess_ratio > 1:
            errors.append(f"temperature.target_ess_ratio must be in (0, 1], got {self.target_ess_ratio}")
        if self.max_beta_step <= 0:
            errors.append(f"temperature.max_beta_step must be positive, got {self.max_beta_step}")
        if self.tolerance <= 0:
            errors.append(f"temperature.tolerance must be positive, got {self.tolerance}")
        if self.max_iterations <= 0:
            errors.append(f"temperature.max_iterations must be positive, got {self.max_iterations}")
        return errors


@dataclass
class MHAdaptConfig:
    """Adaptive MH stopping configuration (mirrors core.sampler.MHAdaptConfig).

    Default adaptive=False uses a fixed mh_steps_per_temp. `policy` is the
    user-facing selector (fixed | adaptive_stop | cap_adapt | hybrid); None
    derives the policy from adaptive and mixing_beta_cap_floor. Semantics live
    in smc_common.utils.mh_policy (shared with the core class).
    """
    adaptive: bool = False
    min_steps: int = 5
    max_steps: int = 60
    mixing_tol: float = 0.02
    patience: int = 3
    acc_min: float = 0.05
    ess_min_ratio: float = 0.1
    eps_stable_delta: float = 0.1
    mixing_beta_cap_floor: float = 0.0
    tol_mix: float = 0.02
    cap_floor_patience: int = 5
    policy: Optional[str] = None
    cap_shrink_factor: float = 2.0
    cap_growth_factor: float = 2.0
    cap_growth_patience: int = 1
    # Circular-aware proposal covariance; mirrors core.sampler.MHAdaptConfig.
    circular_covariance: bool = True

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

    @property
    def resolved_policy(self) -> str:
        """Effective policy implied by the primitives (None policy = derived)."""
        return mh_policy.resolved_policy_name(self.adaptive, self.mixing_beta_cap_floor)

    def next_beta_cap(
        self, current_cap: float, drift: float, max_beta_step: float, passing_run: int
    ):
        """Same controller as core.sampler.MHAdaptConfig (shared implementation).

        Present on the mirror so a loader-parsed config can be handed to the
        sampler without a structural mismatch.
        """
        return mh_policy.next_beta_cap(
            self.tol_mix, self.mixing_beta_cap_floor,
            self.cap_shrink_factor, self.cap_growth_factor, self.cap_growth_patience,
            current_cap, drift, max_beta_step, passing_run,
        )

    def validate(self) -> List[str]:
        errors = []
        if not isinstance(self.adaptive, bool):
            errors.append(f"sampler.mh.adaptive must be a boolean, got {self.adaptive!r}")
        if self.min_steps < 1:
            errors.append(f"sampler.mh.min_steps must be >= 1, got {self.min_steps}")
        if self.max_steps < self.min_steps:
            errors.append(
                f"sampler.mh.max_steps ({self.max_steps}) must be >= min_steps ({self.min_steps})"
            )
        if not 0 < self.mixing_tol < 1:
            errors.append(f"sampler.mh.mixing_tol must be in (0, 1), got {self.mixing_tol}")
        if self.patience < 1:
            errors.append(f"sampler.mh.patience must be >= 1, got {self.patience}")
        if not 0 <= self.acc_min < 1:
            errors.append(f"sampler.mh.acc_min must be in [0, 1), got {self.acc_min}")
        if not 0 <= self.ess_min_ratio <= 1:
            errors.append(f"sampler.mh.ess_min_ratio must be in [0, 1], got {self.ess_min_ratio}")
        if self.cap_floor_patience < 1:
            errors.append(f"sampler.mh.cap_floor_patience must be >= 1, got {self.cap_floor_patience}")
        # Policy selector consistency + cap controller ranges (shared logic).
        errors.extend(
            mh_policy.policy_errors(self.policy, self.adaptive, self.mixing_beta_cap_floor)
        )
        errors.extend(
            mh_policy.cap_control_errors(
                self.cap_shrink_factor, self.cap_growth_factor, self.cap_growth_patience
            )
        )
        return errors


@dataclass
class ConcurrencyConfig:
    """Object-level concurrency (K targets sampled simultaneously).

    ORTHOGONAL to `replicates`: K concurrent OBJECTS, while the R replicas of a
    single object still run sequentially (R-hat needs all R before it can
    decide whether to pool).

    K=1 means no concurrency at all - the serial code path, byte-identical.
    Workers are PROCESSES, not threads: the sampler draws proposals from the
    global torch RNG, so only process isolation preserves reproducibility
    (see utils/concurrency.py).
    """
    max_objects: int = 1
    auto_scale_by_memory: bool = True
    memory_fraction: float = 0.6

    @classmethod
    def from_dict(cls, data: dict) -> "ConcurrencyConfig":
        return cls(
            max_objects=data.get("max_objects", 1),
            auto_scale_by_memory=data.get("auto_scale_by_memory", True),
            memory_fraction=data.get("memory_fraction", 0.6),
        )

    def validate(self) -> List[str]:
        errors = []
        # Explicit bool check (YAML 0/1 must not pass as a bool).
        if not isinstance(self.max_objects, int) or isinstance(self.max_objects, bool):
            errors.append(
                f"sampler.concurrency.max_objects must be an integer, got {self.max_objects!r}"
            )
        elif self.max_objects < 1:
            errors.append(
                f"sampler.concurrency.max_objects must be >= 1, got {self.max_objects}"
            )
        if not isinstance(self.auto_scale_by_memory, bool):
            errors.append(
                f"sampler.concurrency.auto_scale_by_memory must be a boolean, "
                f"got {self.auto_scale_by_memory!r}"
            )
        if not isinstance(self.memory_fraction, (int, float)) or isinstance(
            self.memory_fraction, bool
        ):
            errors.append(
                f"sampler.concurrency.memory_fraction must be a number, "
                f"got {self.memory_fraction!r}"
            )
        elif not 0.0 < self.memory_fraction <= 1.0:
            errors.append(
                f"sampler.concurrency.memory_fraction must be in (0, 1], "
                f"got {self.memory_fraction}"
            )
        return errors


@dataclass
class ConsistencyConfig:
    """Multi-seed replica consistency policy."""
    rhat_threshold: float = 1.15
    pool: bool = True
    on_fail: str = "flag_only"   # or "rerun_strict"

    @classmethod
    def from_dict(cls, data: dict) -> "ConsistencyConfig":
        return cls(
            rhat_threshold=data.get("rhat_threshold", 1.15),
            pool=data.get("pool", True),
            on_fail=data.get("on_fail", "flag_only"),
        )

    def validate(self) -> List[str]:
        errors = []
        if self.rhat_threshold < 1.0:
            errors.append(f"sampler.consistency.rhat_threshold must be >= 1.0, got {self.rhat_threshold}")
        if self.on_fail not in ("flag_only", "rerun_strict"):
            errors.append(f"sampler.consistency.on_fail must be 'flag_only' or 'rerun_strict', got '{self.on_fail}'")
        return errors


@dataclass
class SMCConfig:
    """Configuration for SMC sampler."""
    n_particles: int = 8000
    random_seed: int = 42
    temperature: TemperatureConfig = field(default_factory=TemperatureConfig)
    mh_steps_per_temp: int = 40
    resample_method: str = "systematic"
    # DEFAULT ON. Safe only for in-bounds inputs; see the rationale in
    # core/sampler.py::predict_light_curves_tensor. Set to false ONLY to debug
    # / for strict bit-reproducibility.
    enable_amp: bool = True
    # Compute uniqueness diagnostics every N temperature steps (1 = every step).
    # Higher values skip O(N log N) torch.unique calls and their host syncs on
    # non-diagnostic steps.
    diagnostics_every: int = 1
    # Particle initialization method: 'lhs' (Latin hypercube, stratified -
    # default, better box coverage at equal N) or 'uniform' (iid).
    init_method: str = "lhs"
    # Adaptive MH stopping (scheme A). Default off uses fixed MH steps.
    mh: MHAdaptConfig = field(default_factory=MHAdaptConfig)
    # Multi-seed replicas + R-hat consistency. 1 = single run.
    replicates: int = 1
    consistency: ConsistencyConfig = field(default_factory=ConsistencyConfig)
    # Object-level concurrency (K). 1 = serial.
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    # Pin kernel selection (cuBLAS workspace + deterministic algorithms + no
    # TF32) so that K>1 under the NVIDIA MPS server stays bit-reproducible.
    # Default OFF: it costs ~21% wall-clock on the serial path and defines a
    # DIFFERENT numerical regime (its own bitwise baselines). Enable it
    # together with concurrency.max_objects > 1 AND the MPS daemon.
    strict_determinism: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "SMCConfig":
        return cls(
            n_particles=data.get("n_particles", 8000),
            random_seed=data.get("random_seed", 42),
            temperature=TemperatureConfig.from_dict(data.get("temperature", {})),
            mh_steps_per_temp=data.get("mh_steps_per_temp", 40),
            resample_method=data.get("resample_method", "systematic"),
            enable_amp=data.get("enable_amp", True),
            diagnostics_every=data.get("diagnostics_every", 1),
            init_method=data.get("init_method", "lhs"),
            mh=MHAdaptConfig.from_dict(data.get("mh", {})),
            replicates=data.get("replicates", 1),
            consistency=ConsistencyConfig.from_dict(data.get("consistency", {})),
            concurrency=ConcurrencyConfig.from_dict(data.get("concurrency", {})),
            strict_determinism=data.get("strict_determinism", False),
         )

    def validate(self) -> List[str]:
        errors = []
        if self.n_particles < 10:
            errors.append(f"sampler.n_particles must be >= 10, got {self.n_particles}")
        if self.mh_steps_per_temp <= 0:
            errors.append(f"sampler.mh_steps_per_temp must be positive, got {self.mh_steps_per_temp}")
        if self.diagnostics_every < 1:
            errors.append(f"sampler.diagnostics_every must be >= 1, got {self.diagnostics_every}")
        if self.resample_method not in ("systematic", "multinomial"):
            errors.append(
                f"sampler.resample_method must be 'systematic' or 'multinomial', got '{self.resample_method}'"
            )
        if self.init_method not in ("lhs", "uniform"):
            errors.append(
                f"sampler.init_method must be 'lhs' or 'uniform', got '{self.init_method}'"
            )
        # Explicit bool check: isinstance(1, int) is True but isinstance(1, bool)
        # is False, so this rejects YAML integers 0/1 that a truthiness or
        # `in (0, 1)` test would wrongly accept.
        if not isinstance(self.enable_amp, bool):
            errors.append(
                f"sampler.enable_amp must be a boolean, got {self.enable_amp!r}"
            )
        if not isinstance(self.strict_determinism, bool):
            errors.append(
                f"sampler.strict_determinism must be a boolean, got {self.strict_determinism!r}"
            )
        errors.extend(self.temperature.validate())
        errors.extend(self.mh.validate())
        if self.replicates < 1:
            errors.append(f"sampler.replicates must be >= 1, got {self.replicates}")
        errors.extend(self.consistency.validate())
        errors.extend(self.concurrency.validate())
        # Scheme B cross-field check: a floor at/above the configured cap makes
        # the adaptation a no-op (and would fire cap_floor_stuck immediately).
        if 0.0 < self.mh.mixing_beta_cap_floor >= self.temperature.max_beta_step:
            errors.append(
                f"sampler.mh.mixing_beta_cap_floor ({self.mh.mixing_beta_cap_floor}) must be < "
                f"temperature.max_beta_step ({self.temperature.max_beta_step}) for scheme B to have room to shrink"
            )
        return errors


@dataclass
class OutputConfig:
    """Configuration for output paths and visualization."""
    dir: str = "results"
    checkpoint_interval: int = 200
    plot_enabled: bool = True


    @classmethod
    def from_dict(cls, data: dict) -> "OutputConfig":
        return cls(
            dir=data.get("dir", "results"),
            checkpoint_interval=data.get("checkpoint_interval", 200),
            plot_enabled=data.get("plot_enabled", True),

        )

    def validate(self) -> List[str]:
        errors = []
        if not self.dir:
            errors.append("output.dir cannot be empty")
        if self.checkpoint_interval <= 0:
            errors.append(f"output.checkpoint_interval must be positive, got {self.checkpoint_interval}")
        return errors


@dataclass
class BoxConstraintConfig:
    """Configuration for a box constraint on a parameter (strict +/- tolerance)."""
    param: str
    tolerance: float
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "BoxConstraintConfig":
        return cls(
            param=data["param"],
            tolerance=data["tolerance"],
            enabled=data.get("enabled", True),
        )

    def validate(self) -> List[str]:
        errors = []
        if not self.param:
            errors.append("box_constraint.param cannot be empty")
        if self.tolerance <= 0:
            errors.append(f"box_constraint.tolerance must be positive, got {self.tolerance}")
        return errors


@dataclass
class PipelineConfig:
    """Main configuration container for SMC pipeline."""
    name: str = "unnamed"
    forward_model: Optional[ForwardModelConfig] = None
    observations: Optional[ObservationsConfig] = None
    parameter_space: List[ParameterConfig] = field(default_factory=list)
    sampler: Optional[SMCConfig] = None
    output: Optional[OutputConfig] = None
    box_constraints: List[BoxConstraintConfig] = field(default_factory=list)
    # Unknown YAML keys collected at parse time (strict schema). Excluded from
    # equality/repr so to_dict round-trips compare cleanly.
    unknown_keys: List[str] = field(default_factory=list, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: dict) -> "PipelineConfig":
        unknown: List[str] = []
        _collect_unknown(data, _KNOWN_TOP, "", unknown)

        parameters = []
        param_space = data.get("parameter_space", {})
        if isinstance(param_space, dict):
            _collect_unknown(param_space, _KNOWN_PARAMETER_SPACE, "parameter_space.", unknown)
            for param_dict in param_space.get("parameters", []):
                if isinstance(param_dict, dict):
                    for name, cfg in param_dict.items():
                        if isinstance(cfg, dict):
                            _collect_unknown(cfg, _KNOWN_PARAMETER,
                                             f"parameter_space.parameters[{name}].", unknown)
                            parameters.append(ParameterConfig.from_dict(name, cfg))

        fm_data = data.get("forward_model", {})
        if fm_data:
            _collect_unknown(fm_data, _KNOWN_FORWARD_MODEL, "forward_model.", unknown)
        forward_model = ForwardModelConfig.from_dict(fm_data) if fm_data else None

        obs_data = data.get("observations", {})
        if obs_data:
            _collect_unknown(obs_data, _KNOWN_OBSERVATIONS, "observations.", unknown)
        observations = ObservationsConfig.from_dict(obs_data) if obs_data else None

        sampler_data = data.get("sampler", {})
        if sampler_data:
            _collect_unknown(sampler_data, _KNOWN_SAMPLER, "sampler.", unknown)
            if "temperature" in sampler_data and isinstance(sampler_data["temperature"], dict):
                _collect_unknown(sampler_data["temperature"], _KNOWN_TEMPERATURE,
                                 "sampler.temperature.", unknown)
            if "mh" in sampler_data and isinstance(sampler_data["mh"], dict):
                _collect_unknown(sampler_data["mh"], _KNOWN_MH, "sampler.mh.", unknown)
            if "consistency" in sampler_data and isinstance(sampler_data["consistency"], dict):
                _collect_unknown(sampler_data["consistency"], _KNOWN_CONSISTENCY,
                                 "sampler.consistency.", unknown)
            if "concurrency" in sampler_data and isinstance(sampler_data["concurrency"], dict):
                _collect_unknown(sampler_data["concurrency"], _KNOWN_CONCURRENCY,
                                 "sampler.concurrency.", unknown)
        sampler = SMCConfig.from_dict(sampler_data) if sampler_data else None

        output_data = data.get("output", {})
        if output_data:
            _collect_unknown(output_data, _KNOWN_OUTPUT, "output.", unknown)
        output = OutputConfig.from_dict(output_data) if output_data else None

        box_constraints = []
        for i, bc_data in enumerate(data.get("box_constraints", [])):
            if isinstance(bc_data, dict):
                _collect_unknown(bc_data, _KNOWN_BOX_CONSTRAINT,
                                 f"box_constraints[{i}].", unknown)
                box_constraints.append(BoxConstraintConfig.from_dict(bc_data))

        return cls(
            name=data.get("name", "unnamed"),
            forward_model=forward_model,
            observations=observations,
            parameter_space=parameters,
            sampler=sampler,
            output=output,
            box_constraints=box_constraints,
            unknown_keys=unknown,
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "PipelineConfig":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {})

    def validate(self, base_dir: Optional[Path] = None) -> List[str]:
        errors = []
        # Strict schema: typos must fail loudly, never silently default.
        errors.extend(f"Config: {k}" for k in self.unknown_keys)
        if not self.forward_model:
            errors.append("forward_model required")
        if not self.observations:
            errors.append("observations required")
        if not self.parameter_space:
            errors.append("parameter_space required")

        if self.forward_model:
            errors.extend(self.forward_model.validate(base_dir=base_dir))
        if self.observations:
            errors.extend(self.observations.validate())

        param_names = set()
        for i, param in enumerate(self.parameter_space):
            param_errors = param.validate()
            if param_errors:
                for e in param_errors:
                    errors.append(f"parameter_space[{i}]: {e}")
            if param.name in param_names:
                errors.append(f"Duplicate parameter name: '{param.name}'")
            param_names.add(param.name)

        if self.sampler:
            errors.extend(self.sampler.validate())
        if self.output:
            errors.extend(self.output.validate())

        for i, bc in enumerate(self.box_constraints):
            errors.extend(f"box_constraints[{i}]: {e}" for e in bc.validate())

        if param_names:
            for i, bc in enumerate(self.box_constraints):
                if bc.param not in param_names:
                    errors.append(
                        f"box_constraints[{i}].param '{bc.param}' not found in parameter_space "
                        f"(available: {sorted(param_names)})"
                    )

        return errors

    def to_dict(self) -> dict:
        """Serialize the full configuration: from_dict(to_dict(cfg)) == cfg."""
        param_list = []
        for p in self.parameter_space:
            param_dict = {
                "range": list(p.range),
                "prior": p.prior,
                "period": p.period,
            }
            if p.mean is not None:
                param_dict["mean"] = p.mean
            if p.std is not None:
                param_dict["std"] = p.std
            if p.label is not None:
                param_dict["label"] = p.label
            param_list.append({p.name: param_dict})

        result = {"name": self.name}

        if self.forward_model:
            fm = {
                "script": self.forward_model.script,
                "load_function": self.forward_model.load_function,
                "checkpoint": self.forward_model.checkpoint,
                "notes": list(self.forward_model.notes),
            }
            if self.forward_model.model_sigma is not None:
                fm["model_sigma"] = self.forward_model.model_sigma
            result["forward_model"] = fm

        if self.observations:
            result["observations"] = {
                "script": self.observations.script,
                "function_name": self.observations.function_name,
                "path": self.observations.path,
                "band": self.observations.band,
                "sigma_floor": self.observations.sigma_floor,
                "notes": list(self.observations.notes),
            }

        result["parameter_space"] = {"parameters": param_list}

        if self.sampler:
            s = self.sampler
            result["sampler"] = {
                "n_particles": s.n_particles,
                "random_seed": s.random_seed,
                "mh_steps_per_temp": s.mh_steps_per_temp,
                "resample_method": s.resample_method,
                "enable_amp": s.enable_amp,
                "diagnostics_every": s.diagnostics_every,
                "init_method": s.init_method,
                "temperature": {
                    "target": s.temperature.target,
                    "max_steps": s.temperature.max_steps,
                    "target_ess_ratio": s.temperature.target_ess_ratio,
                    "max_beta_step": s.temperature.max_beta_step,
                    "tolerance": s.temperature.tolerance,
                    "max_iterations": s.temperature.max_iterations,
                },
                "mh": {
                    "adaptive": s.mh.adaptive,
                    "min_steps": s.mh.min_steps,
                    "max_steps": s.mh.max_steps,
                    "mixing_tol": s.mh.mixing_tol,
                    "patience": s.mh.patience,
                    "acc_min": s.mh.acc_min,
                    "ess_min_ratio": s.mh.ess_min_ratio,
                    "eps_stable_delta": s.mh.eps_stable_delta,
                    "mixing_beta_cap_floor": s.mh.mixing_beta_cap_floor,
                    "tol_mix": s.mh.tol_mix,
                    "cap_floor_patience": s.mh.cap_floor_patience,
                    "cap_shrink_factor": s.mh.cap_shrink_factor,
                    "cap_growth_factor": s.mh.cap_growth_factor,
                    "cap_growth_patience": s.mh.cap_growth_patience,
                    **({"policy": s.mh.policy} if s.mh.policy is not None else {}),
                },
                "replicates": s.replicates,
                "consistency": {
                    "rhat_threshold": s.consistency.rhat_threshold,
                    "pool": s.consistency.pool,
                    "on_fail": s.consistency.on_fail,
                },
                "concurrency": {
                    "max_objects": s.concurrency.max_objects,
                    "auto_scale_by_memory": s.concurrency.auto_scale_by_memory,
                    "memory_fraction": s.concurrency.memory_fraction,
                },
                "strict_determinism": s.strict_determinism,
            }

        if self.output:
            result["output"] = {
                "dir": self.output.dir,
                "checkpoint_interval": self.output.checkpoint_interval,
                "plot_enabled": self.output.plot_enabled,
            }

        if self.box_constraints:
            result["box_constraints"] = [
                {
                    "param": bc.param,
                    "tolerance": bc.tolerance,
                    "enabled": bc.enabled,
                }
                for bc in self.box_constraints
            ]

        return result

    def save_yaml(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
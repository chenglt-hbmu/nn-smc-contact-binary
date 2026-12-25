from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import corner
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))

from smc_common.config.loader import PipelineConfig
from smc_common.core.sampler import TemperedSMCSampler, SMCConfig, TemperatureConfig, MHAdaptConfig
from smc_common.core.parameter_space import ParameterSpace, Parameter
from smc_common.data.base import BandObservation
from smc_common.loaders import load_forward_model, load_observations, validate_forward_model
from smc_common.utils.goodness_of_fit import compute_goodness_of_fit, predict_curve_at_obs
from smc_common.utils.uncertainty import combine_uncertainties
from smc_common.utils.consistency import check_consistency, pool_replicas
from smc_common.utils.concurrency import (
    OrderedCommitter,
    enable_strict_determinism,
    resolve_concurrency,
    run_concurrent,
)
from smc_common.utils.circular_stats import (
    is_circular_parameter, estimate_circular_parameter,
    weighted_circular_median, weighted_circular_quantile,
)
from smc_common.utils.resume import (
    CorruptResults,
    acquire_lock,
    build_manifest,
    compare_manifest,
    estimate_seconds,
    fit_cost_model,
    load_checkpoint,
    load_manifest,
    object_ids,
    obs_digest,
    ids_digest,
    plan_resume,
    repair as repair_results,
    save_checkpoint,
    scan_results,
    verify as verify_results,
    write_manifest,
    DEFAULT_MAX_ATTEMPTS,
)
from smc_common.core.smc_utils import diagnose_multimodality, analyze_results, print_results_summary, save_results_analysis


def build_sampler_config(config: PipelineConfig) -> SMCConfig:
    """Build a sampler SMCConfig from a PipelineConfig."""
    cfg_temp = config.sampler.temperature
    temp_config = TemperatureConfig(
        target=cfg_temp.target,
        max_steps=cfg_temp.max_steps,
        target_ess_ratio=cfg_temp.target_ess_ratio,
        max_beta_step=cfg_temp.max_beta_step,
        tolerance=cfg_temp.tolerance,
        max_iterations=cfg_temp.max_iterations,
    )
    return SMCConfig(
        n_particles=config.sampler.n_particles,
        random_seed=config.sampler.random_seed,
        temperature=temp_config,
        mh_steps_per_temp=config.sampler.mh_steps_per_temp,
        verbose=False,
        resample_method=config.sampler.resample_method,
        enable_amp=config.sampler.enable_amp,  # default True; see the rationale in sampler.py
        diagnostics_every=config.sampler.diagnostics_every,
        init_method=config.sampler.init_method,
        mh=MHAdaptConfig(
            adaptive=config.sampler.mh.adaptive,
            min_steps=config.sampler.mh.min_steps,
            max_steps=config.sampler.mh.max_steps,
            mixing_tol=config.sampler.mh.mixing_tol,
            patience=config.sampler.mh.patience,
            acc_min=config.sampler.mh.acc_min,
            ess_min_ratio=config.sampler.mh.ess_min_ratio,
            eps_stable_delta=config.sampler.mh.eps_stable_delta,
            # Scheme B beta-step cap fields
            mixing_beta_cap_floor=config.sampler.mh.mixing_beta_cap_floor,
            tol_mix=config.sampler.mh.tol_mix,
            cap_floor_patience=config.sampler.mh.cap_floor_patience,
            # Policy selector + cap controller gains.
            policy=config.sampler.mh.policy,
            cap_shrink_factor=config.sampler.mh.cap_shrink_factor,
            circular_covariance=config.sampler.mh.circular_covariance,
            cap_growth_factor=config.sampler.mh.cap_growth_factor,
            cap_growth_patience=config.sampler.mh.cap_growth_patience,
        ),
    )


def create_parameter_space(config: PipelineConfig, constraint_values: Optional[Dict[str, float]] = None) -> ParameterSpace:
    params = [
        Parameter(name=p.name, low=p.range[0], high=p.range[1], period=p.period)
        for p in config.parameter_space
    ]
    space = ParameterSpace(parameters=params)

    if constraint_values is None:
        constraint_values = {}

    for bc in config.box_constraints:
        if not bc.enabled:
            continue
        if bc.param not in constraint_values:
            print(f"  WARNING: Box constraint for '{bc.param}' skipped — observed value not provided in observation tuple")
            continue
        space = space.with_box_constraint(bc.param, constraint_values[bc.param], bc.tolerance)

    return space


def _estimate_linear_parameter(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Estimate linear parameter using weighted quantiles.

    This is the existing arithmetic method for linear parameters (period >= 1e10).
    Uses weighted percentiles (16th, 50th, 84th) and approximate standard deviation.

    Args:
        values: Parameter values, shape (n_particles,)
        weights: Normalized weights, shape (n_particles,)

    Returns:
        Dictionary with median, q16, q84, std, is_circular=False, period=1e18
    """
    sorted_indices = np.argsort(values)
    sorted_values = values[sorted_indices]
    sorted_weights = weights[sorted_indices]
    cumsum = np.cumsum(sorted_weights)

    q16_idx = np.searchsorted(cumsum, 0.16)
    q50_idx = np.searchsorted(cumsum, 0.50)
    q84_idx = np.searchsorted(cumsum, 0.84)

    n = len(sorted_values)
    q16 = sorted_values[min(q16_idx, n - 1)]
    q50 = sorted_values[min(q50_idx, n - 1)]
    q84 = sorted_values[min(q84_idx, n - 1)]

    return {
        "median": float(q50),
        "q16": float(q16),
        "q84": float(q84),
        "std": float((q84 - q16) / 2.0),
        "is_circular": False,
        "period": 1e18,
    }


def compute_estimates(particles: np.ndarray, weights: np.ndarray, names: list[str],
                      parameters: list) -> dict[str, dict[str, float]]:
    """
    Compute parameter estimates using weighted quantiles.

    For linear parameters (period >= 1e10): uses weighted percentiles.
    For circular parameters (period < 1e10): uses circular statistics.

    Uses weighted percentiles for linear parameters.

    Args:
        particles: Particle array, shape (n_particles, n_params)
        weights: Weight array, shape (n_particles,)
        names: List of parameter names
        parameters: List of ParameterConfig objects (must have .period attribute)

    Returns:
        Dictionary with estimates for each parameter
    """
    w_normalized = weights / np.sum(weights)

    estimates = {}
    for i, name in enumerate(names):
        if i < particles.shape[1]:
            values = particles[:, i]
            period = parameters[i].period

            if is_circular_parameter(period):
                estimates[name] = estimate_circular_parameter(values, w_normalized, period)
            else:
                estimates[name] = _estimate_linear_parameter(values, w_normalized)

    return estimates


def build_plot_best_params(particles: np.ndarray, w_norm: np.ndarray,
                           names: list, parameters: list) -> np.ndarray:
    """Best-fit parameter vector for plotting only.

    Circular columns (period < 1e10) use the weighted circular mean so a
    seam-straddling cluster (e.g. spot longitude near {359.5, 0.5}) is plotted
    at the correct angle. Linear columns use the weighted arithmetic mean.

    Reported parameter estimates use weighted quantiles; figures use the
    (circular) mean. For unimodal posteriors they differ by much less than
    the posterior width.
    """
    best = np.sum(particles * w_norm[:, np.newaxis], axis=0)
    for i, p in enumerate(parameters):
        if i < best.shape[0] and is_circular_parameter(p.period):
            best[i] = estimate_circular_parameter(
                particles[:, i], w_norm, p.period)['mean']
    return best


def _report_figure_failure(what, object_id, error):
    """Report a figure failure with a traceback.

    Errors here indicate a programming error (renamed or missing helper), not
    a plotting hiccup, and must not be swallowed silently.
    """
    print(f"  !! FIGURE FAILED [{what}] for {object_id}: "
          f"{type(error).__name__}: {error}")
    traceback.print_exception(type(error), error, error.__traceback__)


def run_smc_single(model, param_space, phases, mags, errors, sampler_config, random_seed, sigma_total,
                   plot_enabled=False, output_dir=None, object_id=None, param_names=None, model_info=None,
                   extended_phase=None, extended_indices=None, band='g', device=None):
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    class SingleBandData:
        def __init__(self, band, phase, observation, uncertainty):
            self.band = band
            self._phase = phase
            self._observation = observation
            self._uncertainty = uncertainty

        @property
        def bands(self):
            return [self.band]

        def n_observations(self, band=None):
            return len(self._phase)

        def get_band(self, band):
            if band != self.band:
                raise KeyError(f"Band '{band}' not found")
            return BandObservation(
                band=self.band,
                phase=self._phase,
                observation=self._observation,
                uncertainty=self._uncertainty,
            )

    obs_data = SingleBandData(
        band='g',
        phase=torch.from_numpy(phases).float(),
        observation=torch.from_numpy(mags).float(),
        uncertainty=torch.from_numpy(np.asarray(sigma_total, dtype=np.float64)).float(),
    )

    sampler = TemperedSMCSampler(
        parameter_space=param_space,
        forward_model=model,
        observations=obs_data,
        config=sampler_config,
        extended_phase=extended_phase,
        extended_indices=extended_indices,
    )

    sampler.initialize_particles(random_seed=random_seed, method=sampler_config.init_method)
    results = sampler.run_smc()

    # A WORKER process handles several objects in sequence. The parent clears
    # the CUDA cache between objects; inside a worker that never runs, so do it
    # here - but only when this call actually owns a device (parent path passes
    # device=None and keeps its original behaviour in main()).
    if device is not None:
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass

    if not results["success"]:
        raise RuntimeError(
            f"SMC sampling failed: converged={results.get('converged', False)}, "
            f"final_beta={results.get('final_beta', 0.0):.4f}"
        )

    particles = results["particles"]
    weights = results["weights"]

    if plot_enabled and output_dir and object_id and param_names and model_info:
        try:
            save_corner_plot(
                object_id=object_id,
                particles=particles,
                weights=weights,
                phases=phases,
                mags=mags,
                errors=errors,
                param_names=param_names,
                output_dir=output_dir,
                model_info=model_info,
                sampler=sampler,
                band=band,
                parameters=param_space.parameters,
            )
        except Exception as e:
            _report_figure_failure("corner", object_id, e)

        w_normalized = weights / np.sum(weights)
        best_params = build_plot_best_params(particles, w_normalized,
                                             param_names, param_space.parameters)

        try:
            save_light_curve_comparison_plot(
                object_id=object_id,
                best_params=best_params,
                phases=phases,
                mags=mags,
                errors=errors,
                param_names=param_names,
                output_dir=output_dir,
                model_info=model_info,
                sampler=sampler,
                band=band,
                parameters=param_space.parameters,
            )
        except Exception as e:
            _report_figure_failure("light_curve", object_id, e)

    return particles, weights, results


def run_smc_replicated(model, param_space, phases, mags, errors, sampler_config, random_seed,
                       sigma_total, *, replicates=1, rhat_threshold=1.15, pool=True,
                       on_fail='flag_only', strict_sampler_config=None,
                       plot_enabled=False, output_dir=None, object_id=None,
                       param_names=None, model_info=None, extended_phase=None,
                       extended_indices=None, band='g', worker_device=None):
    """Run R independent SMC replicas of one object, then consistency-check.

    Replicas use independent seeds AND independent temperature ladders -
    that independence is the point: between-replica disagreement beyond MC
    noise exposes MCMC non-equilibrium bias that within-run diagnostics
    (ESS / acceptance / drift) structurally cannot see.

    Returns (particles, weights, results0, consistency_dict).
    - pass + pool: equal-mass mixture over replicas (NOT ESS-weighted).
    - fail: no pooling (a mixture of inconsistent distributions represents
      nothing); replica-0 output is kept for backward compatibility and the
      per-replica estimates are attached under results0['replicas'].
    - on_fail='rerun_strict': one retry round with strict_sampler_config
      (e.g. halved max_beta_step); the retry replaces the replicas if it
      passes, otherwise the retry's R-hat is reported with status fail.
    """
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")

    def _one(seed, cfg, plot):
        return run_smc_single(
            model=model, param_space=param_space, phases=phases, mags=mags,
            errors=errors, sampler_config=cfg, random_seed=seed, device=worker_device,
            sigma_total=sigma_total, plot_enabled=plot, output_dir=output_dir,
            object_id=object_id, param_names=param_names, model_info=model_info,
            extended_phase=extended_phase, extended_indices=extended_indices,
            band=band,
        )

    reps = []
    for r in range(replicates):
        seed = random_seed + r * 1_000_003
        # With multiple replicas, plotting is deferred to the FINAL
        # (pooled or replica-0) sample so figures and param_estimates come
        # from the same sample set. Single-replica path plots inline.
        reps.append(_one(seed, sampler_config, plot_enabled and replicates == 1 and r == 0))

    if replicates == 1:
        p, w, res = reps[0]
        return p, w, res, {"status": "not_run", "n_replicates": 1}

    # All replicas MUST share the identical constrained parameter space
    # (box constraints re-derived per replica would silently differ if the
    # caller ever mutates constraint_values between runs).
    b0 = param_space.get_bounds()
    lo0, hi0 = b0[0].tolist(), b0[1].tolist()

    names = param_names or param_space.names
    periods = [p.period for p in param_space.parameters]
    circular_cols = [i for i, p in enumerate(param_space.parameters) if p.period < 1e10]

    def _check(rep_list):
        return check_consistency(
            [(p, w) for p, w, _ in rep_list], names,
            circular_cols=circular_cols, periods=periods,
            rhat_threshold=rhat_threshold,
        )

    # Non-finite guard: a poisoned replica must NOT enter R-hat arithmetic
    # (NaN comparisons would yield garbage/masked verdicts). Bail out with
    # replica-0 output so the main loop's finiteness gate handles the skip.
    for p, w, _ in reps:
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(w))):
            particles, weights, res0 = reps[0]
            return particles, weights, res0, {
                "status": "skipped_nonfinite", "n_replicates": replicates,
            }

    cons = _check(reps)

    if cons["status"] == "fail" and on_fail == "rerun_strict" and strict_sampler_config is not None:
        reps = []
        for r in range(replicates):
            seed = random_seed + r * 1_000_003 + 7_000_001
            reps.append(_one(seed, strict_sampler_config, False))
        cons = _check(reps)
        cons["rerun_strict"] = True

    particles, weights, res0 = reps[0]
    if cons["status"] == "pass" and pool:
        particles, weights = pool_replicas([(p, w) for p, w, _ in reps])
    elif cons["status"] == "fail":
        # no pooling; attach per-replica estimates for post-hoc inspection
        res0 = dict(res0)
        res0["replicas"] = [
            {
                "seed_offset": r * 1_000_003,
                "estimates": compute_estimates(p, w, names, param_space.parameters),
                "final_ess": rr.get("final_ess", 0.0),
                "betas": rr.get("betas", []),
            }
            for r, (p, w, rr) in enumerate(reps)
        ]
    cons["bounds_signature"] = [lo0, hi0]

    if plot_enabled and replicates > 1 and output_dir and object_id and param_names and model_info:
        # Deferred plotting: figures use the SAME final sample (pooled on
        # pass, replica-0 on fail) as param_estimates below.
        class _ExtShim:
            pass
        shim = _ExtShim()
        shim.extended_phase = extended_phase
        shim.extended_indices = extended_indices
        shim.particles = particles
        shim.weights = weights
        try:
            save_corner_plot(
                object_id=object_id, particles=particles, weights=weights,
                phases=phases, mags=mags, errors=errors, param_names=param_names,
                output_dir=output_dir, model_info=model_info, sampler=shim,
                band=band, parameters=param_space.parameters,
            )
        except Exception as e:
            _report_figure_failure("corner", object_id, e)
        w_norm = np.asarray(weights, dtype=np.float64) / np.sum(weights)
        best_params = build_plot_best_params(np.asarray(particles), w_norm,
                                             param_names, param_space.parameters)
        try:
            save_light_curve_comparison_plot(
                object_id=object_id, best_params=best_params, phases=phases,
                mags=mags, errors=errors, param_names=param_names,
                output_dir=output_dir, model_info=model_info, sampler=shim, band=band,
                parameters=param_space.parameters,
            )
        except Exception as e:
            _report_figure_failure("light_curve", object_id, e)

    return particles, weights, res0, cons


# Display names for corner-plot axes, using conventional parameter symbols
# rather than the internal column names.
CORNER_DISPLAY_NAMES = {
    "Fillout_factor": r"$f$",
    "Mass_ratio": r"$q$",
    "Inclination": r"$i$",
    "T_secondary": r"$T_2/T_1$",
    "t_primary": r"$T_1/10^{4}$",
    "Spot_lat": r"$\theta_s$",
    "Spot_lon": r"$\phi_s$",
    "Spot_radius": r"$R_s$",
    "Spot_temp_factor": r"$T_s/T_1$",
    "x_bias": "phase offset",
    "y_bias": "mag offset",
}


def corner_labels(param_names: list) -> list:
    """Display symbols for the given parameter columns (falls back to the name)."""
    return [CORNER_DISPLAY_NAMES.get(n, n) for n in param_names]


def save_corner_plot(
    object_id: str,
    particles: np.ndarray,
    weights: np.ndarray,
    phases: np.ndarray,
    mags: np.ndarray,
    errors: np.ndarray,
    param_names: list,
    output_dir: str,
    model_info: tuple,
    sampler,
    band: str = "g",
    parameters=None,
):
    """
    Save corner plot showing parameter posterior distributions.

    Args:
        object_id: Object identifier
        particles: Particle array [N, 11]
        weights: Weight array [N]
        phases: Observed phase array
        mags: Observed magnitude array
        errors: Observation errors
        param_names: List of 11 parameter names
        output_dir: Parent output directory
        model_info: Tuple of (model, para_scaler, curve_scaler, checkpoint)
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        corner_dir = output_dir

        # Set plot font settings
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['mathtext.fontset'] = 'stix'
        plt.rcParams['font.size'] = 10

        model, = model_info

        # Sample particles for predictions (max 500)
        n_predict = min(500, len(particles))
        if len(particles) > n_predict:
            indices = np.random.choice(
                len(particles),
                n_predict,
                replace=False,
                p=weights / np.sum(weights),
            )
            sample_particles = particles[indices]
        else:
            sample_particles = particles

        # Dynamically find bias parameter indices from param_names
        x_bias_idx = param_names.index('x_bias')
        y_bias_idx = param_names.index('y_bias')
        star_param_count = x_bias_idx  # All params before x_bias are stellar params

        # Extract stellar params and bias params
        star_params = sample_particles[:, :star_param_count]
        x_bias = sample_particles[:, x_bias_idx]
        y_bias = sample_particles[:, y_bias_idx]

        # Pass raw params to wrapped_model (handles scaling internally like SMC)
        params_tensor = torch.tensor(star_params, dtype=torch.float32, device=model.device)

        with torch.no_grad():
            predicted_curves = model(params_tensor).cpu().numpy()

        # Apply phase shift and magnitude offset
        extended_phase = sampler.extended_phase.cpu()

        predicted_curves_with_bias = []
        extended_indices = sampler.extended_indices.cpu().numpy()
        for i in range(len(sample_particles)):
            curve_extended = predicted_curves[i][extended_indices]
            target = phases + x_bias[i]
            shifted = np.interp(target, extended_phase, curve_extended)
            shifted = shifted + y_bias[i]
            predicted_curves_with_bias.append(shifted)

        # Downsample for corner plot (max 10000)
        max_samples = 10000
        if len(particles) > max_samples:
            indices = np.random.choice(
                len(particles), size=max_samples, replace=True, p=weights / np.sum(weights)
            )
            plot_samples = particles[indices]
        else:
            plot_samples = particles

        # Rotate circular parameters around their circular median
        # so that corner.corner() arithmetic quantiles give correct results
        circular_cols = {}
        circular_medians = {}
        if parameters is not None:
            for i, p in enumerate(parameters):
                if is_circular_parameter(p.period):
                    circular_cols[i] = p.period

        plot_samples_rotated = plot_samples.copy()
        for col_idx, period in circular_cols.items():
            col = plot_samples[:, col_idx]
            w_uniform = np.ones(len(col)) / len(col)
            median = weighted_circular_median(col, w_uniform, period)
            circular_medians[col_idx] = median
            plot_samples_rotated[:, col_idx] = (col - median + period / 2) % period - period / 2

        # Create corner plot
        fig = plt.figure(figsize=(12, 12))
        display_names = corner_labels(param_names)

        corner.corner(
            plot_samples_rotated,
            fig=fig,
            labels=display_names,
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_kwargs={"fontsize": 8},
            levels=[0.393, 0.865, 0.989],  # 1, 2, 3 sigma
            bins=30,
            smooth=1.0,
            color="steelblue",
            hist_kwargs={"density": True},
            label_kwargs={"fontsize": 8},
            max_n_ticks=4,
        )

        # Adjust tick label sizes
        axes = np.array(fig.get_axes()).reshape(len(param_names), len(param_names))
        for ax in axes.flat:
            ax.tick_params(labelsize=6)

        # Override titles for circular params with circular-aware statistics
        for col_idx, period in circular_cols.items():
            ax = axes[col_idx, col_idx]
            col = plot_samples[:, col_idx]
            w_uniform = np.ones(len(col)) / len(col)
            est = estimate_circular_parameter(col, w_uniform, period)

            median = est["median"]
            q16 = est["q16"]
            q84 = est["q84"]

            err_low = (median - q16 + period) % period
            err_high = (q84 - median + period) % period

            title = f"{display_names[col_idx]}\n${median:.1f}_{{-{err_low:.1f}}}^{{+{err_high:.1f}}}$"
            ax.set_title(title, fontsize=8)

        # Restore x-axis labels for circular params (show original degrees)
        from matplotlib.ticker import FuncFormatter

        for col_idx, period in circular_cols.items():
            median = circular_medians[col_idx]

            def make_formatter(median, period):
                def formatter(x, pos):
                    return f"{(x + median) % period:.0f}"
                return formatter

            fmt = make_formatter(median, period)

            for row in range(len(param_names)):
                if row == col_idx:
                    continue
                ax = axes[row, col_idx]
                ax.xaxis.set_major_formatter(FuncFormatter(fmt))

            ax = axes[col_idx, col_idx]
            ax.xaxis.set_major_formatter(FuncFormatter(fmt))

        # Add light curve inset in upper right
        n_params = particles.shape[1]
        corner_size_ratio = min(0.55, n_params * 0.05)

        lc_left = corner_size_ratio + 0.01
        lc_bottom = corner_size_ratio + 0.08
        lc_width = 0.97 - lc_left
        lc_height = 0.92 - lc_bottom

        ax_lc = fig.add_axes((lc_left, lc_bottom, lc_width, lc_height * 0.9))

        # Plot observed data with error bars
        ax_lc.errorbar(
            phases,
            mags,
            yerr=errors,
            fmt="ko",
            markersize=2,
            alpha=0.7,
            label="Observed",
        )

        # Plot predicted curves
        for curve in predicted_curves_with_bias[:200]:
            ax_lc.plot(phases, curve, "b-", alpha=0.1, linewidth=0.5)

        # Plot median curve
        median_curve = np.median(predicted_curves_with_bias, axis=0)
        ax_lc.plot(phases, median_curve, "r-", linewidth=2, label="Median (DNN)")

        ax_lc.set_ylabel("Magnitude", fontsize=8)
        ax_lc.invert_yaxis()
        ax_lc.legend(loc="best", fontsize=8)
        ax_lc.tick_params(labelsize=6)
        ax_lc.grid(True, alpha=0.3)

        # Save figure
        save_path = os.path.join(corner_dir, f"{object_id}.png")
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        del params_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"  Warning: Failed to save corner plot: {e}")
        import traceback
        traceback.print_exc()


def save_light_curve_comparison_plot(
    object_id: str,
    best_params: np.ndarray,
    phases: np.ndarray,
    mags: np.ndarray,
    errors: np.ndarray,
    param_names: list,
    output_dir: str,
    model_info: tuple,
    sampler,
    band: str = "g",
    parameters=None,
):
    """
    Save light curve comparison plot showing observations with best-fit model curve.

    Args:
        object_id: Object identifier
        best_params: Best-fit parameters [11] (weighted mean or MAP)
        phases: Observed phase array
        mags: Observed magnitude array
        errors: Observation errors
        param_names: List of 11 parameter names
        output_dir: Parent output directory
        model_info: Tuple of (model, para_scaler, curve_scaler, checkpoint)
        sampler: SMC sampler instance
        band: Observation band
    """
    try:
        figures_dir = os.path.join(output_dir, "figures")
        os.makedirs(figures_dir, exist_ok=True)

        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['mathtext.fontset'] = 'stix'
        plt.rcParams['font.size'] = 10

        model, = model_info

        x_bias_idx = param_names.index('x_bias')
        y_bias_idx = param_names.index('y_bias')
        star_param_count = x_bias_idx

        star_params = best_params[:star_param_count]
        x_bias = best_params[x_bias_idx]
        y_bias = best_params[y_bias_idx]

        params_tensor = torch.tensor(star_params.reshape(1, -1), dtype=torch.float32, device=model.device)

        with torch.no_grad():
            predicted_curve = model(params_tensor).cpu().numpy()[0]

        extended_phase = sampler.extended_phase.cpu()
        extended_indices = sampler.extended_indices.cpu().numpy()
        curve_extended = predicted_curve[extended_indices]
        target = phases + x_bias
        shifted = np.interp(target, extended_phase, curve_extended)
        shifted = shifted + y_bias

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.errorbar(
            phases,
            mags,
            yerr=errors,
            fmt="ko",
            markersize=3,
            alpha=0.7,
            capsize=2,
            label="Observed",
        )

        ax.plot(phases, shifted, "r-", linewidth=1.5, label="Best-fit Model (DNN)")

        ax.set_xlabel("Phase", fontsize=10)
        ax.set_ylabel("Magnitude", fontsize=10)
        ax.invert_yaxis()
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)

        param_text_lines = ["Estimated Parameters:"]
        weights_np = sampler.weights.cpu().numpy() if hasattr(sampler.weights, 'cpu') else np.array(sampler.weights)
        particles_np = sampler.particles.cpu().numpy() if hasattr(sampler.particles, 'cpu') else np.array(sampler.particles)
        w_normalized = weights_np / np.sum(weights_np)
        # Plot labels must agree with the plotted curve: use the same
        # circular-aware helper as the best_params input. parameters=None keeps
        # the linear arithmetic behaviour.
        if parameters is not None:
            best_params_est = build_plot_best_params(
                particles_np, w_normalized, param_names, parameters)
        else:
            best_params_est = np.sum(particles_np * w_normalized[:, np.newaxis], axis=0)
        for i, name in enumerate(param_names[:len(best_params_est)]):
            param_text_lines.append(f"  {name}: {best_params_est[i]:.4f}")

        text_bbox = dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="gray")
        ax.text(
            0.02,
            0.98,
            "\n".join(param_text_lines),
            transform=ax.transAxes,
            fontsize=7,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=text_bbox,
        )

        save_path = os.path.join(figures_dir, f"{object_id}_lc_comparison.png")
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        del params_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"  Warning: Failed to save light curve comparison plot: {e}")
        import traceback
        traceback.print_exc()


class ObjectTimeout(RuntimeError):
    """Raised by the SIGALRM handler when one object exceeds its budget."""


class ResumeState:
    """Authoritative resume state for one output directory.

    Deliberately small: ``results.jsonl`` is the only source of truth for "done"
    (a complete line IS the proof), so this object holds only the *failure ledger*
    (which objects are terminally parked and why) plus the interrupt flag.

    The earlier design kept ``processed_ids`` here as well and unioned it with the
    results file. That created a second source of truth: a checkpoint written
    before a record was flushed could hide an object forever, silently, and a
    checkpoint missing one object re-opened a hole that re-ran the whole tail.
    """

    def __init__(self, results_file, checkpoint_file, failures_file, manifest_file,
                 max_attempts=None):
        self.results_file = Path(results_file)
        self.checkpoint_file = Path(checkpoint_file)
        self.failures_file = Path(failures_file)
        self.manifest_file = Path(manifest_file)
        self.max_attempts = dict(max_attempts or DEFAULT_MAX_ATTEMPTS)
        self.failed_ids: Dict[str, str] = {}
        self.attempts: Dict[str, int] = {}
        self.interrupted = False
        self.scan = None
        self.session_committed = 0
        self._seen_times: List[float] = []
        self._baseline: Optional[float] = None

    # -- lifecycle ------------------------------------------------------
    def load(self) -> None:
        self.failed_ids, self.attempts = load_checkpoint(self.checkpoint_file)
        try:
            self.scan = scan_results(self.results_file)
        except CorruptResults as exc:
            print(f"Error: {exc}\n"
                  f"  results.jsonl has a record the run cannot account for. "
                  f"Refusing to guess which row to drop; inspect line {exc.line_no}.",
                  file=sys.stderr)
            raise SystemExit(2)

    def save(self) -> None:
        save_checkpoint(self.checkpoint_file, self.failed_ids, self.attempts,
                        extra={"n_committed_session": self.session_committed})

    def finalize(self, manifest: Dict[str, Any], n_expected: int) -> None:
        self.save()
        manifest = dict(manifest)
        manifest["counts"] = {
            "records": self.scan.n_lines if self.scan else 0,
            "terminal_failed": len(self.failed_ids),
        }
        manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_manifest(self.manifest_file, manifest)

    # -- per-object accounting ------------------------------------------
    def record_failure(self, object_id: str, kind: str, reason: str) -> bool:
        """One attempt spent. Returns True if the object is now terminal."""
        budget = self.max_attempts.get(kind, 1)
        n = self.attempts.get(object_id, 0) + 1
        if n >= budget:
            self.failed_ids[object_id] = f"{kind}: {reason}"
            self.attempts.pop(object_id, None)
            self._append_failure(object_id, kind, reason, n)
            self.save()
            return True
        self.attempts[object_id] = n
        self.save()
        return False

    def _append_failure(self, object_id: str, kind: str, reason: str, attempts: int) -> None:
        with open(self.failures_file, "a") as fh:
            fh.write(json.dumps({
                "object_id": object_id, "kind": kind, "reason": reason[:500],
                "attempts": attempts,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }) + "\n")
            fh.flush()

    def note_time(self, seconds: float) -> Optional[str]:
        """Throughput drift detector - the most likely failure mode of a long run
        is not a crash but a silent slowdown (fragmentation, thermal throttling)."""
        if not seconds or seconds != seconds:      # nan
            return None
        self._seen_times.append(float(seconds))
        if self._baseline is None and len(self._seen_times) >= 100:
            self._baseline = sorted(self._seen_times[:100])[50]
            return None
        if self._baseline and len(self._seen_times) % 50 == 0:
            recent = sorted(self._seen_times[-50:])[25]
            if recent > self._baseline * 1.2:
                return (f"throughput drift: last 50 objects median {recent:.2f} s "
                        f"vs first-100 baseline {self._baseline:.2f} s (>20% slower)")
        return None

    # -- signals ---------------------------------------------------------
    def handler(self, signum, frame):
        """First interrupt: stop cleanly. Second: leave immediately."""
        if self.interrupted:
            print("\nSecond interrupt - exiting now. A partially written record, "
                  "if any, is repaired on the next start.")
            sys.stderr.flush()
            os._exit(130)
        self.interrupted = True
        print("\n\n⚠️  Interrupt received. Finishing the current object, then stopping "
              "(press again to abort immediately)...")

    def alarm_handler(self, signum, frame):
        raise ObjectTimeout(f"object exceeded its wall-clock budget")


class ObjectOutcome:
    """Result of processing ONE object: a picklable, writer-free payload.

    The per-object body runs either in the parent (K=1) or in a worker process.
    It MUST NOT write to the output dir or print: the parent is the single
    writer and prints in object-index order. `messages` carries the user-facing
    lines that used to be printed inline, so log order stays deterministic.
    """
    __slots__ = ("index", "object_id", "constraint_values", "record", "messages",
                 "failure_kind", "reason", "traceback_text", "n_replicas_used")

    def __init__(self, index, object_id, constraint_values=None, record=None,
                 messages=None, failure_kind=None, reason=None, traceback_text=None,
                 n_replicas_used=1):
        self.index = index
        self.object_id = object_id
        self.constraint_values = constraint_values or {}
        self.record = record
        self.messages = list(messages or [])
        # failure_kind: None | "constraint" | "nonfinite" | "error" | "timeout"
        self.failure_kind = failure_kind
        self.reason = reason
        self.traceback_text = traceback_text
        self.n_replicas_used = n_replicas_used

    @property
    def ok(self) -> bool:
        return self.record is not None

    def to_dict(self):
        return {s: getattr(self, s) for s in self.__slots__}


# --- Worker-side global context ------------------------------------------
# One model per worker PROCESS (loaded once, reused for every object that
# worker handles). Kept module-level because spawn pickles the initializer
# target, not the closure.
_WORKER_CTX = None


def _worker_init(config_path: str, config_dir: str, model_sigma: float, temp_config_blob,
                 sampler_config_blob, strict_config_blob, param_names, band: str,
                 n_objects_hint: int, sigma_floor: float):
    """ProcessPoolExecutor initializer (spawn). Runs once per worker."""
    global _WORKER_CTX
    # A spawned worker does NOT inherit the parent's torch flags, and it will
    # create its own CUDA context here - so it must re-apply them BEFORE the
    # model load. Without this, MPS + K>1 is not bit-reproducible.
    config = PipelineConfig.from_yaml(config_path)
    if getattr(config.sampler, "strict_determinism", False):
        enable_strict_determinism()

    # CPU-side oversubscription: K processes x N BLAS threads would thrash.
    # Each worker does real numpy work (the temperature bisection), so cap it.
    try:
        import torch as _torch

        _torch.set_num_threads(1)
        try:
            _torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # already started in this process; harmless
    except Exception:
        pass

    phase_arr, model, ck_sigma = load_forward_model(config, Path(config_dir))
    x_bias_param = next(p for p in config.parameter_space if p.name == "x_bias")
    extended_phase, extended_indices = TemperedSMCSampler.build_extended_phase_and_indices(
        phase_arr, x_bias_param.range
    )
    _WORKER_CTX = {
        "config": config,
        "config_dir": Path(config_dir),
        "model": model,
        "model_sigma": float(model_sigma),
        "phase_arr": phase_arr,
        "extended_phase": extended_phase,
        "extended_indices": extended_indices,
        "temp_config": temp_config_blob,
        "sampler_config": sampler_config_blob,
        "strict_config": strict_config_blob,
        "param_names": list(param_names),
        "band": band,
        "sigma_floor": float(sigma_floor),
        "device": getattr(model, "device", None),
    }


def _worker_process(task):
    """Pool entry point. Returns the outcome as a plain dict.

    The scheduler supplies the index; the dict also carries it (so a
    reordered commit still knows its object's position).

    A worker must never raise for a per-object problem: it returns a failure
    outcome so ONE bad object cannot take down the run. Infrastructure faults
    (OOM / CUDA corruption) are reported as `worker_error` and deliberately
    NOT marked as failed, so a resume retries them.
    """
    index, obs = task
    try:
        return _process_one_object(_WORKER_CTX, index, obs).to_dict()
    except MemoryError as e:
        return ObjectOutcome(
            index, str(obs[0] if isinstance(obs, (tuple, list)) and obs else f"obj_{index}"),
            failure_kind="worker_error", reason=f"worker out of memory: {e}",
            traceback_text=traceback.format_exc(),
        ).to_dict()
    except Exception as e:  # infrastructure fault in THIS worker
        return ObjectOutcome(
            index, str(obs[0] if isinstance(obs, (tuple, list)) and obs else f"obj_{index}"),
            failure_kind="worker_error", reason=f"{type(e).__name__}: {e}",
            traceback_text=traceback.format_exc(),
        ).to_dict()


def _unpack_observation(index, obs):
    """Normalise the 8-tuple / dict observation schemas. No side effects."""
    if isinstance(obs, tuple):
        object_id = obs[0]
        raw = obs[1] if len(obs) >= 2 else None
        messages = []
        if isinstance(raw, dict):
            constraint_values = raw
        elif isinstance(raw, (int, float)):
            constraint_values = {"t_primary": float(raw)}
            messages.append(
                f"  WARNING: Observation for {object_id} uses legacy scalar at position 1; "
                f"please migrate to dict-schema format (see README 'Canonical 8-Tuple Reference')."
            )
        else:
            constraint_values = {}
        phases = obs[2] if len(obs) >= 3 else None
        mags = obs[3] if len(obs) >= 4 else None
        errors = obs[4] if len(obs) >= 5 else None
    else:
        object_id = obs.get("object_id", f"obj_{index}")
        constraint_values = obs.get("constraint_values") or {}
        phases = obs.get("phases")
        mags = obs.get("mags") or obs.get("magnitude")
        errors = obs.get("errors") or obs.get("uncertainty")
        messages = []
    return object_id, constraint_values, phases, mags, errors, messages


def _process_one_object(ctx, index, obs):
    """Sample ONE object, return an ObjectOutcome. Never writes, never prints.

    Per-object failure semantics are unchanged from the original serial loop:
      - constraint violation  -> mark_failed (no retry)
      - non-finite weights   -> mark_failed (no retry)
      - any other exception  -> SKIP WITHOUT MARKING (retried on resume)
    """
    messages = []
    object_id, constraint_values, phases, mags, errors, unpack_msgs = _unpack_observation(
        index, obs
    )
    messages.extend(unpack_msgs)

    config = ctx["config"]
    model = ctx["model"]
    param_names = ctx["param_names"]

    try:
        param_space = create_parameter_space(config, constraint_values=constraint_values)
    except ValueError as e:
        reason = str(e).splitlines()[0] if str(e) else "constraint violation"
        messages.append(f"WARNING: Skipping {object_id} due to constraint violation:")
        messages.append(f"  {reason}")
        return ObjectOutcome(index, object_id, constraint_values, failure_kind="constraint",
                             reason=reason, messages=messages)

    try:
        sigma_total = combine_uncertainties(errors, ctx["sigma_floor"], ctx["model_sigma"])
        cons_cfg = getattr(config.sampler, "consistency", None)
        replicates = getattr(config.sampler, "replicates", 1)
        particles, weights, smc_results, consistency = run_smc_replicated(
            model=model,
            param_space=param_space,
            phases=phases,
            mags=mags,
            errors=errors,
            sampler_config=ctx["sampler_config"],
            # Seeds derive from the object INDEX, never from completion order:
            # this is what makes an interrupted + resumed run reproduce the
            # serial digests.
            random_seed=config.sampler.random_seed + index,
            sigma_total=sigma_total,
            replicates=replicates,
            rhat_threshold=getattr(cons_cfg, "rhat_threshold", 1.15) if cons_cfg else 1.15,
            pool=getattr(cons_cfg, "pool", True) if cons_cfg else True,
            on_fail=getattr(cons_cfg, "on_fail", "flag_only") if cons_cfg else "flag_only",
            strict_sampler_config=ctx["strict_config"],
            # Plotting is PARENT-ONLY, and that is enforced by construction: the
            # worker ctx never carries 'plot_enabled'/'output_dir', so these
            # .get() defaults keep every worker silent. Upstream, plot_enabled
            # also forces K=1, so in practice this is only ever truthy in the
            # parent - which is the single writer.
            plot_enabled=ctx.get("plot_enabled", False),
            output_dir=ctx.get("output_dir"),
            object_id=object_id,
            param_names=param_names,
            model_info=(model,),
            extended_phase=ctx["extended_phase"],
            extended_indices=ctx["extended_indices"],
            band=ctx["band"],
            worker_device=ctx.get("device"),
        )

        weights_arr = np.asarray(weights, dtype=np.float64)
        n_finite = int(np.sum(np.isfinite(weights_arr)))
        n_total = len(weights_arr)
        if n_finite < n_total:
            reason = (
                f"Non-finite weights detected: {n_total - n_finite}/{n_total} "
                f"non-finite ({n_finite} finite)"
            )
            messages.append(f"WARNING: Skipping {object_id} — {reason}")
            return ObjectOutcome(index, object_id, constraint_values, failure_kind="nonfinite",
                                 reason=reason, messages=messages)

        estimates = compute_estimates(particles, weights, param_names, config.parameter_space)

        # Goodness-of-fit from the reported (median) estimates — unweighted.
        median_params = np.array([estimates[name]["median"] for name in param_names])
        x_bias_idx = param_names.index("x_bias")
        goodness_of_fit = compute_goodness_of_fit(
            mags,
            predict_curve_at_obs(
                star_params=median_params[:x_bias_idx],
                x_bias=median_params[x_bias_idx],
                y_bias=median_params[param_names.index("y_bias")],
                phases=phases,
                model=model,
                extended_phase=ctx["extended_phase"],
                extended_indices=ctx["extended_indices"],
            ),
            sigma_total,
            n_params=len(param_names),
        )

        mm_diagnostic = diagnose_multimodality(
            betas=smc_results.get("betas", []),
            max_steps=config.sampler.temperature.max_steps,
        )

        record = {
            "schema_version": 2,
            "object_id": object_id,
            "constraint_values": constraint_values,
            "param_estimates": estimates,
            "goodness_of_fit": goodness_of_fit,
            "betas": smc_results.get("betas", []),
            "ess_history": smc_results.get("ess_history", []),
            "n_temperatures_used": smc_results.get("n_temperatures_used", 0),
            "total_time": smc_results.get("total_time", 0.0),
            "converged": smc_results.get("converged", False),
            "final_beta": smc_results.get("final_beta", 0.0),
            "final_ess": smc_results.get("final_ess", 0.0),
            "n_resamples": smc_results.get("n_resamples", 0),
            "total_mh_steps": smc_results.get("total_mh_steps", 0),
            "cap_floor_stuck": smc_results.get("cap_floor_stuck", False),
            "n_cap_floor_steps": smc_results.get("n_cap_floor_steps", 0),
            "log_evidence": smc_results.get("log_evidence", float("nan")),
            "log_evidence_se": smc_results.get("log_evidence_se", float("nan")),
            "multimodality_diagnostic": mm_diagnostic,
            "consistency": consistency,
            **({"replicas": smc_results["replicas"]} if "replicas" in smc_results else {}),
        }
        messages.extend(_record_messages(object_id, record, config))
        return ObjectOutcome(index, object_id, constraint_values, record=record,
                             messages=messages, n_replicas_used=replicates)

    except Exception as e:
        return ObjectOutcome(index, object_id, constraint_values, failure_kind="error",
                             reason=f"{type(e).__name__}: {e}", messages=messages,
                             traceback_text=traceback.format_exc())


def _record_messages(object_id, record, config):
    """The user-facing lines the serial loop used to print after a result."""
    out = []
    if not record.get("converged", True):
        out.append(
            f"  WARNING: {object_id} did not converge "
            f"(final_beta={record.get('final_beta', 0.0):.4f}, "
            f"target={config.sampler.temperature.target})"
        )
    mm = record.get("multimodality_diagnostic") or {}
    if mm.get("risk_level") == "high":
        out.append(
            f"  WARNING: {object_id} — high multi-modality risk "
            f"(score={mm.get('risk_score', 0.0):.2f}):"
        )
        for msg in mm.get("messages", []):
            out.append(f"    - {msg}")
    elif mm.get("risk_level") == "medium":
        out.append(
            f"  NOTE: {object_id} — moderate multi-modality risk "
            f"(score={mm.get('risk_score', 0.0):.2f})"
        )
    consistency = record.get("consistency") or {}
    if consistency.get("status") == "fail":
        out.append(
            f"  WARNING: {object_id} — CONSISTENCY FAIL "
            f"(R={consistency.get('n_replicates')}, "
            f"failing={consistency.get('failing_params')})"
        )
    elif consistency.get("status") == "pass":
        worst = max(
            (v["rhat_mean"] for v in consistency.get("rhat", {}).values()), default=0.0
        )
        out.append(
            f"  consistency: pass (R={consistency['n_replicates']}, worst R_hat={worst:.3f})"
        )
    estimates = record.get("param_estimates", {})
    if "T_primary" in estimates:
        out.append(
            f"  T_primary: {estimates['T_primary']['median']:.4f} "
            f"± {estimates['T_primary']['std']:.4f}"
        )
    if "Fillout_factor" in estimates:
        out.append(
            f"  Fillout: {estimates['Fillout_factor']['median']:.4f} "
            f"± {estimates['Fillout_factor']['std']:.4f}"
        )
    return out


def _commit_outcome(outcome, results_file, state):
    """Single writer: persist the record, then account for the object.

    Order matters and is load-bearing (P4): the record is written and fsync'ed
    BEFORE anything is recorded about the object, so the results file can only
    ever run ahead of the ledger, never behind it. That is what makes
    "a complete line means done" true even across a SIGKILL.

    Figures are NOT written here: they are produced inside `_process_one_object`
    on the parent's serial path, which is the code that actually holds the
    sample.
    """
    for line in outcome.messages:
        print(line)

    kind = outcome.failure_kind
    if kind:
        terminal = state.record_failure(outcome.object_id, kind, outcome.reason or "")
        label = "ERROR" if kind in ("error", "worker_error", "timeout") else "SKIP"
        print(f"  {label}: {outcome.object_id} [{kind}] {outcome.reason}"
              f"{' (terminal)' if terminal else ' (will retry)'}")
        if kind in ("error", "worker_error") and outcome.traceback_text:
            print(outcome.traceback_text)
        return kind

    with open(results_file, "a") as f:
        json.dump(outcome.record, f)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    state.session_committed += 1
    return "ok"


def write_config_snapshot(config: PipelineConfig, output_dir: Path) -> None:
    """Persist the EFFECTIVE config next to the results (reproducibility chain).

    results.jsonl is otherwise bound to no config: the YAML on disk can be
    edited after the run. to_dict() is full-fidelity (round-trip locked), so
    config_resolved.yaml alone reconstructs the exact sampling setup.
    Never fatal: a snapshot failure warns but does not stop sampling.
    """
    try:
        import yaml
        snapshot = output_dir / "config_resolved.yaml"
        with open(snapshot, "w") as f:
            yaml.safe_dump(config.to_dict(), f, default_flow_style=False,
                           sort_keys=False, allow_unicode=True)
    except Exception as e:
        print(f"  Warning: config snapshot failed: {e}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-mode", action="store_true")
    parser.add_argument("--analyze", action="store_true",
                        help="Analyze existing results.jsonl and print summary (no sampling)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (CLI overrides config.output.dir; falls back to './output')",
    )
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--verify", action="store_true",
                        help="Check results.jsonl against the observation list "
                             "(no sampling, no model load) and exit")
    parser.add_argument("--repair", action="store_true",
                        help="Drop duplicate rows and a truncated tail from results.jsonl "
                             "(atomic, keeps a .bak) and exit")
    parser.add_argument("--plan", action="store_true",
                        help="Print the resume plan and an estimated duration, then exit")
    parser.add_argument("--adopt-legacy", action="store_true",
                        help="Write a run manifest for an output dir that predates it "
                             "(warns; the old rows are then trusted)")
    parser.add_argument("--force-mix", action="store_true",
                        help="Ignore a manifest mismatch. Refuses to reuse the same "
                             "directory: the caller must also pass a fresh --output-dir")
    parser.add_argument("--only-object", action="append", default=None, metavar="ID",
                        help="Restrict the run to the given object id(s); repeatable. "
                             "Used to redraw a single system's figures without touching "
                             "the main run.")
    parser.add_argument("--object-timeout", type=float, default=300.0,
                        help="Soft per-object wall-clock limit in seconds (default 300). "
                             "A hard CUDA hang cannot be interrupted from inside the "
                             "process; use an external watchdog for that")
    args = parser.parse_args()

    if args.analyze:
        import os
        output_dir = args.output_dir or "output"
        results_path = os.path.join(output_dir, "results.jsonl")
        if not os.path.exists(results_path):
            print(f"Error: {results_path} not found")
            sys.exit(1)
        analysis = analyze_results(results_path)
        print_results_summary(analysis)
        analysis_path = os.path.join(output_dir, "results_analysis.json")
        save_results_analysis(analysis, analysis_path)
        sys.exit(0)

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    config_dir = config_path.parent

    config = PipelineConfig.from_yaml(config_path)

    # Strict determinism must be enabled BEFORE any CUDA work (the model load
    # below creates the cuBLAS handle, which reads CUBLAS_WORKSPACE_CONFIG).
    if getattr(config.sampler, "strict_determinism", False):
        enable_strict_determinism()
        print("Strict determinism: ON (cuBLAS workspace pinned, TF32 off, "
              "deterministic algorithms enabled)")

    # Validate the full configuration before any sampling. Config errors must
    # stop the run before any GPU work.
    config_errors = config.validate(base_dir=config_dir)
    if config_errors:
        print(f"Error: configuration validation failed ({len(config_errors)} issue(s)):", file=sys.stderr)
        for e in config_errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    PARAM_NAMES = [p.label if p.label else p.name for p in config.parameter_space]

    # Resolve the output directory BEFORE any GPU work: --verify/--repair/--plan
    # must run without loading the model, and the lock and manifest bookkeeping
    # belong to the directory, not to the sampler.
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    elif config.output and config.output.dir:
        output_dir = Path(config.output.dir)
    else:
        output_dir = Path("output")
    output_dir.mkdir(exist_ok=True, parents=True)
    results_file = output_dir / "results.jsonl"
    checkpoint_file = output_dir / "checkpoint.json"
    manifest_file = output_dir / "run_manifest.json"
    failures_file = output_dir / "failures.jsonl"
    lock_file = output_dir / ".run.lock"

    if (args.verify or args.repair or args.plan) and args.test_mode:
        print("Error: --verify/--repair/--plan need the full observation list; "
              "they cannot be combined with --test-mode", file=sys.stderr)
        sys.exit(1)

    if args.repair:
        out = repair_results(results_file)
        print(f"repair: kept {out['kept']} row(s), dropped {out['dropped']} duplicate(s), "
              f"truncated {out['truncated']} byte(s); backup at {results_file}.bak")
        sys.exit(0)

    if args.verify or args.plan:
        print(f"Loading observations from: {config.observations.path}")
        observations = load_observations(config, config_dir, max_objects=None)
        all_ids = object_ids(observations)
        failed, attempts = load_checkpoint(checkpoint_file)
        if args.verify:
            rep = verify_results(results_file, all_ids, failed)
            print(f"verify: expected {rep.n_expected} | records {rep.n_records} | "
                  f"unique {rep.n_unique} | duplicates {rep.duplicates} | "
                  f"terminal {rep.n_terminal} | missing {len(rep.missing)} | "
                  f"orphans {len(rep.orphans)}")
            for oid in rep.missing[:10]:
                print(f"  missing: {oid}")
            print("OK" if rep.ok else "FAILED: " + ", ".join(rep.problems))
            sys.exit(0 if rep.ok else 1)

        scan = scan_results(results_file)
        plan = plan_resume(all_ids, scan, failed)
        for w in plan.warnings:
            print(f"  WARNING: {w}")
        id_to_nobs = {}
        for i, obs in enumerate(observations):
            errs = obs[4] if isinstance(obs, tuple) and len(obs) >= 5 else (
                (obs.get("errors") or obs.get("uncertainty")) if isinstance(obs, dict) else None)
            if errs is not None:
                id_to_nobs[all_ids[i]] = len(errs)
        model_cfg = fit_cost_model(results_file, id_to_nobs)
        secs, rough = estimate_seconds(
            plan.indices, observations, model_cfg,
            replicates=int(getattr(config.sampler, "replicates", 1) or 1))
        print(f"plan: expected {plan.n_expected} | done {plan.n_done} | "
              f"terminal {plan.n_terminal} | pending {plan.n_pending} | "
              f"orphans {len(plan.orphans)}")
        print(f"      estimated {secs / 3600.0:.1f} h"
              f"{' (rough: no history to regress on)' if rough else ' (regression on n_obs)'}")
        if plan.indices:
            print(f"      first pending index {plan.indices[0]}, last {plan.indices[-1]}")
        sys.exit(0)

    with acquire_lock(lock_file):
        return _run_with_resume(args, config, config_dir, config_path, output_dir,
                                results_file, checkpoint_file, manifest_file, failures_file,
                                PARAM_NAMES)


def _run_with_resume(args, config, config_dir, config_path, output_dir,
                     results_file, checkpoint_file, manifest_file, failures_file,
                     PARAM_NAMES) -> int:
    """Sampling body, wrapped so the lock is always released."""
    print(f"Loading model from: {config.forward_model.script}")
    phase_arr, model, model_sigma = load_forward_model(config, config_dir)
    print(f"Model loaded: stellar_input_dim={model.stellar_input_dim}, output_dim={model.output_dim}, model_sigma={model_sigma}")

    x_bias_param = next(p for p in config.parameter_space if p.name == 'x_bias')
    x_bias_range = x_bias_param.range
    extended_phase, extended_indices = TemperedSMCSampler.build_extended_phase_and_indices(
        phase_arr, x_bias_range
    )

    validate_forward_model(config, model)

    print(f"Loading observations from: {config.observations.path}")
    observations = load_observations(config, config_dir, max_objects=10 if args.test_mode else None)
    if args.only_object:
        wanted = {str(x) for x in args.only_object}
        before = len(observations)
        observations = [o for o in observations if str(o[0]) in wanted]
        print(f"  restricted to --only-object: {len(observations)} of {before} objects")
        if not observations:
            raise SystemExit("--only-object matched no object in this data set")
    print(f"Loaded {len(observations)} objects")

    sampler_config = build_sampler_config(config)
    temp_config = sampler_config.temperature
    print(f"Sampler: policy={sampler_config.mh.resolved_policy} "
          f"(declared={sampler_config.mh.policy or 'auto'}), "
          f"replicates={config.sampler.replicates}, "
          f"ess_ratio={temp_config.target_ess_ratio}, "
          f"mh_steps/temp={sampler_config.mh_steps_per_temp}")

    write_config_snapshot(config, output_dir)

    plot_enabled = config.output.plot_enabled if config.output else False
    corner_dir = output_dir / "corner"
    corner_dir.mkdir(exist_ok=True)

    # ---- run identity -------------------------------------------------
    # A long run may be restarted several times; the manifest turns a changed
    # setting into a refusal instead of a silently mixed output set.
    all_ids = object_ids(observations)
    state = ResumeState(
        results_file=results_file,
        checkpoint_file=checkpoint_file,
        failures_file=failures_file,
        manifest_file=manifest_file,
        max_attempts=dict(DEFAULT_MAX_ATTEMPTS),
    )
    state.load()

    execution = {
        "mode": "serial",
        "strict_determinism": bool(getattr(config.sampler, "strict_determinism", False)),
        "resolved_k": 1,
        "test_mode": bool(args.test_mode),
    }
    manifest = build_manifest(
        config, all_ids, observations,
        model_path=getattr(config.forward_model, "checkpoint", None),
        config_path=str(config_path),
        execution=execution,
    )
    existing_manifest = load_manifest(manifest_file)
    if existing_manifest is None:
        if state.scan.n_lines > 0 and not args.adopt_legacy:
            print("Error: results exist but no run_manifest.json is present, so the "
                  "identity of those rows cannot be verified.\n"
                  "  Re-run with --adopt-legacy to accept them (they will be trusted), "
                  "or point --output-dir at a fresh directory.", file=sys.stderr)
            return 2
        if state.scan.n_lines > 0:
            print("WARNING: adopting a pre-manifest results file; its provenance is "
                  "recorded as legacy and cannot be checked.")
            manifest["legacy"] = True
        write_manifest(manifest_file, manifest)
    else:
        hard, soft = compare_manifest(existing_manifest, manifest)
        for s in soft:
            print(f"  WARNING (manifest): {s}")
        if hard and not args.force_mix:
            print("Error: this output directory was produced by a different run:",
                  file=sys.stderr)
            for h in hard:
                print(f"  - {h}", file=sys.stderr)
            print("  Refusing to mix. Use a fresh --output-dir, or --force-mix to "
                  "explicitly start a separate one.", file=sys.stderr)
            return 2
        if hard and args.force_mix:
            print("WARNING: --force-mix given; the manifest mismatch is ignored and "
                  "rows from different runs may end up in one file.")

    plan = plan_resume(all_ids, state.scan, state.failed_ids)
    for w in plan.warnings:
        print(f"  WARNING: {w}")
    print(f"Resume: expected {plan.n_expected} | done {plan.n_done} | "
          f"terminal {plan.n_terminal} | pending {plan.n_pending} | "
          f"orphans {len(plan.orphans)}")
    if not plan.indices:
        print("Nothing to do: every object already has a record or is terminally failed.")
        state.finalize(manifest, n_expected=plan.n_expected)
        return 0

    observations_list = observations = list(observations)

    checkpoint_handler = state
    signal.signal(signal.SIGINT, checkpoint_handler.handler)
    signal.signal(signal.SIGTERM, checkpoint_handler.handler)
    signal.signal(signal.SIGALRM, checkpoint_handler.alarm_handler)

# ---- concurrency resolution -------------------------------------------
    # The strict (halved max_beta_step) retry config is needed by BOTH the
    # serial loop and every worker, so build it once here.
    cons_cfg_global = getattr(config.sampler, "consistency", None)
    strict_config = None
    if cons_cfg_global is not None and getattr(cons_cfg_global, "on_fail", "flag_only") == "rerun_strict":
        from dataclasses import replace as _replace

        strict_temp = _replace(temp_config, max_beta_step=max(0.02, temp_config.max_beta_step / 2.0))
        strict_config = _replace(sampler_config, temperature=strict_temp)

    conc_cfg = getattr(config.sampler, "concurrency", None)
    requested_k = getattr(conc_cfg, "max_objects", 1) if conc_cfg else 1
    auto_scale = getattr(conc_cfg, "auto_scale_by_memory", True) if conc_cfg else True
    memory_fraction = getattr(conc_cfg, "memory_fraction", 0.6) if conc_cfg else 0.6

    # COUPLING (deliberate, and the reason for the YAML comment): figures are
    # written by the PARENT, because only the parent holds the final sample -
    # a worker returns a picklable record without particles/weights. So
    # plot_enabled cannot coexist with K>1. Rather than shipping a plot path
    # that silently produces nothing under concurrency, force serial and say so.
    if requested_k > 1 and plot_enabled:
        print("  NOTE: output.plot_enabled is true -> concurrency disabled "
              "(max_objects forced to 1: only the parent holds the sample "
              "needed to draw figures). Expect ~1.4x slower than the "
              "concurrent setting; for large runs keep plot_enabled false "
              "and redraw figures afterwards from results.jsonl.")
        requested_k = 1
        auto_scale = False

    n_obs_hint = 0
    for row in observations_list:
        try:
            errs = row[4] if isinstance(row, tuple) and len(row) >= 5 else (
                (row.get("errors") or row.get("uncertainty")) if isinstance(row, dict) else None
            )
            if errs is not None:
                n_obs_hint = max(n_obs_hint, len(errs))
        except TypeError:
            continue

    resolved_k = resolve_concurrency(
        max_objects=requested_k,
        n_particles=config.sampler.n_particles,
        n_obs_points=n_obs_hint,
        memory_fraction=memory_fraction,
        auto_scale=auto_scale,
    )

    parent_ctx = {
        "config": config,
        "config_dir": config_dir,
        "model": model,
        "model_sigma": model_sigma,
        "phase_arr": phase_arr,
        "extended_phase": extended_phase,
        "extended_indices": extended_indices,
        "sampler_config": sampler_config,
        "strict_config": strict_config,
        "param_names": PARAM_NAMES,
        "band": config.observations.band if config.observations else "g",
        "sigma_floor": config.observations.sigma_floor,
        "device": getattr(model, "device", None),
        # Figures are written by the parent only. `plot_enabled` already forces
        # resolved_k == 1 above, so this can never be active in a worker; the
        # worker ctx simply omits these two keys.
        "plot_enabled": bool(plot_enabled and resolved_k == 1),
        "output_dir": str(corner_dir) if plot_enabled else None,
    }

    if resolved_k > 1:
        # Object-level concurrency is disabled in this release: its resume
        # path for sparse pending sets is not implemented.
        print(f"Error: sampler.concurrency.max_objects={requested_k} resolved to K={resolved_k}, "
              f"but object-level concurrency is disabled in this version "
              f"(its resume path is not implemented for sparse pending sets).\n"
              f"  Set sampler.concurrency.max_objects: 1 (the default configuration uses 1).",
              file=sys.stderr)
        return 2

    pending_indices = plan.indices
    print(
        f"Concurrency: K=1 (serial; requested max_objects={requested_k}, "
        f"n_objects={len(pending_indices)}, n_obs_hint={n_obs_hint})"
    )

    counts = {"ok": 0}

    def _commit(outcome):
        status = _commit_outcome(outcome, results_file, checkpoint_handler)
        counts[status] = counts.get(status, 0) + 1

    # ---------------- serial: one object at a time ----------------
    for i in pending_indices:
        if checkpoint_handler.interrupted:
            break
        obs = observations_list[i]
        object_id, constraint_values, _p, _m, _e, _msgs = _unpack_observation(i, obs)
        cv_summary = (
            ", ".join(f"{k}={v:.4f}" for k, v in constraint_values.items())
            if constraint_values else "none"
        )
        print(f"\n[{i + 1}/{len(observations_list)}] {object_id} | Constraints: {cv_summary}")
        # Soft per-object budget. A hard CUDA hang cannot be interrupted from
        # inside the process - deploy/watchdog-smc.sh covers that case.
        if args.object_timeout and args.object_timeout > 0:
            signal.setitimer(signal.ITIMER_REAL, float(args.object_timeout))
        try:
            outcome = _process_one_object(parent_ctx, i, obs)
        except ObjectTimeout as exc:
            outcome = ObjectOutcome(
                i, object_id, constraint_values,
                failure_kind="timeout", reason=str(exc),
                traceback_text="per-object wall-clock budget exceeded",
            )
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        _commit(outcome)
        drift = checkpoint_handler.note_time((outcome.record or {}).get("total_time")) \
            if outcome.record else None
        if drift:
            print(f"  WARNING: {drift}")
        # GPU cache is cleared BETWEEN objects only (the sampler no longer
        # calls empty_cache() per temperature step - shapes are fixed within
        # an object, so per-step clearing only forces syncs + re-mallocs).
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # Object-level concurrency is disabled (see the guard above); the worker
    # pool path is intentionally gone rather than left unreachable, so nobody
    # can re-enable it by editing a YAML value and silently get the old,
    # tail-re-running resume behaviour.

    n_failed = len(checkpoint_handler.failed_ids)
    print(f"\nSession: committed {checkpoint_handler.session_committed} object(s) | "
          f"terminal failures {n_failed} | interrupted={checkpoint_handler.interrupted}")
    print(f"Results saved to: {results_file}")
    state.finalize(manifest, n_expected=plan.n_expected)
    print(f"Manifest: {manifest_file}")

    # Reset signal handlers to default on normal exit
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    return 0



if __name__ == "__main__":
    sys.exit(main())
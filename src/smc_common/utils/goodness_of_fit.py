"""Goodness-of-fit metrics for SMC results.

Reduced chi-square uses the dof-corrected denominator chi2/(n_points - n_params).
The statistics are unweighted and no sigma_floor clamp is applied.
"""
import numpy as np
import torch


def compute_goodness_of_fit(observed_curve, predicted_curve, errors, n_params):
    """Unweighted GoF dict with keys: chi2, reduced_chi2, rmse, mae, r_squared."""
    residuals = observed_curve - predicted_curve
    n_points = len(observed_curve)
    chi2 = float(np.sum((residuals / errors) ** 2))
    dof = n_points - n_params
    reduced_chi2 = chi2 / dof if dof > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((observed_curve - np.mean(observed_curve)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "chi2": chi2,
        "reduced_chi2": reduced_chi2,
        "rmse": rmse,
        "mae": mae,
        "r_squared": r_squared,
    }


def predict_curve_at_obs(star_params, x_bias, y_bias, phases, model,
                         extended_phase, extended_indices):
    """DNN prediction -> interpolate onto observed phases -> add bias."""
    params_tensor = torch.tensor(
        star_params.reshape(1, -1), dtype=torch.float32, device=model.device
    )
    with torch.no_grad():
        predicted_curve = model(params_tensor).cpu().numpy()[0]
    curve_extended = predicted_curve[extended_indices]
    target = phases + x_bias
    shifted = np.interp(target, extended_phase, curve_extended)
    return shifted + y_bias
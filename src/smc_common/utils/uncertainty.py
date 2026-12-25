"""Uncertainty combination for the SMC likelihood.

Semantics: clamp-then-quadrature in units of magnitude.

    sigma_total = sqrt(max(sigma_obs, sigma_floor)^2 + model_sigma^2)

- ``sigma_floor`` guards degenerate (zero / tiny) observation errors so they
  never reach the likelihood division unchecked.
- ``model_sigma`` is a scalar DNN-model error in magnitudes (0 = none).

Pure numpy implementation; no torch import. All outputs are float64.
"""

import numpy as np


def combine_uncertainties(errors, sigma_floor: float, model_sigma: float = 0.0) -> np.ndarray:
    """Combine observation errors with a sigma floor and a model error.

    Parameters
    ----------
    errors : array-like
        1-D array of per-point observation errors (magnitudes).
    sigma_floor : float
        Lower bound for each observation error (magnitudes); must be finite
        and >= 0.
    model_sigma : float, optional
        Scalar DNN-model error in magnitudes (0 = none); must be finite and
        >= 0.

    Returns
    -------
    np.ndarray
        float64 array of total uncertainties, same length as ``errors``:
        ``sqrt(max(err, sigma_floor)**2 + model_sigma**2)``.

    Raises
    ------
    ValueError
        If ``errors`` is not 1-D, contains non-finite values, or if
        ``sigma_floor`` / ``model_sigma`` are non-numeric, non-finite, or
        negative.
    """
    err = np.asarray(errors, dtype=np.float64)
    if err.ndim != 1:
        raise ValueError(f"errors must be a 1-D array (got ndim={err.ndim})")
    if not np.all(np.isfinite(err)):
        bad_count = int(np.count_nonzero(~np.isfinite(err)))
        raise ValueError(f"{bad_count} non-finite value(s) in errors")

    try:
        floor = float(sigma_floor)
    except (TypeError, ValueError):
        raise ValueError("sigma_floor must be numeric") from None
    try:
        model = float(model_sigma)
    except (TypeError, ValueError):
        raise ValueError("model_sigma must be numeric") from None

    if not np.isfinite(floor):
        raise ValueError("sigma_floor must be finite")
    if not np.isfinite(model):
        raise ValueError("model_sigma must be finite")
    if floor < 0:
        raise ValueError("sigma_floor must be >= 0")
    if model < 0:
        raise ValueError("model_sigma must be >= 0")

    return np.sqrt(np.maximum(err, floor) ** 2 + model ** 2)
"""Generic model loader for dynamic script loading using load_function pattern."""

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch


class GenericModelLoader:
    """Loads user model scripts via the load_function pattern (ScaledModel-compatible)."""

    @staticmethod
    def load(
        script_path: str,
        load_function: str = 'load_model',
        checkpoint_path: Optional[str] = None,
        device: str = 'auto'
    ) -> Tuple[np.ndarray, object, float]:
        """Load a user model script using the load_function pattern.

        The script is expected to define a function named `load_function` (default
        'load_model') that returns `(phase_arr, model)` or
        `(phase_arr, model, model_sigma)`, matching the new
        ScaledModel/load_function contract. A missing model_sigma resolves to
        0.0 with a UserWarning.

        Args:
            script_path: path to user Python script
            load_function: name of the function to call (default 'load_model')
            checkpoint_path: optional checkpoint path passed to load_function
            device: device string ('auto', 'cpu', 'cuda')

        Returns:
            A 3-tuple of (phase_arr, model, model_sigma) where model_sigma is
            the scalar DNN-model error in magnitudes (0.0 when the script
            omits it).
        """
        _path = Path(script_path)
        if not _path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")

        module_name = f"user_model_{id(_path)}"
        spec = importlib.util.spec_from_file_location(module_name, _path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load module spec from {script_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        if not hasattr(module, load_function):
            raise AttributeError(f"Function '{load_function}' not found in {script_path}")
        load_func = getattr(module, load_function)

        ckpt_arg = str(checkpoint_path) if checkpoint_path else None
        if ckpt_arg is not None and 'device' in load_func.__code__.co_varnames:
            result = load_func(ckpt_arg, device=device)
        elif ckpt_arg is not None:
            result = load_func(ckpt_arg)
        else:
            result = load_func()

        if not isinstance(result, tuple) or len(result) not in (2, 3):
            raise ValueError(
                f"{load_function} must return (phase_arr, model), got {type(result)}"
            )

        phase_arr, model = result[0], result[1]
        if len(result) == 2:
            model_sigma = 0.0
            warnings.warn(
                f"model script {script_path} does not return model_sigma; "
                "assuming 0.0 (see README 'Forward Model Contract')",
                UserWarning,
                stacklevel=2,
            )
        else:
            try:
                model_sigma = float(result[2])
            except (TypeError, ValueError):
                raise ValueError("model_sigma (3rd return value) must be numeric")
            if not np.isfinite(model_sigma) or model_sigma < 0:
                raise ValueError(
                    "model_sigma (3rd return value) must be finite and >= 0"
                )

        return phase_arr, model, model_sigma

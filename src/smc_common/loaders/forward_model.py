"""Generic forward model loading glue.

Provides load_forward_model() which dynamically imports and instantiates
a forward model based on config and wraps it in BiasAwareModelWrapper.
Provides validate_forward_model() which checks that the config parameter
space matches the model's stellar_input_dim.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch.nn as nn

from smc_common.config.loader import PipelineConfig
from smc_common.models.bias_aware_wrapper import BiasAwareModelWrapper
from smc_common.models.generic import GenericModelLoader
from smc_common.utils.validator import validate_model_param_match


def load_forward_model(config: PipelineConfig, config_dir: Path) -> Tuple[np.ndarray, nn.Module, float]:
    """Load the forward model defined in the config.

    This function dynamically imports the user-provided model script
    (via config.forward_model.script), calls the named load function
    (via config.forward_model.load_function), wraps the result in
    BiasAwareModelWrapper, and returns a 3-tuple of
    (phase_arr, model, model_sigma).

    Problem-specific loading logic (DNN architecture, scaler format, etc.)
    lives in the user-side script.

    Args:
        config: Loaded pipeline configuration.
        config_dir: Directory of the config file (for resolving relative paths).

    Returns:
        A 3-tuple of (phase_arr, model, model_sigma) where:
        - phase_arr: 1-D numpy array of phase points
        - model: BiasAwareModelWrapper ready to predict magnitude light curves
        - model_sigma: scalar DNN-model error in magnitudes (0.0 when the
          model script omits it)
    """
    model_script = config_dir / config.forward_model.script
    checkpoint = config_dir / config.forward_model.checkpoint if config.forward_model.checkpoint else None

    phase_arr, scaled_model, model_sigma = GenericModelLoader.load(
        script_path=str(model_script),
        load_function=config.forward_model.load_function,
        checkpoint_path=str(checkpoint) if checkpoint else None,
        device='auto',
    )

    # Config-side override (forward_model.model_sigma): lets the error budget
    # carry a surrogate-error term even when the checkpoint omits one
    # (checkpoint-provided model_sigma=0.0 is the current shipped state).
    override = getattr(config.forward_model, "model_sigma", None)
    if override is not None:
        if float(override) != float(model_sigma):
            print(f"NOTE: forward_model.model_sigma override {float(override):.4f} "
                  f"replaces checkpoint value {float(model_sigma):.4f}")
        model_sigma = float(override)

    # Wrap in BiasAwareModelWrapper (now thin pass-through)
    wrapped_model = BiasAwareModelWrapper(
        model=scaled_model,
        stellar_input_dim=scaled_model.stellar_input_dim,
        output_dim=scaled_model.output_dim,
        model_sigma=model_sigma,
    )

    return phase_arr, wrapped_model, model_sigma


def validate_forward_model(config: PipelineConfig, model: BiasAwareModelWrapper) -> None:
    """Validate that config parameter_space matches the loaded model's input dim.

    Thin wrapper around smc_common.utils.validator.validate_model_param_match
    that converts the error list into a single ValueError with a uniform format.
    Preserves the original main.py error message format.

    Args:
        config: Loaded pipeline configuration.
        model: Loaded model instance with `stellar_input_dim` attribute.

    Raises:
        ValueError: If config declares a different number of stellar parameters
                   than the model expects.
    """
    errors = validate_model_param_match(config, model)
    if errors:
        error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(error_msg)

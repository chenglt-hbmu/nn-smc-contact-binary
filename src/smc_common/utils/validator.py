"""Configuration validation utilities."""

from typing import List


def validate_model_param_match(config, model) -> List[str]:
    """
    Validate that parameter_space count (minus bias parameters)
    matches the model's stellar_input_dim.

    The configuration should declare N stellar parameters plus optional x_bias/y_bias.
    The model is expected to expose `stellar_input_dim` (e.g., ScaledModel or
    BiasAwareModelWrapper after refactor) indicating M stellar input dimensions.

    This function checks: len(parameter_space) - num_bias_params == model.stellar_input_dim

    Args:
        config: PipelineConfig object with parameter_space attribute
        model: model instance with `stellar_input_dim` property (e.g., ScaledModel,
               BiasAwareModelWrapper)

    Returns:
        List of error messages (empty list means validation passed)
    """
    errors = []

    # Count total parameters in config
    param_count = len(config.parameter_space)
    if param_count == 0:
        errors.append("parameter_space is empty - at least 1 stellar parameter required")
        return errors

    # Determine which parameters are bias parameters
    # x_bias and y_bias are the last two parameters in the standard 11-parameter scheme
    param_names = [p.name for p in config.parameter_space]

    # Check for bias parameters (case-insensitive)
    has_x_bias = any('x_bias' in name.lower() for name in param_names)
    has_y_bias = any('y_bias' in name.lower() for name in param_names)

    # Count bias parameters
    num_bias = (1 if has_x_bias else 0) + (1 if has_y_bias else 0)

    # Stellar parameter count = total - bias count
    stellar_param_count = param_count - num_bias

    if stellar_param_count <= 0:
        errors.append(
            f"Invalid parameter count: {param_count} total with {num_bias} bias params "
            f"leaves 0 stellar parameters. At least 1 stellar parameter required."
        )
        return errors

    # Get model input_dim from model instance
    model_input_dim = getattr(model, 'stellar_input_dim', None)
    if model_input_dim is None:
        errors.append(
            f"Cannot determine model stellar_input_dim: model does not expose 'stellar_input_dim' attribute."
        )
        return errors

    # Compare stellar param count with model input_dim
    if stellar_param_count != model_input_dim:
        errors.append(
            f"Parameter mismatch: "
            f"config declares {stellar_param_count} stellar parameters "
            f"(total {param_count} - {num_bias} bias params {param_names[-num_bias:] if num_bias > 0 else 'none'}), "
            f"but model indicates stellar_input_dim={model_input_dim}. "
            f"These must match for proper SMC sampling."
        )

    return errors
"""Loader package for the SMC pipeline.

This package provides generic loading glue for the forward model and
observation data, dynamically importing user-provided scripts via
configuration.
"""

from .forward_model import load_forward_model, validate_forward_model
from .observations import load_observations
__all__ = ["load_forward_model", "load_observations", "validate_forward_model"]

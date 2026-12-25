"""Generic observation loader for the SMC pipeline.

Loads observation data by dynamically importing a user-provided data script
and calling its configured load function.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import importlib.util

from smc_common.config.loader import PipelineConfig


def load_observations(config: PipelineConfig, config_dir: Path, max_objects: Optional[int] = None) -> List[Tuple]:
    """Load observation data using the configured data script.

    Args:
        config: Pipeline configuration containing observations settings.
        config_dir: Base directory for resolving relative paths.
        max_objects: Optional limit on the number of observations to load.

    Returns:
        List of observation tuples (object_id, t1_value, phases, mags, errors)
        as returned by the user-provided data script.
    """
    data_script = config_dir / config.observations.script
    data_path = config_dir / config.observations.path

    _spec = importlib.util.spec_from_file_location(f"user_obs_{id(data_script)}", str(data_script))
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Failed to load spec from {data_script}")
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    load_func = getattr(_module, config.observations.function_name)
    return load_func(str(data_path), max_objects=max_objects)

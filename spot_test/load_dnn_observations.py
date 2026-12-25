import pickle
import numpy as np
from typing import List, Tuple


def load_dnn_observations(path: str, max_objects: int = None) -> List[Tuple]:
    """Load observations in canonical dict-schema format.

    Returns list of 8-tuples:
        (object_id,        # str
         constraint_values,# dict[str, float] — keys match box_constraints config
         phases,           # np.ndarray
         mags,             # np.ndarray
         errors,           # np.ndarray
         true_params,      # np.ndarray (optional, for tests)
         x_bias,           # float (optional)
         y_bias)           # float (optional)

    The loader returns the canonical dict-schema tuple format accepted by
    the pipeline.
    """
    with open(path, "rb") as f:
        data = pickle.load(f)
    
    if isinstance(data, dict):
        observations = data.get("observations", data)
    else:
        observations = data
    
    # Ensure position 1 is a dict (handles older pickle files with scalar t1_value)
    transformed = []
    for item in observations:
        if not isinstance(item[1], dict):
            item = (item[0], {"t_primary": item[1]}, *item[2:])
        transformed.append(item)
    
    if max_objects is not None:
        transformed = transformed[:max_objects]
    
    return transformed
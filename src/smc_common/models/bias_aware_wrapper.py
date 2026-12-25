"""Thin pass-through model wrapper preserving ForwardModelProto interface.

The scaling logic (input scaling + output unscaling) is now handled by ScaledModel
inside the wrapped model. This wrapper preserves the public API surface for
consumers like sampler.py.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional


class BiasAwareModelWrapper:
    """Thin pass-through wrapper that preserves the ForwardModelProto interface.

    The actual scaling (input scaling + output unscaling) is now handled by
    ScaledModel inside the model. This wrapper simply delegates forward() and
    predict() to the inner model, while exposing the API properties that
    sampler.py and other consumers depend on.
    """

    def __init__(
        self,
        model: nn.Module,
        stellar_input_dim: int,
        output_dim: int,
        phases: Optional[np.ndarray] = None,
        model_sigma: float = 0.0,
    ):
        self._model = model
        self._stellar_input_dim = stellar_input_dim
        self._output_dim = output_dim
        self._phases = phases
        self._model_sigma = float(model_sigma)

        if hasattr(model, 'device'):
            self._device = model.device
        else:
            self._device = next(model.parameters()).device

    @property
    def input_dim(self) -> int:
        return self._stellar_input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def stellar_input_dim(self) -> int:
        return self._stellar_input_dim

    @property
    def model_sigma(self) -> float:
        return self._model_sigma

    @property
    def device(self):
        return self._device

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        return self._model.forward(params)

    def predict(self, params) -> np.ndarray:
        if isinstance(params, torch.Tensor):
            params = params.detach().cpu().numpy()
        params_t = torch.from_numpy(params).float().to(self.device)
        with torch.no_grad():
            result = self.forward(params_t)
        return result.cpu().numpy()

    def __call__(self, params: torch.Tensor) -> torch.Tensor:
        return self.forward(params)

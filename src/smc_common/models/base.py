"""Abstract base class for forward models."""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Optional
import numpy as np


class AbstractForwardModel(nn.Module):
    """Abstract base class for forward models.

    A forward model maps physical parameters to observable predictions.
    Subclasses must implement: input_dim, output_dim, forward, load_checkpoint.
    """

    def __init__(self):
        super().__init__()
        # Enforce that this class cannot be instantiated directly
        if self.__class__ is AbstractForwardModel:
            raise TypeError(f"Cannot instantiate AbstractForwardModel directly. "
                          f"Subclass {self.__class__.__name__} must implement abstract methods.")

    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Parameter space dimension.

        Returns:
            int: Number of input parameters (e.g., 9 for stellar params)
        """
        pass

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Output dimension (e.g., number of observation points).

        Returns:
            int: Number of output predictions (e.g., 101 for phase curve)
        """
        pass

    @property
    def device(self) -> torch.device:
        """Device where model parameters are stored.

        Returns:
            torch.device: CUDA or CPU device
        """
        return next(self.parameters()).device

    @abstractmethod
    def forward(self, params: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            params: [batch, input_dim] parameter tensor

        Returns:
            output: [batch, output_dim] predictions
        """
        pass

    def predict(self, params) -> np.ndarray:
        """NumPy interface for convenience.

        Args:
            params: np.ndarray or torch.Tensor of shape [batch, input_dim]

        Returns:
            np.ndarray: predictions of shape [batch, output_dim]
        """
        if isinstance(params, np.ndarray):
            params = torch.from_numpy(params).float()
        with torch.no_grad():
            result = self.forward(params.to(self.device))
        return result.cpu().numpy()

    @abstractmethod
    def load_checkpoint(self, path: str, device: Optional[str] = None):
        """Load model weights.

        Args:
            path: Path to PyTorch checkpoint file (.pth)
            device: Optional device string ('cuda', 'cpu', etc.)
        """
        pass

    def save_checkpoint(self, path: str):
        """Save model weights.

        Args:
            path: Destination path for checkpoint file
        """
        torch.save(self.state_dict(), path)
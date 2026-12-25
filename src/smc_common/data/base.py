"""Abstract observation data interface."""

from abc import ABC, abstractmethod
import torch
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class BandObservation:
    """Single band observation data.
    
    Contains phase, magnitude, and uncertainty arrays for one photometric band.
    """
    band: str
    phase: torch.Tensor
    observation: torch.Tensor
    uncertainty: torch.Tensor


class ObservationData(ABC):
    """Abstract base class for observation data.
    
    Defines the interface for accessing photometric observation data
    across multiple wavelength bands (e.g., g-band and r-band).
    """
    
    @property
    @abstractmethod
    def bands(self) -> List[str]:
        """List of available photometric bands.
        
        Returns:
            List of band identifiers (e.g., ['g', 'r']).
        """
        pass

    @abstractmethod
    def n_observations(self, band: Optional[str] = None) -> int:
        """Number of observation data points.
        
        Args:
            band: Optional band identifier. If None, returns total across all bands.
            
        Returns:
            Number of observation points for the specified band or total.
        """
        pass

    @abstractmethod
    def get_band(self, band: str) -> BandObservation:
        """Get observation data for a specific band.
        
        Args:
            band: Band identifier.
            
        Returns:
            BandObservation containing phase, observation, uncertainty tensors.
            
        Raises:
            KeyError: If band is not available.
        """
        pass

    @abstractmethod
    def slice(self, start: int, end: int, band: Optional[str] = None) -> 'ObservationData':
        """Return a subset of observations by index range.
        
        Args:
            start: Starting index (inclusive).
            end: Ending index (exclusive).
            band: Optional band to slice. If None, slices all bands.
            
        Returns:
            New ObservationData instance with sliced data.
        """
        pass

    def to(self, device: torch.device) -> 'ObservationData':
        """Move data tensors to the specified device.
        
        Args:
            device: Target torch device.
            
        Returns:
            New ObservationData instance with data on target device.
            
        Raises:
            NotImplementedError: If subclass does not implement this method.
        """
        raise NotImplementedError("Override in subclass to enable device transfer")
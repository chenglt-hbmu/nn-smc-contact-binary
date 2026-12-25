"""Reader for the ZTF contact-binary catalogue."""

from .read_catalogue import COLUMNS, PARAMETERS, read_catalogue, validate

__all__ = ["COLUMNS", "PARAMETERS", "read_catalogue", "validate"]

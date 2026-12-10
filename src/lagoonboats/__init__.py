"""Small-boat detection in the Venice lagoon from Sentinel-2, with a Sentinel-1 comparison.

Code for Kanan, Vittorio & Giupponi (2026), "A Deep Learning Approach for Boat Detection in the
Venice Lagoon", Remote Sensing 18(3), 421, https://doi.org/10.3390/rs18030421.
"""
from .config import Settings, study_dates

__version__ = "0.1.0"
__all__ = ["Settings", "study_dates", "__version__"]

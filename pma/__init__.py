"""Personalized Metabolic Avatar: short-term body-weight forecasting from daily self-monitoring."""
from .avatar import PMA
from .synthetic import make_synthetic_subject

__all__ = ["PMA", "make_synthetic_subject"]
__version__ = "1.0.0"

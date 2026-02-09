# pdcl/__init__.py
"""
PDCL Package - Priority-aware Dynamic Communication Learning cho DA-MAPF

Components:
- data: Data generation và loading
- core: RRA*, Environment, DA-CBS
- network: Neural network architecture
- training: Training loop và utilities
- evaluation: Model evaluation
- visualization: Plotting và video recording
"""

from .config import PDCLConfig, DEFAULT_CONFIG

__version__ = '1.0.0'
__author__ = 'Your Name'

__all__ = [
    'PDCLConfig',
    'DEFAULT_CONFIG'
]
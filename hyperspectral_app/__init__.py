"""
Hyperspectral Anomaly Detection & Classification Platform

A comprehensive platform for hyperspectral image analysis using deep learning.
"""

__version__ = '1.0.0'
__author__ = 'Hyperspectral Analysis Team'

from .data_loader import DatasetLoader, DATASETS_CONFIG
from .preprocessing import HyperspectralPreprocessor
from .model import HyperspectralCNN
from .anomaly_detector import AnomalyDetector

__all__ = [
    'DatasetLoader',
    'DATASETS_CONFIG',
    'HyperspectralPreprocessor',
    'HyperspectralCNN',
    'AnomalyDetector',
]

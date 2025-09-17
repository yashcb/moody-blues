"""
Geometric Language Model - Official Implementation

A revolutionary language model that treats tokens as 3D geometric objects 
with spatial properties, connection points, and assembly rules.

This is the production-ready implementation of the architecture that 
successfully trained the 257M parameter model.
"""

from .models import (
    GeometricLanguageModel, 
    GeometricLanguageModelLegacy,
    A100AdvancedGeometricGLM  # Hardware-specific legacy alias
)
from .inference import GeometricInference, load_model
from .data import prepare_training_data, TrainingExample

__version__ = "1.0.0"
__author__ = "Geometric GLM Team"

__all__ = [
    'GeometricLanguageModel',
    'GeometricLanguageModelLegacy',
    'A100AdvancedGeometricGLM',  # Hardware-specific legacy alias
    'GeometricInference', 
    'load_model',
    'prepare_training_data',
    'TrainingExample'
]

# Quick setup function
def quick_inference(model_path: str = None):
    """Quick setup for inference"""
    return load_model(model_path)
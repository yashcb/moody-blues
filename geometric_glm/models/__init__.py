"""Geometric GLM Models Package"""

from .geometric_language_model import (
    GeometricLanguageModel,
    AdvancedGeometricTokenizer,
    EnhancedCompatibilityEngine,
    OptimizedCompatibilityEngine,  # Clean functional name
    EnhancedGeometricAttention,
    LegacyGeometricAttention,  # Clean functional name
    GeometricLanguageModelLegacy,  # Clean functional name
    # Legacy hardware-specific aliases for backward compatibility
    A100OptimizedCompatibilityEngine,
    A100GeometricAttention,
    A100AdvancedGeometricGLM
)

__all__ = [
    'GeometricLanguageModel',
    'AdvancedGeometricTokenizer',
    'EnhancedCompatibilityEngine',
    'OptimizedCompatibilityEngine',
    'EnhancedGeometricAttention', 
    'LegacyGeometricAttention',
    'GeometricLanguageModelLegacy',
    # Legacy hardware-specific aliases
    'A100OptimizedCompatibilityEngine',
    'A100GeometricAttention',
    'A100AdvancedGeometricGLM'
]
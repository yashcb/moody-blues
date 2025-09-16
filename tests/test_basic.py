"""
Basic tests for Geometric Language Model package
"""

import unittest
import sys
from pathlib import Path

# Add package to path
sys.path.append(str(Path(__file__).parent.parent))

from geometric_glm.models import GeometricLanguageModel
from geometric_glm.inference import GeometricInference


class TestGeometricGLM(unittest.TestCase):
    """Test cases for Geometric GLM package"""
    
    def test_model_initialization(self):
        """Test that model can be initialized"""
        model = GeometricLanguageModel(vocab_size=1000)
        self.assertIsNotNone(model)
        self.assertEqual(model.vocab_size, 1000)
    
    def test_model_info(self):
        """Test model info retrieval"""
        model = GeometricLanguageModel(vocab_size=1000)
        info = model.get_model_info()
        
        self.assertIn('model_name', info)
        self.assertIn('parameters', info)
        self.assertEqual(info['vocab_size'], 1000)
    
    def test_inference_initialization(self):
        """Test inference system initialization"""
        # Test with non-existent model path (should handle gracefully)
        inference = GeometricInference("non_existent_model.pth")
        self.assertFalse(inference.model_loaded)
    
    def test_tokenization(self):
        """Test basic tokenization"""
        inference = GeometricInference("non_existent_model.pth")
        
        # This will use basic tokenizer since no model is loaded
        tokens = inference._simple_tokenize("Hello world test")
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)


if __name__ == '__main__':
    unittest.main()
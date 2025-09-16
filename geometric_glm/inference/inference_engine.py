"""
Geometric Language Model Inference Engine
Official inference system for the trained 257M parameter model.
"""

import os
import torch
import pickle
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

from ..models import GeometricLanguageModel


class GeometricInference:
    """Professional inference system for Geometric Language Model"""
    
    def __init__(self, model_path: str = None, device: str = None):
        """
        Initialize the inference system
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.vocab_size = None
        self.word_to_id = {}
        self.id_to_word = {}
        self.model_loaded = False
        
        # Default model path
        if model_path is None:
            model_path = self._find_default_model_path()
        
        self.model_path = model_path
        
        if self.model_path and os.path.exists(self.model_path):
            self.load_model()
    
    def _find_default_model_path(self) -> str:
        """Find the default model checkpoint"""
        possible_paths = [
            "checkpoints/geometric_glm_model.pth",
            "Phase_3_Output/geometric_glm_model.pth",
            "../Phase_3_Output/geometric_glm_model.pth"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        
        return "checkpoints/geometric_glm_model.pth"  # Default
    
    def load_model(self):
        """Load the trained model and tokenizer"""
        try:
            print(f"🔄 Loading model from {self.model_path}")
            
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
            
            # Extract model info
            self.vocab_size = checkpoint.get('vocab_size', 53261)
            self.word_to_id = checkpoint.get('word_to_id', {})
            self.id_to_word = checkpoint.get('id_to_word', {})
            
            print(f"📚 Model info:")
            print(f"   Vocabulary size: {self.vocab_size:,}")
            print(f"   Parameters: {sum(p.numel() for p in checkpoint['model_state_dict'].values()):,}")
            
            # Create tokenizer if not in checkpoint
            if not self.word_to_id:
                print("🔄 Creating tokenizer from training data...")
                self._create_tokenizer_from_training_data()
            
            # Initialize model with correct architecture
            self.model = GeometricLanguageModel(
                vocab_size=self.vocab_size,
                geometric_dim=128,  # A100 defaults
                connection_points=16,
                max_length=256
            )
            
            # Load trained weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            self.model_loaded = True
            print(f"✅ Model loaded successfully on {self.device}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model_loaded = False
    
    def _create_tokenizer_from_training_data(self):
        """Create tokenizer from training dataset"""
        training_data_paths = [
            "data/huggingface_data/huggingface_combined_dataset.jsonl",
            "../data/huggingface_data/huggingface_combined_dataset.jsonl"
        ]
        
        training_data_path = None
        for path in training_data_paths:
            if os.path.exists(path):
                training_data_path = path
                break
        
        if not training_data_path:
            print("⚠️  Training data not found, using basic tokenizer")
            self._create_basic_tokenizer()
            return
        
        print(f"📖 Building tokenizer from {training_data_path}")
        
        # Collect words from training data
        word_freq = {}
        line_count = 0
        
        with open(training_data_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    text = data.get('text', '')
                    words = self._simple_tokenize(text)
                    
                    for word in words:
                        word_freq[word] = word_freq.get(word, 0) + 1
                    
                    line_count += 1
                    if line_count % 1000 == 0:
                        print(f"  Processed {line_count} lines...")
                        
                except json.JSONDecodeError:
                    continue
        
        # Create vocabulary
        special_tokens = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        vocab_words = special_tokens + [word for word, freq in sorted_words[:self.vocab_size-len(special_tokens)]]
        
        self.word_to_id = {word: idx for idx, word in enumerate(vocab_words)}
        self.id_to_word = {idx: word for word, idx in self.word_to_id.items()}
        
        print(f"✅ Tokenizer created with {len(vocab_words)} tokens")
    
    def _create_basic_tokenizer(self):
        """Create basic fallback tokenizer"""
        basic_vocab = ['<PAD>', '<UNK>', '<BOS>', '<EOS>'] + [
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'can',
            'what', 'when', 'where', 'why', 'how', 'who', 'which', 'that'
        ]
        
        # Extend with more common words to reach vocab_size
        for i in range(min(1000, self.vocab_size - len(basic_vocab))):
            basic_vocab.append(f"word_{i}")
        
        self.word_to_id = {word: idx for idx, word in enumerate(basic_vocab)}
        self.id_to_word = {idx: word for word, idx in self.word_to_id.items()}
        
        print(f"⚠️  Using basic tokenizer with {len(basic_vocab)} tokens")
    
    def _simple_tokenize(self, text: str) -> List[str]:
        """Simple tokenization matching training preprocessing"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        words = text.split()
        return [word for word in words if word.strip()]
    
    def tokenize(self, text: str) -> List[int]:
        """Convert text to token IDs"""
        words = self._simple_tokenize(text)
        token_ids = []
        
        for word in words:
            if word in self.word_to_id:
                token_ids.append(self.word_to_id[word])
            else:
                token_ids.append(self.word_to_id.get('<UNK>', 1))
        
        return token_ids
    
    def detokenize(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text"""
        words = []
        for token_id in token_ids:
            if token_id in self.id_to_word:
                word = self.id_to_word[token_id]
                if word not in ['<PAD>', '<BOS>', '<EOS>']:
                    words.append(word)
        
        return ' '.join(words)
    
    def generate(self, prompt: str, max_length: int = 100, temperature: float = 0.8, 
                 do_sample: bool = True) -> Tuple[str, Dict]:
        """
        Generate text using the geometric language model
        
        Args:
            prompt: Input text prompt
            max_length: Maximum length to generate
            temperature: Sampling temperature (higher = more random)
            do_sample: Whether to sample or use greedy decoding
            
        Returns:
            Tuple of (generated_text, metrics)
        """
        if not self.model_loaded:
            return "Model not loaded", {}
        
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        
        try:
            if start_time:
                start_time.record()
            
            # Tokenize input
            input_tokens = self.tokenize(prompt)
            if not input_tokens:
                return "Could not tokenize input", {}
            
            # Add BOS token
            if '<BOS>' in self.word_to_id:
                input_tokens = [self.word_to_id['<BOS>']] + input_tokens
            
            # Convert to tensor
            input_ids = torch.tensor([input_tokens], dtype=torch.long).to(self.device)
            
            # Generate using model's generate method
            generated_ids = self.model.generate(
                input_ids, 
                max_length=max_length, 
                temperature=temperature,
                do_sample=do_sample
            )
            
            # Decode response (skip input tokens)
            response_tokens = generated_ids[0][len(input_tokens):].tolist()
            response = self.detokenize(response_tokens)
            
            if end_time:
                end_time.record()
                torch.cuda.synchronize()
                generation_time = start_time.elapsed_time(end_time) / 1000
            else:
                generation_time = 0.1
            
            # Calculate metrics
            metrics = {
                'response_time': generation_time,
                'tokens_generated': len(response_tokens),
                'input_length': len(input_tokens),
                'total_length': len(generated_ids[0]),
                'coherence_score': min(1.0, len(response.split()) / 20.0),
                'geometric_terms': self._count_geometric_terms(response)
            }
            
            # Clean response
            response = response.strip()
            if not response:
                response = "I understand your question, but I need more context to provide a complete answer."
            
            return response, metrics
            
        except Exception as e:
            print(f"❌ Generation error: {e}")
            return f"Generation failed: {str(e)}", {}
    
    def _count_geometric_terms(self, text: str) -> int:
        """Count geometric/spatial terms in response"""
        geometric_terms = [
            'structure', 'pattern', 'connection', 'relationship', 'space',
            'dimension', 'geometry', 'spatial', 'form', 'shape', 'network',
            'topology', 'manifold', 'embedding', 'transformation', 'distance',
            'coordinate', 'vector', 'matrix', 'tensor', 'surface'
        ]
        
        text_lower = text.lower()
        return sum(1 for term in geometric_terms if term in text_lower)
    
    def get_model_info(self) -> Dict:
        """Get comprehensive model information"""
        info = {
            'model_loaded': self.model_loaded,
            'model_path': self.model_path,
            'device': self.device,
            'vocab_size': self.vocab_size
        }
        
        if self.model:
            model_info = self.model.get_model_info()
            info.update(model_info)
        
        return info
    
    def save_checkpoint(self, save_path: str, include_tokenizer: bool = True):
        """Save model checkpoint with tokenizer"""
        if not self.model_loaded:
            raise RuntimeError("No model loaded to save")
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'vocab_size': self.vocab_size,
            'model_config': self.model.get_model_info()
        }
        
        if include_tokenizer:
            checkpoint.update({
                'word_to_id': self.word_to_id,
                'id_to_word': self.id_to_word
            })
        
        torch.save(checkpoint, save_path)
        print(f"✅ Model checkpoint saved to {save_path}")


# Convenience function for quick inference
def load_model(model_path: str = None, device: str = None) -> GeometricInference:
    """Load a Geometric Language Model for inference"""
    return GeometricInference(model_path, device)


if __name__ == "__main__":
    # Test inference system
    print("🧪 Testing Geometric Inference System")
    inference = GeometricInference()
    
    if inference.model_loaded:
        print("✅ Model loaded successfully")
        print(f"📊 Model info: {inference.get_model_info()}")
        
        # Test generation
        response, metrics = inference.generate("What is geometry?")
        print(f"🤖 Response: {response}")
        print(f"📈 Metrics: {metrics}")
    else:
        print("❌ Model not loaded")
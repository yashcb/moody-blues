"""
Enhanced Geometric GLM - Phase 1 Optimization

This script implements parameter optimization for the Enhanced Geometric Compatibility Engine
to achieve consistent improvements across all prompts while preserving geometric innovation.

Key Optimization Areas:
1. Compatibility scale weights (geometric/semantic/temporal)
2. Energy thresholds and diversity parameters  
3. Anti-collapse mechanism tuning
4. Attractor competition balance
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enhanced_geometric_compatibility import EnhancedGeometricCompatibility
from enhanced_geometric_glm import EnhancedGeometricGLM
import pickle

@dataclass
class OptimizationConfig:
    """Configuration for optimization process"""
    # Compatibility scale weight ranges
    geometric_weight_range: Tuple[float, float] = (0.3, 0.8)
    semantic_weight_range: Tuple[float, float] = (0.1, 0.5)
    temporal_weight_range: Tuple[float, float] = (0.1, 0.4)
    
    # Energy threshold ranges
    min_energy_range: Tuple[float, float] = (0.1, 0.3)
    diversity_threshold_range: Tuple[float, float] = (0.05, 0.15)
    
    # Anti-collapse parameters
    collapse_threshold_range: Tuple[float, float] = (0.7, 0.95)
    diversity_boost_range: Tuple[float, float] = (0.1, 0.5)
    
    # Optimization settings
    num_trials: int = 20
    max_iterations: int = 10
    convergence_threshold: float = 0.01

class ParameterOptimizer:
    """Optimizes Enhanced Geometric GLM parameters for consistent performance"""
    
    def __init__(self, model_path: str, tokenizer_path: str):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.config = OptimizationConfig()
        
        # Load tokenizer
        with open(tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)
        
        # Test prompts for optimization
        self.test_prompts = [
            "Mathematics is",
            "Philosophy explores", 
            "The nature of",
            "What is the meaning",
            "Science reveals",
            "Logic demonstrates",
            "Truth emerges when",
            "Knowledge represents"
        ]
        
        # Initialize results tracking
        self.optimization_history = []
        self.best_params = None
        self.best_score = float('-inf')
        
    def sample_parameters(self) -> Dict[str, float]:
        """Sample random parameters within defined ranges"""
        return {
            # Compatibility scales
            'geometric_scale': np.random.uniform(*self.config.geometric_weight_range),
            'semantic_scale': np.random.uniform(*self.config.semantic_weight_range),
            'temporal_scale': np.random.uniform(*self.config.temporal_weight_range),
            
            # Energy thresholds
            'min_energy_threshold': np.random.uniform(*self.config.min_energy_range),
            'diversity_threshold': np.random.uniform(*self.config.diversity_threshold_range),
            
            # Anti-collapse parameters
            'collapse_threshold': np.random.uniform(*self.config.collapse_threshold_range),
            'diversity_boost': np.random.uniform(*self.config.diversity_boost_range)
        }
    
    def create_enhanced_model(self, params: Dict[str, float]) -> EnhancedGeometricGLM:
        """Create enhanced model with specific parameters"""
        
        # Load base model
        model = EnhancedGeometricGLM.from_pretrained(self.model_path)
        
        # Update compatibility engine parameters
        compatibility_engine = model.compatibility_engine
        
        # Update scale weights
        compatibility_engine.geometric_scale = params['geometric_scale']
        compatibility_engine.semantic_scale = params['semantic_scale'] 
        compatibility_engine.temporal_scale = params['temporal_scale']
        
        # Update energy thresholds
        compatibility_engine.diversity_regularizer.min_energy_threshold = params['min_energy_threshold']
        compatibility_engine.diversity_regularizer.diversity_threshold = params['diversity_threshold']
        
        # Update anti-collapse parameters
        compatibility_engine.collapse_threshold = params['collapse_threshold']
        compatibility_engine.diversity_boost = params['diversity_boost']
        
        return model
    
    def evaluate_model_performance(self, model: EnhancedGeometricGLM) -> Dict[str, float]:
        """Evaluate model performance on test prompts"""
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        total_score = 0.0
        prompt_scores = {}
        repetition_rates = {}
        
        with torch.no_grad():
            for prompt in self.test_prompts:
                
                # Tokenize prompt
                input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(device)
                
                # Generate text
                outputs = model.generate(
                    input_ids=input_ids,
                    max_length=min(50, input_ids.shape[1] + 30),
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                
                # Decode generated text
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Calculate repetition rate
                words = generated_text.split()
                if len(words) > 1:
                    repetitions = sum(1 for i in range(1, len(words)) if words[i] == words[i-1])
                    repetition_rate = repetitions / max(1, len(words) - 1)
                else:
                    repetition_rate = 0.0
                
                repetition_rates[prompt] = repetition_rate
                
                # Score: lower repetition = higher score
                prompt_score = max(0, 1.0 - repetition_rate)
                prompt_scores[prompt] = prompt_score
                total_score += prompt_score
        
        # Calculate average score
        avg_score = total_score / len(self.test_prompts)
        
        return {
            'avg_score': avg_score,
            'prompt_scores': prompt_scores,
            'repetition_rates': repetition_rates,
            'total_score': total_score
        }
    
    def optimize_parameters(self) -> Dict[str, any]:
        """Run parameter optimization using random search"""
        
        print("🔧 Starting Enhanced Geometric GLM Parameter Optimization")
        print(f"📊 Testing {self.config.num_trials} parameter combinations")
        print(f"🎯 Target: Consistent performance across {len(self.test_prompts)} prompts")
        print("-" * 60)
        
        for trial in range(self.config.num_trials):
            
            print(f"\n🧪 Trial {trial + 1}/{self.config.num_trials}")
            
            # Sample parameters
            params = self.sample_parameters()
            print(f"📋 Parameters: {json.dumps({k: round(v, 3) for k, v in params.items()}, indent=2)}")
            
            try:
                # Create model with these parameters
                model = self.create_enhanced_model(params)
                
                # Evaluate performance
                results = self.evaluate_model_performance(model)
                
                print(f"📈 Score: {results['avg_score']:.3f}")
                print(f"🔄 Avg Repetition: {np.mean(list(results['repetition_rates'].values())):.3f}")
                
                # Track results
                trial_result = {
                    'trial': trial + 1,
                    'parameters': params.copy(),
                    'results': results,
                    'score': results['avg_score']
                }
                self.optimization_history.append(trial_result)
                
                # Update best parameters
                if results['avg_score'] > self.best_score:
                    self.best_score = results['avg_score']
                    self.best_params = params.copy()
                    print(f"🎯 NEW BEST SCORE: {self.best_score:.3f}")
                
                # Clean up model
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
            except Exception as e:
                print(f"❌ Trial failed: {str(e)}")
                continue
        
        # Analyze results
        return self.analyze_optimization_results()
    
    def analyze_optimization_results(self) -> Dict[str, any]:
        """Analyze optimization results and extract insights"""
        
        if not self.optimization_history:
            return {"error": "No successful trials completed"}
        
        print("\n" + "="*60)
        print("📊 OPTIMIZATION RESULTS ANALYSIS")
        print("="*60)
        
        # Sort by score
        sorted_results = sorted(self.optimization_history, key=lambda x: x['score'], reverse=True)
        
        # Top 5 results
        print(f"\n🏆 TOP 5 PARAMETER COMBINATIONS:")
        for i, result in enumerate(sorted_results[:5]):
            print(f"\n#{i+1} - Score: {result['score']:.3f}")
            for param, value in result['parameters'].items():
                print(f"  {param}: {value:.3f}")
        
        # Best parameters analysis
        print(f"\n🎯 BEST PARAMETERS (Score: {self.best_score:.3f}):")
        for param, value in self.best_params.items():
            print(f"  {param}: {value:.3f}")
        
        # Parameter sensitivity analysis
        param_correlations = self.analyze_parameter_sensitivity()
        
        print(f"\n📈 PARAMETER SENSITIVITY:")
        for param, correlation in param_correlations.items():
            direction = "📈" if correlation > 0 else "📉"
            print(f"  {param}: {direction} {correlation:.3f}")
        
        # Performance consistency analysis
        consistency_analysis = self.analyze_performance_consistency()
        
        print(f"\n🎯 PERFORMANCE CONSISTENCY:")
        print(f"  Best Score: {consistency_analysis['best_score']:.3f}")
        print(f"  Worst Score: {consistency_analysis['worst_score']:.3f}")
        print(f"  Score Range: {consistency_analysis['score_range']:.3f}")
        print(f"  Score Std: {consistency_analysis['score_std']:.3f}")
        
        return {
            'best_parameters': self.best_params,
            'best_score': self.best_score,
            'optimization_history': self.optimization_history,
            'parameter_correlations': param_correlations,
            'consistency_analysis': consistency_analysis,
            'top_results': sorted_results[:5]
        }
    
    def analyze_parameter_sensitivity(self) -> Dict[str, float]:
        """Analyze correlation between parameters and performance"""
        
        if len(self.optimization_history) < 3:
            return {}
        
        correlations = {}
        scores = [result['score'] for result in self.optimization_history]
        
        for param_name in self.optimization_history[0]['parameters'].keys():
            param_values = [result['parameters'][param_name] for result in self.optimization_history]
            
            # Calculate correlation coefficient
            correlation = np.corrcoef(param_values, scores)[0, 1]
            correlations[param_name] = correlation if not np.isnan(correlation) else 0.0
        
        return correlations
    
    def analyze_performance_consistency(self) -> Dict[str, float]:
        """Analyze consistency of performance across trials"""
        
        scores = [result['score'] for result in self.optimization_history]
        
        return {
            'best_score': max(scores),
            'worst_score': min(scores),
            'score_range': max(scores) - min(scores),
            'score_std': np.std(scores),
            'mean_score': np.mean(scores)
        }
    
    def save_optimization_results(self, output_dir: str):
        """Save optimization results to files"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save complete results
        results = {
            'best_parameters': self.best_params,
            'best_score': self.best_score,
            'optimization_history': self.optimization_history,
            'config': {
                'geometric_weight_range': self.config.geometric_weight_range,
                'semantic_weight_range': self.config.semantic_weight_range,
                'temporal_weight_range': self.config.temporal_weight_range,
                'min_energy_range': self.config.min_energy_range,
                'diversity_threshold_range': self.config.diversity_threshold_range,
                'collapse_threshold_range': self.config.collapse_threshold_range,
                'diversity_boost_range': self.config.diversity_boost_range,
                'num_trials': self.config.num_trials
            }
        }
        
        # Save as JSON
        with open(os.path.join(output_dir, 'optimization_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save best parameters separately for easy loading
        with open(os.path.join(output_dir, 'best_parameters.json'), 'w') as f:
            json.dump(self.best_params, f, indent=2)
        
        print(f"\n💾 Results saved to {output_dir}")
        print(f"   📄 optimization_results.json - Complete results")
        print(f"   📄 best_parameters.json - Best parameters for deployment")


def main():
    """Main optimization execution"""
    
    # Define paths
    model_path = "data/processed_data"
    tokenizer_path = "data/processed_data/tokenizer.pkl"
    output_dir = "solutions/optimization_results"
    
    # Verify paths exist
    if not os.path.exists(model_path):
        print(f"❌ Model path not found: {model_path}")
        return
    
    if not os.path.exists(tokenizer_path):
        print(f"❌ Tokenizer path not found: {tokenizer_path}")
        return
    
    try:
        # Initialize optimizer
        optimizer = ParameterOptimizer(model_path, tokenizer_path)
        
        # Run optimization
        results = optimizer.optimize_parameters()
        
        # Save results
        optimizer.save_optimization_results(output_dir)
        
        print("\n🎯 OPTIMIZATION COMPLETE!")
        print(f"Best Score: {optimizer.best_score:.3f}")
        print(f"Best Parameters saved to: {output_dir}/best_parameters.json")
        
    except Exception as e:
        print(f"❌ Optimization failed: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
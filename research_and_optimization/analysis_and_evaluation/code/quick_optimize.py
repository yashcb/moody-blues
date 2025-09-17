"""
Quick Parameter Tuning for Enhanced Geometric GLM

This script performs focused optimization on the most promising parameters
based on our initial analysis, with faster execution for immediate improvements.
"""

import torch
import numpy as np
import json
import os
import sys
import pickle
from typing import Dict, List, Tuple

# Add solutions directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_geometric_glm import EnhancedGeometricLanguageModel

class QuickOptimizer:
    """Fast parameter optimization for immediate improvements"""
    
    def __init__(self, model_path: str, tokenizer_path: str):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        
        # Load tokenizer
        with open(tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)
        
        # Focus on prompts that showed improvement potential
        self.test_prompts = [
            "Mathematics is",
            "Philosophy explores",
            "The nature of"
        ]
        
        # Parameter ranges based on initial analysis
        self.param_ranges = {
            'geometric_scale': [0.4, 0.5, 0.6, 0.7],  # Core geometric weight
            'semantic_scale': [0.1, 0.2, 0.3],        # Semantic enhancement
            'temporal_scale': [0.1, 0.15, 0.2],       # Temporal coherence
            'diversity_threshold': [0.08, 0.1, 0.12], # Energy diversity
            'collapse_threshold': [0.8, 0.85, 0.9]    # Anti-collapse
        }
    
    def test_parameter_combination(self, params: Dict[str, float]) -> float:
        """Test a specific parameter combination and return performance score"""
        
        try:
            # Create model with parameters
            model = EnhancedGeometricLanguageModel.from_pretrained(self.model_path)
            
            # Update parameters
            compatibility_engine = model.compatibility_engine
            compatibility_engine.geometric_scale = params['geometric_scale']
            compatibility_engine.semantic_scale = params['semantic_scale']
            compatibility_engine.temporal_scale = params['temporal_scale']
            compatibility_engine.diversity_regularizer.diversity_threshold = params['diversity_threshold']
            compatibility_engine.collapse_threshold = params['collapse_threshold']
            
            # Set device
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
            model.eval()
            
            total_score = 0.0
            
            with torch.no_grad():
                for prompt in self.test_prompts:
                    
                    # Tokenize
                    input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(device)
                    
                    # Generate
                    outputs = model.generate(
                        input_ids=input_ids,
                        max_length=min(40, input_ids.shape[1] + 25),
                        num_return_sequences=1,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                    
                    # Decode and analyze
                    generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                    words = generated_text.split()
                    
                    # Calculate repetition penalty
                    if len(words) > 1:
                        repetitions = sum(1 for i in range(1, len(words)) if words[i] == words[i-1])
                        repetition_rate = repetitions / max(1, len(words) - 1)
                    else:
                        repetition_rate = 0.0
                    
                    # Score (lower repetition = higher score)
                    prompt_score = max(0, 1.0 - repetition_rate)
                    total_score += prompt_score
            
            # Clean up
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            return total_score / len(self.test_prompts)
            
        except Exception as e:
            print(f"❌ Parameter test failed: {str(e)}")
            return 0.0
    
    def grid_search_optimization(self) -> Dict[str, any]:
        """Perform grid search on parameter combinations"""
        
        print("🎯 Quick Parameter Optimization - Grid Search")
        print("=" * 50)
        
        best_params = None
        best_score = 0.0
        all_results = []
        
        # Generate all combinations
        from itertools import product
        
        param_combinations = list(product(
            self.param_ranges['geometric_scale'],
            self.param_ranges['semantic_scale'], 
            self.param_ranges['temporal_scale'],
            self.param_ranges['diversity_threshold'],
            self.param_ranges['collapse_threshold']
        ))
        
        total_combinations = len(param_combinations)
        print(f"📊 Testing {total_combinations} parameter combinations")
        print(f"🎯 Prompts: {', '.join(self.test_prompts)}")
        print("-" * 50)
        
        for i, (geo, sem, temp, div, col) in enumerate(param_combinations):
            
            params = {
                'geometric_scale': geo,
                'semantic_scale': sem,
                'temporal_scale': temp,
                'diversity_threshold': div,
                'collapse_threshold': col
            }
            
            print(f"\n🧪 Test {i+1}/{total_combinations}")
            print(f"   Geo:{geo:.1f} Sem:{sem:.1f} Temp:{temp:.2f} Div:{div:.2f} Col:{col:.2f}")
            
            # Test this combination
            score = self.test_parameter_combination(params)
            print(f"   Score: {score:.3f}")
            
            # Track results
            result = {
                'params': params.copy(),
                'score': score,
                'rank': 0  # Will be set later
            }
            all_results.append(result)
            
            # Update best
            if score > best_score:
                best_score = score
                best_params = params.copy()
                print(f"   🎯 NEW BEST: {best_score:.3f}")
        
        # Sort and rank results
        all_results.sort(key=lambda x: x['score'], reverse=True)
        for i, result in enumerate(all_results):
            result['rank'] = i + 1
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': all_results[:10],  # Top 10
            'total_tested': total_combinations
        }
    
    def focused_optimization(self) -> Dict[str, any]:
        """Perform focused optimization around promising regions"""
        
        print("🔍 Focused Parameter Optimization")
        print("=" * 40)
        
        # Start with promising baseline
        baseline_params = {
            'geometric_scale': 0.6,      # Core geometric reasoning
            'semantic_scale': 0.2,       # Moderate semantic help
            'temporal_scale': 0.15,      # Light temporal coherence
            'diversity_threshold': 0.1,  # Balanced diversity
            'collapse_threshold': 0.85   # Prevent collapse
        }
        
        print("📋 Testing baseline configuration...")
        baseline_score = self.test_parameter_combination(baseline_params)
        print(f"📈 Baseline score: {baseline_score:.3f}")
        
        best_params = baseline_params.copy()
        best_score = baseline_score
        
        # Fine-tune each parameter
        for param_name in baseline_params:
            print(f"\n🔧 Tuning {param_name}...")
            
            # Define fine-tuning range
            base_value = baseline_params[param_name]
            if param_name == 'geometric_scale':
                test_values = [base_value - 0.1, base_value, base_value + 0.1]
            elif param_name in ['semantic_scale', 'temporal_scale']:
                test_values = [base_value - 0.05, base_value, base_value + 0.05]
            else:  # thresholds
                test_values = [base_value - 0.02, base_value, base_value + 0.02]
            
            # Test each value
            for test_value in test_values:
                if test_value <= 0:
                    continue
                    
                test_params = best_params.copy()
                test_params[param_name] = test_value
                
                score = self.test_parameter_combination(test_params)
                print(f"   {param_name}={test_value:.3f} → Score: {score:.3f}")
                
                if score > best_score:
                    best_score = score
                    best_params = test_params.copy()
                    print(f"   🎯 Improved to {best_score:.3f}")
        
        return {
            'baseline_params': baseline_params,
            'baseline_score': baseline_score,
            'optimized_params': best_params,
            'optimized_score': best_score,
            'improvement': best_score - baseline_score
        }
    
    def run_quick_optimization(self) -> Dict[str, any]:
        """Run complete quick optimization"""
        
        print("🚀 ENHANCED GEOMETRIC GLM - QUICK OPTIMIZATION")
        print("=" * 60)
        
        # Run focused optimization (faster)
        focused_results = self.focused_optimization()
        
        print("\n" + "=" * 60)
        print("📊 OPTIMIZATION RESULTS")
        print("=" * 60)
        
        print(f"\n📈 BASELINE PERFORMANCE:")
        for param, value in focused_results['baseline_params'].items():
            print(f"   {param}: {value:.3f}")
        print(f"   Score: {focused_results['baseline_score']:.3f}")
        
        print(f"\n🎯 OPTIMIZED PERFORMANCE:")
        for param, value in focused_results['optimized_params'].items():
            print(f"   {param}: {value:.3f}")
        print(f"   Score: {focused_results['optimized_score']:.3f}")
        print(f"   Improvement: +{focused_results['improvement']:.3f}")
        
        # Save optimized parameters
        os.makedirs('solutions/optimization_results', exist_ok=True)
        
        with open('solutions/optimization_results/quick_optimization.json', 'w') as f:
            json.dump(focused_results, f, indent=2)
        
        with open('solutions/optimization_results/optimal_parameters.json', 'w') as f:
            json.dump(focused_results['optimized_params'], f, indent=2)
        
        print(f"\n💾 Results saved to solutions/optimization_results/")
        
        return focused_results


def main():
    """Main execution"""
    
    model_path = "data/processed_data"
    tokenizer_path = "data/processed_data/tokenizer.pkl"
    
    # Verify paths
    if not os.path.exists(tokenizer_path):
        print(f"❌ Tokenizer not found: {tokenizer_path}")
        return
    
    try:
        optimizer = QuickOptimizer(model_path, tokenizer_path)
        results = optimizer.run_quick_optimization()
        
        print("\n🎯 QUICK OPTIMIZATION COMPLETE!")
        print(f"Final improvement: +{results['improvement']:.3f}")
        
    except Exception as e:
        print(f"❌ Optimization failed: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
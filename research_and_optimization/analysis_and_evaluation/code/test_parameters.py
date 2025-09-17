"""
Quick Parameter Test for Enhanced Geometric GLM

Tests the enhanced model with different parameter settings to find optimal configuration.
Uses the actual checkpoint and structure from the existing project.
"""

import sys
import os
import torch
import numpy as np
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from solutions directory
from enhanced_geometric_glm import create_enhanced_model_from_checkpoint, EnhancedGeometricLanguageModel

def test_parameter_settings():
    """Test different parameter settings for the enhanced model"""
    
    print("🎯 Enhanced Geometric GLM Parameter Testing")
    print("=" * 50)
    
    # Check if checkpoint exists
    checkpoint_path = "checkpoints/geometric_glm_model.pth"
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    # Test parameter combinations
    param_configs = [
        {
            'name': 'Baseline',
            'geometric_scale': 0.5,
            'semantic_scale': 0.2,
            'temporal_scale': 0.15,
            'diversity_threshold': 0.1,
            'collapse_threshold': 0.85
        },
        {
            'name': 'Geometric Focus',
            'geometric_scale': 0.7,
            'semantic_scale': 0.15,
            'temporal_scale': 0.1,
            'diversity_threshold': 0.08,
            'collapse_threshold': 0.9
        },
        {
            'name': 'Balanced Enhancement',
            'geometric_scale': 0.6,
            'semantic_scale': 0.25,
            'temporal_scale': 0.2,
            'diversity_threshold': 0.12,
            'collapse_threshold': 0.8
        },
        {
            'name': 'Diversity Focus',
            'geometric_scale': 0.55,
            'semantic_scale': 0.2,
            'temporal_scale': 0.15,
            'diversity_threshold': 0.15,
            'collapse_threshold': 0.75
        }
    ]
    
    test_prompts = [
        "Mathematics is",
        "Philosophy explores",
        "Science reveals"
    ]
    
    results = []
    
    for config in param_configs:
        print(f"\n🧪 Testing {config['name']} Configuration")
        print("-" * 30)
        
        try:
            # Create enhanced model
            enhanced_model, word_to_id, id_to_word = create_enhanced_model_from_checkpoint(checkpoint_path)
            
            # Update parameters
            compatibility_engine = enhanced_model.enhanced_compatibility_engine
            compatibility_engine.geometric_scale = config['geometric_scale']
            compatibility_engine.semantic_scale = config['semantic_scale']
            compatibility_engine.temporal_scale = config['temporal_scale']
            compatibility_engine.diversity_regularizer.diversity_threshold = config['diversity_threshold']
            compatibility_engine.collapse_threshold = config['collapse_threshold']
            
            print(f"📋 Parameters set:")
            for key, value in config.items():
                if key != 'name':
                    print(f"   {key}: {value}")
            
            # Set device
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            enhanced_model.to(device)
            enhanced_model.eval()
            
            config_scores = []
            
            # Test each prompt
            with torch.no_grad():
                for prompt in test_prompts:
                    print(f"\n🔤 Testing: '{prompt}'")
                    
                    # Simple tokenization (using word_to_id if available)
                    if word_to_id:
                        words = prompt.lower().split()
                        input_ids = []
                        for word in words:
                            if word in word_to_id:
                                input_ids.append(word_to_id[word])
                            else:
                                input_ids.append(word_to_id.get('<unk>', 0))
                        input_ids = torch.tensor([input_ids], dtype=torch.long).to(device)
                    else:
                        # Fallback to simple indices
                        words = prompt.split()
                        input_ids = torch.tensor([[hash(word) % 1000 + 1 for word in words]], dtype=torch.long).to(device)
                    
                    # Generate
                    try:
                        outputs = enhanced_model.generate_enhanced(
                            input_ids, 
                            max_length=min(30, input_ids.shape[1] + 20),
                            temperature=0.8,
                            do_sample=True,
                            return_diagnostics=True
                        )
                        
                        generated_ids = outputs['generated_ids'][0]
                        
                        # Decode if possible
                        if id_to_word:
                            generated_words = []
                            for token_id in generated_ids:
                                if token_id.item() in id_to_word:
                                    generated_words.append(id_to_word[token_id.item()])
                                else:
                                    generated_words.append('<unk>')
                            generated_text = ' '.join(generated_words)
                        else:
                            generated_text = f"Generated {len(generated_ids)} tokens"
                        
                        print(f"   Generated: {generated_text[:100]}")
                        
                        # Analyze diagnostics
                        diagnostics = outputs.get('diagnostics', [])
                        if diagnostics:
                            # Calculate attractor diversity from compatibility info
                            compatibility_infos = [d.get('compatibility_info') for d in diagnostics if d.get('compatibility_info')]
                            if compatibility_infos:
                                diversity_scores = [info.get('attractor_diversity', 0.0) for info in compatibility_infos if isinstance(info, dict)]
                                num_attractors_list = [info.get('num_attractors', 0) for info in compatibility_infos if isinstance(info, dict)]
                                
                                diversity_score = np.mean(diversity_scores) if diversity_scores else 0.0
                                num_attractors = np.mean(num_attractors_list) if num_attractors_list else 0
                            else:
                                diversity_score = 0.0
                                num_attractors = 0
                        else:
                            diversity_score = 0.0
                            num_attractors = 0
                        
                        print(f"   Attractors: {num_attractors:.1f}, Diversity: {diversity_score:.3f}")
                        
                        # Check for repetition (simple heuristic)
                        if id_to_word:
                            words = generated_text.split()
                            if len(words) > 1:
                                repetitions = sum(1 for i in range(1, len(words)) if words[i] == words[i-1])
                                repetition_rate = repetitions / max(1, len(words) - 1)
                            else:
                                repetition_rate = 0.0
                        else:
                            repetition_rate = 0.0
                        
                        print(f"   Repetition rate: {repetition_rate:.3f}")
                        
                        # Score: prefer low repetition and high diversity
                        diversity_component = min(1.0, diversity_score * 2)
                        repetition_component = max(0.0, 1.0 - repetition_rate)
                        attractor_component = min(1.0, num_attractors / 5)
                        
                        score = (diversity_component + repetition_component + attractor_component) / 3
                        config_scores.append(score)
                        
                    except Exception as e:
                        print(f"   ❌ Generation failed: {str(e)}")
                        config_scores.append(0.0)
            
            # Calculate average score
            avg_score = np.mean(config_scores) if config_scores else 0.0
            print(f"\n📈 {config['name']} Average Score: {avg_score:.3f}")
            
            results.append({
                'config': config,
                'scores': config_scores,
                'avg_score': avg_score
            })
            
            # Clean up
            del enhanced_model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
        except Exception as e:
            print(f"❌ Configuration failed: {str(e)}")
            results.append({
                'config': config,
                'scores': [],
                'avg_score': 0.0
            })
    
    # Analyze results
    print("\n" + "=" * 60)
    print("📊 PARAMETER TESTING RESULTS")
    print("=" * 60)
    
    # Sort by score
    results.sort(key=lambda x: x['avg_score'], reverse=True)
    
    for i, result in enumerate(results):
        config = result['config']
        print(f"\n#{i+1} {config['name']} - Score: {result['avg_score']:.3f}")
        for key, value in config.items():
            if key != 'name':
                print(f"   {key}: {value}")
    
    # Save results
    os.makedirs('solutions/optimization_results', exist_ok=True)
    with open('solutions/optimization_results/parameter_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to solutions/optimization_results/parameter_test_results.json")
    
    if results:
        best_config = results[0]['config']
        print(f"\n🎯 BEST CONFIGURATION: {best_config['name']}")
        print("📋 Optimal Parameters:")
        for key, value in best_config.items():
            if key != 'name':
                print(f"   {key}: {value}")


if __name__ == "__main__":
    test_parameter_settings()
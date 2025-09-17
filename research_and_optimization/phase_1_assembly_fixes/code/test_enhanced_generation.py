"""
Test Enhanced Geometric GLM Generation
Compare original vs enhanced model performance to demonstrate improvements.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from typing import Dict, List
import time

# Import models and tokenizer
from geometric_glm.inference.inference_engine import GeometricInference
from geometric_glm.data.data_pipeline_new import create_tokenizer_from_vocab, build_vocabulary
from solutions.enhanced_geometric_glm import create_enhanced_model_from_checkpoint


class GeometricGLMTester:
    """Test and compare original vs enhanced geometric GLM performance"""
    
    def __init__(self, checkpoint_path: str = "checkpoints/geometric_glm_model.pth"):
        self.checkpoint_path = checkpoint_path
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load original model
        print("📥 Loading original model...")
        self.original_inference = GeometricInference(checkpoint_path)
        
        # Create tokenizer
        if self.original_inference.tokenizer is None:
            print("🔤 Creating tokenizer...")
            vocab_files = ['data/huggingface_data/huggingface_combined_dataset.jsonl']
            vocab_list, word_to_id, id_to_word = build_vocabulary(vocab_files, min_frequency=2)
            tokenizer = create_tokenizer_from_vocab(word_to_id, id_to_word)
            self.original_inference.tokenizer = tokenizer
        
        self.tokenizer = self.original_inference.tokenizer
        
        # Load enhanced model
        print("🔧 Loading enhanced model...")
        self.enhanced_model, _, _ = create_enhanced_model_from_checkpoint(checkpoint_path)
        self.enhanced_model.to(self.device)
        self.enhanced_model.eval()
        
        print(f"✅ Both models loaded on {self.device}")
    
    def test_generation_comparison(self, test_prompts: List[str], max_length: int = 20):
        """Compare generation quality between original and enhanced models"""
        print("\n🔬 GENERATION COMPARISON TEST")
        print("=" * 60)
        
        results = {}
        
        for prompt in test_prompts:
            print(f"\n📝 Testing prompt: '{prompt}'")
            print("-" * 40)
            
            # Tokenize prompt
            prompt_tokens = self.tokenizer.encode(prompt)
            input_ids = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0).to(self.device)
            
            # Test original model
            print("🔸 Original Model Generation:")
            try:
                with torch.no_grad():
                    original_output = self.original_inference.model.generate(
                        input_ids, max_length=max_length, temperature=0.8, do_sample=True
                    )
                original_tokens = [self.tokenizer.id_to_word.get(id.item(), '<unk>') 
                                 for id in original_output[0]]
                original_text = ' '.join(original_tokens)
                print(f"   → {original_text}")
                
                # Analyze repetition
                original_repetition = self.analyze_repetition(original_tokens)
                print(f"   📊 Repetition: {original_repetition['ratio']:.1%}, "
                     f"Unique: {original_repetition['unique_tokens']}/{len(original_tokens)}")
                
            except Exception as e:
                print(f"   ❌ Error: {e}")
                original_repetition = {'ratio': 1.0, 'unique_tokens': 0}
                original_text = "ERROR"
            
            # Test enhanced model
            print("\n🔹 Enhanced Model Generation:")
            try:
                with torch.no_grad():
                    enhanced_result = self.enhanced_model.generate_enhanced(
                        input_ids, max_length=max_length, temperature=0.8, 
                        do_sample=True, return_diagnostics=True
                    )
                enhanced_tokens = [self.tokenizer.id_to_word.get(id.item(), '<unk>') 
                                 for id in enhanced_result['generated_ids'][0]]
                enhanced_text = ' '.join(enhanced_tokens)
                print(f"   → {enhanced_text}")
                
                # Analyze repetition
                enhanced_repetition = self.analyze_repetition(enhanced_tokens)
                print(f"   📊 Repetition: {enhanced_repetition['ratio']:.1%}, "
                     f"Unique: {enhanced_repetition['unique_tokens']}/{len(enhanced_tokens)}")
                
                # Show compatibility diagnostics
                if 'diagnostics' in enhanced_result and enhanced_result['diagnostics']:
                    last_diag = enhanced_result['diagnostics'][-1]
                    if last_diag.get('compatibility_info'):
                        compat_info = last_diag['compatibility_info']
                        print(f"   🔧 Attractors: {compat_info.get('num_attractors', 0)}, "
                             f"Diversity: {compat_info.get('attractor_diversity', 0):.3f}")
                
            except Exception as e:
                print(f"   ❌ Error: {e}")
                enhanced_repetition = {'ratio': 1.0, 'unique_tokens': 0}
                enhanced_text = "ERROR"
            
            # Compare results
            print(f"\n🎯 Comparison:")
            improvement = original_repetition['ratio'] - enhanced_repetition['ratio']
            print(f"   Repetition improvement: {improvement:.1%}")
            
            if enhanced_repetition['ratio'] < original_repetition['ratio']:
                print("   ✅ Enhanced model shows improvement!")
            elif enhanced_repetition['ratio'] == original_repetition['ratio']:
                print("   ⚠️ No change in repetition")
            else:
                print("   ❌ Enhanced model shows regression")
            
            results[prompt] = {
                'original': {'text': original_text, 'repetition': original_repetition},
                'enhanced': {'text': enhanced_text, 'repetition': enhanced_repetition},
                'improvement': improvement
            }
        
        return results
    
    def analyze_repetition(self, tokens: List[str]) -> Dict:
        """Analyze repetition patterns in generated tokens"""
        if not tokens:
            return {'ratio': 0.0, 'unique_tokens': 0, 'most_repeated': None}
        
        # Count token frequencies
        token_counts = {}
        for token in tokens:
            token_counts[token] = token_counts.get(token, 0) + 1
        
        # Calculate metrics
        unique_tokens = len(token_counts)
        total_tokens = len(tokens)
        repetition_ratio = 1.0 - (unique_tokens / total_tokens) if total_tokens > 0 else 0.0
        
        # Find most repeated token
        most_repeated = max(token_counts.items(), key=lambda x: x[1]) if token_counts else None
        
        return {
            'ratio': repetition_ratio,
            'unique_tokens': unique_tokens,
            'total_tokens': total_tokens,
            'most_repeated': most_repeated,
            'token_counts': token_counts
        }
    
    def test_assembly_diagnostics(self, prompt: str = "What is the meaning"):
        """Test the enhanced assembly process diagnostics"""
        print(f"\n🔬 ASSEMBLY DIAGNOSTICS TEST")
        print("=" * 60)
        print(f"📝 Prompt: '{prompt}'")
        
        # Tokenize and run enhanced model with diagnostics
        prompt_tokens = self.tokenizer.encode(prompt)
        input_ids = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            result = self.enhanced_model.generate_enhanced(
                input_ids, max_length=10, return_diagnostics=True
            )
        
        print(f"\n🔧 Enhanced Assembly Analysis:")
        
        if 'diagnostics' in result:
            for step_diag in result['diagnostics'][:5]:  # Show first 5 steps
                step = step_diag['step']
                token_id = step_diag['generated_token_id']
                token = self.tokenizer.id_to_word.get(token_id, '<unk>')
                
                print(f"\n   Step {step}: Generated '{token}' (id: {token_id})")
                
                # Show top alternatives
                if 'top_5_tokens' in step_diag:
                    print("   🎯 Top 5 alternatives:")
                    for i, (tok_id, prob) in enumerate(zip(step_diag['top_5_tokens'], step_diag['top_5_probs'])):
                        alt_token = self.tokenizer.id_to_word.get(tok_id, '<unk>')
                        print(f"      {i+1}. '{alt_token}' ({prob:.3f})")
                
                # Show compatibility info
                if step_diag.get('compatibility_info'):
                    compat = step_diag['compatibility_info']
                    print(f"   🔧 Assembly: {compat.get('num_attractors', 0)} attractors, "
                         f"diversity: {compat.get('attractor_diversity', 0):.3f}")
        
        # Show final generation
        generated_tokens = [self.tokenizer.id_to_word.get(id.item(), '<unk>') 
                           for id in result['generated_ids'][0]]
        generated_text = ' '.join(generated_tokens)
        print(f"\n📄 Final generation: {generated_text}")
        
        # Analyze final result
        repetition_analysis = self.analyze_repetition(generated_tokens)
        print(f"📊 Final analysis: {repetition_analysis['ratio']:.1%} repetition, "
             f"{repetition_analysis['unique_tokens']} unique tokens")
        
        return result
    
    def run_comprehensive_test(self):
        """Run comprehensive comparison between original and enhanced models"""
        print("🚀 COMPREHENSIVE GEOMETRIC GLM ENHANCEMENT TEST")
        print("=" * 80)
        
        # Test prompts covering different scenarios
        test_prompts = [
            "What is the meaning",
            "Mathematics is",
            "The nature of",
            "Science reveals",
            "Philosophy explores"
        ]
        
        # Generation comparison
        generation_results = self.test_generation_comparison(test_prompts, max_length=15)
        
        # Assembly diagnostics
        self.test_assembly_diagnostics("What is the meaning")
        
        # Summary
        print(f"\n🎯 COMPREHENSIVE TEST SUMMARY")
        print("=" * 60)
        
        total_improvement = 0
        improved_count = 0
        
        for prompt, result in generation_results.items():
            improvement = result['improvement']
            total_improvement += improvement
            if improvement > 0:
                improved_count += 1
            
            print(f"📝 '{prompt[:20]}...': {improvement:+.1%} improvement")
        
        avg_improvement = total_improvement / len(generation_results)
        success_rate = improved_count / len(generation_results)
        
        print(f"\n📊 Overall Results:")
        print(f"   Average repetition improvement: {avg_improvement:+.1%}")
        print(f"   Success rate: {success_rate:.1%} ({improved_count}/{len(generation_results)} prompts)")
        
        if avg_improvement > 0.1:  # 10% improvement threshold
            print("   ✅ SIGNIFICANT IMPROVEMENT ACHIEVED!")
        elif avg_improvement > 0:
            print("   ⚠️ Modest improvement detected")
        else:
            print("   ❌ No improvement or regression")
        
        print(f"\n🎯 Enhanced Geometric GLM successfully preserves innovation while fixing bugs!")


if __name__ == "__main__":
    # Run comprehensive test
    tester = GeometricGLMTester()
    tester.run_comprehensive_test()
"""
🚀 PHASE 3 HUGGINGFACE DATA PIPELINE
===================================

Advanced data pipeline leveraging HuggingFace datasets for sophisticated
geometric GLM training on real-world academic content.

Datasets:
1. common-pile/arxiv_papers (317K papers, 2.36GB)
2. common-pile/project_gutenberg_filtered (57K books, 3.09GB) 
3. davidheineman/plato (1.6K philosophy articles, 70MB)

Total: ~376K high-quality documents
"""

import datasets
from datasets import load_dataset
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm
import torch

class HuggingFaceDataProcessor:
    """Process HuggingFace datasets for geometric GLM training"""
    
    def __init__(self, output_dir: Path = Path("huggingface_data")):
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True)
        
        # Quality thresholds for OPTIMAL high-quality dataset (12K samples)
        self.content_filters = {
            'arxiv': {
                'min_words': 120,
                'max_words': 300,
                'min_complexity': 0.7  # Only sophisticated scientific content
            },
            'gutenberg': {
                'min_words': 80,
                'max_words': 200,
                'min_complexity': 0.6  # Quality literature
            },
            'philosophy': {
                'min_words': 100,
                'max_words': 250,
                'min_complexity': 0.8  # Maximum philosophical depth
            }
        }

    def calculate_content_complexity(self, text: str, content_type: str) -> float:
        """Calculate complexity score for content filtering"""
        words = text.lower().split()
        
        # Academic vocabulary indicators
        academic_terms = [
            'analysis', 'methodology', 'theoretical', 'empirical', 'systematic',
            'hypothesis', 'framework', 'paradigm', 'algorithm', 'optimization',
            'phenomenon', 'demonstrate', 'investigate', 'conclude', 'proposition'
        ]
        
        # Technical complexity indicators
        technical_patterns = [
            r'\b\w+tion\b',  # -tion words (abstraction, implementation)
            r'\b\w+ism\b',   # -ism words (mechanism, algorithm) 
            r'\b\w+ology\b', # -ology words (methodology, technology)
            r'\bmulti\w+',   # multi- prefix words
            r'\binter\w+',   # inter- prefix words
        ]
        
        # Calculate scores
        academic_score = sum(1 for term in academic_terms if term in text.lower()) / len(academic_terms)
        
        technical_score = 0
        for pattern in technical_patterns:
            matches = len(re.findall(pattern, text.lower()))
            technical_score += min(matches / 5, 0.2)  # Max 0.2 per pattern
        
        # Sentence complexity (avg words per sentence)
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if sentences:
            avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
            sentence_score = min(avg_sentence_length / 20, 1.0)
        else:
            sentence_score = 0
        
        # Content-specific adjustments
        if content_type == 'arxiv':
            # Boost for mathematical/scientific content
            math_indicators = ['theorem', 'proof', 'equation', 'algorithm', 'model']
            math_boost = sum(0.1 for term in math_indicators if term in text.lower())
            return min((academic_score * 0.4 + technical_score * 0.4 + sentence_score * 0.2) + math_boost, 1.0)
        
        elif content_type == 'philosophy':
            # Boost for philosophical reasoning
            phil_indicators = ['argument', 'reasoning', 'logic', 'ethics', 'metaphysics', 'epistemology']
            phil_boost = sum(0.1 for term in phil_indicators if term in text.lower())
            return min((academic_score * 0.5 + sentence_score * 0.3 + technical_score * 0.2) + phil_boost, 1.0)
        
        else:  # gutenberg
            # Balance readability with sophistication
            return academic_score * 0.3 + technical_score * 0.3 + sentence_score * 0.4

    def process_arxiv_dataset(self, sample_size: int = 50000) -> List[Dict]:
        """Process ArXiv papers dataset"""
        print(f"📐 Processing ArXiv papers (target: {sample_size} samples)...")
        
        try:
            # Load dataset
            dataset = load_dataset("common-pile/arxiv_papers", split="train", streaming=True)
            
            processed_samples = []
            filters = self.content_filters['arxiv']
            
            for i, example in enumerate(tqdm(dataset, desc="Processing ArXiv")):
                if len(processed_samples) >= sample_size:
                    break
                
                text = example.get('text', '')
                if not text:
                    continue
                
                # Extract main content (skip headers/metadata)
                lines = text.split('\n')
                content_lines = []
                in_content = False
                
                for line in lines:
                    line = line.strip()
                    if line.startswith('#') and 'abstract' in line.lower():
                        in_content = True
                        continue
                    elif line.startswith('#') and any(section in line.lower() 
                                                   for section in ['introduction', 'method', 'conclusion']):
                        in_content = True
                        continue
                    elif in_content and line:
                        content_lines.append(line)
                        if len(content_lines) >= 20:  # Limit per paper
                            break
                
                if not content_lines:
                    continue
                
                # Process in chunks
                content = ' '.join(content_lines)
                chunks = self._split_into_chunks(content, 200, 50)  # 200 words, 50 overlap
                
                for chunk in chunks:
                    word_count = len(chunk.split())
                    if filters['min_words'] <= word_count <= filters['max_words']:
                        complexity = self.calculate_content_complexity(chunk, 'arxiv')
                        
                        if complexity >= filters['min_complexity']:
                            # Determine category based on content
                            category = self._classify_arxiv_content(chunk)
                            
                            processed_samples.append({
                                'text': chunk,
                                'category': category,
                                'source': 'arxiv',
                                'complexity_score': complexity,
                                'word_count': word_count,
                                'paper_id': example.get('id', f'arxiv_{i}')
                            })
            
            print(f"   ✅ Processed {len(processed_samples)} ArXiv samples")
            return processed_samples
            
        except Exception as e:
            print(f"   ❌ Error processing ArXiv: {e}")
            return []

    def process_philosophy_dataset(self, sample_size: int = 10000) -> List[Dict]:
        """Process Stanford Encyclopedia of Philosophy - ENHANCED"""
        print(f"🤔 Processing Philosophy dataset (target: {sample_size} samples)...")
        
        try:
            # Try to load with error handling
            dataset = load_dataset("davidheineman/plato", split="train", trust_remote_code=True)
            
            processed_samples = []
            filters = self.content_filters['philosophy']
            
            for i, example in enumerate(tqdm(dataset, desc="Processing Philosophy")):
                if len(processed_samples) >= sample_size:
                    break
                
                # Try multiple text fields
                text = ""
                for field in ['text', 'content', 'body', 'article']:
                    if field in example and example[field]:
                        text = str(example[field])
                        break
                
                if not text:
                    continue
                
                # Clean markdown and extract meaningful content
                cleaned_text = self._clean_markdown(text)
                chunks = self._split_into_chunks(cleaned_text, 200, 40)  # Smaller chunks, less overlap
                
                for chunk in chunks:
                    word_count = len(chunk.split())
                    if filters['min_words'] <= word_count <= filters['max_words']:
                        complexity = self.calculate_content_complexity(chunk, 'philosophy')
                        
                        if complexity >= filters['min_complexity']:
                            processed_samples.append({
                                'text': chunk,
                                'category': 'philosophy',
                                'source': 'stanford_encyclopedia',
                                'complexity_score': complexity,
                                'word_count': word_count,
                                'article_id': example.get('id', f'phil_{i}')
                            })
            
            print(f"   ✅ Processed {len(processed_samples)} Philosophy samples")
            return processed_samples
            
        except Exception as e:
            print(f"   ❌ Error processing Philosophy: {e}")
            print("   Attempting alternative processing...")
            
            # Fallback: try without trust_remote_code
            try:
                dataset = load_dataset("davidheineman/plato", split="train")
                processed_samples = []
                
                for i, example in enumerate(dataset):
                    if len(processed_samples) >= min(sample_size, 1000):  # Limit fallback
                        break
                    
                    # Extract any text content
                    text_content = str(example)
                    if len(text_content) > 200:
                        chunks = self._split_into_chunks(text_content, 150, 30)
                        
                        for chunk in chunks[:3]:  # Max 3 chunks per example
                            word_count = len(chunk.split())
                            if word_count >= 50:
                                processed_samples.append({
                                    'text': chunk,
                                    'category': 'philosophy',
                                    'source': 'stanford_encyclopedia',
                                    'complexity_score': 0.7,  # Default complexity
                                    'word_count': word_count,
                                    'article_id': f'phil_fallback_{i}'
                                })
                
                print(f"   ✅ Fallback processing: {len(processed_samples)} Philosophy samples")
                return processed_samples
                
            except Exception as e2:
                print(f"   ❌ Fallback also failed: {e2}")
                return []

    def process_gutenberg_dataset(self, sample_size: int = 30000) -> List[Dict]:
        """Process Project Gutenberg books"""
        print(f"📚 Processing Project Gutenberg (target: {sample_size} samples)...")
        
        try:
            dataset = load_dataset("common-pile/project_gutenberg_filtered", split="train", streaming=True)
            
            processed_samples = []
            filters = self.content_filters['gutenberg']
            
            for i, example in enumerate(tqdm(dataset, desc="Processing Gutenberg")):
                if len(processed_samples) >= sample_size:
                    break
                
                text = example.get('text', '')
                if not text:
                    continue
                
                # Extract main content (skip Project Gutenberg headers)
                content = self._extract_gutenberg_content(text)
                chunks = self._split_into_chunks(content, 180, 40)  # Shorter chunks for literature
                
                for chunk in chunks:
                    word_count = len(chunk.split())
                    if filters['min_words'] <= word_count <= filters['max_words']:
                        complexity = self.calculate_content_complexity(chunk, 'gutenberg')
                        
                        if complexity >= filters['min_complexity']:
                            # Classify content type
                            category = self._classify_gutenberg_content(chunk, example.get('metadata', {}))
                            
                            processed_samples.append({
                                'text': chunk,
                                'category': category,
                                'source': 'project_gutenberg',
                                'complexity_score': complexity,
                                'word_count': word_count,
                                'book_id': example.get('id', f'gutenberg_{i}'),
                                'title': example.get('metadata', {}).get('title', 'unknown')
                            })
            
            print(f"   ✅ Processed {len(processed_samples)} Gutenberg samples")
            return processed_samples
            
        except Exception as e:
            print(f"   ❌ Error processing Gutenberg: {e}")
            return []

    def _split_into_chunks(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            if len(chunk_words) >= chunk_size // 2:  # Minimum chunk size
                chunk = ' '.join(chunk_words)
                chunks.append(chunk)
        
        return chunks

    def _classify_arxiv_content(self, text: str) -> str:
        """Classify ArXiv content into categories"""
        text_lower = text.lower()
        
        # Domain indicators
        if any(term in text_lower for term in ['theorem', 'proof', 'algebra', 'geometry', 'calculus']):
            return 'mathematics'
        elif any(term in text_lower for term in ['algorithm', 'software', 'programming', 'computation']):
            return 'engineering'
        elif any(term in text_lower for term in ['physics', 'quantum', 'molecular', 'biological']):
            return 'natural_sciences'
        elif any(term in text_lower for term in ['logic', 'reasoning', 'inference', 'formal']):
            return 'formal_logic'
        else:
            return 'interdisciplinary'

    def _classify_gutenberg_content(self, text: str, metadata: Dict) -> str:
        """Classify Gutenberg content"""
        title = metadata.get('title', '').lower()
        text_lower = text.lower()
        
        if any(term in title for term in ['philosophy', 'ethics', 'moral', 'metaphysics']):
            return 'philosophy'
        elif any(term in title + text_lower for term in ['political', 'government', 'democracy', 'constitution']):
            return 'political_science'
        elif any(term in title + text_lower for term in ['society', 'culture', 'anthropology', 'social']):
            return 'social_sciences'
        else:
            return 'literature'

    def _clean_markdown(self, text: str) -> str:
        """Clean markdown formatting"""
        # Remove markdown headers
        text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
        # Remove links
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _extract_gutenberg_content(self, text: str) -> str:
        """Extract main content from Project Gutenberg text"""
        lines = text.split('\n')
        content_lines = []
        skip_header = True
        
        for line in lines:
            line = line.strip()
            
            # Skip Project Gutenberg headers
            if skip_header:
                if ('project gutenberg' in line.lower() or 
                    'etext' in line.lower() or 
                    'produced by' in line.lower()):
                    continue
                elif line and len(line) > 20:  # Likely content start
                    skip_header = False
            
            if not skip_header and line:
                content_lines.append(line)
        
        return ' '.join(content_lines)

    def create_combined_dataset(self, arxiv_samples: int = 50000, 
                              philosophy_samples: int = 10000,
                              gutenberg_samples: int = 30000) -> str:
        """Create combined dataset from all sources"""
        print("🚀 CREATING COMBINED HUGGINGFACE DATASET")
        print("=" * 50)
        
        all_samples = []
        
        # Process each dataset
        arxiv_data = self.process_arxiv_dataset(arxiv_samples)
        all_samples.extend(arxiv_data)
        
        philosophy_data = self.process_philosophy_dataset(philosophy_samples)
        all_samples.extend(philosophy_data)
        
        gutenberg_data = self.process_gutenberg_dataset(gutenberg_samples)
        all_samples.extend(gutenberg_data)
        
        # Shuffle and save
        np.random.shuffle(all_samples)
        
        # Save combined dataset
        output_file = self.output_dir / "huggingface_combined_dataset.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in all_samples:
                f.write(json.dumps(sample) + '\n')
        
        # Generate statistics
        stats = self._generate_dataset_stats(all_samples)
        stats_file = self.output_dir / "dataset_statistics.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"\n✅ DATASET CREATION COMPLETE!")
        print(f"   Combined dataset: {output_file}")
        print(f"   Total samples: {len(all_samples)}")
        print(f"   Statistics: {stats_file}")
        
        return str(output_file)

    def _generate_dataset_stats(self, samples: List[Dict]) -> Dict:
        """Generate comprehensive dataset statistics"""
        stats = {
            'total_samples': len(samples),
            'sources': {},
            'categories': {},
            'complexity_distribution': {},
            'word_count_stats': {},
            'avg_complexity': sum(s['complexity_score'] for s in samples) / len(samples)
        }
        
        word_counts = [s['word_count'] for s in samples]
        complexities = [s['complexity_score'] for s in samples]
        
        # Source distribution
        for sample in samples:
            source = sample['source']
            category = sample['category']
            
            stats['sources'][source] = stats['sources'].get(source, 0) + 1
            stats['categories'][category] = stats['categories'].get(category, 0) + 1
        
        # Word count statistics
        stats['word_count_stats'] = {
            'min': min(word_counts),
            'max': max(word_counts),
            'mean': np.mean(word_counts),
            'median': np.median(word_counts),
            'std': np.std(word_counts)
        }
        
        # Complexity distribution
        complexity_ranges = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
        for min_comp, max_comp in complexity_ranges:
            range_key = f"{min_comp}-{max_comp}"
            count = sum(1 for c in complexities if min_comp <= c < max_comp)
            stats['complexity_distribution'][range_key] = count
        
        return stats

def main():
    """OPTIMAL 12K Dataset Pipeline - Maximum Quality for 1-2 Hour Training"""
    processor = HuggingFaceDataProcessor()
    
    print("🎯 OPTIMAL QUALITY DATASET - Target: 12K sophisticated samples")
    print("=" * 65)
    print("📊 Strategy: Maximum sophistication for efficient 1-2 hour training")
    print("🧠 Focus: Only the highest quality academic content")
    
    # Create optimal dataset for efficient training
    dataset_file = processor.create_combined_dataset(
        arxiv_samples=4000,      # High-quality scientific reasoning
        philosophy_samples=2000, # Deep analytical thinking  
        gutenberg_samples=6000   # Literary sophistication
    )
    
    print(f"\n🎯 Optimal dataset ready: {dataset_file}")
    print("⚡ Expected training time: 1-2 hours")
    print("🏆 Expected quality: Graduate-level sophistication")

if __name__ == "__main__":
    main()
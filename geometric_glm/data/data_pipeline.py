"""
Geometric GLM Data Pipeline
Unified data processing system for training and evaluation.
"""

import json
import os
import re
import random
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset, DataLoader


@dataclass
class TrainingExample:
    """Unified training example format"""
    text: str
    source: str
    category: str
    metadata: Optional[Dict] = None


class GeometricDataset(Dataset):
    """PyTorch dataset for Geometric Language Model"""
    
    def __init__(self, examples: List[TrainingExample], tokenizer: Dict, max_length: int = 256):
        self.examples = examples
        self.word_to_id = tokenizer['word_to_id']
        self.max_length = max_length
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Tokenize text
        tokens = self._tokenize(example.text)
        
        # Convert to IDs and pad/truncate
        token_ids = self._tokens_to_ids(tokens)
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'source': example.source,
            'category': example.category
        }
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return text.split()
    
    def _tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """Convert tokens to IDs with padding/truncation"""
        # Add special tokens
        token_ids = [self.word_to_id.get('<BOS>', 0)]
        
        # Convert tokens
        for token in tokens[:self.max_length-2]:  # Leave room for BOS/EOS
            token_ids.append(self.word_to_id.get(token, self.word_to_id.get('<UNK>', 1)))
        
        # Add EOS
        token_ids.append(self.word_to_id.get('<EOS>', 2))
        
        # Pad to max_length
        while len(token_ids) < self.max_length:
            token_ids.append(self.word_to_id.get('<PAD>', 0))
        
        return token_ids


class DataProcessor:
    """Process and prepare data for training"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        
    def load_huggingface_data(self, file_path: str) -> List[TrainingExample]:
        """Load the HuggingFace combined dataset"""
        examples = []
        
        if not os.path.exists(file_path):
            print(f"⚠️  Data file not found: {file_path}")
            return examples
        
        print(f"📖 Loading data from {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    
                    example = TrainingExample(
                        text=data.get('text', ''),
                        source=data.get('source', 'unknown'),
                        category=data.get('category', 'general'),
                        metadata=data.get('metadata', {})
                    )
                    
                    examples.append(example)
                    
                    if line_num % 1000 == 0:
                        print(f"  Loaded {line_num} examples...")
                        
                except json.JSONDecodeError:
                    continue
        
        print(f"✅ Loaded {len(examples)} examples")
        return examples
    
    def build_tokenizer(self, examples: List[TrainingExample], vocab_size: int = 50000) -> Dict:
        """Build tokenizer from examples"""
        print(f"🔧 Building tokenizer with {vocab_size} vocabulary...")
        
        # Count word frequencies
        word_freq = {}
        
        for example in examples:
            words = self._tokenize(example.text)
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Create vocabulary
        special_tokens = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        vocab_words = special_tokens + [word for word, freq in sorted_words[:vocab_size-len(special_tokens)]]
        
        word_to_id = {word: idx for idx, word in enumerate(vocab_words)}
        id_to_word = {idx: word for word, idx in word_to_id.items()}
        
        tokenizer = {
            'word_to_id': word_to_id,
            'id_to_word': id_to_word,
            'vocab_size': len(vocab_words)
        }
        
        print(f"✅ Tokenizer built with {len(vocab_words)} tokens")
        return tokenizer
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return text.split()
    
    def create_train_splits(self, examples: List[TrainingExample], 
                           train_ratio: float = 0.8, val_ratio: float = 0.1) -> Tuple[List, List, List]:
        """Split examples into train/val/test sets"""
        random.shuffle(examples)
        
        total = len(examples)
        train_end = int(total * train_ratio)
        val_end = int(total * (train_ratio + val_ratio))
        
        train_examples = examples[:train_end]
        val_examples = examples[train_end:val_end]
        test_examples = examples[val_end:]
        
        print(f"📊 Data splits:")
        print(f"  Train: {len(train_examples)} examples")
        print(f"  Validation: {len(val_examples)} examples") 
        print(f"  Test: {len(test_examples)} examples")
        
        return train_examples, val_examples, test_examples
    
    def create_data_loaders(self, train_examples: List[TrainingExample], 
                           val_examples: List[TrainingExample], 
                           tokenizer: Dict, batch_size: int = 8, 
                           max_length: int = 256) -> Tuple[DataLoader, DataLoader]:
        """Create PyTorch data loaders"""
        
        train_dataset = GeometricDataset(train_examples, tokenizer, max_length)
        val_dataset = GeometricDataset(val_examples, tokenizer, max_length)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 for Windows compatibility
            pin_memory=torch.cuda.is_available()
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )
        
        return train_loader, val_loader
    
    def save_processed_data(self, train_examples: List[TrainingExample],
                           val_examples: List[TrainingExample], 
                           test_examples: List[TrainingExample],
                           tokenizer: Dict, output_dir: str = "processed_data"):
        """Save processed data and tokenizer"""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save examples as JSONL
        splits = {
            'train': train_examples,
            'val': val_examples, 
            'test': test_examples
        }
        
        for split_name, examples in splits.items():
            file_path = output_path / f"{split_name}.jsonl"
            with open(file_path, 'w', encoding='utf-8') as f:
                for example in examples:
                    data = {
                        'text': example.text,
                        'source': example.source,
                        'category': example.category,
                        'metadata': example.metadata
                    }
                    f.write(json.dumps(data) + '\n')
            print(f"💾 Saved {len(examples)} {split_name} examples to {file_path}")
        
        # Save tokenizer
        tokenizer_path = output_path / "tokenizer.json"
        with open(tokenizer_path, 'w', encoding='utf-8') as f:
            json.dump(tokenizer, f, indent=2)
        print(f"💾 Saved tokenizer to {tokenizer_path}")
        
        # Save statistics
        stats = {
            'total_examples': len(train_examples) + len(val_examples) + len(test_examples),
            'train_examples': len(train_examples),
            'val_examples': len(val_examples),
            'test_examples': len(test_examples),
            'vocab_size': tokenizer['vocab_size'],
            'sources': list(set(ex.source for ex in train_examples + val_examples + test_examples)),
            'categories': list(set(ex.category for ex in train_examples + val_examples + test_examples))
        }
        
        stats_path = output_path / "dataset_stats.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)
        print(f"📊 Saved dataset statistics to {stats_path}")


def prepare_training_data(data_file: str = "data/huggingface_data/huggingface_combined_dataset.jsonl",
                         output_dir: str = "data/processed",
                         vocab_size: int = 50000,
                         train_ratio: float = 0.8,
                         val_ratio: float = 0.1) -> Dict:
    """
    Complete data preparation pipeline
    
    Returns:
        Dictionary with paths to processed data
    """
    processor = DataProcessor()
    
    # Load raw data
    examples = processor.load_huggingface_data(data_file)
    if not examples:
        raise ValueError("No training examples found")
    
    # Build tokenizer
    tokenizer = processor.build_tokenizer(examples, vocab_size)
    
    # Create splits
    train_examples, val_examples, test_examples = processor.create_train_splits(
        examples, train_ratio, val_ratio
    )
    
    # Save processed data
    processor.save_processed_data(
        train_examples, val_examples, test_examples, tokenizer, output_dir
    )
    
    return {
        'output_dir': output_dir,
        'tokenizer_path': f"{output_dir}/tokenizer.json",
        'train_path': f"{output_dir}/train.jsonl",
        'val_path': f"{output_dir}/val.jsonl", 
        'test_path': f"{output_dir}/test.jsonl",
        'stats_path': f"{output_dir}/dataset_stats.json"
    }


if __name__ == "__main__":
    # Test data pipeline
    print("🧪 Testing Geometric GLM Data Pipeline")
    
    try:
        result = prepare_training_data()
        print(f"✅ Data preparation completed!")
        print(f"📁 Output directory: {result['output_dir']}")
        
    except Exception as e:
        print(f"❌ Data preparation failed: {e}")
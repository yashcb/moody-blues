"""
Data pipeline for Geometric Language Model.
Handles vocabulary building and tokenization.
"""

import json
import re
from collections import Counter
from typing import List, Dict, Tuple, Optional
import torch

def build_vocabulary(
    data_files: List[str],
    min_frequency: int = 2,
    max_vocab_size: Optional[int] = None,
    special_tokens: Optional[List[str]] = None
) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """
    Build vocabulary from text data files.
    
    Args:
        data_files: List of JSONL file paths
        min_frequency: Minimum token frequency for inclusion
        max_vocab_size: Maximum vocabulary size
        special_tokens: Additional special tokens to include
        
    Returns:
        Tuple of (vocabulary_list, word_to_id, id_to_word)
    """
    print(f"🔤 Building vocabulary from {len(data_files)} files...")
    
    # Default special tokens
    if special_tokens is None:
        special_tokens = ['<pad>', '<unk>', '<start>', '<end>']
    
    # Count all tokens
    token_counter = Counter()
    
    for file_path in data_files:
        print(f"📖 Processing {file_path}...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f):
                    if line_num % 10000 == 0:
                        print(f"   Processed {line_num:,} lines...")
                    
                    try:
                        data = json.loads(line.strip())
                        text = data.get('text', '')
                        tokens = tokenize_text(text)
                        token_counter.update(tokens)
                    except json.JSONDecodeError:
                        continue
        except FileNotFoundError:
            print(f"⚠️  File not found: {file_path}")
            continue
    
    print(f"✅ Found {len(token_counter):,} unique tokens")
    
    # Filter tokens by frequency
    filtered_tokens = [
        token for token, count in token_counter.items() 
        if count >= min_frequency
    ]
    
    print(f"✅ {len(filtered_tokens):,} tokens after frequency filtering (min_freq={min_frequency})")
    
    # Sort by frequency (most common first)
    filtered_tokens.sort(key=lambda x: token_counter[x], reverse=True)
    
    # Apply max vocabulary size
    if max_vocab_size:
        filtered_tokens = filtered_tokens[:max_vocab_size - len(special_tokens)]
    
    # Build vocabulary with special tokens first
    vocabulary = special_tokens + filtered_tokens
    
    # Create mappings
    word_to_id = {word: idx for idx, word in enumerate(vocabulary)}
    id_to_word = {idx: word for idx, word in enumerate(vocabulary)}
    
    print(f"🎯 Final vocabulary size: {len(vocabulary):,} tokens")
    
    return vocabulary, word_to_id, id_to_word

def tokenize_text(text: str) -> List[str]:
    """
    Tokenize text preserving mathematical symbols and logical operators.
    
    Args:
        text: Input text to tokenize
        
    Returns:
        List of tokens
    """
    # Preserve mathematical and logical symbols
    text = text.lower()
    
    # Split on whitespace and punctuation, but preserve special symbols
    pattern = r'\w+|[^\w\s]'
    tokens = re.findall(pattern, text)
    
    # Filter out empty tokens
    tokens = [token for token in tokens if token.strip()]
    
    return tokens

def create_tokenizer_from_vocab(word_to_id: Dict[str, int], id_to_word: Dict[int, str]):
    """Create a tokenizer object from vocabulary mappings."""
    
    class SimpleTokenizer:
        def __init__(self, word_to_id, id_to_word):
            self.word_to_id = word_to_id
            self.id_to_word = id_to_word
            self.vocab_size = len(word_to_id)
            self.pad_token_id = word_to_id.get('<pad>', 0)
            self.unk_token_id = word_to_id.get('<unk>', 1)
            
        def encode(self, text: str) -> List[int]:
            """Encode text to token IDs."""
            tokens = tokenize_text(text)
            return [self.word_to_id.get(token, self.unk_token_id) for token in tokens]
            
        def decode(self, token_ids: List[int]) -> str:
            """Decode token IDs to text."""
            tokens = [self.id_to_word.get(token_id, '<unk>') for token_id in token_ids]
            return ' '.join(tokens)
    
    return SimpleTokenizer(word_to_id, id_to_word)
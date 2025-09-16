# API Reference - Geometric Language Model

## Overview

This document provides comprehensive API documentation for the Geometric Language Model (GLM) package.

## Installation

```bash
pip install torch numpy matplotlib
# Clone repository and install requirements
pip install -r requirements.txt
```

## Core Classes

### GeometricInference

The main class for model inference and text generation.

```python
from geometric_glm import GeometricInference
```

#### Constructor

```python
GeometricInference(model_path: str, device: str = None, config: dict = None)
```

**Parameters**:

- `model_path` (str): Path to the trained model checkpoint (.pth file)
- `device` (str, optional): Device to run inference on ('cuda', 'cpu', or None for auto)
- `config` (dict, optional): Configuration overrides for inference

**Example**:

```python
# Basic usage
inference = GeometricInference("checkpoints/geometric_glm_model.pth")

# With custom device
inference = GeometricInference(
    "checkpoints/geometric_glm_model.pth",
    device="cuda:0"
)

# With custom config
config = {"temperature": 0.9, "max_length": 150}
inference = GeometricInference(
    "checkpoints/geometric_glm_model.pth",
    config=config
)
```

#### Methods

##### generate()

Generate text from a prompt using the trained model.

```python
generate(
    prompt: str,
    max_length: int = 100,
    temperature: float = 0.8,
    do_sample: bool = True,
    return_metrics: bool = True
) -> Union[str, Tuple[str, dict]]
```

**Parameters**:

- `prompt` (str): Input text to continue/complete
- `max_length` (int): Maximum number of tokens to generate
- `temperature` (float): Sampling temperature (0.1-2.0)
- `do_sample` (bool): Whether to use sampling vs greedy decoding
- `return_metrics` (bool): Whether to return performance metrics

**Returns**:

- `str`: Generated text (if return_metrics=False)
- `Tuple[str, dict]`: Generated text and metrics (if return_metrics=True)

**Example**:

```python
# Simple generation
text = inference.generate("The nature of reality")

# With custom parameters
text, metrics = inference.generate(
    "Mathematical proof shows",
    max_length=150,
    temperature=0.7,
    return_metrics=True
)
print(f"Generated: {text}")
print(f"Time: {metrics['generation_time']:.2f}s")
print(f"Tokens/sec: {metrics['tokens_per_second']:.1f}")
```

##### get_model_info()

Get information about the loaded model.

```python
get_model_info() -> dict
```

**Returns**:

- `dict`: Model information including parameters, vocabulary size, architecture details

**Example**:

```python
info = inference.get_model_info()
print(f"Parameters: {info['total_parameters']:,}")
print(f"Vocabulary: {info['vocab_size']:,}")
print(f"Architecture: {info['architecture']}")
```

##### analyze_geometric_features()

Analyze the geometric properties of input text.

```python
analyze_geometric_features(text: str) -> dict
```

**Parameters**:

- `text` (str): Input text to analyze

**Returns**:

- `dict`: Geometric analysis including spatial relationships, connection patterns

**Example**:

```python
analysis = inference.analyze_geometric_features("quantum mechanics principles")
print(f"Geometric relationships: {analysis['spatial_relationships']}")
print(f"Connection strength: {analysis['avg_binding_strength']}")
```

### GeometricLanguageModel

The core model architecture class.

```python
from geometric_glm.models import GeometricLanguageModel
```

#### Constructor

```python
GeometricLanguageModel(
    vocab_size: int,
    geometric_dim: int = 128,
    connection_points: int = 16,
    max_length: int = 256
)
```

**Parameters**:

- `vocab_size` (int): Size of the vocabulary
- `geometric_dim` (int): Dimensionality of geometric space
- `connection_points` (int): Number of connection points per token
- `max_length` (int): Maximum sequence length

**Example**:

```python
model = GeometricLanguageModel(
    vocab_size=53261,
    geometric_dim=128,
    connection_points=16,
    max_length=256
)
```

#### Methods

##### forward()

Forward pass through the model.

```python
forward(input_ids: torch.Tensor) -> dict
```

**Parameters**:

- `input_ids` (torch.Tensor): Input token IDs of shape (batch_size, seq_len)

**Returns**:

- `dict`: Dictionary containing:
  - `logits`: Output logits for next token prediction
  - `geometric_features`: Intermediate geometric representations
  - `attention_weights`: Attention weight matrices
  - `generation_modes`: Predicted generation strategies

##### get_geometric_properties()

Extract geometric properties for given tokens.

```python
get_geometric_properties(token_ids: torch.Tensor) -> dict
```

**Parameters**:

- `token_ids` (torch.Tensor): Token IDs to analyze

**Returns**:

- `dict`: Geometric properties including coordinates, connections, energies

## Data Processing

### prepare_training_data()

Prepare training data from various sources.

```python
from geometric_glm.data import prepare_training_data

prepare_training_data(
    data_source: str,
    output_dir: str = "data/processed",
    config: dict = None
) -> dict
```

**Parameters**:

- `data_source` (str): Path to data file or dataset identifier
- `output_dir` (str): Directory to save processed data
- `config` (dict, optional): Processing configuration

**Returns**:

- `dict`: Processing results including vocabulary size, sample count

**Example**:

```python
results = prepare_training_data(
    data_source="data/raw/training.jsonl",
    output_dir="data/processed",
    config={"min_frequency": 2, "max_vocab_size": 50000}
)
print(f"Vocabulary size: {results['vocab_size']}")
print(f"Training samples: {results['num_samples']}")
```

### build_vocabulary()

Build vocabulary from text data.

```python
from geometric_glm.data import build_vocabulary

build_vocabulary(
    data_files: List[str],
    min_frequency: int = 2,
    max_vocab_size: int = None,
    special_tokens: List[str] = None
) -> Tuple[List[str], dict, dict]
```

**Parameters**:

- `data_files` (List[str]): List of data file paths
- `min_frequency` (int): Minimum token frequency for inclusion
- `max_vocab_size` (int, optional): Maximum vocabulary size
- `special_tokens` (List[str], optional): Additional special tokens

**Returns**:

- `Tuple`: (vocabulary_list, word_to_id, id_to_word)

## Command Line Interface

### glm_cli.py

The CLI provides convenient access to all functionality.

#### Model Information

```bash
python glm_cli.py info --model-path checkpoints/geometric_glm_model.pth [--detailed]
```

**Options**:

- `--model-path`: Path to model checkpoint
- `--detailed`: Show detailed architecture information

#### Text Generation

```bash
python glm_cli.py inference --model-path checkpoints/geometric_glm_model.pth [options]
```

**Options**:

- `--model-path`: Path to model checkpoint
- `--prompt`: Text prompt for generation
- `--max-length`: Maximum tokens to generate (default: 100)
- `--temperature`: Sampling temperature (default: 0.8)
- `--interactive`: Start interactive chat mode

**Examples**:

```bash
# Single prompt
python glm_cli.py inference --model-path checkpoints/model.pth --prompt "The universe"

# Interactive mode
python glm_cli.py inference --model-path checkpoints/model.pth --interactive

# Custom parameters
python glm_cli.py inference --model-path checkpoints/model.pth \
    --prompt "Mathematical proof" --max-length 150 --temperature 0.7
```

#### Data Preparation

```bash
python glm_cli.py prepare-data --config config/default.json [options]
```

**Options**:

- `--config`: Configuration file path
- `--source`: Data source ('huggingface', 'file', 'custom')
- `--input`: Input file path (for 'file' source)
- `--output`: Output directory

## Configuration

### Configuration Schema

Configuration files use JSON format with the following structure:

```json
{
  "model": {
    "vocab_size": 53261,
    "geometric_dim": 128,
    "connection_points": 16,
    "max_length": 256
  },
  "inference": {
    "temperature": 0.8,
    "max_length": 100,
    "do_sample": true,
    "device": "auto"
  },
  "data": {
    "source": "huggingface",
    "min_frequency": 2,
    "max_vocab_size": 60000,
    "sequence_length": 256
  },
  "training": {
    "batch_size": 32,
    "learning_rate": 2e-4,
    "num_epochs": 15,
    "warmup_steps": 1000,
    "weight_decay": 0.01
  }
}
```

### Loading Configuration

```python
from geometric_glm.utils import load_config

config = load_config("config/default.json")
inference = GeometricInference("model.pth", config=config)
```

## Examples

### Basic Text Generation

```python
from geometric_glm import GeometricInference

# Load model
inference = GeometricInference("checkpoints/geometric_glm_model.pth")

# Generate text
prompts = [
    "The fundamental principle of",
    "In quantum mechanics,",
    "Mathematical proof demonstrates",
    "The nature of consciousness"
]

for prompt in prompts:
    text, metrics = inference.generate(prompt, return_metrics=True)
    print(f"Prompt: {prompt}")
    print(f"Generated: {text}")
    print(f"Time: {metrics['generation_time']:.2f}s")
    print("-" * 50)
```

### Geometric Analysis

```python
# Analyze geometric properties
text = "The relationship between space and time"
analysis = inference.analyze_geometric_features(text)

print(f"Spatial relationships: {analysis['spatial_relationships']}")
print(f"Connection patterns: {analysis['connection_patterns']}")
print(f"Binding strength: {analysis['avg_binding_strength']:.3f}")
```

### Batch Processing

```python
import json

# Process multiple prompts
prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
results = []

for prompt in prompts:
    text, metrics = inference.generate(prompt, return_metrics=True)
    results.append({
        "prompt": prompt,
        "generated": text,
        "metrics": metrics
    })

# Save results
with open("generation_results.json", "w") as f:
    json.dump(results, f, indent=2)
```

### Custom Model Loading

```python
import torch
from geometric_glm.models import GeometricLanguageModel

# Load checkpoint manually
checkpoint = torch.load("checkpoints/model.pth", map_location="cpu")

# Create model with custom parameters
model = GeometricLanguageModel(
    vocab_size=checkpoint['vocab_size'],
    geometric_dim=256,  # Larger than default
    connection_points=32  # More connection points
)

# Load weights
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

## Error Handling

### Common Exceptions

```python
from geometric_glm.inference import GeometricInference
from geometric_glm.exceptions import ModelLoadError, InferenceError

try:
    inference = GeometricInference("invalid_path.pth")
except ModelLoadError as e:
    print(f"Failed to load model: {e}")

try:
    text = inference.generate("prompt")
except InferenceError as e:
    print(f"Inference failed: {e}")
```

### GPU Memory Management

```python
import torch

# Clear GPU cache if needed
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Monitor memory usage
if torch.cuda.is_available():
    memory_allocated = torch.cuda.memory_allocated() / 1e9
    print(f"GPU memory: {memory_allocated:.1f} GB")
```

## Performance Optimization

### Batch Inference

```python
# Process multiple prompts efficiently
prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]

# Batch generation (if implemented)
results = inference.generate_batch(prompts, max_length=100)
```

### Memory Optimization

```python
# Use half precision for reduced memory usage
inference = GeometricInference(
    "model.pth",
    config={"use_half_precision": True}
)
```

### CPU vs GPU

```python
# Force CPU usage
inference = GeometricInference("model.pth", device="cpu")

# Specific GPU
inference = GeometricInference("model.pth", device="cuda:1")
```

This API reference provides comprehensive documentation for all public interfaces in the Geometric Language Model package.

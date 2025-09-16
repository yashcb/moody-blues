# Training Guide - Geometric Language Model

## Overview

This guide covers training the Geometric Language Model (GLM) from data preparation to model deployment. Our current model is a 257M parameter architecture trained on A100 GPU.

## Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended: A100, RTX 3080+)
- 16GB+ RAM
- 40GB+ storage for data and checkpoints

## Quick Training Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare training data
python glm_cli.py prepare-data --config config/default.json

# 3. Train model (requires GPU)
python glm_cli.py train --config config/training.json
```

## Data Preparation

### Supported Data Formats

The GLM accepts training data in JSONL format:

```json
{
  "text": "The fundamental principle of geometry involves understanding spatial relationships...",
  "source": "academic_paper",
  "category": "mathematics",
  "complexity_score": 0.7
}
```

### Data Pipeline

1. **Raw Data**: Place your JSONL files in `data/raw/`
2. **Processing**: Run data preparation to create vocabulary and tokenize
3. **Output**: Processed data saved to `data/huggingface_data/`

```bash
# Prepare data from HuggingFace dataset
python glm_cli.py prepare-data --source huggingface --config config/default.json

# Prepare data from custom JSONL file
python glm_cli.py prepare-data --source file --input data/raw/custom.jsonl
```

### Vocabulary Creation

The GLM creates a vocabulary optimized for geometric reasoning:

- Preserves mathematical symbols: `+`, `-`, `×`, `÷`, `∫`, `∑`
- Maintains logical operators: `→`, `∧`, `∨`, `¬`
- Includes special tokens: `<start>`, `<end>`, `<pad>`, `<unk>`

## Training Configuration

### Basic Configuration

Create a training configuration file:

```json
{
  "model": {
    "vocab_size": 53261,
    "geometric_dim": 128,
    "connection_points": 16,
    "max_length": 256
  },
  "training": {
    "batch_size": 32,
    "learning_rate": 2e-4,
    "num_epochs": 15,
    "warmup_steps": 1000,
    "weight_decay": 0.01,
    "gradient_clip_norm": 1.0
  },
  "data": {
    "train_split": 0.9,
    "val_split": 0.1,
    "sequence_length": 256
  },
  "hardware": {
    "mixed_precision": true,
    "gradient_accumulation_steps": 4,
    "dataloader_workers": 4
  }
}
```

### A100 GPU Optimization

For A100 GPU training, use these optimized settings:

```json
{
  "training": {
    "batch_size": 64,
    "gradient_accumulation_steps": 2,
    "mixed_precision": true,
    "compile_model": true
  },
  "hardware": {
    "enable_tf32": true,
    "cudnn_benchmark": true,
    "memory_efficient_attention": true
  }
}
```

## Training Process

### Local Training

```bash
# Start training with config file
python glm_cli.py train --config config/training.json --output checkpoints/

# Resume from checkpoint
python glm_cli.py train --config config/training.json --resume checkpoints/latest.pth
```

### Google Colab Training

For large-scale training on A100:

1. Upload the training notebook: `notebooks/GLM_A100_Optimized_Training.ipynb`
2. Mount Google Drive and upload your dataset
3. Follow the notebook cells for optimized A100 training
4. Download the trained model to `checkpoints/`

### Training Monitoring

Monitor training progress:

```bash
# View training logs
tail -f logs/training.log

# Check GPU utilization
nvidia-smi -l 1

# Monitor training metrics
python scripts/monitor_training.py --checkpoint-dir checkpoints/
```

## Training Results

### Current Model Performance

Our 257M parameter model achieved:

- **Training Loss**: 6.84 (final)
- **Validation Loss**: 6.84 (best)
- **Training Time**: 132 minutes on A100
- **Convergence**: Epoch 14/15
- **Memory Usage**: ~15GB VRAM

### Loss Curves

Training typically shows:

- Rapid initial loss reduction (epochs 1-5)
- Steady improvement (epochs 6-10)
- Convergence (epochs 11-15)

### Expected Performance by GPU

| GPU Model | Batch Size | Training Time | Memory Usage |
| --------- | ---------- | ------------- | ------------ |
| A100 80GB | 64         | ~2 hours      | 40GB         |
| A100 40GB | 32         | ~3 hours      | 25GB         |
| RTX 4090  | 16         | ~6 hours      | 20GB         |
| RTX 3080  | 8          | ~12 hours     | 10GB         |

## Troubleshooting

### Common Issues

**Out of Memory Error**:

```bash
# Reduce batch size in config
"batch_size": 16  # or smaller
"gradient_accumulation_steps": 8  # to maintain effective batch size
```

**Slow Convergence**:

```bash
# Increase learning rate
"learning_rate": 3e-4
# Add warmup
"warmup_steps": 2000
```

**NaN Loss**:

```bash
# Enable gradient clipping
"gradient_clip_norm": 1.0
# Reduce learning rate
"learning_rate": 1e-4
```

### Debugging

Enable debug mode:

```bash
python glm_cli.py train --config config/training.json --debug --verbose
```

Check model architecture:

```bash
python glm_cli.py info --model-path checkpoints/model.pth --detailed
```

## Best Practices

### Data Quality

- Use high-quality, diverse text sources
- Maintain consistent formatting
- Include domain-specific vocabulary
- Balance training data across categories

### Training Strategy

- Start with smaller models for experimentation
- Use mixed precision for memory efficiency
- Monitor validation loss for early stopping
- Save checkpoints regularly

### Resource Management

- Use gradient accumulation for larger effective batch sizes
- Enable model compilation for speed (PyTorch 2.0+)
- Clear GPU cache between experiments
- Use efficient data loading with multiple workers

## Advanced Topics

### Custom Tokenization

```python
from geometric_glm.data import build_vocabulary

# Create custom vocabulary
vocab = build_vocabulary(
    data_files=["data/custom.jsonl"],
    min_frequency=2,
    special_tokens=["<custom>"]
)
```

### Curriculum Learning

```python
# Implement curriculum learning
config = {
    "curriculum": {
        "enabled": true,
        "start_complexity": 0.3,
        "end_complexity": 1.0,
        "ramp_epochs": 5
    }
}
```

### Multi-GPU Training

```bash
# Distributed training
torchrun --nproc_per_node=2 glm_cli.py train --config config/distributed.json
```

## Next Steps

After training:

1. [Evaluate your model](docs/evaluation.md)
2. [Deploy for inference](docs/api_reference.md)
3. [Fine-tune for specific tasks](docs/fine_tuning.md)

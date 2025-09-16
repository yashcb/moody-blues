# Configuration Options - Geometric Language Model

## Overview

The Geometric Language Model uses JSON configuration files to control all aspects of training, inference, and data processing. This document provides comprehensive documentation of all available configuration options.

## Configuration File Structure

Configuration files are organized into logical sections:

```json
{
  "model": { ... },        // Model architecture parameters
  "training": { ... },     // Training hyperparameters
  "data": { ... },         // Data processing options
  "inference": { ... },    // Generation parameters
  "hardware": { ... },     // Hardware optimization settings
  "logging": { ... }       // Logging and monitoring
}
```

## Model Configuration

Controls the architecture and size of the Geometric Language Model.

### Basic Parameters

```json
{
  "model": {
    "vocab_size": 53261,
    "geometric_dim": 128,
    "connection_points": 16,
    "max_length": 256,
    "num_heads": 8,
    "dropout": 0.1
  }
}
```

#### Parameters Reference

| Parameter           | Type  | Default | Description                                      |
| ------------------- | ----- | ------- | ------------------------------------------------ |
| `vocab_size`        | int   | 53261   | Size of the vocabulary (determined by data)      |
| `geometric_dim`     | int   | 128     | Dimensionality of geometric token space          |
| `connection_points` | int   | 16      | Number of connection points per token            |
| `max_length`        | int   | 256     | Maximum sequence length for training/inference   |
| `num_heads`         | int   | 8       | Number of attention heads in geometric attention |
| `dropout`           | float | 0.1     | Dropout probability for regularization           |

### Advanced Architecture Options

```json
{
  "model": {
    "geometric_tokenizer": {
      "coordinate_scale": 0.3,
      "connection_scale": 0.2,
      "binding_types": 4,
      "semantic_domains": 8,
      "normalize_coordinates": true
    },
    "compatibility_engine": {
      "distance_scales": [1.0, 0.5, 2.0, 0.8],
      "energy_thresholds": [0.3, 0.5, 0.2, 0.4],
      "max_connections": 8,
      "enable_domain_compatibility": true
    },
    "attention": {
      "use_geometric_bias": true,
      "cross_domain_attention": true,
      "hierarchical_processing": true,
      "attention_dropout": 0.1
    },
    "assembly_encoder": {
      "hidden_sizes": [512, 256],
      "activation": "relu",
      "layer_norm": true,
      "residual_connections": false
    }
  }
}
```

## Training Configuration

Controls the training process, optimization, and hyperparameters.

### Basic Training Settings

```json
{
  "training": {
    "batch_size": 32,
    "learning_rate": 2e-4,
    "num_epochs": 15,
    "weight_decay": 0.01,
    "gradient_clip_norm": 1.0,
    "warmup_steps": 1000,
    "save_frequency": 5,
    "validation_frequency": 1
  }
}
```

#### Parameters Reference

| Parameter              | Type  | Default | Description                    |
| ---------------------- | ----- | ------- | ------------------------------ |
| `batch_size`           | int   | 32      | Training batch size            |
| `learning_rate`        | float | 2e-4    | Base learning rate             |
| `num_epochs`           | int   | 15      | Number of training epochs      |
| `weight_decay`         | float | 0.01    | L2 regularization strength     |
| `gradient_clip_norm`   | float | 1.0     | Gradient clipping threshold    |
| `warmup_steps`         | int   | 1000    | Learning rate warmup steps     |
| `save_frequency`       | int   | 5       | Save checkpoint every N epochs |
| `validation_frequency` | int   | 1       | Validate every N epochs        |

### Advanced Training Options

```json
{
  "training": {
    "optimizer": {
      "type": "adamw",
      "betas": [0.9, 0.999],
      "eps": 1e-8,
      "amsgrad": false,
      "component_specific_lr": {
        "geometric_tokenizer": 1e-4,
        "compatibility_engine": 2e-4,
        "geometric_attention": 2e-4,
        "assembly_encoder": 3e-4,
        "output_projection": 2e-4
      }
    },
    "scheduler": {
      "type": "cosine_with_warmup",
      "warmup_steps": 1000,
      "min_lr_ratio": 0.1,
      "restart_period": null
    },
    "loss": {
      "type": "cross_entropy",
      "label_smoothing": 0.1,
      "ignore_index": 0,
      "complexity_weighting": true,
      "geometric_regularization": {
        "enabled": false,
        "weight": 0.1,
        "type": "spatial_consistency"
      }
    },
    "early_stopping": {
      "enabled": true,
      "patience": 3,
      "min_delta": 0.001,
      "monitor": "val_loss"
    }
  }
}
```

### Curriculum Learning

```json
{
  "training": {
    "curriculum": {
      "enabled": false,
      "strategy": "complexity_based",
      "start_complexity": 0.3,
      "end_complexity": 1.0,
      "ramp_epochs": 5,
      "complexity_field": "complexity_score"
    }
  }
}
```

## Data Configuration

Controls data loading, preprocessing, and augmentation.

### Basic Data Settings

```json
{
  "data": {
    "source": "huggingface",
    "train_split": 0.9,
    "val_split": 0.1,
    "sequence_length": 256,
    "min_frequency": 2,
    "max_vocab_size": 60000,
    "shuffle": true,
    "seed": 42
  }
}
```

#### Parameters Reference

| Parameter         | Type  | Default       | Description                     |
| ----------------- | ----- | ------------- | ------------------------------- |
| `source`          | str   | "huggingface" | Data source type                |
| `train_split`     | float | 0.9           | Training data proportion        |
| `val_split`       | float | 0.1           | Validation data proportion      |
| `sequence_length` | int   | 256           | Sequence length for training    |
| `min_frequency`   | int   | 2             | Minimum token frequency         |
| `max_vocab_size`  | int   | 60000         | Maximum vocabulary size         |
| `shuffle`         | bool  | true          | Shuffle training data           |
| `seed`            | int   | 42            | Random seed for reproducibility |

### Data Source Configurations

#### HuggingFace Dataset

```json
{
  "data": {
    "source": "huggingface",
    "huggingface": {
      "dataset_name": "arxiv",
      "config_name": null,
      "split": "train",
      "streaming": false,
      "cache_dir": "./cache",
      "text_field": "text",
      "filter_criteria": {
        "min_length": 100,
        "max_length": 5000,
        "language": "en"
      }
    }
  }
}
```

#### Custom JSONL File

```json
{
  "data": {
    "source": "file",
    "file": {
      "train_path": "data/train.jsonl",
      "val_path": "data/val.jsonl",
      "text_field": "text",
      "category_field": "category",
      "complexity_field": "complexity_score"
    }
  }
}
```

### Tokenization Options

```json
{
  "data": {
    "tokenization": {
      "preserve_math": true,
      "preserve_logic": true,
      "preserve_punctuation": true,
      "lowercase": true,
      "special_tokens": {
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "start_token": "<start>",
        "end_token": "<end>",
        "custom_tokens": ["<math>", "<logic>", "<proof>"]
      },
      "regex_pattern": "\\w+|[^\\w\\s]",
      "vocab_filters": {
        "remove_digits": false,
        "remove_punctuation": false,
        "min_word_length": 1,
        "max_word_length": 50
      }
    }
  }
}
```

## Inference Configuration

Controls text generation and model inference behavior.

### Basic Inference Settings

```json
{
  "inference": {
    "temperature": 0.8,
    "max_length": 100,
    "do_sample": true,
    "top_k": 50,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "device": "auto"
  }
}
```

#### Parameters Reference

| Parameter            | Type  | Default | Description                     |
| -------------------- | ----- | ------- | ------------------------------- |
| `temperature`        | float | 0.8     | Sampling temperature (0.1-2.0)  |
| `max_length`         | int   | 100     | Maximum tokens to generate      |
| `do_sample`          | bool  | true    | Use sampling vs greedy decoding |
| `top_k`              | int   | 50      | Top-k sampling parameter        |
| `top_p`              | float | 0.9     | Nucleus sampling parameter      |
| `repetition_penalty` | float | 1.1     | Penalty for repeated tokens     |
| `device`             | str   | "auto"  | Device for inference            |

### Advanced Generation Options

```json
{
  "inference": {
    "generation_strategy": {
      "strategy": "adaptive",
      "geometric_guidance": true,
      "domain_consistency": true,
      "spatial_coherence_weight": 0.1
    },
    "stopping_criteria": {
      "max_length": 100,
      "stop_tokens": ["<end>", ".", "!", "?"],
      "geometric_convergence": false,
      "semantic_completeness": false
    },
    "batch_inference": {
      "enabled": false,
      "batch_size": 8,
      "parallel_beams": 1
    },
    "memory_optimization": {
      "use_half_precision": false,
      "gradient_checkpointing": false,
      "cache_management": "auto"
    }
  }
}
```

## Hardware Configuration

Optimizes performance for different hardware configurations.

### GPU Settings

```json
{
  "hardware": {
    "device": "auto",
    "mixed_precision": true,
    "compile_model": true,
    "gpu": {
      "memory_fraction": 0.9,
      "allow_growth": true,
      "enable_tf32": true,
      "cudnn_benchmark": true,
      "deterministic": false
    }
  }
}
```

### A100 Optimization

```json
{
  "hardware": {
    "a100_optimization": {
      "enabled": true,
      "tensor_cores": true,
      "memory_efficient_attention": true,
      "flash_attention": false,
      "gradient_accumulation_steps": 4,
      "pin_memory": true,
      "persistent_workers": true
    }
  }
}
```

### Multi-GPU Training

```json
{
  "hardware": {
    "distributed": {
      "enabled": false,
      "backend": "nccl",
      "world_size": 2,
      "rank": 0,
      "local_rank": 0,
      "master_addr": "localhost",
      "master_port": "12355"
    }
  }
}
```

### CPU Optimization

```json
{
  "hardware": {
    "cpu": {
      "num_threads": 8,
      "enable_mkldnn": true,
      "jit_optimization": true
    }
  }
}
```

## Logging and Monitoring

Controls logging, metrics collection, and experiment tracking.

### Basic Logging

```json
{
  "logging": {
    "level": "INFO",
    "log_file": "logs/training.log",
    "console_output": true,
    "log_frequency": 100
  }
}
```

### Metrics and Monitoring

```json
{
  "logging": {
    "metrics": {
      "track_loss": true,
      "track_perplexity": true,
      "track_learning_rate": true,
      "track_gradient_norm": true,
      "track_memory_usage": true,
      "track_geometric_properties": false
    },
    "visualization": {
      "enabled": true,
      "save_plots": true,
      "plot_frequency": 5,
      "plot_directory": "plots/"
    },
    "wandb": {
      "enabled": false,
      "project": "geometric-glm",
      "entity": null,
      "tags": ["geometric", "language-model"],
      "config": {
        "log_model": false,
        "log_gradients": false,
        "log_parameters": false
      }
    }
  }
}
```

## Environment-Specific Configurations

### Development Configuration

```json
{
  "model": {
    "vocab_size": 1000,
    "geometric_dim": 32,
    "connection_points": 4,
    "max_length": 64
  },
  "training": {
    "batch_size": 4,
    "num_epochs": 2,
    "learning_rate": 1e-3,
    "validation_frequency": 1
  },
  "data": {
    "sequence_length": 64,
    "train_split": 0.8,
    "val_split": 0.2
  },
  "logging": {
    "level": "DEBUG",
    "log_frequency": 10
  }
}
```

### Production Configuration

```json
{
  "model": {
    "vocab_size": 53261,
    "geometric_dim": 128,
    "connection_points": 16,
    "max_length": 256
  },
  "training": {
    "batch_size": 64,
    "num_epochs": 25,
    "learning_rate": 2e-4,
    "gradient_accumulation_steps": 4
  },
  "hardware": {
    "mixed_precision": true,
    "compile_model": true,
    "a100_optimization": {
      "enabled": true
    }
  },
  "logging": {
    "level": "INFO",
    "wandb": {
      "enabled": true
    }
  }
}
```

### Colab A100 Configuration

```json
{
  "hardware": {
    "device": "cuda",
    "mixed_precision": true,
    "a100_optimization": {
      "enabled": true,
      "tensor_cores": true,
      "memory_efficient_attention": true
    }
  },
  "training": {
    "batch_size": 64,
    "gradient_accumulation_steps": 2,
    "num_epochs": 15
  },
  "data": {
    "dataloader_workers": 4,
    "pin_memory": true,
    "persistent_workers": true
  }
}
```

## Configuration Loading and Validation

### Loading Configurations

```python
from geometric_glm.utils import load_config, validate_config

# Load configuration
config = load_config("config/production.json")

# Validate configuration
is_valid, errors = validate_config(config)
if not is_valid:
    print("Configuration errors:", errors)
```

### Configuration Inheritance

```json
{
  "base_config": "config/base.json",
  "model": {
    "geometric_dim": 256
  }
}
```

### Environment Variables

Configuration values can be overridden with environment variables:

```bash
export GLM_BATCH_SIZE=64
export GLM_LEARNING_RATE=3e-4
export GLM_DEVICE=cuda:1
```

### Configuration Profiles

```json
{
  "profiles": {
    "development": "config/dev.json",
    "production": "config/prod.json",
    "colab": "config/colab.json"
  },
  "active_profile": "development"
}
```

## Best Practices

### Configuration Organization

1. **Use inheritance** for common settings
2. **Environment-specific overrides** for deployment
3. **Version control** for reproducibility
4. **Validation** before training
5. **Documentation** for custom parameters

### Performance Tuning

1. **Start with defaults** and adjust based on results
2. **Monitor GPU memory** usage and adjust batch size
3. **Use mixed precision** for memory efficiency
4. **Enable compilation** for speed (PyTorch 2.0+)
5. **Optimize data loading** with workers and pinned memory

### Debugging

1. **Enable debug logging** for troubleshooting
2. **Use smaller models** for quick iteration
3. **Validate configurations** before long training runs
4. **Track metrics** to identify issues
5. **Save checkpoints** frequently

This configuration system provides fine-grained control over all aspects of the Geometric Language Model while maintaining sensible defaults for quick setup.

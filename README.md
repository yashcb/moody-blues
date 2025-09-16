# Geometric Language Model

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An experimental language model that treats tokens as 3D geometric objects with spatial properties, connection points, and assembly rules. Currently trained with 257M parameters.

## Quick Start

```bash
# Install dependencies
pip install torch numpy matplotlib

# Run inference with trained model
python glm_cli.py inference --model-path checkpoints/geometric_glm_model.pth

# Interactive chat
python glm_cli.py inference --model-path checkpoints/geometric_glm_model.pth
```

## Installation

```bash
git clone https://github.com/yashcb/moody-blues.git
cd moody-blues
pip install -r requirements.txt
```

## Architecture

The Geometric Language Model introduces:

- **3D Geometric Tokens**: Each token has coordinates, connection points, and binding energies
- **Spatial Attention**: Attention mechanism based on geometric compatibility
- **Assembly Rules**: Tokens combine based on geometric and semantic constraints
- **A100 Optimization**: Memory-efficient implementation for high-performance training

### Model Specifications

- **Parameters**: 257,730,305 (257M)
- **Vocabulary**: 53,261 tokens
- **Architecture**: A100-Optimized Geometric GLM
- **Training Data**: 8,249 high-quality examples (philosophy, mathematics, literature)
- **Training Time**: 132 minutes on Google Colab A100

## Usage

### Command Line Interface

```bash
# Show model information
python glm_cli.py info --model-path checkpoints/geometric_glm_model.pth

# Single prompt generation
python glm_cli.py inference --model-path checkpoints/geometric_glm_model.pth --prompt "Your question here"

# Interactive chat mode
python glm_cli.py inference --model-path checkpoints/geometric_glm_model.pth

# Prepare training data
python glm_cli.py prepare-data --config config/default.json
```

### Python API

```python
from geometric_glm import GeometricInference

# Load model
inference = GeometricInference("checkpoints/geometric_glm_model.pth")

# Generate text
response, metrics = inference.generate("What is geometry?")
print(f"Response: {response}")
print(f"Metrics: {metrics}")
```

### Advanced Usage

```python
from geometric_glm import GeometricLanguageModel, prepare_training_data

# Load model architecture
model = GeometricLanguageModel(vocab_size=53261)

# Prepare training data
prepare_training_data(
    data_file="data/your_dataset.jsonl",
    output_dir="data/processed"
)
```

## Project Structure

```
puzzle-pieces/
├── geometric_glm/           # Main package
│   ├── models/             # Model architectures
│   ├── inference/          # Inference engine
│   ├── data/              # Data processing
│   └── utils/             # Utilities
├── config/                # Configuration files
├── checkpoints/           # Model checkpoints
├── data/                  # Training data
├── docs/                  # Documentation
└── glm_cli.py            # Command-line interface
```

## Configuration

Configure training and inference with JSON files:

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
    "do_sample": true
  }
}
```

## Performance

- **Training**: 132 minutes on A100 GPU
- **Inference**: ~24 seconds for 100 tokens on RTX GPU
- **Memory**: Optimized for A100 (40GB VRAM)
- **Vocabulary**: 53K tokens from academic sources

## Key Features

- **Real Neural Generation**: Uses actual trained 257M parameter weights
- **Geometric Reasoning**: Spatial token relationships and assembly rules
- **Production Ready**: Clean, industry-standard codebase
- **CLI Interface**: Professional command-line tools
- **Python API**: Easy integration into existing projects
- **A100 Optimized**: Memory-efficient for high-performance GPUs

## Training Results

- **Final Loss**: 6.8367
- **Training Examples**: 8,249 high-quality samples
- **Domains**: Philosophy, mathematics, literature, scientific papers
- **Architecture**: Successfully trained A100-optimized geometric attention

## Research

This model implements novel concepts in:

- **Geometric Language Processing**: Tokens as 3D objects with spatial properties
- **Compatibility-Based Assembly**: Neural assembly rules for token combination
- **Multi-Scale Attention**: Geometric attention mechanisms
- **Domain Specialization**: Semantic layers for different knowledge domains

## Documentation

- [Training Guide](docs/training_guide.md)
- [Architecture Details](docs/architecture.md)
- [API Reference](docs/api_reference.md)
- [Configuration Options](docs/configuration.md)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

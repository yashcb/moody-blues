# Project Structure

## Current Directory Structure

```
puzzle-pieces/                    # Main project directory
├── geometric_glm/               # Main Package
│   ├── __init__.py             # Package initialization
│   ├── models/                 # Model architectures
│   │   ├── __init__.py
│   │   └── geometric_language_model.py  # Model architecture
│   ├── inference/              # Inference engine
│   │   ├── __init__.py
│   │   └── inference_engine.py
│   ├── data/                   # Data processing
│   │   ├── __init__.py
│   │   └── data_pipeline.py
│   └── utils/                  # Utilities
│       └── __init__.py
├── config/                     # Configuration
│   ├── default.json           # Default settings
│   └── a100.json              # A100 GPU settings
├── checkpoints/                # Model storage
│   └── geometric_glm_model.pth # Trained 257M model
├── data/                       # Training data
│   ├── huggingface_data/       # HuggingFace dataset
│   └── huggingface_data_pipeline.py
├── docs/                       # Documentation
│   ├── a100_training_guide.md
│   ├── cloud_training.md
│   ├── colab_setup.md
│   └── training_guide.md
├── notebooks/                  # Jupyter notebooks
│   ├── GLM_A100_Optimized_Training.ipynb  # Training notebook
│   └── colab/
│       └── GLM_Full_Scale_Training.ipynb
├── tests/                      # Test suite
│   ├── __init__.py
│   └── test_basic.py
├── Phase_3_Output/             # Training results
├── assets/                     # Images and assets
├── glm_cli.py                 # Command-line interface
├── README.md                  # Main documentation
└── requirements.txt           # Dependencies
```

## Essential Files Only

### Core Package

- `geometric_glm/` - Main package with clean architecture
- `glm_cli.py` - Professional command-line interface

### Model & Data

- `checkpoints/geometric_glm_model.pth` - Trained 257M model
- `data/huggingface_data/` - Training dataset (8,249 examples)

### Documentation & Configuration

- `README.md` - Updated comprehensive documentation
- `config/` - Clean configuration system
- `docs/` - Essential documentation only

### Development

- `tests/` - Basic test suite
- `notebooks/` - Training notebooks
- `requirements.txt` - Clean dependencies

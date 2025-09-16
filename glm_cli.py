#!/usr/bin/env python3
"""
Geometric Language Model CLI
Professional command-line interface for training and inference.
"""

import argparse
import json
import sys
from pathlib import Path

# Add the package to path
sys.path.append(str(Path(__file__).parent))

from geometric_glm import GeometricInference, prepare_training_data


def load_config(config_path: str) -> dict:
    """Load configuration file"""
    with open(config_path, 'r') as f:
        return json.load(f)


def cmd_prepare_data(args):
    """Prepare training data"""
    print("🔄 Preparing training data...")
    
    config = load_config(args.config)
    data_config = config['data']
    
    result = prepare_training_data(
        data_file=data_config['dataset_path'],
        output_dir=data_config['processed_data_dir'],
        vocab_size=data_config['vocab_size'],
        train_ratio=data_config['train_ratio'],
        val_ratio=data_config['val_ratio']
    )
    
    print("✅ Data preparation completed!")
    print(f"📁 Processed data saved to: {result['output_dir']}")


def cmd_inference(args):
    """Run inference with the model"""
    print("🔄 Loading model for inference...")
    
    config = load_config(args.config)
    inference_config = config['inference']
    
    # Load model
    inference = GeometricInference(args.model_path)
    
    if not inference.model_loaded:
        print("❌ Failed to load model")
        return
    
    print("✅ Model loaded successfully!")
    print(f"📊 Model info: {inference.get_model_info()}")
    
    if args.prompt:
        # Single prompt
        response, metrics = inference.generate(
            args.prompt,
            max_length=inference_config['max_length'],
            temperature=inference_config['temperature'],
            do_sample=inference_config['do_sample']
        )
        
        print(f"\n📝 Prompt: {args.prompt}")
        print(f"🤖 Response: {response}")
        print(f"📈 Metrics: {metrics}")
    
    else:
        # Interactive mode
        print("\n🗨️  Interactive mode - type 'quit' to exit")
        
        while True:
            try:
                prompt = input("\n👤 You: ").strip()
                
                if prompt.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not prompt:
                    continue
                
                response, metrics = inference.generate(
                    prompt,
                    max_length=inference_config['max_length'],
                    temperature=inference_config['temperature'],
                    do_sample=inference_config['do_sample']
                )
                
                print(f"🤖 GLM: {response}")
                
            except KeyboardInterrupt:
                break
        
        print("\n👋 Goodbye!")


def cmd_info(args):
    """Show model information"""
    inference = GeometricInference(args.model_path)
    
    if inference.model_loaded:
        info = inference.get_model_info()
        print("📊 Model Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")
    else:
        print("❌ Could not load model")


def main():
    parser = argparse.ArgumentParser(description="Geometric Language Model CLI")
    parser.add_argument("--config", default="config/default.json", help="Configuration file")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Data preparation
    data_parser = subparsers.add_parser("prepare-data", help="Prepare training data")
    
    # Inference  
    inference_parser = subparsers.add_parser("inference", help="Run inference")
    inference_parser.add_argument("--model-path", help="Path to model checkpoint")
    inference_parser.add_argument("--prompt", help="Text prompt for generation")
    
    # Model info
    info_parser = subparsers.add_parser("info", help="Show model information")
    info_parser.add_argument("--model-path", help="Path to model checkpoint")
    
    args = parser.parse_args()
    
    if args.command == "prepare-data":
        cmd_prepare_data(args)
    elif args.command == "inference":
        cmd_inference(args)
    elif args.command == "info":
        cmd_info(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
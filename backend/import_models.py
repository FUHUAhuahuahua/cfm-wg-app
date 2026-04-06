"""
Import existing model files into CFM-WG Model Zoo system

This script registers existing .pt files into the metadata system
so they appear in the frontend.

Usage:
    python import_models.py --name "MNIST MLP" --arch mlp_mnist --dir ./data/model_zoo/mlp_mnist
"""

import os
import json
import uuid
import shutil
from pathlib import Path
from datetime import datetime
import argparse

def import_models(name: str, architecture: str, source_dir: str, data_dir: str = "./data"):
    """
    Import existing model files into the Model Zoo system
    
    Args:
        name: Display name for the Model Zoo
        architecture: Model architecture (mlp_mnist, mlp_fashion_mnist, resnet20_cifar10)
        source_dir: Directory containing .pt files
        data_dir: Base data directory
    """
    source_path = Path(source_dir)
    model_zoo_dir = Path(data_dir) / "model_zoo"
    metadata_file = model_zoo_dir / "metadata.json"
    
    # Find all .pt files
    model_files = sorted(source_path.glob("*.pt"))
    if not model_files:
        print(f"No .pt files found in {source_dir}")
        return
    
    print(f"Found {len(model_files)} model files")
    
    # Load existing metadata
    metadata = {}
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
    
    # Generate new zoo ID
    zoo_id = str(uuid.uuid4())[:8]
    zoo_dir = model_zoo_dir / zoo_id
    zoo_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine dataset from architecture
    dataset_map = {
        'mlp_mnist': 'mnist',
        'mlp_fashion_mnist': 'fashion_mnist',
        'resnet20_cifar10': 'cifar10',
    }
    dataset = dataset_map.get(architecture, 'unknown')
    
    # Copy files and rename
    print(f"Copying models to {zoo_dir}...")
    for i, src_file in enumerate(model_files):
        dst_file = zoo_dir / f"model_{i:04d}.pt"
        shutil.copy(src_file, dst_file)
        print(f"  {src_file.name} -> {dst_file.name}")
    
    # Create metadata entry
    metadata[zoo_id] = {
        "id": zoo_id,
        "name": name,
        "architecture": architecture,
        "dataset": dataset,
        "num_models": len(model_files),
        "mean_accuracy": None,
        "created_at": datetime.now().isoformat(),
        "is_aligned": False
    }
    
    # Save metadata
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSuccess!")
    print(f"  Zoo ID: {zoo_id}")
    print(f"  Name: {name}")
    print(f"  Architecture: {architecture}")
    print(f"  Models: {len(model_files)}")
    print(f"\nRefresh the frontend page to see the new Model Zoo.")


def main():
    parser = argparse.ArgumentParser(description='Import models into CFM-WG system')
    parser.add_argument('--name', type=str, required=True, help='Display name for Model Zoo')
    parser.add_argument('--arch', type=str, required=True, 
                       choices=['mlp_mnist', 'mlp_fashion_mnist', 'resnet20_cifar10'],
                       help='Model architecture')
    parser.add_argument('--dir', type=str, required=True, help='Directory with .pt files')
    parser.add_argument('--data-dir', type=str, default='./data', help='Base data directory')
    
    args = parser.parse_args()
    
    import_models(args.name, args.arch, args.dir, args.data_dir)


if __name__ == "__main__":
    main()

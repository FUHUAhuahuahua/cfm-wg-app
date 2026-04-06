"""
CFM-WG Model Zoo Generator
Generate sample pretrained models for testing

Usage:
    python generate_model_zoo.py --model mlp_mnist --n_models 20
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

# =============================================================================
# Model Definitions (same as app.py)
# =============================================================================

class MLP_MNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 10)
        self._init_weights()

    def _init_weights(self):
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class MLP_Fashion_MNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 10)
        self._init_weights()

    def _init_weights(self):
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


MODEL_CLASSES = {
    'mlp_mnist': MLP_MNIST,
    'mlp_fashion_mnist': MLP_Fashion_MNIST,
}


def get_dataset(name, train=True):
    """Load dataset"""
    if name == 'mlp_mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        return torchvision.datasets.MNIST('./data', train=train, download=True, transform=transform)
    
    elif name == 'mlp_fashion_mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        return torchvision.datasets.FashionMNIST('./data', train=train, download=True, transform=transform)
    
    raise ValueError(f"Unknown dataset: {name}")


def train_model(model, train_loader, test_loader, device, epochs=10, lr=0.01):
    """Train a single model"""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    # Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100.0 * correct / total
    return accuracy


def main():
    parser = argparse.ArgumentParser(description='Generate Model Zoo')
    parser.add_argument('--model', type=str, default='mlp_mnist',
                       choices=['mlp_mnist', 'mlp_fashion_mnist'])
    parser.add_argument('--n_models', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default='./data/model_zoo')
    parser.add_argument('--min_acc', type=float, default=85.0)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir) / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load datasets
    train_dataset = get_dataset(args.model, train=True)
    test_dataset = get_dataset(args.model, train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)
    
    model_class = MODEL_CLASSES[args.model]
    
    print(f"Generating {args.n_models} models for {args.model}")
    print(f"Output directory: {output_dir}")
    
    accuracies = []
    saved_count = 0
    
    pbar = tqdm(total=args.n_models, desc="Training models")
    attempt = 0
    
    while saved_count < args.n_models and attempt < args.n_models * 3:
        attempt += 1
        
        # Create model with random seed
        torch.manual_seed(attempt * 42)
        model = model_class()
        
        # Randomize hyperparameters
        lr = 10 ** (-(2 + torch.rand(1).item() * 2))  # 0.01 to 0.0001
        epochs = args.epochs + int(torch.randint(0, 5, (1,)).item())
        
        # Train
        accuracy = train_model(model, train_loader, test_loader, device, epochs, lr)
        
        # Save if meets threshold
        if accuracy >= args.min_acc:
            save_path = output_dir / f"model_{saved_count:04d}.pt"
            torch.save(model.state_dict(), save_path)
            accuracies.append(accuracy)
            saved_count += 1
            pbar.update(1)
            pbar.set_postfix({'acc': f'{accuracy:.2f}%', 'lr': f'{lr:.4f}'})
    
    pbar.close()
    
    print(f"\nGenerated {saved_count} models")
    print(f"Mean accuracy: {sum(accuracies)/len(accuracies):.2f}%")
    print(f"Min accuracy: {min(accuracies):.2f}%")
    print(f"Max accuracy: {max(accuracies):.2f}%")
    print(f"Models saved to: {output_dir}")


if __name__ == "__main__":
    main()

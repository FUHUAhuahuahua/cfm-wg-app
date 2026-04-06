"""
Utility Functions for Data Loading, Evaluation, and Weight Processing
Ported from flowmatching/utils.py - the proven reference implementation.
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

# Data directory — look in parent's generateModelsCode/data or local data/
_HERE = os.path.dirname(os.path.abspath(__file__))
_BACKEND = os.path.dirname(_HERE)
DATA_ROOT = os.path.join(_BACKEND, 'data')

# Also check generateModelsCode/data if it exists
_GEN_DATA = os.path.join(os.path.dirname(os.path.dirname(_BACKEND)), 'generateModelsCode', 'data')
if os.path.isdir(_GEN_DATA):
    DATA_ROOT = _GEN_DATA


def _safe_load(dataset_cls, hint_name, **kwargs):
    """Load a torchvision dataset safely with fallbacks."""
    # 1) Normal local load
    try:
        return dataset_cls(**kwargs, download=False)
    except (RuntimeError, FileNotFoundError):
        pass

    # 2) Files might exist but fail MD5 verification
    root = kwargs.get('root', './data')
    if _data_dir_exists(dataset_cls, root):
        import torchvision.datasets.utils as tv_utils
        orig_fn = tv_utils.check_integrity
        _file_ok = lambda fpath, md5=None: os.path.isfile(fpath)
        patched = []
        for name, mod in list(sys.modules.items()):
            if mod is not None and getattr(mod, 'check_integrity', None) is orig_fn:
                patched.append((mod, orig_fn))
                mod.check_integrity = _file_ok
        try:
            return dataset_cls(**kwargs, download=False)
        finally:
            for mod, fn in patched:
                mod.check_integrity = fn

    # 3) Actually download
    print(f"[utils] {hint_name}: not found locally, trying download...")
    try:
        return dataset_cls(**kwargs, download=True)
    except Exception as e:
        print(f"\n[ERROR] {hint_name} download failed: {e}")
        raise


def _data_dir_exists(dataset_cls, root):
    """Check if dataset data files physically exist on disk."""
    base_folder = getattr(dataset_cls, 'base_folder', None)
    if base_folder:
        data_dir = os.path.join(root, base_folder)
        if os.path.isdir(data_dir) and len(os.listdir(data_dir)) >= 2:
            return True
    for f in ['train_32x32.mat', 'test_32x32.mat']:
        if os.path.isfile(os.path.join(root, f)):
            return True
    for subdir in ['MNIST/raw', 'FashionMNIST/raw']:
        d = os.path.join(root, subdir)
        if os.path.isdir(d) and len(os.listdir(d)) >= 4:
            return True
    return False


# ─── Dataset Loading ───

def load_mnist(batch_size=32):
    transform = transforms.Compose([transforms.ToTensor()])
    test_data = _safe_load(datasets.MNIST, 'mnist',
                           root=DATA_ROOT, train=False, transform=transform)
    return DataLoader(test_data, batch_size=batch_size, shuffle=False)


def load_fashion_mnist(batch_size=32):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])
    test_data = _safe_load(datasets.FashionMNIST, 'fashionmnist',
                           root=DATA_ROOT, train=False, transform=transform)
    return DataLoader(test_data, batch_size=batch_size, shuffle=False)


def load_cifar10(batch_size=128):
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    test_set = _safe_load(datasets.CIFAR10, 'cifar10',
                          root=DATA_ROOT, train=False, transform=transform_test)
    return DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)


def load_iris_dataset(batch_size=32):
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    iris = load_iris()
    X, y = iris.data, iris.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    scaler.fit(X)
    X_test = scaler.transform(X_test)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    test_ds = TensorDataset(X_test, y_test)
    return DataLoader(test_ds, batch_size=batch_size)


def get_data_loader(dataset_name: str, batch_size: int = 32):
    """Unified function to get test DataLoader for a dataset."""
    dataset_name = dataset_name.lower()

    if dataset_name == "mnist":
        return load_mnist(batch_size=batch_size)
    elif dataset_name == "fashion_mnist":
        return load_fashion_mnist(batch_size=batch_size)
    elif dataset_name == "cifar10":
        return load_cifar10(batch_size=batch_size)
    elif dataset_name == "iris":
        return load_iris_dataset(batch_size=batch_size)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def get_train_data_loader(dataset_name: str, batch_size: int = 64):
    """Get training DataLoader for model zoo generation."""
    dataset_name = dataset_name.lower()

    if dataset_name == "mnist":
        transform = transforms.Compose([transforms.ToTensor()])
        train_data = _safe_load(datasets.MNIST, 'mnist',
                                root=DATA_ROOT, train=True, transform=transform)
        return DataLoader(train_data, batch_size=batch_size, shuffle=True)
    elif dataset_name == "fashion_mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        train_data = _safe_load(datasets.FashionMNIST, 'fashionmnist',
                                root=DATA_ROOT, train=True, transform=transform)
        return DataLoader(train_data, batch_size=batch_size, shuffle=True)
    elif dataset_name == "cifar10":
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        train_data = _safe_load(datasets.CIFAR10, 'cifar10',
                                root=DATA_ROOT, train=True, transform=transform)
        return DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    elif dataset_name == "iris":
        from sklearn.datasets import load_iris
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        iris = load_iris()
        X, y = iris.data, iris.target
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)

        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)

        train_ds = TensorDataset(X_train, y_train)
        return DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ─── Evaluation ───

def evaluate_model(model, test_loader, device):
    """Evaluate model accuracy on test set."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    return 100 * correct / total if total > 0 else 0.0


def print_stats(models, test_loader, device):
    """Evaluate and print statistics for a list of generated models."""
    accuracies = []
    for model in models:
        acc = evaluate_model(model, test_loader, device)
        accuracies.append(acc)

    accuracies = np.array(accuracies)
    mean = accuracies.mean()
    std = accuracies.std()

    print(f"\n=== Summary ===")
    print(f"Average Accuracy: {mean:.2f}% ± {std:.2f}%")
    print(f"Min Accuracy: {accuracies.min():.2f}%")
    print(f"Max Accuracy: {accuracies.max():.2f}%")

    return mean, std


def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─── BN Recalibration ───

def recalibrate_bn_stats(model, device='cpu', dataset='cifar10'):
    """Recalculate BatchNorm statistics for generated weights using training data."""
    model.train()
    model.to(device)

    if dataset in ('cifar10', 'cifar-10'):
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        train_set = _safe_load(datasets.CIFAR10, 'cifar10',
                               root=DATA_ROOT, train=True, transform=transform_train)
        train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=0)
    else:
        return model  # No BN recalibration needed for non-CNN models

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None

    with torch.no_grad():
        for inputs, _ in train_loader:
            inputs = inputs.to(device)
            _ = model(inputs)

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1

    return model
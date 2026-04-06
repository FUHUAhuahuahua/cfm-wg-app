"""
Neural Network Model Definitions
Ported from flowmatching/models.py - the proven reference implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from typing import Optional, Tuple
from dataclasses import dataclass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── MLP MNIST ───

class MLP_MNIST(nn.Module):
    def __init__(self, init_type='xavier', seed=None):
        super(MLP_MNIST, self).__init__()
        self.fc1 = nn.Linear(784, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 10)

        if seed is not None:
            torch.manual_seed(seed)
        self.init_weights(init_type)

    def init_weights(self, init_type):
        if init_type == 'xavier':
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.xavier_uniform_(self.fc3.weight)
        elif init_type == 'he':
            nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
            nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
            nn.init.kaiming_uniform_(self.fc3.weight, nonlinearity='relu')
        else:
            nn.init.normal_(self.fc1.weight)
            nn.init.normal_(self.fc2.weight)
            nn.init.normal_(self.fc3.weight)

        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ─── MLP Fashion MNIST ───

class MLP_Fashion_MNIST(nn.Module):
    def __init__(self, init_type='xavier', seed=None):
        super(MLP_Fashion_MNIST, self).__init__()
        self.fc1 = nn.Linear(784, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 10)

        if seed is not None:
            torch.manual_seed(seed)
        self.init_weights(init_type)

    def init_weights(self, init_type):
        if init_type == 'xavier':
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.xavier_uniform_(self.fc3.weight)
        elif init_type == 'he':
            nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
            nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
            nn.init.kaiming_uniform_(self.fc3.weight, nonlinearity='relu')
        else:
            nn.init.normal_(self.fc1.weight)
            nn.init.normal_(self.fc2.weight)
            nn.init.normal_(self.fc3.weight)

        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ─── MLP Iris ───

class MLP_Iris(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=16, output_dim=3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


# ─── ResNet20 ───

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 16

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def ResNet20():
    return ResNet(BasicBlock, [3, 3, 3])


# ─── Architecture Registry ───

MODEL_CLASSES = {
    'mlp_mnist': MLP_MNIST,
    'mlp_fashion_mnist': MLP_Fashion_MNIST,
    'mlp_iris': MLP_Iris,
    'resnet20_cifar10': ResNet20,
}

DATASET_CONFIGS = {
    'mlp_mnist': {'dataset': 'mnist', 'input_dim': 784, 'num_classes': 10,
                  'layer_layout': [784, 32, 32, 10]},
    'mlp_fashion_mnist': {'dataset': 'fashion_mnist', 'input_dim': 784, 'num_classes': 10,
                          'layer_layout': [784, 32, 32, 10]},
    'mlp_iris': {'dataset': 'iris', 'input_dim': 4, 'num_classes': 3,
                 'layer_layout': [4, 16, 3]},
    'resnet20_cifar10': {'dataset': 'cifar10', 'input_dim': 3072, 'num_classes': 10},
}

ARCHITECTURE_INFO = {
    'mlp_mnist': {'name': 'MLP (MNIST)', 'params': '~27K', 'dataset': 'mnist',
                  'type': 'mlp'},
    'mlp_fashion_mnist': {'name': 'MLP (Fashion-MNIST)', 'params': '~27K',
                          'dataset': 'fashion_mnist', 'type': 'mlp'},
    'mlp_iris': {'name': 'MLP (Iris)', 'params': '~115', 'dataset': 'iris',
                 'type': 'mlp'},
    'resnet20_cifar10': {'name': 'ResNet-20 (CIFAR-10)', 'params': '~270K',
                         'dataset': 'cifar10', 'type': 'resnet'},
}

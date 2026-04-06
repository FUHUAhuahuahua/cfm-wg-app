"""
CFM-WG Core Module
Provides flow matching algorithms, model definitions, and utilities.
"""

from .flow_matching import FlowMatching, WeightSpaceFlowModel, VisionTransformerFlowModel, Bunch
from .models import (
    MLP_MNIST, MLP_Fashion_MNIST, MLP_Iris,
    BasicBlock, ResNet, ResNet20,
    MODEL_CLASSES, DATASET_CONFIGS, ARCHITECTURE_INFO
)
from .utils import (
    evaluate_model, print_stats, count_parameters,
    get_data_loader, get_train_data_loader,
    load_mnist, load_fashion_mnist, load_cifar10, load_iris_dataset,
    recalibrate_bn_stats
)
from .weight_space_objects import (
    WeightSpaceObjectMLP, WeightSpaceObjectResnet,
    AttentionWeights, TransformerBlockWeights,
    VisionTransformerWeightSpace
)

__all__ = [
    'FlowMatching', 'WeightSpaceFlowModel', 'VisionTransformerFlowModel', 'Bunch',
    'MLP_MNIST', 'MLP_Fashion_MNIST', 'MLP_Iris',
    'BasicBlock', 'ResNet', 'ResNet20',
    'MODEL_CLASSES', 'DATASET_CONFIGS', 'ARCHITECTURE_INFO',
    'evaluate_model', 'print_stats', 'count_parameters',
    'get_data_loader', 'get_train_data_loader',
    'load_mnist', 'load_fashion_mnist', 'load_cifar10', 'load_iris_dataset',
    'recalibrate_bn_stats',
    'WeightSpaceObjectMLP', 'WeightSpaceObjectResnet',
    'AttentionWeights', 'TransformerBlockWeights',
    'VisionTransformerWeightSpace',
]

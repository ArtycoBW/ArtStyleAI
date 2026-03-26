from typing import Iterable, List

import torch.nn as nn
from torchvision import models


def _resnet18_with_weights():
    if hasattr(models, "ResNet18_Weights"):
        return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    return models.resnet18(pretrained=True)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> nn.Module:
    for name, parameter in model.named_parameters():
        if not name.startswith("fc."):
            parameter.requires_grad = trainable
    return model


def get_trainable_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def get_classifier(
    num_classes: int,
    freeze_backbone: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    model = _resnet18_with_weights()
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    set_backbone_trainable(model, trainable=not freeze_backbone)
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    return model


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def get_backbone_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    for name, parameter in model.named_parameters():
        if not name.startswith("fc."):
            yield parameter


def get_head_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    for name, parameter in model.named_parameters():
        if name.startswith("fc."):
            yield parameter

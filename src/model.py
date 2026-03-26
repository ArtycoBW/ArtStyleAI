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


def get_classifier(
    num_classes: int,
    freeze_backbone: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    model = _resnet18_with_weights()
    if freeze_backbone:
        set_backbone_trainable(model, trainable=False)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    return model

import torch.nn as nn
from torchvision import models


def build_model(backbone="resnet50", num_classes=8, pretrained=True):
    """Transfer-learning CNN with a multi-label head (sigmoid applied outside)."""
    if backbone in ("resnet18", "resnet50"):
        ctor = getattr(models, backbone)
        weights = None
        if pretrained:
            try:
                weights = getattr(models, f"ResNet{backbone[6:]}_Weights").DEFAULT
            except Exception:
                weights = None
        try:
            m = ctor(weights=weights)
        except Exception as e:  # offline / download failure
            print(f"[warn] could not load pretrained weights ({e}); using random init")
            m = ctor(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
        return m
    if backbone == "vgg16":
        try:
            m = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
        except Exception as e:
            print(f"[warn] could not load pretrained weights ({e}); using random init")
            m = models.vgg16(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(f"Unsupported backbone: {backbone}")


def get_target_layer(model, backbone):
    """Last conv block, used by Grad-CAM."""
    if backbone.startswith("resnet"):
        return model.layer4
    if backbone == "vgg16":
        return model.features[-2]
    raise ValueError(backbone)

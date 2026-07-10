import torch
import torch.nn as nn
import torchvision.models as models


class ModelBuilder:
    def __init__(self, num_classes, device=None):
        self.num_classes = num_classes
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build_resnet18(self, pretrained=True, freeze_backbone=False):
        weights = "IMAGENET1K_V1" if pretrained else None
        model = models.resnet18(weights=weights)

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        # Replace final layer to match number of classes
        model.fc = nn.Linear(model.fc.in_features, self.num_classes)

        model = model.to(self.device)
        return model
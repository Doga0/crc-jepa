import torch.nn as nn
import torchvision.models as tv_models

class ResNet50Backbone(nn.Module):
    """
    ResNet50 feature extractor.

    Output:
        features [B, 2048]
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        if pretrained:
            try:
                weights = tv_models.ResNet50_Weights.IMAGENET1K_V2
            except AttributeError:
                weights = tv_models.ResNet50_Weights.DEFAULT

            model = tv_models.resnet50(weights=weights)
        else:
            model = tv_models.resnet50(weights=None)

        self.feature_dim = model.fc.in_features

        # Remove classification head
        model.fc = nn.Identity()

        self.model = model

    def forward(self, x):
        return self.model(x)

    def forward_features(self, x):
        return self.forward(x)
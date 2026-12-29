import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# How much of the backbone is trained. Everything before the named block stays frozen.
#   "head"   : only the embedding head learns
#   "layer4" : layer4 + head learn  (the original, default behaviour)
#   "layer3" : layer3 + layer4 + head learn
UNFREEZE_CHOICES = ("head", "layer4", "layer3")
_FROZEN_BLOCKS = {
    "head": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "layer4": ["conv1", "bn1", "layer1", "layer2", "layer3"],
    "layer3": ["conv1", "bn1", "layer1", "layer2"],
}


class Model(nn.Module):
    def __init__(self, dropout_p: float = 0.5, pretrained: bool = True,
                 embed_dim: int = 32, unfreeze: str = "layer4"):
        super().__init__()
        if unfreeze not in UNFREEZE_CHOICES:
            raise ValueError(f"unfreeze must be one of {UNFREEZE_CHOICES}, got {unfreeze!r}")
        # pretrained=False skips the ImageNet download. Use it when you are about
        # to load your own checkpoint anyway (inference), so no network is needed.
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        self.dropout = nn.Dropout(p=dropout_p)
        self.head = nn.Linear(512, embed_dim)

        # Freeze once, here. (forward() used to re-freeze on every call, which
        # would silently undo any deeper unfreezing.)
        for name in _FROZEN_BLOCKS[unfreeze]:
            for param in getattr(self, name).parameters():
                param.requires_grad_(False)

        self.train()

    def train(self, train_mode: bool = True):
        super().train(train_mode)

        # BatchNorm statistics stay fixed everywhere (small batches, tiny dataset).
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.head(x)
        return x

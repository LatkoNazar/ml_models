import torch.nn.functional as Func
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class NNModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        self.num_classes = num_classes

        self.resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        for param in self.resnet.parameters():
            param.requires_grad = True

        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

        self.resnet.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

    def forward(self, x):
        x = self.resnet(x)
        return x
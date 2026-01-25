# resnet50.py
import torch
import torch.nn as nn
from torchvision import models
import matplotlib.pyplot as plt


class ResNetTransfer(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights="DEFAULT")
        num_filters = backbone.fc.in_features
        layers = list(backbone.children())[:-1]
        self.feature_extractor = nn.Sequential(*layers)
        self.feature_extractor.eval()

        num_target_classes = 7
        self.linear = nn.Linear(num_filters, 256)
        self.classifier = nn.Linear(256, num_target_classes)

    def forward(self, x):
        # self.visualize(x)
        with torch.no_grad():
            representations = self.feature_extractor(x).flatten(1)
        x = self.linear(representations)
        x = self.classifier(x)
        return x

    def visualize(self, x):
        print("-------------------Resnet----------------")
        print(x.shape)
        img = x[0]
        image_np = img.permute(1, 2, 0).cpu().numpy()
        plt.imshow(image_np, cmap="gray")
        plt.show()

# resnet50.py
import torch
import torch.nn as nn
from torchvision import models
import matplotlib.pyplot as plt


class CNNResNetFinetuned(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=None)
        num_filters = backbone.fc.in_features
        layers = list(backbone.children())[:-1]
        self.resNetBody = nn.Sequential(*layers)
        self.resNetBody.train

        num_target_classes = 7
        self.classifier = nn.Linear(num_filters, num_target_classes)

    def forward(self, x):
        # self.visualize(x)
        representations = self.resNetBody(x).flatten(1)
        x = self.classifier(representations)
        return x

    def visualize(self, x):
        print("-------------------Resnet----------------")
        print(x.shape)
        img = x[0]
        image_np = img.permute(1, 2, 0).cpu().numpy()
        plt.imshow(image_np, cmap="gray")
        plt.show()

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import urllib.request
from copy import deepcopy
from urllib.error import HTTPError

import matplotlib
import matplotlib.pyplot as plt
import matplotlib_inline.backend_inline
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data
import torchvision
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torchvision import transforms
from torchvision.datasets import STL10
from tqdm.notebook import tqdm
import numpy as np
from torchvision.transforms import v2 as T

from src.data_scripts.load_data import DocumentDataLoader


VISUALIZE = False


class ContrastiveTransformations(object):
    def __init__(self, n_views=2):
        self.base_transforms = transforms.Compose(
            [
                T.ToImage(),
                T.RandomPerspective(distortion_scale=(0.2), fill=(255), p=0.1),
                T.RandomRotation(degrees=25, fill=(255)),
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                T.RandomResizedCrop(
                    size=(224, 224),
                    scale=(0.8, 1.0),
                    ratio=(0.9, 1.1),
                ),
                T.RandomAffine(
                    degrees=5,
                    translate=(0.05, 0.05),
                    scale=(0.95, 1.05),
                    shear=2,
                    fill=255,
                ),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(
                    mean=[0.9762, 0.9742, 0.9761],
                    std=[0.0800, 0.0878, 0.0818],
                ),
            ]
        )
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transforms(x) for i in range(self.n_views)]


if VISUALIZE:
    documentDataLoader = DocumentDataLoader(
        no_workers=True,
        batch_size=1,
        training_distribution="sampled",
        max_samples=5,
        transforms=ContrastiveTransformations(n_views=2),
    )
    train_loader, val_loader, test_loader = documentDataLoader.get_dataloaders(
        validation_set=True,
    )
    iterator = flattened_images = [
        view for batch in train_loader for view in batch["image"]
    ]
    imgs = torch.stack(
        [view for batch in train_loader for view in batch["image"]], dim=0
    ).squeeze()
    print(imgs.shape)
    img_grid = torchvision.utils.make_grid(imgs, nrow=4, normalize=True, pad_value=0.9)
    img_grid = img_grid.permute(1, 2, 0)

    plt.figure(figsize=(10, 5))
    plt.title("Augmented image examples of the Document dataset")
    plt.imshow(img_grid)
    plt.axis("off")
    plt.show()
    plt.close()

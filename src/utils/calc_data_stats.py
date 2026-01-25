import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
from PIL import Image
import random
from src.data_scripts.load_data import get_dataloaders
import torch
from torchvision.transforms import v2 as T


def calculate_mean_std_color():
    train_loader, val_loader, test_loader = get_dataloaders(
        label_file=r"data\synthetic\Zuordnung.xlsx",
        root_dir=r"data\synthetic",
        test_file=r"data\processed_img\Zuordnung.xlsx",
        test_root_dir=r"data\processed_img",
        visualize=True,
    )
    mean, std = [], []

    for idx, batch in enumerate(val_loader):

        images = batch["image"]
        print(images.shape)
        mean = torch.mean(images, dim=(0, 2, 3))
        std = torch.std(images, dim=(0, 2, 3))
        break
    return mean, std


if __name__ == "__main__":
    mean, std = calculate_mean_std_color()
    print("Mean:", mean)
    print("Std:", std)

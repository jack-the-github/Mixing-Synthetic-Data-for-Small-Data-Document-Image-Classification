import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import urllib.request
from copy import deepcopy
from urllib.error import HTTPError
from lightning.pytorch.loggers import (
    MLFlowLogger,
)  # Keep this if you plan to use PL's MLFlowLogger
from lightning.pytorch.callbacks import ModelCheckpoint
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
from src.model_scripts.contrastive_learning.simCLR import SimCLR
from src.data_scripts.load_data import DocumentDataLoader
from src.model_scripts.contrastive_learning.contrastive import (
    ContrastiveTransformations,
)
from src.data_scripts.transformations import Transformations


class LogisticRegression(pl.LightningModule):
    def __init__(self, feature_dim, num_classes, lr, weight_decay, max_epochs=100):
        super().__init__()
        self.save_hyperparameters()
        # Mapping from representation h to classes
        self.model = nn.Linear(feature_dim, num_classes)

    # ADD THIS FORWARD METHOD
    def forward(self, x):
        """
        Defines the forward pass of the logistic regression model.
        Args:
            x (torch.Tensor): Input features.
        Returns:
            torch.Tensor: Logits (raw scores) for each class.
        """
        return self.model(x)

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        lr_scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[
                int(self.hparams.max_epochs * 0.6),
                int(self.hparams.max_epochs * 0.8),
            ],
            gamma=0.1,
        )
        return [optimizer], [lr_scheduler]

    def _calculate_loss(self, batch, mode="train"):
        feats, labels = batch
        # Call the forward method explicitly or implicitly (PyTorch handles it)
        # You can keep it as self.model(feats) or change to self(feats)
        preds = self.model(
            feats
        )  # This calls the self.forward(feats) implicitly if self is a Module
        loss = F.cross_entropy(preds, labels)
        acc = (preds.argmax(dim=-1) == labels).float().mean()

        self.log(mode + "_loss", loss)
        self.log(mode + "_acc", acc)
        return loss

    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="train")

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")

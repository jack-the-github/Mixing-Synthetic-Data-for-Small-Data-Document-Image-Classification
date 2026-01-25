import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import urllib.request
from copy import deepcopy
from urllib.error import HTTPError
from lightning.pytorch.loggers import MLFlowLogger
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

# Path to the folder where the datasets are/should be downloaded (e.g. CIFAR10)
# Path to the folder where the pretrained models are saved
CHECKPOINT_PATH = os.environ.get("PATH_CHECKPOINT", "saved_models/ContrastiveLearning/")
NOWORKERS = False


def train_simclr(batch_size, data_set, max_samples, max_epochs=500, **kwargs):
    mlf_logger = MLFlowLogger(
        experiment_name="lightning_logs",
        tracking_uri=r"src\utils\lightning_logs\mlruns",
    )
    for (
        transform
    ) in (
        Transformations.train_transforms.transforms
    ):  # ! not the transforms used get logged
        name, args = Transformations.sanitize_key(transform)
        mlf_logger.log_hyperparams({f"transform_{name}": str(args)})
    mlf_logger.log_hyperparams({"data_distribution": data_set})

    trainer = pl.Trainer(
        default_root_dir=os.path.join(CHECKPOINT_PATH, "SimCLR"),
        accelerator="auto",
        max_epochs=max_epochs,
        logger=mlf_logger,
        callbacks=[
            ModelCheckpoint(save_weights_only=True, mode="max", monitor="val_acc_top5"),
            LearningRateMonitor("epoch"),
        ],
        log_every_n_steps=1,
    )
    trainer.logger._default_hp_metric = (
        None  # Optional logging argument that we don't need
    )

    documentDataLoader = DocumentDataLoader(
        training_distribution=data_set,
        batch_size=batch_size,
        no_workers=False,
        max_samples=max_samples,
        transforms=ContrastiveTransformations(n_views=2),
    )

    train_loader, val_loader, test_loader = documentDataLoader.get_dataloaders(
        validation_set=True
    )

    pl.seed_everything(42)  # To be reproducible
    model = SimCLR(max_epochs=max_epochs, **kwargs)
    trainer.fit(model, train_loader, val_loader)
    # Load best checkpoint after training
    print(f"Best Model Path: {trainer.checkpoint_callback.best_model_path}")
    model = SimCLR.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    return model

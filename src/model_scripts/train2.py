# training.py
import os
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import random as rnd
import matplotlib.pyplot as plt

import torch
import torch.optim as optim
from torch.utils.data import Subset

import lightning as L
import torch.nn as nn
from torchsummary import summary

import optuna
from optuna.pruners import MedianPruner

import mlflow
import mlflow.pytorch

from src.data_scripts.load_data import DocumentDataLoader
from lightning.pytorch.loggers import MLFlowLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from src.data_scripts.transformations import Transformations
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.tuner import Tuner

from src.model_scripts.model_architecture.resnet50 import ResNetTransfer
from src.model_scripts.model_architecture.cnn_own import CNN
from src.model_scripts.finetuner import FineTuning
from src.utils.rnd_seed import set_seed

LR = 3e-5  # This will be used as fallback if LR finder fails
NOWORKERS = False
MODEL = ResNetTransfer
DATA_SET = "synthetic"
MAX_SAMPLES = 40000
MAX_EPOCHS = 5
USE_LR_FINDER = True  # Set to False to use manual LR
LR_FINDER_MIN_LR = 1e-11
LR_FINDER_MAX_LR = 1e-1
LR_FINDER_NUM_TRAINING = 100


def find_optimal_lr(trainer, model, train_loader):
    """
    Find optimal learning rate using PyTorch Lightning's built-in LR finder
    For Lightning 2.5.0
    """
    print("Finding optimal learning rate...")

    tuner = Tuner(trainer)
    lr_finder = tuner.lr_find(
        model,
        train_dataloaders=train_loader,
        min_lr=LR_FINDER_MIN_LR,
        max_lr=LR_FINDER_MAX_LR,
        num_training=LR_FINDER_NUM_TRAINING,
        mode="exponential",
        early_stop_threshold=4.0,
    )

    # Get suggested learning rate
    suggested_lr = lr_finder.suggestion()
    print(f"Suggested learning rate: {suggested_lr}")

    # Plot the learning rate finder results
    try:
        fig = lr_finder.plot(suggest=True, show=False)
        plt.savefig("lr_finder_plot.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Learning rate finder plot saved as 'lr_finder_plot.png'")
    except Exception as e:
        print(f"Could not save LR finder plot: {e}")

    return suggested_lr


def train_model():
    # Set seed for reproducibility
    set_seed()

    # MLflow logger
    mlf_logger = MLFlowLogger(
        experiment_name="lightning_logs",
        tracking_uri=r"src\utils\lightning_logs\mlruns",
    )
    for transform in Transformations.train_transforms.transforms:
        name, args = Transformations.sanitize_key(transform)
        mlf_logger.log_hyperparams({f"transform_{name}": str(args)})
    mlf_logger.log_hyperparams({"data_distribution": DATA_SET})

    # Data Loaders
    documentDataLoader = DocumentDataLoader(
        training_distribution=DATA_SET,
        batch_size=32,
        no_workers=NOWORKERS,
        max_samples=MAX_SAMPLES,
    )
    train_loader, val_loader, test_loader = documentDataLoader.get_dataloaders(
        validation_set=True
    )

    # Unwrap Subset to get original dataset and LabelEncoder
    test_ds = test_loader.dataset
    if isinstance(test_ds, Subset):
        test_ds = test_ds.dataset
    label_encoder = test_ds.label_encoder

    # Model initialization with initial LR
    model = MODEL()
    print(summary(model, (3, 256, 256)))
    predictionModel = FineTuning(model, lr=LR, label_encoder=label_encoder)

    # Checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        monitor="val_accuracy",
        dirpath=r"src\utils\lightning_logs\checkpoints",
        filename=f"{MODEL.__name__}" + "-{epoch:02d}-{val_accuracy:.2f}",
        save_top_k=3,
        mode="max",
        verbose=True,
    )

    # Trainer setup for LR finding
    trainer = L.Trainer(
        default_root_dir=r"src\utils\lightning_logs\mlruns\models",
        deterministic=True,
        check_val_every_n_epoch=1,
        max_epochs=MAX_EPOCHS,
        log_every_n_steps=100,
        logger=mlf_logger,
        accelerator="auto",
        enable_checkpointing=False,  # Disable for LR finder
    )

    # Find optimal learning rate if enabled
    optimal_lr = LR  # Default fallback
    if USE_LR_FINDER:
        try:
            optimal_lr = find_optimal_lr(trainer, predictionModel, train_loader)

            # Update model with optimal learning rate
            predictionModel.lr = optimal_lr
            predictionModel.configure_optimizers()  # Reconfigure optimizer with new LR

            print(f"Using optimal learning rate: {optimal_lr}")

            # Log the found learning rate
            mlf_logger.log_hyperparams(
                {"optimal_lr": optimal_lr, "lr_finder_used": True}
            )

        except Exception as e:
            print(f"LR finder failed: {e}")
            print(f"Using fallback learning rate: {LR}")
            optimal_lr = LR
            mlf_logger.log_hyperparams(
                {
                    "optimal_lr": optimal_lr,
                    "lr_finder_used": False,
                    "lr_finder_error": str(e),
                }
            )
    else:
        print(f"Using manual learning rate: {LR}")
        mlf_logger.log_hyperparams({"optimal_lr": optimal_lr, "lr_finder_used": False})

    # Reinitialize trainer for actual training (with checkpointing enabled)
    trainer = L.Trainer(
        default_root_dir=r"src\utils\lightning_logs\mlruns\models",
        deterministic=True,
        check_val_every_n_epoch=1,
        max_epochs=MAX_EPOCHS,
        log_every_n_steps=10,
        logger=mlf_logger,
        callbacks=[checkpoint_callback],
        accelerator="auto",
    )

    # Train + Test
    trainer.fit(
        model=predictionModel,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )
    trainer.test(predictionModel, dataloaders=test_loader)

    print(f"Training completed with learning rate: {optimal_lr}")


if __name__ == "__main__":
    time.sleep(12600)
    train_model()

import os
from copy import deepcopy

import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils import data
from tqdm import tqdm

# Assume these are correctly defined elsewhere in your project
from src.data_scripts.load_data import DocumentDataLoader
from src.model_scripts.contrastive_learning.pretrain_contrastive import (
    train_simclr,
    SimCLR,
)
from src.model_scripts.contrastive_learning.logistic_regression import (
    LogisticRegression,
)

# Import necessary metrics
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score
import numpy as np

# Import MLflow
import mlflow
import mlflow.pytorch

# --- Configuration ---
CHECKPOINT_PATH = "./saved_models"
os.makedirs(CHECKPOINT_PATH, exist_ok=True)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0 if os.name == "nt" else 4

# --- User-defined variables ---
NOWORKERS = False
MAX_EPOCHS = 3
DATA_SET = "synthetic"
MAX_SAMPLES = 40000
MAX_SAMPLES_REGRESSION = int(MAX_SAMPLES * 0.3)
CONTRASTIVE_MODEL_PATH = None
# --- Hardcoded num_classes ---
# Make sure this value is correct for your dataset
HARDCODED_NUM_CLASSES = (
    7  # Example value, adjust according to your actual number of classes
)


def pipeline():
    """
    Main pipeline to pre-train, extract features, and evaluate.
    """
    mlflow.set_tracking_uri(r"src\utils\lightning_logs\mlruns")
    mlflow.set_experiment("contrastive_pretraining")
    # Start MLflow run for the entire pipeline
    with mlflow.start_run():
        # Log general pipeline parameters
        mlflow.log_param("data_set", DATA_SET)
        mlflow.log_param("max_samples", MAX_SAMPLES)
        mlflow.log_param("hardcoded_num_classes", HARDCODED_NUM_CLASSES)
        simclr_model = None
        if not CONTRASTIVE_MODEL_PATH:
            print("Step 1: Training SimCLR model...")
            simclr_model = train_simclr(
                batch_size=512,
                hidden_dim=128,
                lr=5e-4,
                temperature=0.07,
                weight_decay=1e-4,
                max_epochs=MAX_EPOCHS,
                data_set=DATA_SET,
                max_samples=MAX_SAMPLES,
            )
            # Log SimCLR specific parameters (you might want to pass these from train_simclr's return)
            mlflow.log_params(
                {
                    "simclr_batch_size": 256,
                    "simclr_hidden_dim": 128,
                    "simclr_lr": 5e-4,
                    "simclr_temperature": 0.07,
                    "simclr_weight_decay": 1e-4,
                    "simclr_max_epochs": MAX_EPOCHS,
                }
            )
        else:
            simclr_model = SimCLR.load_from_checkpoint(CONTRASTIVE_MODEL_PATH)
        mlflow.set_tag("model_type", "SimCLR_LogisticRegression")

        print("\nStep 2: Preparing data loaders...")
        documentDataLoader = DocumentDataLoader(
            training_distribution=DATA_SET,
            batch_size=512,
            no_workers=False,
            max_samples=MAX_SAMPLES_REGRESSION,
        )
        train_loader, val_loader, test_loader = documentDataLoader.get_dataloaders(
            validation_set=True
        )

        print("\nStep 3: Extracting features from the pretrained model...")
        train_feats_data = prepare_data_features(simclr_model, train_loader)
        val_feats_data = prepare_data_features(simclr_model, val_loader)
        test_feats_data = prepare_data_features(simclr_model, test_loader)

        feature_dim = train_feats_data.tensors[0].shape[1]
        # Use the hardcoded number of classes
        num_classes = HARDCODED_NUM_CLASSES

        print("\nStep 4: Training and evaluating the Logistic Regression classifier...")
        logreg_model, result = train_logreg(
            batch_size=256,
            train_feats_data=train_feats_data,
            val_feats_data=val_feats_data,
            test_feats_data=test_feats_data,
            model_suffix="simclr_eval",
            feature_dim=feature_dim,
            num_classes=num_classes,
            lr=1e-3,
            weight_decay=1e-4,
            max_epochs=100,
        )

        # Log final aggregated metrics to the main MLflow run
        mlflow.log_metrics(
            {
                "train_accuracy": result["train"]["accuracy"],
                "val_accuracy": result["val"]["accuracy"],
                "test_accuracy": result["test"]["accuracy"],
                "test_cohens_kappa": result["test"]["kappa"],
                "test_f1_macro": result["test"]["f1_macro"],
                "test_precision_macro": result["test"]["precision_macro"],
                "test_recall_macro": result["test"]["recall_macro"],
            }
        )

        # Log per-class metrics
        for i in range(num_classes):
            mlflow.log_metric(f"test_f1_class_{i}", result["test"]["f1_per_class"][i])
            mlflow.log_metric(
                f"test_precision_class_{i}", result["test"]["precision_per_class"][i]
            )
            mlflow.log_metric(
                f"test_recall_class_{i}", result["test"]["recall_per_class"][i]
            )

        print(f"\nTraining finished!")
        print(f"Final Train Accuracy: {result['train']['accuracy']:.4f}")
        print(f"Final Validation Accuracy: {result['val']['accuracy']:.4f}")
        print(f"Final Test Accuracy: {result['test']['accuracy']:.4f}")

        print("\n--- Test Set Metrics ---")
        print(f"Test Kappa Score: {result['test']['kappa']:.4f}")
        print(f"Test F1 Score (Macro Avg): {result['test']['f1_macro']:.4f}")
        print(f"Test Precision (Macro Avg): {result['test']['precision_macro']:.4f}")
        print(f"Test Recall (Macro Avg): {result['test']['recall_macro']:.4f}")

        print("\nPer-class Test Metrics:")
        for i in range(num_classes):
            print(f"  Class {i}:")
            print(f"    F1 Score: {result['test']['f1_per_class'][i]:.4f}")
            print(f"    Precision: {result['test']['precision_per_class'][i]:.4f}")
            print(f"    Recall: {result['test']['recall_per_class'][i]:.4f}")

        # Log the trained Logistic Regression model
        mlflow.pytorch.log_model(logreg_model, "logistic_regression_model")

    print("MLflow run finished.")


@torch.no_grad()
def prepare_data_features(model, data_loader):
    """
    Extracts features from a pretrained model for a given dataset.
    """
    network = deepcopy(model.convnet)
    network.fc = nn.Identity()
    network.eval()
    network.to(device)

    feats, labels = [], []

    for batch in tqdm(data_loader, desc="Extracting features"):
        batch_imgs = batch["image"].to(device)
        batch_labels = batch["label_numeric"]

        batch_feats = network(batch_imgs)
        feats.append(batch_feats.detach().cpu())
        labels.append(batch_labels)

    feats = torch.cat(feats, dim=0)
    labels = torch.cat(labels, dim=0)

    # Comprehensive mapping for non-consecutive or arbitrary integer labels
    unique_labels = torch.unique(labels)
    label_to_index = {label.item(): i for i, label in enumerate(unique_labels)}
    labels = torch.tensor(
        [label_to_index[label.item()] for label in labels], dtype=torch.long
    )

    labels, idxs = labels.sort()
    feats = feats[idxs]

    return data.TensorDataset(feats, labels)


def train_logreg(
    batch_size,
    train_feats_data,
    val_feats_data,
    test_feats_data,
    model_suffix,
    max_epochs=100,
    **kwargs,
):
    """
    Trains a logistic regression classifier on extracted features and logs metrics to MLflow.
    """
    # MLflow automatically logs with PyTorch Lightning's MLFlowLogger
    # However, since we're doing manual evaluation *after* trainer.fit,
    # we'll log those specific metrics explicitly to the *current* active run.
    # We can also start a nested run for just the logistic regression training.
    mlflow.set_tracking_uri(r"src\utils\lightning_logs\mlruns")
    mlflow.set_experiment("lightning_logs")
    with mlflow.start_run(
        run_name=f"Logistic_Regression_Training_{model_suffix}", nested=True
    ):
        # Log logistic regression specific parameters
        mlflow.log_params(
            {
                "logreg_batch_size": batch_size,
                "logreg_feature_dim": kwargs["feature_dim"],
                "logreg_num_classes": kwargs["num_classes"],
                "logreg_lr": kwargs.get("lr"),
                "logreg_weight_decay": kwargs.get("weight_decay"),
                "logreg_max_epochs": max_epochs,
                "net": "Contrastive_CNN",
            }
        )

        trainer = pl.Trainer(
            default_root_dir=os.path.join(CHECKPOINT_PATH, "LogisticRegression"),
            accelerator="auto",
            devices=1,
            max_epochs=max_epochs,
            callbacks=[
                ModelCheckpoint(save_weights_only=True, mode="max", monitor="val_acc"),
                LearningRateMonitor("epoch"),
            ],
            enable_progress_bar=False,
            check_val_every_n_epoch=10,
            # If you want PyTorch Lightning to automatically log to MLflow
            # you would pass an MLFlowLogger here:
            # logger=mlflow.pytorch.MLFlowLogger(experiment_name="Logistic Regression", log_model=False)
            # However, for fine-grained control and logging per-class metrics,
            # we'll do manual logging after the trainer.fit.
        )
        trainer.logger._default_hp_metric = (
            None  # Disable default hyperparameter logging from PL if desired
        )

        train_loader = data.DataLoader(
            train_feats_data,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=True,
            num_workers=NUM_WORKERS,
        )
        val_loader = data.DataLoader(
            val_feats_data,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            num_workers=NUM_WORKERS,
        )
        test_loader = data.DataLoader(
            test_feats_data,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            num_workers=NUM_WORKERS,
        )

        pretrained_filename = os.path.join(
            CHECKPOINT_PATH, f"LogisticRegression_{model_suffix}.ckpt"
        )
        if os.path.isfile(pretrained_filename):
            print(f"Found pretrained model at {pretrained_filename}, loading...")
            model = LogisticRegression.load_from_checkpoint(pretrained_filename)
        else:
            print(
                "No pretrained logistic regression model found. Training from scratch."
            )
            pl.seed_everything(42)
            model = LogisticRegression(**kwargs)
            trainer.fit(model, train_loader, val_loader)
            model = LogisticRegression.load_from_checkpoint(
                trainer.checkpoint_callback.best_model_path
            )

        # --- Evaluation and Metric Calculation ---
        results = {}
        for name, loader in [
            ("train", train_loader),
            ("val", val_loader),
            ("test", test_loader),
        ]:
            print(f"Calculating metrics for {name} set...")
            all_preds = []
            all_labels = []
            model.eval()
            mlflow.log_param("data_set", DATA_SET)

            with torch.no_grad():
                for feats, labels in loader:
                    feats = feats.to(device)
                    logits = model(feats)
                    preds = torch.argmax(logits, dim=1)
                    all_preds.append(preds.cpu())
                    all_labels.append(labels.cpu())

            all_preds = torch.cat(all_preds).numpy()
            all_labels = torch.cat(all_labels).numpy()

            accuracy = np.mean(all_preds == all_labels)
            kappa = cohen_kappa_score(all_labels, all_preds)

            f1_per_class = f1_score(
                all_labels,
                all_preds,
                average=None,
                labels=range(HARDCODED_NUM_CLASSES),
                zero_division=0,
            )
            precision_per_class = precision_score(
                all_labels,
                all_preds,
                average=None,
                labels=range(HARDCODED_NUM_CLASSES),
                zero_division=0,
            )
            recall_per_class = recall_score(
                all_labels,
                all_preds,
                average=None,
                labels=range(HARDCODED_NUM_CLASSES),
                zero_division=0,
            )

            f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
            precision_macro = precision_score(
                all_labels, all_preds, average="macro", zero_division=0
            )
            recall_macro = recall_score(
                all_labels, all_preds, average="macro", zero_division=0
            )

            results[name] = {
                "accuracy": accuracy,
                "kappa": kappa,
                "f1_macro": f1_macro,
                "precision_macro": precision_macro,
                "recall_macro": recall_macro,
                "f1_per_class": f1_per_class,
                "precision_per_class": precision_per_class,
                "recall_per_class": recall_per_class,
            }

            # Log metrics to MLflow for the current run (the nested one)
            mlflow.log_metrics(
                {
                    f"{name}_accuracy": accuracy,
                    f"{name}_cohens_kappa": kappa,
                    f"{name}_f1_macro": f1_macro,
                    f"{name}_precision_macro": precision_macro,
                    f"{name}_recall_macro": recall_macro,
                }
            )
            for i in range(HARDCODED_NUM_CLASSES):
                mlflow.log_metric(f"{name}_f1_class_{i}", f1_per_class[i])
                mlflow.log_metric(f"{name}_precision_class_{i}", precision_per_class[i])
                mlflow.log_metric(f"{name}_recall_class_{i}", recall_per_class[i])

        # We log the model to the nested run, which will then be accessible from the parent run
        mlflow.pytorch.log_model(
            model, artifact_path=f"logistic_regression_model_{model_suffix}"
        )

        return model, results  # Return results from the nested run


if __name__ == "__main__":
    torch.cuda.empty_cache()
    pipeline()

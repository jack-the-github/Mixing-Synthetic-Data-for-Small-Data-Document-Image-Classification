import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import lightning as L
import numpy as np
from sklearn.metrics import classification_report, cohen_kappa_score


class FineTuning(L.LightningModule):
    def __init__(self, net, lr, label_encoder):
        super().__init__()
        self.net = net
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
        self.save_hyperparameters()

        # Containers to accumulate test predictions and labels
        self.test_preds = []
        self.test_targets = []
        # store the label encoder passed in
        self.label_encoder = label_encoder

    def training_step(self, batch, batch_idx):
        x, y = batch["image"], batch["label_numeric"].squeeze()
        logits = self.net(x)
        preds = logits.argmax(dim=1)

        loss = self.criterion(logits, y)
        acc = (preds == y).float().mean()

        self.log("train_loss", loss, prog_bar=True, on_step=True)
        self.log("train_accuracy", acc, on_step=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch["image"], batch["label_numeric"].squeeze()
        logits = self.net(x)
        preds = logits.argmax(dim=1)

        loss = self.criterion(logits, y)
        acc = (preds == y).float().mean()

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_accuracy", acc, prog_bar=True, sync_dist=True)
        return acc

    def test_step(self, batch, batch_idx):
        x, y = batch["image"], batch["label_numeric"].squeeze()
        logits = self.net(x)
        preds = logits.argmax(dim=1)

        # accumulate for epoch-end summary
        self.test_preds.append(preds.cpu())
        self.test_targets.append(y.cpu())

        loss = self.criterion(logits, y)
        acc = (preds == y).float().mean()
        self.log("test_loss", loss, prog_bar=True)
        self.log("test_accuracy", acc)

    def on_test_epoch_end(self):
        # concatenate all batches
        all_preds = torch.cat(self.test_preds).numpy()
        all_targets = torch.cat(self.test_targets).numpy()

        # get the human-readable class names
        classes = self.label_encoder.classes_

        # Calculate Cohen's Kappa
        kappa = cohen_kappa_score(all_targets, all_preds)

        # Log Cohen's Kappa to Lightning
        self.log("test_cohens_kappa", kappa)

        # generate report using those names
        report = classification_report(
            all_targets,
            all_preds,
            target_names=classes,
            digits=4,
            output_dict=True,
        )

        print("\n--- Test Set Results ---")
        print(f"Cohen's Kappa: {kappa:.4f}")

        # Interpret Cohen's Kappa
        if kappa < 0:
            kappa_interpretation = "Poor (worse than random)"
        elif kappa < 0.20:
            kappa_interpretation = "Slight agreement"
        elif kappa < 0.40:
            kappa_interpretation = "Fair agreement"
        elif kappa < 0.60:
            kappa_interpretation = "Moderate agreement"
        elif kappa < 0.80:
            kappa_interpretation = "Substantial agreement"
        else:
            kappa_interpretation = "Almost perfect agreement"

        print(f"Kappa Interpretation: {kappa_interpretation}")

        print("\n--- Class-Specific Test Accuracy (recall) ---")
        for class_name in classes:
            recall = report[class_name]["recall"]
            print(f"{class_name:20s}: {recall:.4f}")

        # Also log class accuracy to Lightning logs
        for i, class_name in enumerate(classes):
            self.log(f"test_class_{class_name}_recall", report[class_name]["recall"])

        # Log metrics to MLflow if available
        if self.logger:
            # Log Cohen's Kappa
            self.logger.experiment.log_metric(self.logger.run_id, "cohens_kappa", kappa)

            # Log overall metrics
            self.logger.experiment.log_metric(
                self.logger.run_id, "test_macro_avg_f1", report["macro avg"]["f1-score"]
            )

            self.logger.experiment.log_metric(
                self.logger.run_id,
                "test_weighted_avg_f1",
                report["weighted avg"]["f1-score"],
            )

            # Log each class accuracy
            for class_name in classes:
                self.logger.experiment.log_metric(
                    self.logger.run_id,
                    f"class_{class_name}_recall",
                    report[class_name]["recall"],
                )

                # Also log precision and f1-score for each class
                self.logger.experiment.log_metric(
                    self.logger.run_id,
                    f"class_{class_name}_precision",
                    report[class_name]["precision"],
                )

                self.logger.experiment.log_metric(
                    self.logger.run_id,
                    f"class_{class_name}_f1",
                    report[class_name]["f1-score"],
                )

        # Print summary statistics
        print(f"\n--- Overall Test Performance ---")
        print(f"Overall Accuracy: {report['accuracy']:.4f}")
        print(f"Macro Avg F1-Score: {report['macro avg']['f1-score']:.4f}")
        print(f"Weighted Avg F1-Score: {report['weighted avg']['f1-score']:.4f}")
        print(f"Cohen's Kappa: {kappa:.4f} ({kappa_interpretation})")

        # clear buffers
        self.test_preds.clear()
        self.test_targets.clear()

    def configure_optimizers(self):
        optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
        # log the optimizer class name
        self.logger.log_hyperparams({"optimizer": optimizer.__class__.__name__})
        return optimizer

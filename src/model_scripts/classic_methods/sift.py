import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, cohen_kappa_score
from tqdm import tqdm
import torch

from src.data_scripts.load_data import DocumentDataLoader

DATA_SET = "sampled"
MAX_SAMPLES = 0
import mlflow


def extract_sift_descriptors(data_loader, max_descriptors=100000, visualize=False):
    sift = cv2.SIFT_create()
    descs = []
    for sample in tqdm(data_loader, desc="Extracting SIFT"):
        img = sample["image"].squeeze().permute(1, 2, 0).numpy()
        gray = cv2.normalize(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, 0, 255, cv2.NORM_MINMAX
        ).astype("uint8")
        _, d = sift.detectAndCompute(gray, None)
        if d is not None:
            descs.append(d)
        if sum(d.shape[0] for d in descs) >= max_descriptors:
            break
    return np.vstack(descs)


def build_vocabulary(descriptors, n_clusters=50):
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters, batch_size=n_clusters * 20, random_state=42
    )
    kmeans.fit(descriptors)
    return kmeans


def image_to_bovw(img, kmeans):
    sift = cv2.SIFT_create()
    arr = img.squeeze().permute(1, 2, 0).numpy()
    gray = cv2.normalize(
        cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY), None, 0, 255, cv2.NORM_MINMAX
    ).astype("uint8")
    _, desc = sift.detectAndCompute(gray, None)
    hist = np.zeros(kmeans.n_clusters, dtype=float)
    if desc is not None:
        words = kmeans.predict(desc)
        for w in words:
            hist[w] += 1
        hist /= hist.sum()
    return hist


def build_dataset(data_loader, kmeans):
    X, y = [], []
    for sample in tqdm(data_loader, desc="Building dataset"):
        X.append(image_to_bovw(sample["image"], kmeans))
        y.append(sample["label_numeric"])
    return np.vstack(X), np.array(y)


if __name__ == "__main__":
    documentDataLoader = DocumentDataLoader(
        training_distribution=DATA_SET,
        batch_size=1,
        no_workers=True,
        max_samples=MAX_SAMPLES,
    )

    train_loader, val_loader, test_loader = documentDataLoader.get_dataloaders(
        validation_set=True
    )

    descriptors = extract_sift_descriptors(train_loader, max_descriptors=50000)
    kmeans = build_vocabulary(descriptors, n_clusters=50)

    X_train, y_train = build_dataset(train_loader, kmeans)
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)

    svm = SVC(kernel="linear", C=1.0, random_state=42)
    svm.fit(X_train, y_train)

    # --- Train set evaluation ---
    X_train, y_train = build_dataset(train_loader, kmeans)
    X_train = scaler.transform(X_train)
    y_pred = svm.predict(X_train)
    train_acc = accuracy_score(y_train, y_pred)
    print(f"Train Accuracy: {train_acc:.4f}")

    # --- Validation set evaluation ---
    X_val, y_val = build_dataset(val_loader, kmeans)
    X_val = scaler.transform(X_val)
    y_pred = svm.predict(X_val)
    val_acc = accuracy_score(y_val, y_pred)
    print(f"Validation Accuracy: {val_acc:.4f}")

    # --- Test set evaluation ---
    X_test, y_test = build_dataset(test_loader, kmeans)
    X_test = scaler.transform(X_test)
    y_pred = svm.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    kappa_score = cohen_kappa_score(y_test, y_pred)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Cohen's Kappa Score: {kappa_score:.4f}")

    # mlflow.set_tracking_uri(r"src\utils\lightning_logs\mlruns")
    # mlflow.set_experiment("lightning_logs")
    # mlflow.start_run()
    # mlflow.log_metric("train_accuracy", train_acc)
    # mlflow.log_metric("val_accuracy", val_acc)
    # mlflow.log_metric("test_accuracy", test_acc)
    # mlflow.log_metric("test_cohens_kappa", kappa_score)
    # mlflow.log_params(
    #    {
    #        "data_distribution": DATA_SET,
    #        "data_amount": MAX_SAMPLES if MAX_SAMPLES > 0 else "-",
    #        "net": "SIFT",
    #    }
    # )
    # mlflow.end_run()

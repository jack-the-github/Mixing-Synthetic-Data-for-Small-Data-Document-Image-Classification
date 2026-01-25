import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import matplotlib.pyplot as plt
import torch
from torchvision.transforms import v2 as T
from skimage import io
from src.data_scripts.transformations import Transformations
from src.data_scripts.load_data import DocumentDataLoader


def extract_individual_transforms(transform_pipeline):
    if isinstance(transform_pipeline, T.Compose):
        return transform_pipeline.transforms
    else:
        return [transform_pipeline]


def visualize_individual_transforms(dataset, num_examples=3):
    # Access the actual dataset and original index from Subset
    if isinstance(dataset, torch.utils.data.Subset):
        original_dataset = dataset.dataset
        base_index = dataset.indices[0]
    else:
        original_dataset = dataset
        base_index = 0

    # Load the original untransformed image using full path
    img_filename = original_dataset.error_labels.iloc[base_index, 0]
    image_path = f"{original_dataset.root_dir}/{img_filename}.jpeg"
    original_image = io.imread(image_path)

    transforms = extract_individual_transforms(Transformations.train_transforms)

    for t in transforms:
        # Skip Normalize since we don’t want it for visualization
        if isinstance(t, T.Normalize):
            continue

        fig, axs = plt.subplots(1, num_examples, figsize=(15, 5))
        fig.suptitle(f"{t.__class__.__name__}", fontsize=16)

        for i in range(num_examples):
            composed = T.Compose(
                [
                    (
                        T.ToImage()
                        if not isinstance(t, T.ToImage)
                        else T.Lambda(lambda x: x)
                    ),
                    t,
                    T.ToDtype(torch.float32, scale=True),
                ]
            )

            transformed_image = composed(original_image)

            # Convert to numpy and bring pixel values to display range
            img_np = transformed_image.permute(1, 2, 0).numpy()
            img_np = (img_np * 255).clip(0, 255).astype("uint8")

            axs[i].imshow(img_np)
            axs[i].axis("off")
            axs[i].set_xlabel(f"Example {i+1}", fontsize=12)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()


# Load dataset
data_loader = DocumentDataLoader(
    transforms=Transformations.train_transforms, no_workers=True
)
datasets = data_loader.create_datasets()
train_dataset = datasets["train"]

# Visualize transforms
visualize_individual_transforms(train_dataset, num_examples=3)

"""
dataset.py

PyTorch Dataset class for the MBDD2025 dataset.

Author: Somya Raj
Project: Explainable ResNet50 for Multi-Label Building Surface Defect Classification
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from config import IMAGE_DIR, IMAGE_SIZE


# ==========================================================
# CLASS NAMES
# ==========================================================

CLASS_NAMES = [
    "crack",
    "leakage",
    "corrosion",
    "abscission",
    "bulge"
]


# ==========================================================
# DATASET CLASS
# ==========================================================

class BuildingDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        # Read CSV
        self.data = pd.read_csv(csv_file)

        # Default image transforms
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transform

    # ------------------------------------------------------

    def __len__(self):
        return len(self.data)

    # ------------------------------------------------------

    def __getitem__(self, idx):

        # Read image filename
        image_name = self.data.loc[idx, "image"]

        # Build complete image path
        image_path = os.path.join(IMAGE_DIR, image_name)

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Apply transforms
        image = self.transform(image)

        # Read labels
        label_values = (
            self.data.loc[idx, CLASS_NAMES]
            .astype("float32")
            .to_numpy()
            .copy()
        )

        # Convert labels to tensor
        label = torch.from_numpy(label_values)

        return image, label
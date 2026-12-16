
import cv2
import numpy as np
import torch

from torch.utils.data import Dataset


class SkinLesionDataset(Dataset):
    """
    PyTorch Dataset for ISIC 2018 Task 1 skin-lesion segmentation.

    Expected manifest columns:
        Image_ID, Image_Path, Mask_Path

    Images:
        RGB uint8 -> float32 -> [0,1] -> standardized tensor

    Masks:
        Binary uint8 {0,255} -> float32 {0,1}
        Shape: [1,H,W]
    """

    def __init__(
        self,
        dataframe,
        transform=None,
        mean=(0.710491, 0.547116, 0.502974),
        std=(0.170804, 0.171182, 0.186535)
    ):
        required = ["Image_ID", "Image_Path", "Mask_Path"]

        missing = [
            column for column in required
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required manifest columns: {missing}"
            )

        if len(dataframe) == 0:
            raise ValueError("Dataset cannot be empty.")

        if any(value <= 0 for value in std):
            raise ValueError("Normalization standard deviations must be positive.")

        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.transform = transform

        self.mean = torch.tensor(
            mean, dtype=torch.float32
        ).view(3, 1, 1)

        self.std = torch.tensor(
            std, dtype=torch.float32
        ).view(3, 1, 1)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_id = str(row["Image_ID"])
        image_path = str(row["Image_Path"])
        mask_path = str(row["Mask_Path"])

        # Read RGB image
        image = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError(
                f"Unable to read image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Read grayscale mask
        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise ValueError(
                f"Unable to read mask: {mask_path}"
            )

        # Validate original geometry
        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Image-mask geometry mismatch: {image_id}"
            )

        # Validate original binary mask
        original_values = set(
            np.unique(mask).tolist()
        )

        if not original_values.issubset({0, 255}):
            raise ValueError(
                f"Invalid original mask values: {original_values}"
            )

        # Apply synchronized image-mask transform
        if self.transform is not None:
            transformed = self.transform(
                image=image,
                mask=mask
            )

            image = transformed["image"]
            mask = transformed["mask"]

        # Validate augmented geometry
        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Augmented geometry mismatch: {image_id}"
            )

        # Validate augmented binary mask
        mask_values = set(
            np.unique(mask).tolist()
        )

        if not mask_values.issubset({0, 255}):
            raise ValueError(
                f"Invalid augmented mask values: {mask_values}"
            )

        # Convert RGB image to [0,1]
        image = image.astype(
            np.float32
        ) / 255.0

        # Convert HWC -> CHW
        image = torch.from_numpy(
            np.ascontiguousarray(
                image.transpose(2, 0, 1)
            )
        )

        # Dataset-specific RGB standardization
        image = (image - self.mean) / self.std

        # Convert binary mask to {0.0,1.0}
        mask = (
            mask.astype(np.float32) / 255.0
        )

        mask = torch.from_numpy(
            np.ascontiguousarray(mask)
        ).unsqueeze(0)

        return {
            "image": image,
            "mask": mask,
            "image_id": image_id
        }

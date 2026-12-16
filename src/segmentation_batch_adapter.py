import torch


class SegmentationBatchAdapter:
    """
    Convert dictionary segmentation batches into
    (images, masks) tuples for the training engine.
    """

    def __init__(self, dataloader):
        self.dataloader = dataloader

    def __iter__(self):
        for batch in self.dataloader:

            if not isinstance(batch, dict):
                raise TypeError(
                    "Expected dictionary batch."
                )

            if "image" not in batch or "mask" not in batch:
                raise KeyError(
                    "Missing image or mask key."
                )

            images = batch["image"]
            masks = batch["mask"]

            if not isinstance(images, torch.Tensor):
                raise TypeError("Images must be tensors.")

            if not isinstance(masks, torch.Tensor):
                raise TypeError("Masks must be tensors.")

            yield images, masks

    def __len__(self):
        return len(self.dataloader)

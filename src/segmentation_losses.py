
import torch
import torch.nn as nn


def binary_cross_entropy_loss(logits, targets):
    """Numerically stable BCE loss for raw segmentation logits."""
    if logits.shape != targets.shape:
        raise ValueError("Logits and targets must have identical shapes.")

    return nn.functional.binary_cross_entropy_with_logits(
        logits, targets
    )


def soft_dice_loss(logits, targets, smooth=1e-6):
    """Soft Dice loss calculated independently for each sample."""
    if logits.shape != targets.shape:
        raise ValueError("Logits and targets must have identical shapes.")

    probabilities = torch.sigmoid(logits)

    dimensions = (1, 2, 3)

    intersection = torch.sum(
        probabilities * targets, dim=dimensions
    )

    denominator = (
        torch.sum(probabilities, dim=dimensions)
        + torch.sum(targets, dim=dimensions)
    )

    dice_score = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1.0 - dice_score.mean()


def combined_segmentation_loss(
    logits,
    targets,
    bce_weight=0.5,
    dice_weight=0.5,
    smooth=1e-6
):
    """Weighted combination of BCE and Soft Dice losses."""

    if logits.shape != targets.shape:
        raise ValueError("Logits and targets must have identical shapes.")

    if abs((bce_weight + dice_weight) - 1.0) > 1e-8:
        raise ValueError("Loss weights must sum to 1.")

    bce = binary_cross_entropy_loss(logits, targets)

    dice = soft_dice_loss(
        logits, targets, smooth=smooth
    )

    total = bce_weight * bce + dice_weight * dice

    return total, bce, dice

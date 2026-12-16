
import torch


def _unpack_batch(batch):
    """
    Extract image and mask tensors.

    Supported batch formats:
      1. Dictionary with 'image' and 'mask' keys.
      2. Tuple/list containing images and masks.
    """

    if isinstance(batch, dict):
        if "image" not in batch or "mask" not in batch:
            raise KeyError(
                "Dictionary batch must contain 'image' and 'mask'."
            )

        images = batch["image"]
        masks = batch["mask"]

    elif isinstance(batch, (tuple, list)):
        if len(batch) < 2:
            raise ValueError(
                "Tuple/list batch must contain images and masks."
            )

        images = batch[0]
        masks = batch[1]

    else:
        raise TypeError(
            f"Unsupported batch type: {type(batch).__name__}"
        )

    if not isinstance(images, torch.Tensor):
        raise TypeError("Images must be PyTorch tensors.")

    if not isinstance(masks, torch.Tensor):
        raise TypeError("Masks must be PyTorch tensors.")

    return images, masks


def _extract_loss(loss_result):
    """
    Support scalar loss or combined loss tuple:
    (total_loss, bce_loss, dice_loss).
    """

    if isinstance(loss_result, (tuple, list)):
        if not loss_result:
            raise ValueError("Loss function returned an empty result.")

        loss = loss_result[0]

    else:
        loss = loss_result

    if not isinstance(loss, torch.Tensor):
        raise TypeError("Training loss must be a PyTorch Tensor.")

    if loss.ndim != 0:
        raise ValueError("Training loss must be a scalar.")

    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite loss detected.")

    return loss


def _calculate_metrics(logits, targets, threshold=0.5, eps=1e-7):
    probabilities = torch.sigmoid(logits)

    predictions = probabilities >= threshold
    targets = targets >= 0.5

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    intersection = (predictions & targets).sum().float()
    predicted_pixels = predictions.sum().float()
    target_pixels = targets.sum().float()
    union = (predictions | targets).sum().float()

    dice = (
        2.0 * intersection + eps
    ) / (
        predicted_pixels + target_pixels + eps
    )

    iou = (
        intersection + eps
    ) / (
        union + eps
    )

    return dice.item(), iou.item()


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    loss_fn,
    device,
    max_grad_norm=1.0,
    threshold=0.5
):
    if len(dataloader) == 0:
        raise ValueError("Training DataLoader is empty.")

    model.train()

    total_loss = 0.0
    total_samples = 0

    total_intersection = 0.0
    total_predicted = 0.0
    total_target = 0.0
    total_union = 0.0

    gradient_norms = []

    for batch in dataloader:

        images, masks = _unpack_batch(batch)

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        if logits.shape != masks.shape:
            raise ValueError(
                f"Output/target shape mismatch: "
                f"{logits.shape} vs {masks.shape}"
            )

        loss = _extract_loss(loss_fn(logits, masks))

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=max_grad_norm
        )

        if not torch.isfinite(grad_norm).item():
            raise FloatingPointError(
                "Non-finite gradient norm detected."
            )

        gradient_norms.append(
            float(grad_norm.detach().cpu().item())
        )

        optimizer.step()

        batch_size = images.size(0)
        total_samples += batch_size

        total_loss += loss.detach().item() * batch_size

        with torch.no_grad():

            predictions = torch.sigmoid(logits) >= threshold
            targets = masks >= 0.5

            total_intersection += (
                predictions & targets
            ).sum().item()

            total_predicted += predictions.sum().item()
            total_target += targets.sum().item()

            total_union += (
                predictions | targets
            ).sum().item()

    eps = 1e-7

    return {
        "loss": total_loss / total_samples,

        "dice_score": (
            2.0 * total_intersection + eps
        ) / (
            total_predicted + total_target + eps
        ),

        "iou_score": (
            total_intersection + eps
        ) / (
            total_union + eps
        ),

        "samples": total_samples,
        "batches": len(dataloader),

        "mean_gradient_norm": (
            sum(gradient_norms) / len(gradient_norms)
        )
    }


def validate_one_epoch(
    model,
    dataloader,
    loss_fn,
    device,
    threshold=0.5
):
    if len(dataloader) == 0:
        raise ValueError("Validation DataLoader is empty.")

    previous_mode = model.training
    model.eval()

    total_loss = 0.0
    total_samples = 0

    total_intersection = 0.0
    total_predicted = 0.0
    total_target = 0.0
    total_union = 0.0

    try:

        with torch.no_grad():

            for batch in dataloader:

                images, masks = _unpack_batch(batch)

                images = images.to(device)
                masks = masks.to(device)

                logits = model(images)

                if logits.shape != masks.shape:
                    raise ValueError(
                        f"Output/target shape mismatch: "
                        f"{logits.shape} vs {masks.shape}"
                    )

                loss = _extract_loss(loss_fn(logits, masks))

                batch_size = images.size(0)
                total_samples += batch_size

                total_loss += loss.item() * batch_size

                predictions = torch.sigmoid(logits) >= threshold
                targets = masks >= 0.5

                total_intersection += (
                    predictions & targets
                ).sum().item()

                total_predicted += predictions.sum().item()
                total_target += targets.sum().item()

                total_union += (
                    predictions | targets
                ).sum().item()

    finally:
        model.train(previous_mode)

    eps = 1e-7

    return {
        "loss": total_loss / total_samples,

        "dice_score": (
            2.0 * total_intersection + eps
        ) / (
            total_predicted + total_target + eps
        ),

        "iou_score": (
            total_intersection + eps
        ) / (
            total_union + eps
        ),

        "samples": total_samples,
        "batches": len(dataloader)
    }

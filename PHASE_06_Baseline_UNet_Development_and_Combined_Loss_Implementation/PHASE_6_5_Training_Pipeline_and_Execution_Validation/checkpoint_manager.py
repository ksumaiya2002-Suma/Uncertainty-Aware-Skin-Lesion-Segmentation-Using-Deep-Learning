
import os
import torch
import tempfile


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler=None,
    epoch=0,
    metrics=None,
    configuration=None
):
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)

    checkpoint = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "metrics": metrics or {},
        "configuration": configuration or {}
    }

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=directory,
            suffix=".tmp",
            delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name

        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)

    except Exception:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise

    return path


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    map_location="cpu"
):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if scheduler is not None:
        scheduler_state = checkpoint.get("scheduler_state_dict")

        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)

    return checkpoint

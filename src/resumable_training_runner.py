
import os
import math
import time
import torch

from training_engine import train_one_epoch, validate_one_epoch
from checkpoint_manager import save_checkpoint, load_checkpoint
from training_logger import append_epoch_log


def run_training(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    loss_fn,
    device,
    config,
    checkpoint_dir,
    log_dir,
    resume=False,
):

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    latest_path = os.path.join(
        checkpoint_dir, "latest_checkpoint.pth"
    )
    best_path = os.path.join(
        checkpoint_dir, "best_checkpoint.pth"
    )

    csv_path = os.path.join(log_dir, "training_history.csv")
    json_path = os.path.join(log_dir, "training_history.json")

    max_epochs = int(config["training"]["maximum_epochs"])
    patience = int(config["training"]["early_stopping_patience"])
    min_delta = float(
        config["training"]["early_stopping_min_delta"]
    )
    max_grad_norm = float(
        config["training"]["gradient_clipping_max_norm"]
    )

    start_epoch = 1
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    if resume:
        if not os.path.isfile(latest_path):
            raise FileNotFoundError(
                "Resume requested but latest checkpoint is missing."
            )

        checkpoint = load_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler,
            map_location=device,
        )

        start_epoch = int(checkpoint["epoch"]) + 1

        metrics = checkpoint.get("metrics") or {}

        best_val_loss = float(
            metrics.get("best_validation_loss", float("inf"))
        )

        epochs_without_improvement = int(
            metrics.get("epochs_without_improvement", 0)
        )

    history = []

    if start_epoch > max_epochs:
        return {
            "status": "already_completed",
            "start_epoch": start_epoch,
            "history": history,
            "best_validation_loss": best_val_loss,
        }

    for epoch in range(start_epoch, max_epochs + 1):

        epoch_start = time.time()

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            max_grad_norm=max_grad_norm,
        )

        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        train_loss = float(train_metrics["loss"])
        val_loss = float(val_metrics["loss"])

        if not math.isfinite(train_loss):
            raise FloatingPointError(
                f"Non-finite training loss at epoch {epoch}."
            )

        if not math.isfinite(val_loss):
            raise FloatingPointError(
                f"Non-finite validation loss at epoch {epoch}."
            )

        # Record the learning rate USED during this epoch.
        current_lr = float(optimizer.param_groups[0]["lr"])

        if not math.isfinite(current_lr) or current_lr <= 0:
            raise ValueError(
                f"Invalid learning rate before scheduler step: {current_lr}"
            )

        improved = val_loss < (best_val_loss - min_delta)

        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_duration = time.time() - epoch_start

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "dice_score": float(val_metrics["dice_score"]),
            "iou_score": float(val_metrics["iou_score"]),
            "learning_rate": current_lr,
            "epoch_duration_seconds": float(epoch_duration),
        }

        # Write the actual epoch learning rate to the logs.
        append_epoch_log(csv_path, json_path, record)
        history.append(record)

        # Update scheduler for the NEXT epoch.
        if isinstance(
            scheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau
        ):
            scheduler.step(val_loss)

        elif scheduler is not None:
            scheduler.step()

        next_lr = float(optimizer.param_groups[0]["lr"])

        if not math.isfinite(next_lr) or next_lr <= 0:
            raise ValueError(
                f"Scheduler produced invalid next learning rate: {next_lr}"
            )

        checkpoint_metrics = {
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "best_validation_loss": best_val_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "dice_score": record["dice_score"],
            "iou_score": record["iou_score"],
        }

        checkpoint_configuration = {
            "experiment_id": config["experiment_id"],
            "maximum_epochs": max_epochs,
            "monitor_metric": "validation_loss",
        }

        # Save the latest state after scheduler update.
        save_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metrics=checkpoint_metrics,
            configuration=checkpoint_configuration,
        )

        if improved:
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=checkpoint_metrics,
                configuration=checkpoint_configuration,
            )

        if epochs_without_improvement >= patience:
            break

    return {
        "status": "completed",
        "start_epoch": start_epoch,
        "last_epoch": history[-1]["epoch"] if history else start_epoch - 1,
        "epochs_run": len(history),
        "best_validation_loss": best_val_loss,
        "history": history,
        "latest_checkpoint": latest_path,
        "best_checkpoint": best_path,
        "csv_log": csv_path,
        "json_log": json_path,
    }

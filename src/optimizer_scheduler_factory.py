
import torch
import torch.optim as optim


OPTIMIZER_CONFIGS = {
    "C1_AdamW": {
        "name": "AdamW",
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "betas": (0.9, 0.999),
        "eps": 1e-8
    },
    "C2_Adam": {
        "name": "Adam",
        "lr": 1e-4,
        "weight_decay": 0.0,
        "betas": (0.9, 0.999),
        "eps": 1e-8
    },
    "C3_SGD": {
        "name": "SGD",
        "lr": 1e-2,
        "weight_decay": 1e-4,
        "momentum": 0.9,
        "nesterov": True
    }
}


SCHEDULER_CONFIGS = {
    "S1_ReduceLROnPlateau": {
        "name": "ReduceLROnPlateau",
        "mode": "min",
        "factor": 0.5,
        "patience": 3,
        "min_lr": 1e-7
    },
    "S2_CosineAnnealingLR": {
        "name": "CosineAnnealingLR",
        "T_max": 30,
        "eta_min": 1e-7
    }
}


def build_optimizer(model, optimizer_name="C1_AdamW"):
    if optimizer_name not in OPTIMIZER_CONFIGS:
        raise ValueError(
            f"Unknown optimizer configuration: {optimizer_name}"
        )

    parameters = [
        p for p in model.parameters() if p.requires_grad
    ]

    if not parameters:
        raise ValueError("Model has no trainable parameters.")

    config = OPTIMIZER_CONFIGS[optimizer_name]

    if config["name"] == "AdamW":
        return optim.AdamW(
            parameters,
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            betas=config["betas"],
            eps=config["eps"]
        )

    if config["name"] == "Adam":
        return optim.Adam(
            parameters,
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            betas=config["betas"],
            eps=config["eps"]
        )

    if config["name"] == "SGD":
        return optim.SGD(
            parameters,
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            momentum=config["momentum"],
            nesterov=config["nesterov"]
        )

    raise ValueError("Unsupported optimizer.")


def build_scheduler(optimizer, scheduler_name):
    if scheduler_name not in SCHEDULER_CONFIGS:
        raise ValueError(
            f"Unknown scheduler configuration: {scheduler_name}"
        )

    config = SCHEDULER_CONFIGS[scheduler_name]

    if config["name"] == "ReduceLROnPlateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config["mode"],
            factor=config["factor"],
            patience=config["patience"],
            min_lr=config["min_lr"]
        )

    if config["name"] == "CosineAnnealingLR":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["T_max"],
            eta_min=config["eta_min"]
        )

    raise ValueError("Unsupported scheduler.")

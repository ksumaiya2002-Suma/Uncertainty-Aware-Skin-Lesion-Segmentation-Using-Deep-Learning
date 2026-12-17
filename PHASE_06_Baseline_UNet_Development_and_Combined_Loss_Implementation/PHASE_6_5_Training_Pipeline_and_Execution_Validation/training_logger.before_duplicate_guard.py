
import os
import csv
import json


LOG_FIELDS = [
    "epoch",
    "train_loss",
    "validation_loss",
    "dice_score",
    "iou_score",
    "learning_rate",
    "epoch_duration_seconds"
]


def append_epoch_log(csv_path, json_path, record):

    missing = [
        field for field in LOG_FIELDS
        if field not in record
    ]

    if missing:
        raise ValueError(
            f"Missing required log fields: {missing}"
        )

    normalized = {}

    for field in LOG_FIELDS:
        value = record[field]

        if isinstance(value, bool):
            raise ValueError(f"Invalid Boolean value: {field}")

        if not isinstance(value, (int, float)):
            raise TypeError(f"Invalid numeric value: {field}")

        if not float("-inf") < float(value) < float("inf"):
            raise ValueError(f"Non-finite value: {field}")

        normalized[field] = value

    if normalized["epoch"] < 1:
        raise ValueError("Epoch must be at least 1.")

    if normalized["epoch"] != int(normalized["epoch"]):
        raise ValueError("Epoch must be an integer.")

    if normalized["epoch_duration_seconds"] < 0:
        raise ValueError("Epoch duration cannot be negative.")

    for metric in [
        "dice_score",
        "iou_score"
    ]:
        if not 0 <= normalized[metric] <= 1:
            raise ValueError(f"{metric} must be between 0 and 1.")

    if normalized["learning_rate"] <= 0:
        raise ValueError("Learning rate must be positive.")

    for loss_name in ["train_loss", "validation_loss"]:
        if normalized[loss_name] < 0:
            raise ValueError(f"{loss_name} cannot be negative.")

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    file_exists = os.path.isfile(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=LOG_FIELDS
        )

        if not file_exists or os.path.getsize(csv_path) == 0:
            writer.writeheader()

        writer.writerow(normalized)

    records = []

    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as file:
            records = json.load(file)

    records.append(normalized)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, allow_nan=False)

    return normalized


def read_epoch_logs(csv_path, json_path):

    with open(csv_path, "r", encoding="utf-8") as file:
        csv_records = list(csv.DictReader(file))

    with open(json_path, "r", encoding="utf-8") as file:
        json_records = json.load(file)

    return csv_records, json_records

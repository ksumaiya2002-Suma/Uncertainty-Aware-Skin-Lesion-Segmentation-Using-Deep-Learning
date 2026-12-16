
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

    epoch = normalized["epoch"]

    if epoch < 1 or epoch != int(epoch):
        raise ValueError("Epoch must be a positive integer.")

    if normalized["epoch_duration_seconds"] < 0:
        raise ValueError("Epoch duration cannot be negative.")

    for metric in ["dice_score", "iou_score"]:
        if not 0 <= normalized[metric] <= 1:
            raise ValueError(f"{metric} must be between 0 and 1.")

    if normalized["learning_rate"] <= 0:
        raise ValueError("Learning rate must be positive.")

    for loss_name in ["train_loss", "validation_loss"]:
        if normalized[loss_name] < 0:
            raise ValueError(f"{loss_name} cannot be negative.")

    csv_records = []
    json_records = []

    if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:

        with open(csv_path, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            if reader.fieldnames != LOG_FIELDS:
                raise ValueError("Existing CSV header mismatch.")

            csv_records = list(reader)

    if os.path.isfile(json_path):

        with open(json_path, "r", encoding="utf-8") as file:
            json_records = json.load(file)

        if not isinstance(json_records, list):
            raise ValueError("JSON history must be a list.")

    csv_epochs = [
        int(float(record["epoch"]))
        for record in csv_records
    ]

    json_epochs = [
        int(record["epoch"])
        for record in json_records
    ]

    if len(csv_epochs) != len(set(csv_epochs)):
        raise ValueError("Existing CSV contains duplicate epochs.")

    if len(json_epochs) != len(set(json_epochs)):
        raise ValueError("Existing JSON contains duplicate epochs.")

    if csv_epochs != json_epochs:
        raise ValueError("CSV and JSON epoch histories are inconsistent.")

    if int(epoch) in csv_epochs:
        raise ValueError(
            f"Epoch {int(epoch)} already exists. Duplicate rejected."
        )

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)

    csv_exists = (
        os.path.isfile(csv_path)
        and os.path.getsize(csv_path) > 0
    )

    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=LOG_FIELDS
        )

        if not csv_exists:
            writer.writeheader()

        writer.writerow(normalized)

    json_records.append(normalized)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            json_records,
            file,
            indent=4,
            allow_nan=False
        )

    return normalized


def read_epoch_logs(csv_path, json_path):

    with open(csv_path, "r", encoding="utf-8") as file:
        csv_records = list(csv.DictReader(file))

    with open(json_path, "r", encoding="utf-8") as file:
        json_records = json.load(file)

    return csv_records, json_records

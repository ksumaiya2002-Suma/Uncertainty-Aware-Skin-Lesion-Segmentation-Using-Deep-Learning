
import json
import inspect
import cv2
import albumentations as A


INTERPOLATION_MAP = {
    "INTER_NEAREST": cv2.INTER_NEAREST,
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_LANCZOS4": cv2.INTER_LANCZOS4
}

BORDER_MAP = {
    "BORDER_CONSTANT": cv2.BORDER_CONSTANT,
    "BORDER_REPLICATE": cv2.BORDER_REPLICATE,
    "BORDER_REFLECT": cv2.BORDER_REFLECT,
    "BORDER_WRAP": cv2.BORDER_WRAP,
    "BORDER_REFLECT_101": cv2.BORDER_REFLECT_101
}

PARAMETER_ALIASES = {
    "limit_degrees": "limit",
    "image_interpolation": "interpolation",
    "image_fill": "fill",
    "mask_fill": "fill_mask",
    "saturation_shift_limit": "sat_shift_limit",
    "value_shift_limit": "val_shift_limit"
}


def _convert_constant(value, mapping, parameter_name):

    if isinstance(value, str):

        if value not in mapping:
            raise ValueError(
                f"Unsupported {parameter_name}: {value}"
            )

        return mapping[value]

    return value


def _build_transform(item):

    name = item["name"]

    probability = float(
        item.get("probability", item.get("p", 1.0))
    )

    if not 0 <= probability <= 1:
        raise ValueError(
            f"Invalid probability for {name}"
        )

    if not hasattr(A, name):
        raise ValueError(
            f"Transform unavailable: {name}"
        )

    transform_class = getattr(A, name)

    signature = inspect.signature(
        transform_class.__init__
    )

    allowed = {
        key for key in signature.parameters
        if key not in ["self", "p"]
    }

    parameters = {}

    for original_key, value in item.items():

        if original_key in ["name", "probability", "p"]:
            continue

        mapped_key = PARAMETER_ALIASES.get(
            original_key, original_key
        )

        if mapped_key not in allowed:
            raise ValueError(
                f"{name}: unsupported parameter "
                f"{original_key} -> {mapped_key}"
            )

        if mapped_key in [
            "interpolation",
            "mask_interpolation"
        ]:
            value = _convert_constant(
                value,
                INTERPOLATION_MAP,
                mapped_key
            )

        if mapped_key == "border_mode":
            value = _convert_constant(
                value,
                BORDER_MAP,
                mapped_key
            )

        if isinstance(value, list):
            value = tuple(value)

        parameters[mapped_key] = value

    return transform_class(
        **parameters,
        p=probability
    )


def build_training_augmentation(config_path, seed=42):

    with open(config_path, "r") as file:
        config = json.load(file)

    geometric = config.get(
        "geometric_augmentations", []
    )

    photometric = config.get(
        "photometric_augmentations", []
    )

    if len(geometric) != 4 or len(photometric) != 4:
        raise ValueError(
            "Expected four geometric and four photometric transforms."
        )

    transforms = [
        _build_transform(item)
        for item in geometric + photometric
    ]

    return A.Compose(
        transforms,
        seed=seed
    )


def build_evaluation_augmentation():

    # Identity pipeline: no random augmentation.
    return A.Compose([])


def get_augmentation_policy():

    return {
        "training": "random_augmentation_enabled",
        "validation": "no_random_augmentation",
        "test": "no_random_augmentation"
    }

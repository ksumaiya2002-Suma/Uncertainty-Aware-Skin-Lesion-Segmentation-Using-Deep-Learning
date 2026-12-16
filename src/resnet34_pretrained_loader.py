
import hashlib
import torch

def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_resnet34_pretrained_encoder(
    model,
    weights_path,
    expected_sha256
):
    """
    Load official ResNet34 ImageNet weights into the exact
    matching encoder submodule of a segmentation model.

    Does not train, save checkpoints, or modify source files.
    """

    actual_hash = _sha256_file(weights_path)

    if actual_hash != expected_sha256:
        raise ValueError("Pretrained weight SHA256 mismatch.")

    pretrained = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True
    )

    pretrained_encoder = {
        key: value
        for key, value in pretrained.items()
        if not key.startswith("fc.")
    }

    if len(pretrained_encoder) != 180:
        raise ValueError(
            f"Expected 180 encoder tensors; "
            f"found {len(pretrained_encoder)}."
        )

    candidates = []

    for module_name, submodule in model.named_modules():
        current_state = submodule.state_dict()

        exact_matches = [
            key
            for key, value in pretrained_encoder.items()
            if key in current_state
            and tuple(current_state[key].shape) == tuple(value.shape)
        ]

        if len(exact_matches) == 180:
            candidates.append(
                (module_name, submodule, current_state)
            )

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected one exact ResNet34 encoder candidate; "
            f"found {len(candidates)}."
        )

    encoder_name, encoder, current_state = candidates[0]

    merged_state = {
        key: value.detach().clone()
        for key, value in current_state.items()
    }

    for key, value in pretrained_encoder.items():
        if key not in merged_state:
            raise KeyError(f"Missing encoder key: {key}")

        if tuple(merged_state[key].shape) != tuple(value.shape):
            raise ValueError(f"Shape mismatch: {key}")

        merged_state[key] = value.clone()

    load_result = encoder.load_state_dict(
        merged_state,
        strict=True
    )

    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Strict encoder loading returned incompatible keys."
        )

    loaded_state = encoder.state_dict()

    exact_matches = sum(
        torch.equal(
            loaded_state[key].detach().cpu(),
            expected_tensor
        )
        for key, expected_tensor in pretrained_encoder.items()
    )

    if exact_matches != 180:
        raise RuntimeError(
            f"Only {exact_matches}/180 encoder tensors matched."
        )

    return {
        "status": "PRETRAINED_ENCODER_LOADED",
        "encoder_module_name": encoder_name,
        "encoder_tensor_count": len(pretrained_encoder),
        "exact_tensor_matches": exact_matches,
        "missing_keys": load_result.missing_keys,
        "unexpected_keys": load_result.unexpected_keys,
        "sha256": actual_hash
    }

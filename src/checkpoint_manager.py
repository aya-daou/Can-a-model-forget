from pathlib import Path

import torch

from experiment_log import validate_run_id


def save_checkpoint(
    model,
    run_id,
    checkpoint_dir="checkpoints"
):

    validate_run_id(run_id)

    directory = Path(checkpoint_dir)
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    path = directory / f"{run_id}.pt"

    if path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {path}"
        )

    state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }

    temporary_path = directory / f"{run_id}.tmp"

    torch.save(
        state_dict,
        temporary_path
    )

    temporary_path.replace(path)

    return path


def load_checkpoint(
    model,
    checkpoint_path,
    device="cpu"
):

    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    state_dict = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(device)

    return model
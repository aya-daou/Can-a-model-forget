from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from medmnist import PathMNIST


@dataclass
class SplitIDs:
    forget: np.ndarray
    retain: np.ndarray
    non_member: np.ndarray
    retain_tuning: np.ndarray

    def validate(self, total_samples):

        groups = {
            "forget": self.forget,
            "retain": self.retain,
            "non_member": self.non_member,
            "retain_tuning": self.retain_tuning
        }

        for name, ids in groups.items():

            if ids.ndim != 1:
                raise ValueError(f"{name}: IDs must be 1D")

            if not np.issubdtype(ids.dtype, np.integer):
                raise ValueError(f"{name}: IDs must be integers")

            if len(ids) == 0:
                raise ValueError(f"{name}: Empty split")

            if len(np.unique(ids)) != len(ids):
                raise ValueError(f"{name}: Duplicate IDs")

            if np.any(ids < 0) or np.any(ids >= total_samples):
                raise ValueError(f"{name}: Invalid IDs")

        forget = set(self.forget.tolist())
        retain = set(self.retain.tolist())
        non_member = set(self.non_member.tolist())
        retain_tuning = set(self.retain_tuning.tolist())

        if forget & retain:
            raise ValueError("Forget and retain sets overlap")

        if forget & non_member:
            raise ValueError("Forget and non-member sets overlap")

        if retain & non_member:
            raise ValueError("Retain and non-member sets overlap")

        if not retain_tuning.issubset(retain):
            raise ValueError("Invalid retain tuning subset")

        return True


def create_debug_ids(total_samples, seed=1):

    rng = np.random.default_rng(seed)
    indices = rng.permutation(total_samples)

    non_member = indices[:100]
    forget = indices[100:200]
    retain = indices[200:1200]
    retain_tuning = retain[:200]

    return SplitIDs(
        forget=forget,
        retain=retain,
        non_member=non_member,
        retain_tuning=retain_tuning
    )


def to_tensors(
    images,
    labels,
    device="cpu",
    mean=None,
    std=None
):

    images = (
        torch.from_numpy(images)
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        .div_(255.0)
    )

    labels = torch.from_numpy(
        labels.reshape(-1)
    ).long()

    if (mean is None) != (std is None):
        raise ValueError("Provide both mean and std")

    if mean is not None:
        mean = torch.tensor(mean).view(1, 3, 1, 1)
        std = torch.tensor(std).view(1, 3, 1, 1)

        if torch.any(std <= 0):
            raise ValueError("Standard deviations must be positive")

        images = (images - mean) / std

    return images.to(device), labels.to(device)


def make_loader(
    images,
    labels,
    batch_size=128,
    shuffle=False,
    seed=1
):

    dataset = TensorDataset(images, labels)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=False
    )


def build_loaders(
    split_ids=None,
    data_dir="data",
    batch_size=128,
    seed=1,
    device="cpu",
    mean=None,
    std=None,
    debug=False
):

    Path(data_dir).mkdir(
        parents=True,
        exist_ok=True
    )

    train = PathMNIST(
        split="train",
        root=data_dir,
        download=True,
        size=28
    )

    val = PathMNIST(
        split="val",
        root=data_dir,
        download=True,
        size=28
    )

    test = PathMNIST(
        split="test",
        root=data_dir,
        download=True,
        size=28
    )

    if debug:

        if split_ids is not None:
            raise ValueError(
                "Do not mix debug and frozen IDs"
            )

        split_ids = create_debug_ids(
            len(train), seed
        )

    elif split_ids is None:

        raise ValueError(
            "Frozen experimental IDs are required"
        )

    split_ids.validate(len(train))

    if not debug:

        covered_ids = np.concatenate([
            split_ids.forget,
            split_ids.retain,
            split_ids.non_member
        ])

        if len(covered_ids) != len(train):
            raise ValueError(
                "Experimental splits do not cover "
                "the complete official training population"
            )

        expected_tuning_size = min(
            5000, len(split_ids.retain)
        )

        if len(split_ids.retain_tuning) != expected_tuning_size:
            raise ValueError(
                "Incorrect retain tuning subset size"
            )

    forget_images, forget_labels = to_tensors(
        train.imgs[split_ids.forget],
        train.labels[split_ids.forget],
        device,
        mean,
        std
    )

    retain_images, retain_labels = to_tensors(
        train.imgs[split_ids.retain],
        train.labels[split_ids.retain],
        device,
        mean,
        std
    )

    retain_positions = {
        int(sample_id): position
        for position, sample_id
        in enumerate(split_ids.retain)
    }

    tuning_positions = torch.tensor(
        [
            retain_positions[int(sample_id)]
            for sample_id in split_ids.retain_tuning
        ],
        dtype=torch.long,
        device=device
    )

    tuning_images = retain_images[tuning_positions]
    tuning_labels = retain_labels[tuning_positions]

    loaders = {
        "forget": make_loader(
            forget_images, forget_labels,
            batch_size, True, seed
        ),

        "retain": make_loader(
            retain_images, retain_labels,
            batch_size, True, seed
        ),

        "forget_eval": make_loader(
            forget_images, forget_labels,
            batch_size, False, seed
        ),

        "retain_eval": make_loader(
            retain_images, retain_labels,
            batch_size, False, seed
        ),

        "retain_tuning": make_loader(
            tuning_images, tuning_labels,
            batch_size, False, seed
        )
    }

    for name, dataset in [
        ("validation", val),
        ("test", test)
    ]:

        images = dataset.imgs
        labels = dataset.labels

        if debug:
            images = images[:256]
            labels = labels[:256]

        images, labels = to_tensors(
            images,
            labels,
            device,
            mean,
            std
        )

        loaders[name] = make_loader(
            images,
            labels,
            batch_size,
            False,
            seed
        )

    return loaders, split_ids

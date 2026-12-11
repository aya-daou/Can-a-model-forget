"""Shared experiment identifiers, schema, validation and atomic CSV logging."""
from __future__ import annotations
import csv
import os
import re
from pathlib import Path

METHODS = {"none", "ft", "ga", "rl", "salun", "scrub"}
STAGES = {"orig", "retrain", "unlearn", "shadow"}
FORGET_SETS = {"all", "rand", "class"}
RUN_COLUMNS = [
    "run_id", "stage", "forget_set", "method", "seed", "configuration_id",
    "epochs", "optimizer", "learning_rate", "mask_fraction", "mask_selected",
    "mask_total", "steps", "forward_examples", "backward_examples",
    "wall_seconds", "gpu_type", "platform", "checkpoint_path", "notes",
]
EPOCH_COLUMNS = [
    "run_id", "epoch", "forget_accuracy", "retain_accuracy",
    "validation_accuracy", "validation_remaining_accuracy", "validation_forgotten_accuracy",
    "steps_cumulative", "forward_examples_cumulative", "backward_examples_cumulative",
    "wall_seconds_cumulative",
]
RUN_PATTERN = re.compile(
    r"^(orig|retrain|unlearn)-(all|rand|class)-(none|ft|ga|rl|salun|scrub)-s([1-9][0-9]*)$"
)
SHADOW_PATTERN = re.compile(r"^shadow-all-none-k([1-9][0-9]*)$")


def make_run_id(stage: str, forget_set: str = "all", method: str = "none", seed: int = 1) -> str:
    if stage == "shadow":
        if forget_set != "all" or method != "none":
            raise ValueError("Shadow runs use forget_set='all', method='none'.")
        if seed < 1:
            raise ValueError("Shadow index must be positive.")
        return f"shadow-all-none-k{seed}"
    run_id = f"{stage}-{forget_set}-{method}-s{seed}"
    validate_run_id(run_id)
    return run_id


def validate_run_id(run_id: str) -> None:
    if SHADOW_PATTERN.fullmatch(run_id):
        return
    match = RUN_PATTERN.fullmatch(run_id)
    if not match:
        raise ValueError(f"Invalid run ID: {run_id!r}")
    stage, forget_set, method, _ = match.groups()
    if (stage == "orig" and (forget_set != "all" or method != "none")) or (stage == "retrain" and (forget_set == "all" or method != "none")) or (stage == "unlearn" and (forget_set == "all" or method == "none")):
        raise ValueError(f"Inconsistent stage, method or forget set: {run_id}")


def append_csv(path: str | Path, row: dict, columns: list[str]) -> None:
    """Append a complete row; reject unknown fields and silently missing schema? No."""
    path = Path(path)
    unknown = set(row) - set(columns)
    missing = set(columns) - set(row)
    if unknown or missing:
        raise ValueError(f"CSV schema mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if "run_id" in row:
        validate_run_id(str(row["run_id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open("r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        if header != columns:
            raise ValueError(f"Existing file header does not match expected schema: {path}")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_templates(directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, columns in (("runs.csv", RUN_COLUMNS), ("epochs.csv", EPOCH_COLUMNS)):
        path = directory / name
        if not path.exists():
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(columns)


class PassCounter:
    """Count forward/backward passes at example granularity, including mask generation.

    Call once per model invocation, not once per optimizer step. A teacher and
    student forward on the same batch count as TWO forward_example passes.
    """
    def __init__(self) -> None:
        self.steps = 0
        self.forward_examples = 0
        self.backward_examples = 0

    def forward(self, batch_size: int, num_models: int = 1) -> None:
        self.forward_examples += int(batch_size) * int(num_models)

    def backward(self, batch_size: int, num_models: int = 1) -> None:
        self.backward_examples += int(batch_size) * int(num_models)

    def step(self) -> None:
        self.steps += 1

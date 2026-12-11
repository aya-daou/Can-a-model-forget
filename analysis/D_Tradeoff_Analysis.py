#!/usr/bin/env python3
"""
Person D scenario-aware trade-off analysis for the Machine Unlearning project.

Random forgetting is represented on the online-LiRA axis; class forgetting
is represented by the exact forgotten-training-image accuracy gap. The two
trade-off figures contain separate Random and Class panels.

Inputs:
  1. C's master_table.csv, produced by the shared evaluation script.
  2. H2-compatible run-level cost logs, either one CSV or a directory of CSVs.
     The D_SalUn_H8_Run_Manifest.csv is a valid cost input.

The script never fabricates missing evaluation values. If the master table
contains only original-model rows, it writes a readiness report and a SalUn
cost-only summary, but it does not generate final trade-off plots.

Example:
  python d_tradeoff_analysis.py \
      --master-table 04_results/master_table.csv \
      --cost-logs 03_logs \
      --output-dir D_analysis

Dependencies:
  pandas, numpy, matplotlib
"""

from __future__ import annotations

import argparse
import math
import re
from io import BytesIO
from pathlib import Path
import zipfile
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


EVAL_REQUIRED = {"run_id", "stage", "method", "seed"}
COST_REQUIRED = {"run_id", "forward_examples", "backward_examples"}

# TPR values are stored as proportions (0.01 = 1%).
ATTACK_NEAR_CHANCE_FLOOR = 0.01

ATTACK_TPR_COLUMNS = {
    "lira_online": "lira_online_tpr_at_1pct_fpr",
    "lira_offline": "lira_offline_tpr_at_1pct_fpr",
    "rmia_online": "rmia_online_tpr_at_1pct_fpr",
}

EVAL_ALIASES = {
    "scenario": ("scenario", "forget_set_trained", "forget_set"),
    "stage": ("stage",),
    "method": ("method",),
    "seed": ("seed",),
}
COST_ALIASES = {
    "forward_examples": ("forward_examples", "forward_passes"),
    "backward_examples": ("backward_examples", "backward_passes"),
    "steps": ("steps", "training_steps", "optimizer_steps"),
    "wall_seconds": ("wall_seconds", "wall_clock_seconds", "elapsed_seconds"),
    "scenario": ("scenario", "forget_set", "forget_set_trained"),
    "stage": ("stage",),
    "method": ("method",),
    "seed": ("seed",),
}


def _first_existing(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    cols = set(columns)
    for candidate in candidates:
        if candidate in cols:
            return candidate
    return None


def _rename_aliases(df: pd.DataFrame, aliases: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    rename = {}
    for canonical, candidates in aliases.items():
        if canonical not in df.columns:
            found = _first_existing(df.columns, candidates)
            if found is not None and found != canonical:
                rename[found] = canonical
    return df.rename(columns=rename)


def _derive_from_run_id(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing stage/method/scenario/seed from the agreed run-ID scheme."""
    if "run_id" not in df.columns:
        return df

    parsed = df["run_id"].astype(str).str.extract(
        r"^(?P<stage>orig|retrain|unlearn|shadow)-"
        r"(?P<scenario>rand|class|all)-"
        r"(?P<method>none|ft|ga|rl|salun)-s(?P<seed>\d+)$",
        flags=re.IGNORECASE,
    )
    for col in ("stage", "scenario", "method", "seed"):
        if col not in df.columns:
            df[col] = parsed[col]
        else:
            df[col] = df[col].where(df[col].notna(), parsed[col])
    return df


def _normalize_common(df: pd.DataFrame) -> pd.DataFrame:
    df = _rename_aliases(df, EVAL_ALIASES)
    df = _derive_from_run_id(df)
    for col in ("run_id", "stage", "scenario", "method"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
    if "seed" in df.columns:
        df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
    return df


def read_evaluation_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation master table not found: {path}")
    df = pd.read_csv(path)
    df = _normalize_common(df)

    missing = EVAL_REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Master table is missing required columns: {sorted(missing)}")
    if "scenario" not in df.columns:
        raise ValueError(
            "Master table needs a scenario column (rand/class), or "
            "forget_set_trained/forget_set as an alias."
        )

    df["stage"] = df["stage"].replace({"original": "orig", "retraining": "retrain"})
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
    df = df[df["scenario"].isin(["rand", "class"])].copy()
    if "method" in df.columns:
        df = df[df["method"] != "scrub"].copy()
    if df.duplicated(["run_id", "scenario"]).any():
        duplicates = df.loc[df.duplicated(["run_id", "scenario"], keep=False),
                             ["run_id", "scenario"]]
        raise ValueError("Duplicate evaluation rows detected:\n" + duplicates.to_string(index=False))
    return df


def _normalize_cost_frame(raw: pd.DataFrame) -> pd.DataFrame | None:
    raw = _rename_aliases(raw, COST_ALIASES)
    raw = _derive_from_run_id(raw)
    if not {"run_id", "forward_examples", "backward_examples"}.issubset(raw.columns):
        return None

    raw["run_id"] = raw["run_id"].astype(str).str.strip().str.lower()
    for col in ("forward_examples", "backward_examples", "steps", "wall_seconds", "seed"):
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
    for col in ("scenario", "stage", "method"):
        if col in raw.columns:
            raw[col] = raw[col].astype(str).str.strip().str.lower()
    raw["total_pass_examples"] = raw["forward_examples"] + raw["backward_examples"]
    return raw


def _read_cost_csv(path: Path) -> pd.DataFrame | None:
    try:
        raw = pd.read_csv(path)
    except Exception:
        return None
    return _normalize_cost_frame(raw)


def read_cost_logs(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Cost-log input not found: {path}")

    excluded_tokens = (
        "exploratory", "tuning", "template", "preliminary",
        "epoch", "timing", "baseline_table"
    )

    if path.is_file():
        candidates = [path] if path.suffix.lower() == ".csv" else []
        archives = [path] if path.suffix.lower() == ".zip" else []
    else:
        candidates = [
            candidate for candidate in sorted(path.rglob("*.csv"))
            if not any(token in str(candidate).lower() for token in excluded_tokens)
        ]
        archives = [
            candidate for candidate in sorted(path.rglob("*.zip"))
            if not any(token in str(candidate).lower() for token in excluded_tokens)
        ]

    frames = []
    for candidate in candidates:
        frame = _read_cost_csv(candidate)
        if frame is not None and not frame.empty:
            frame["source_file"] = candidate.name
            frames.append(frame)

    # A's baseline/retraining handoffs are stored as ZIPs. Read only the
    # run-level runs.csv files; baseline_table.csv and epochs.csv are not
    # H2 run-level logs and would create duplicate/incomplete rows.
    for archive in archives:
        try:
            with zipfile.ZipFile(archive) as zf:
                members = [
                    name for name in zf.namelist()
                    if Path(name).name.lower() == "runs.csv"
                ]
                for member in members:
                    try:
                        raw = pd.read_csv(BytesIO(zf.read(member)))
                    except Exception:
                        continue
                    frame = _normalize_cost_frame(raw)
                    if frame is not None and not frame.empty:
                        frame["source_file"] = f"{archive.name}:{member}"
                        frames.append(frame)
        except zipfile.BadZipFile:
            continue

    if not frames:
        raise ValueError(
            f"No run-level cost CSVs found under {path}. "
            "Expected run_id plus forward_examples/backward_examples "
            "(or forward_passes/backward_passes)."
        )

    costs = pd.concat(frames, ignore_index=True, sort=False)
    if "method" in costs.columns:
        costs = costs[costs["method"] != "scrub"].copy()

    # Multiple copies of the same run can exist in a shared log directory.
    # Identical duplicates are harmless; conflicting rows must be resolved.
    metric_cols = [
        c for c in (
            "run_id", "forward_examples", "backward_examples",
            "steps", "wall_seconds", "scenario", "stage", "method", "seed"
        ) if c in costs.columns
    ]
    distinct = costs[metric_cols].drop_duplicates()
    conflicts = distinct[distinct.duplicated(["run_id"], keep=False)]
    if not conflicts.empty:
        raise ValueError(
            "Conflicting cost rows found for the same run_id. "
            "Resolve duplicate logs before analysis:\n"
            + conflicts.to_string(index=False)
        )
    costs = costs.drop_duplicates(subset=["run_id"], keep="first")
    return costs


def _numeric(row: pd.Series, key: str) -> float:
    value = row.get(key, np.nan)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _one_row(df: pd.DataFrame, mask: pd.Series, description: str):
    selected = df.loc[mask]
    if len(selected) != 1:
        return None, f"{description}: expected one row, found {len(selected)}"
    return selected.iloc[0], None


def build_run_level_tradeoffs(
    evaluation: pd.DataFrame,
    costs: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    issues: list[str] = []
    records = []

    eval_unlearn = evaluation[evaluation["stage"] == "unlearn"].copy()
    eval_orig = evaluation[evaluation["stage"] == "orig"].copy()
    eval_retrain = evaluation[evaluation["stage"] == "retrain"].copy()

    if eval_unlearn.empty:
        issues.append(
            "No unlearn-stage rows are present in C's master table. "
            "Only original-model evaluation rows are currently available."
        )

    cost_index = costs.set_index("run_id", drop=False)

    for _, unlearn in eval_unlearn.iterrows():
        scenario = str(unlearn["scenario"])
        method = str(unlearn["method"])
        seed = int(unlearn["seed"]) if pd.notna(unlearn["seed"]) else None
        run_id = str(unlearn["run_id"])

        if seed is None:
            issues.append(f"{run_id}: missing seed.")
            continue

        original, error = _one_row(
            eval_orig,
            (eval_orig["scenario"] == scenario) & (eval_orig["seed"] == seed),
            f"{run_id} original baseline",
        )
        if error:
            issues.append(error)
            continue

        retrained, error = _one_row(
            eval_retrain,
            (eval_retrain["scenario"] == scenario) & (eval_retrain["seed"] == seed),
            f"{run_id} retrained baseline",
        )
        if error:
            issues.append(error)
            continue

        # Agreed protocol: forgetting is measured on the exact forgotten
        # training images for BOTH scenarios. For class forgetting,
        # test_forgotten_accuracy (new class-4 test images) is secondary only.
        forget_column = "forget_accuracy"
        utility_column = "test_accuracy" if scenario == "rand" else "test_remaining_accuracy"
        required_columns = [forget_column, utility_column]
        missing_columns = [column for column in required_columns if column not in evaluation.columns]
        if missing_columns:
            issues.append(f"{run_id}: required evaluation columns are absent: {missing_columns}")
            continue

        unlearn_forget = _numeric(unlearn, forget_column)
        retrain_forget = _numeric(retrained, forget_column)
        original_utility = _numeric(original, utility_column)
        unlearn_utility = _numeric(unlearn, utility_column)
        retrain_utility = _numeric(retrained, utility_column)
        original_test = _numeric(original, "test_accuracy")
        unlearn_test = _numeric(unlearn, "test_accuracy")
        test_forgotten_secondary = _numeric(unlearn, "test_forgotten_accuracy")

        if not all(np.isfinite(v) for v in (
            unlearn_forget, retrain_forget, original_utility, unlearn_utility
        )):
            issues.append(
                f"{run_id}: missing required evaluation values "
                f"({forget_column}, {utility_column}, or their baseline values)."
            )
            continue

        # Utility loss is measured against the corresponding original model.
        # Random uses overall test accuracy; class uses the eight retained classes.
        utility_drop = original_utility - unlearn_utility
        utility_gap_vs_retrain = (
            retrain_utility - unlearn_utility
            if np.isfinite(retrain_utility) else np.nan
        )
        signed_forget_gap = unlearn_forget - retrain_forget

        unlearn_cost = cost_index.loc[run_id] if run_id in cost_index.index else None
        retrain_id = str(retrained["run_id"])
        retrain_cost = cost_index.loc[retrain_id] if retrain_id in cost_index.index else None

        unlearn_total = (
            _numeric(unlearn_cost, "total_pass_examples")
            if isinstance(unlearn_cost, pd.Series) else np.nan
        )
        retrain_total = (
            _numeric(retrain_cost, "total_pass_examples")
            if isinstance(retrain_cost, pd.Series) else np.nan
        )
        cost_ratio = (
            unlearn_total / retrain_total
            if np.isfinite(unlearn_total) and np.isfinite(retrain_total)
            and retrain_total > 0 else np.nan
        )

        remaining_class_gap = utility_gap_vs_retrain if scenario == "class" else np.nan

        record = {
            "run_id": run_id,
            "scenario": scenario,
            "method": method,
            "seed": seed,
            "forget_metric": forget_column,
            "utility_metric": utility_column,
            "unlearn_forget_accuracy": unlearn_forget,
            "retrain_forget_accuracy": retrain_forget,
            "signed_forget_gap_pp": signed_forget_gap,
            "forgetting_gap_pp": abs(signed_forget_gap),
            "overshoot_vs_retrain": bool(signed_forget_gap < 0),
            "original_test_accuracy": original_test,
            "unlearn_test_accuracy": unlearn_test,
            "original_utility_accuracy": original_utility,
            "unlearn_utility_accuracy": unlearn_utility,
            "retrain_utility_accuracy": retrain_utility,
            "test_forgotten_accuracy_secondary": test_forgotten_secondary,
            "utility_drop_pp": utility_drop,
            "utility_gap_vs_retrain_pp": utility_gap_vs_retrain,
            "remaining_class_gap_to_retrained_pp": remaining_class_gap,
            "loss_tpr_at_1pct_fpr": _numeric(unlearn, "loss_tpr_at_1pct_fpr"),
            "unlearn_forward_examples": (
                _numeric(unlearn_cost, "forward_examples")
                if isinstance(unlearn_cost, pd.Series) else np.nan
            ),
            "unlearn_backward_examples": (
                _numeric(unlearn_cost, "backward_examples")
                if isinstance(unlearn_cost, pd.Series) else np.nan
            ),
            "unlearn_total_pass_examples": unlearn_total,
            "retrain_total_pass_examples": retrain_total,
            "cost_ratio_vs_retrain": cost_ratio,
            "speedup_vs_retrain": 1.0 / cost_ratio if np.isfinite(cost_ratio) and cost_ratio > 0 else np.nan,
            "wall_seconds": (
                _numeric(unlearn_cost, "wall_seconds")
                if isinstance(unlearn_cost, pd.Series) else np.nan
            ),
        }

        attack_flags = []
        for attack_name, attack_column in ATTACK_TPR_COLUMNS.items():
            unlearn_tpr = _numeric(unlearn, attack_column)
            retrain_tpr = _numeric(retrained, attack_column)
            # Supplementary conservative threshold: max(retrained mean + 2 sample SD, 1%).
            retrain_values = pd.to_numeric(
                eval_retrain.loc[eval_retrain["scenario"] == scenario, attack_column],
                errors="coerce",
            ).dropna() if attack_column in eval_retrain.columns else pd.Series(dtype=float)
            if len(retrain_values):
                retrained_upper = float(retrain_values.mean()) + 2.0 * (
                    float(retrain_values.std(ddof=1)) if len(retrain_values) >= 2 else 0.0
                )
                threshold = max(retrained_upper, ATTACK_NEAR_CHANCE_FLOOR)
            else:
                retrained_upper = np.nan
                threshold = np.nan
            record[f"{attack_name}_tpr_at_1pct_fpr"] = unlearn_tpr
            record[f"{attack_name}_tpr_gap_vs_retrain"] = (
                unlearn_tpr - retrain_tpr
                if np.isfinite(unlearn_tpr) and np.isfinite(retrain_tpr) else np.nan
            )
            record[f"{attack_name}_retrained_mean_plus_2sd"] = retrained_upper
            record[f"{attack_name}_near_chance_threshold"] = threshold
            flag = (
                bool(unlearn_tpr <= threshold)
                if np.isfinite(unlearn_tpr) and np.isfinite(threshold) else None
            )
            record[f"{attack_name}_near_chance_floor"] = flag
            if flag is not None:
                attack_flags.append(flag)

        online_lira = record.get("lira_online_tpr_at_1pct_fpr", np.nan)
        online_lira_retrain = _numeric(retrained, ATTACK_TPR_COLUMNS["lira_online"])
        record["lira_online_abs_gap_vs_retrain"] = (
            abs(online_lira - online_lira_retrain)
            if np.isfinite(online_lira) and np.isfinite(online_lira_retrain) else np.nan
        )
        record["all_three_attacks_near_chance_floor"] = (
            all(attack_flags) if len(attack_flags) == len(ATTACK_TPR_COLUMNS) else np.nan
        )
        records.append(record)

    return pd.DataFrame(records), issues


def _mean_sd(series: pd.Series) -> tuple[float, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return np.nan, np.nan
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) >= 2 else np.nan
    return mean, sd


def summarize_tradeoffs(run_level: pd.DataFrame) -> pd.DataFrame:
    if run_level.empty:
        return pd.DataFrame()

    rows = []
    metric_names = [
        "forgetting_gap_pp",
        "utility_drop_pp",
        "cost_ratio_vs_retrain",
        "speedup_vs_retrain",
        "wall_seconds",
        "remaining_class_gap_to_retrained_pp",
        "loss_tpr_at_1pct_fpr",
        "lira_online_tpr_at_1pct_fpr",
        "lira_offline_tpr_at_1pct_fpr",
        "rmia_online_tpr_at_1pct_fpr",
        "lira_online_tpr_gap_vs_retrain",
        "lira_online_abs_gap_vs_retrain",
        "lira_offline_tpr_gap_vs_retrain",
        "rmia_online_tpr_gap_vs_retrain",
    ]
    for (scenario, method), group in run_level.groupby(["scenario", "method"]):
        failed_class_ga = scenario == "class" and method == "ga"
        row = {
            "scenario": scenario,
            "method": method,
            "eligibility": "failed_utility_diagnostic" if failed_class_ga else "eligible",
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metric_names:
            mean, sd = _mean_sd(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
        row["overshoot_runs"] = int(group["overshoot_vs_retrain"].sum())
        attack_flags = group["all_three_attacks_near_chance_floor"].dropna()
        row["all_three_attacks_near_chance_seed_count"] = int(attack_flags.sum())
        mean_checks = []
        for attack_name in ATTACK_TPR_COLUMNS:
            threshold_values = pd.to_numeric(
                group[f"{attack_name}_near_chance_threshold"], errors="coerce"
            ).dropna()
            threshold = float(threshold_values.iloc[0]) if not threshold_values.empty else np.nan
            row[f"{attack_name}_near_chance_threshold"] = threshold
            mean_tpr = row.get(f"{attack_name}_tpr_at_1pct_fpr_mean", np.nan)
            mean_checks.append(
                bool(mean_tpr <= threshold)
                if np.isfinite(mean_tpr) and np.isfinite(threshold) else False
            )
        row["all_three_attacks_near_chance_mean"] = all(mean_checks)
        rows.append(row)

    summary = pd.DataFrame(rows)
    eligible = summary["eligibility"] == "eligible"

    # Random-set forgetting is ranked by online-LiRA distance from retraining.
    # Class forgetting is ranked by the exact forgotten-training-image accuracy gap.
    summary["forgetting_rank_metric"] = np.where(
        summary["scenario"] == "rand",
        "lira_online_abs_gap_vs_retrain",
        "forgetting_gap_pp",
    )
    summary["forgetting_rank_metric_mean"] = np.where(
        summary["scenario"] == "rand",
        summary["lira_online_abs_gap_vs_retrain_mean"],
        summary["forgetting_gap_pp_mean"],
    )
    summary["rank_forgetting_gap"] = np.nan
    for scenario, idx in summary.loc[eligible].groupby("scenario").groups.items():
        summary.loc[idx, "rank_forgetting_gap"] = summary.loc[idx].groupby(
            "scenario"
        )["forgetting_rank_metric_mean"].rank(method="min", ascending=True)

    for metric, rank_col in (
        ("utility_drop_pp_mean", "rank_utility_drop"),
        ("cost_ratio_vs_retrain_mean", "rank_cost_ratio"),
    ):
        summary[rank_col] = np.nan
        summary.loc[eligible, rank_col] = (
            summary.loc[eligible]
            .groupby("scenario")[metric]
            .rank(method="min", ascending=True)
        )
    return summary.sort_values(["scenario", "method"]).reset_index(drop=True)


def summarize_cost_only(costs: pd.DataFrame) -> pd.DataFrame:
    data = costs.copy()
    if "scenario" not in data.columns or "method" not in data.columns:
        return pd.DataFrame()
    data = data[(data["stage"] == "unlearn") & (data["method"] == "salun")]
    if data.empty:
        return pd.DataFrame()

    rows = []
    for scenario, group in data.groupby("scenario"):
        row = {"scenario": scenario, "method": "salun", "n_seeds": group["seed"].nunique()}
        for metric in (
            "steps", "forward_examples", "backward_examples",
            "total_pass_examples", "wall_seconds"
        ):
            if metric in group.columns:
                mean, sd = _mean_sd(group[metric])
                row[f"{metric}_mean"] = mean
                row[f"{metric}_sd"] = sd
        gpu_values = sorted(set(group["gpu_type"].dropna().astype(str))) if "gpu_type" in group else []
        platform_values = sorted(set(group["platform"].dropna().astype(str))) if "platform" in group else []
        row["gpu_type"] = "; ".join(gpu_values)
        row["platform"] = "; ".join(platform_values)
        rows.append(row)
    return pd.DataFrame(rows)


def _error_value(value) -> float:
    return 0.0 if not np.isfinite(value) else float(value)


def _plot_panel_points(ax, rows: pd.DataFrame, x_mean: str, x_sd: str,
                       y_mean: str, y_sd: str, *, scale_x: float = 1.0,
                       label_suffix: str = "") -> None:
    methods = ["ft", "ga", "rl", "salun"]
    markers = {"ft": "s", "ga": "X", "rl": "^", "salun": "o"}
    palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    colors = {method: palette[i % len(palette)] for i, method in enumerate(methods)}
    for _, row in rows.iterrows():
        method = str(row["method"])
        diagnostic = row.get("eligibility") == "failed_utility_diagnostic"
        x = float(row[x_mean]) * scale_x
        y = float(row[y_mean])
        xerr = _error_value(row.get(x_sd, np.nan)) * scale_x
        yerr = _error_value(row.get(y_sd, np.nan))
        color = colors.get(method, None)
        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr,
            fmt=markers.get(method, "o"),
            color=color, ecolor=color, capsize=4, markersize=8, alpha=0.85,
            label=f"{method.upper()} (failed-utility diagnostic)" if diagnostic else method.upper(),
            linestyle="none",
        )
        label_offsets = {
            "ft": (5, 5),
            "ga": (5, 5),
            "rl": (5, 10),
            "salun": (5, -12),
        }
        ax.annotate(method.upper(), (x, y), xytext=label_offsets.get(method, (5, 5)),
                    textcoords="offset points", fontsize=8)


def make_scenario_split_plot(
    summary: pd.DataFrame,
    evaluation: pd.DataFrame,
    output_path: Path,
    plot_kind: str,
) -> bool:
    """Create random/class panels with scenario-appropriate forgetting axes."""
    random_rows = summary[summary["scenario"] == "rand"].copy()
    class_rows = summary[summary["scenario"] == "class"].copy()
    if random_rows.empty or class_rows.empty:
        return False

    if plot_kind == "accuracy":
        random_y, random_y_sd = "utility_drop_pp_mean", "utility_drop_pp_sd"
        random_ylabel = "Overall test-accuracy drop vs original (pp)"
        class_y, class_y_sd = (
            "remaining_class_gap_to_retrained_pp_mean",
            "remaining_class_gap_to_retrained_pp_sd",
        )
        class_ylabel = "Remaining-class accuracy gap to retraining (pp)"
        suptitle = "Forgetting versus utility loss, separated by scenario"
        filename = "tradeoff_forgetting_vs_accuracy_loss.png"
    elif plot_kind == "cost":
        random_y = class_y = "cost_ratio_vs_retrain_mean"
        random_y_sd = class_y_sd = "cost_ratio_vs_retrain_sd"
        random_ylabel = class_ylabel = "Computational cost / retraining cost"
        suptitle = "Forgetting versus computational cost, separated by scenario"
        filename = "tradeoff_forgetting_vs_cost.png"
    else:
        raise ValueError("plot_kind must be 'accuracy' or 'cost'")

    original_values = pd.to_numeric(
        evaluation.loc[(evaluation["stage"] == "orig") &
                       (evaluation["scenario"] == "rand"),
                       ATTACK_TPR_COLUMNS["lira_online"]], errors="coerce"
    ).dropna()
    retrained_values = pd.to_numeric(
        evaluation.loc[(evaluation["stage"] == "retrain") &
                       (evaluation["scenario"] == "rand"),
                       ATTACK_TPR_COLUMNS["lira_online"]], errors="coerce"
    ).dropna()
    if original_values.empty or retrained_values.empty:
        raise ValueError("Cannot draw random-panel LiRA references: original/retrained values are missing")
    original_lira_pct = float(original_values.mean()) * 100.0
    retrained_lira_pct = float(retrained_values.mean()) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(suptitle, fontsize=15, fontweight="bold")

    # Random forgetting: online LiRA is the informative forgetting axis.
    ax = axes[0]
    random_rows = random_rows.dropna(subset=["lira_online_tpr_at_1pct_fpr_mean", random_y])
    _plot_panel_points(
        ax, random_rows,
        "lira_online_tpr_at_1pct_fpr_mean", "lira_online_tpr_at_1pct_fpr_sd",
        random_y, random_y_sd, scale_x=100.0,
    )
    ax.axvline(original_lira_pct, color="black", linestyle="--", linewidth=1.5,
               label=f"Original LiRA reference ({original_lira_pct:.2f}%)")
    ax.axvline(retrained_lira_pct, color="dimgray", linestyle=":", linewidth=1.8,
               label=f"Retrained LiRA reference ({retrained_lira_pct:.2f}%)")
    ax.set_title("Random forgetting")
    ax.set_xlabel("Online LiRA TPR at 1% FPR (%)")
    ax.set_ylabel(random_ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fontsize=8)

    # Class forgetting: exact forgotten-training-image accuracy gap is primary.
    ax = axes[1]
    class_rows = class_rows.dropna(subset=["forgetting_gap_pp_mean", class_y])
    _plot_panel_points(
        ax, class_rows,
        "forgetting_gap_pp_mean", "forgetting_gap_pp_sd",
        class_y, class_y_sd,
    )
    ax.set_title("Class forgetting")
    ax.set_xlabel("Absolute forget-accuracy gap to retraining (pp)")
    ax.set_ylabel(class_ylabel)
    ax.grid(True, alpha=0.25)
    if plot_kind == "accuracy":
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1,
                   label="Retrained utility reference (0 pp)")
        ax.legend(frameon=True, fontsize=8)
    else:
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1,
                   label="Retraining cost (1.0×)")
        ax.legend(frameon=True, fontsize=8)

    if plot_kind == "cost":
        axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1,
                        label="Retraining cost (1.0×)")
        axes[0].legend(frameon=True, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def build_forgetting_ranking(summary: pd.DataFrame) -> pd.DataFrame:
    columns = ["scenario", "method", "eligibility", "forgetting_rank_metric",
               "forgetting_rank_metric_mean", "rank_forgetting_gap", "n_seeds"]
    if summary.empty:
        return pd.DataFrame(columns=columns)
    return summary[columns].sort_values(
        ["scenario", "rank_forgetting_gap", "method"], na_position="last"
    ).reset_index(drop=True)


def write_readiness_report(
    path: Path,
    evaluation: pd.DataFrame,
    costs: pd.DataFrame,
    run_level: pd.DataFrame,
    issues: list[str],
) -> None:
    lines = [
        "PERSON D TRADE-OFF ANALYSIS READINESS",
        "====================================",
        f"Evaluation rows: {len(evaluation)}",
        f"Cost-log rows: {len(costs)}",
        f"Unlearning evaluation rows: {int((evaluation['stage'] == 'unlearn').sum())}",
        f"Retraining evaluation rows: {int((evaluation['stage'] == 'retrain').sum())}",
        f"Original evaluation rows: {int((evaluation['stage'] == 'orig').sum())}",
        f"Complete run-level trade-off rows: {len(run_level)}",
        "",
    ]
    if issues:
        lines.append("Items requiring additional shared results or correction:")
        lines.extend(f"- {item}" for item in issues)
    else:
        lines.append("No missing baseline/evaluation pairs were detected.")
    lines += [
        "",
        "Interpretation rules:",
        "- Forgetting gap in both scenarios: absolute difference in forget_accuracy on the exact forgotten training images from retraining.",
        "- Class-forgetting utility: test_remaining_accuracy on the eight retained classes; test_forgotten_accuracy is secondary only.",
        "- Random-forgetting utility: overall test_accuracy.",
        "- Utility drop: original-model utility accuracy minus unlearned utility accuracy (percentage points).",
        "- Remaining-class gap to retraining: retrained test_remaining_accuracy minus unlearned test_remaining_accuracy (percentage points).",
        "- Online LiRA is the headline attack; offline LiRA and RMIA are reported alongside.",
        "- Random-set forgetting ranking uses the absolute online-LiRA TPR gap to retraining; random panels show online LiRA TPR with original and retrained reference lines.",
        "- Class-set forgetting ranking uses the absolute forget_accuracy gap on the exact forgotten training images; class utility is the remaining-class accuracy gap to retraining.",
        "- Supplementary cross-attack check uses max(retrained mean + 2 sample SD, 1% TPR) separately for online LiRA, offline LiRA, and RMIA; it does not replace the pre-registered primary success rule.",
        "- Cost ratio: (forward examples + backward examples) for unlearning divided by the same count for retraining.",
        "- Speedup: reciprocal of the cost ratio.",
        "- Mean and standard deviation are computed across seeds; sample SD (ddof=1) is used.",
        "- Final evaluation metrics must come from C's shared evaluation master table.",
        "- A missing value is not replaced with zero and is never imputed.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-table", required=True, type=Path)
    parser.add_argument("--cost-logs", required=True, type=Path,
                        help="H2 run-level CSV or directory containing run-level CSVs.")
    parser.add_argument("--output-dir", type=Path, default=Path("D_analysis"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = read_evaluation_table(args.master_table)
    costs = read_cost_logs(args.cost_logs)

    cost_summary = summarize_cost_only(costs)
    if not cost_summary.empty:
        cost_summary.to_csv(args.output_dir / "salun_cost_summary.csv", index=False)

    run_level, issues = build_run_level_tradeoffs(evaluation, costs)
    if not run_level.empty:
        run_level.to_csv(args.output_dir / "run_level_tradeoffs.csv", index=False)

    summary = summarize_tradeoffs(run_level)
    if not summary.empty:
        summary.to_csv(args.output_dir / "tradeoff_summary_by_method.csv", index=False)

        ranking = build_forgetting_ranking(summary)
        ranking.to_csv(args.output_dir / "forgetting_ranking_by_scenario.csv", index=False)
        plot1 = make_scenario_split_plot(
            summary, evaluation,
            args.output_dir / "tradeoff_forgetting_vs_accuracy_loss.png",
            plot_kind="accuracy",
        )
        plot2 = make_scenario_split_plot(
            summary, evaluation,
            args.output_dir / "tradeoff_forgetting_vs_cost.png",
            plot_kind="cost",
        )
        print("Accuracy-loss plot:", "created" if plot1 else "not ready")
        print("Computational-cost plot:", "created" if plot2 else "not ready")
        print("Forgetting ranking: random uses absolute online-LiRA gap to retraining; class uses exact forget-accuracy gap.")
        print("Supplementary attack thresholds: max(retrained mean + 2 sample SD, 1% TPR).")
    else:
        print("No complete evaluation pairs yet; final trade-off plots were not generated.")

    readiness_path = args.output_dir / "readiness_report.txt"
    write_readiness_report(readiness_path, evaluation, costs, run_level, issues)

    if not cost_summary.empty:
        print("\nSalUn cost-only summary:")
        print(cost_summary.to_string(index=False))

    print("\nReadiness report:", readiness_path)
    print("Output directory:", args.output_dir)


if __name__ == "__main__":
    main()

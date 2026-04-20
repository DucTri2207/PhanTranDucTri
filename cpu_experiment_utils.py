import argparse
import csv
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch


RESULT_COLUMNS = [
    "Dataset",
    "Baseline_AUC",
    "Improved_AUC",
    "Delta_AUC",
    "Baseline_AUPR",
    "Improved_AUPR",
    "Delta_AUPR",
]


def print_flush(*args, **kwargs):
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def timestamp_now():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_device(requested):
    if str(requested).lower() == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_runtime_dataset(source_dataset_dir, runtime_dataset_dir, k_fold):
    source_dataset_dir = Path(source_dataset_dir)
    runtime_dataset_dir = Path(runtime_dataset_dir)
    runtime_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dataset_dir, runtime_dataset_dir, dirs_exist_ok=True)
    fold_root = runtime_dataset_dir / "fold"
    for fold_id in range(k_fold):
        (fold_root / str(fold_id)).mkdir(parents=True, exist_ok=True)
    return runtime_dataset_dir


def default_save_dir(root_dir, dataset, exp_name, save_dir=None):
    if save_dir:
        path = Path(save_dir)
    else:
        path = Path(root_dir) / "results_cpu" / dataset / exp_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_progress(dataset, fold_id, epoch, best_auc, stale_epochs):
    return (
        f"[{dataset}][Fold {fold_id}] "
        f"epoch={epoch} best_auc={best_auc:.6f} stale={stale_epochs}"
    )


class ExperimentLogger:
    metric_keys = [
        "AUC",
        "AUPR",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Mcc",
    ]

    def __init__(self, dataset, exp_name, save_dir, save_csv=True, num_folds=10):
        self.dataset = dataset
        self.exp_name = exp_name
        self.save_dir = Path(save_dir)
        self.save_csv = save_csv
        self.num_folds = num_folds
        self.header = ["Fold", "Best_Epoch"] + self.metric_keys
        self.fold_rows = []
        self.csv_path = None

    def log_start(self, device, args):
        print_flush(
            f"[{self.exp_name}] dataset={self.dataset} device={device} "
            f"epochs={args.epochs} patience={args.early_stop_patience} "
            f"save_dir={self.save_dir}"
        )
        print_flush(",".join(self.header))

    def log_stage(self, message):
        print_flush(f"[{self.exp_name}] {message}")

    def log_progress(self, fold_id, epoch, best_auc, stale_epochs):
        print_flush(format_progress(self.dataset, fold_id, epoch, best_auc, stale_epochs))

    def add_fold(self, fold_id, best_epoch, metrics):
        row = [f"Fold {fold_id}", best_epoch]
        row.extend(float(metrics[key]) for key in self.metric_keys)
        self.fold_rows.append(row)
        print_flush(",".join(map(str, row)))

    def _summary_rows(self):
        values = np.array(
            [[row[idx] for idx in range(2, len(self.header))] for row in self.fold_rows],
            dtype=float,
        )
        mean_values = values.mean(axis=0)
        std_values = values.std(axis=0)
        mean_row = ["Mean", ""] + mean_values.tolist()
        std_row = ["Std", ""] + std_values.tolist()
        summary = {key: float(value) for key, value in zip(self.metric_keys, mean_values)}
        return mean_row, std_row, summary

    def finalize(self):
        mean_row, std_row, summary = self._summary_rows()
        print_flush(",".join(map(str, mean_row)))
        print_flush(",".join(map(str, std_row)))

        if self.save_csv:
            filename = f"{self.num_folds}_fold_results_{timestamp_now()}.csv"
            self.csv_path = self.save_dir / filename
            with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(self.header)
                writer.writerows(self.fold_rows)
                writer.writerow(mean_row)
                writer.writerow(std_row)
            print_flush(f"[{self.exp_name}] results_csv={self.csv_path}")

        return summary, self.csv_path


def update_final_comparison(root_dir, dataset, kind, summary):
    root_dir = Path(root_dir)
    result_dir = root_dir / "results_cpu"
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / "final_comparison.csv"

    if path.exists():
        frame = pd.read_csv(path)
    else:
        frame = pd.DataFrame(columns=RESULT_COLUMNS)

    if dataset not in frame.get("Dataset", pd.Series(dtype=str)).values:
        frame = pd.concat(
            [frame, pd.DataFrame([{"Dataset": dataset}])],
            ignore_index=True,
        )

    row_mask = frame["Dataset"] == dataset
    if kind == "baseline":
        frame.loc[row_mask, "Baseline_AUC"] = summary["AUC"]
        frame.loc[row_mask, "Baseline_AUPR"] = summary["AUPR"]
    elif kind == "improved":
        frame.loc[row_mask, "Improved_AUC"] = summary["AUC"]
        frame.loc[row_mask, "Improved_AUPR"] = summary["AUPR"]
    else:
        raise ValueError(f"Unknown comparison kind: {kind}")

    if {"Baseline_AUC", "Improved_AUC"}.issubset(frame.columns):
        base_auc = pd.to_numeric(frame["Baseline_AUC"], errors="coerce")
        improved_auc = pd.to_numeric(frame["Improved_AUC"], errors="coerce")
        frame["Delta_AUC"] = improved_auc - base_auc

    if {"Baseline_AUPR", "Improved_AUPR"}.issubset(frame.columns):
        base_aupr = pd.to_numeric(frame["Baseline_AUPR"], errors="coerce")
        improved_aupr = pd.to_numeric(frame["Improved_AUPR"], errors="coerce")
        frame["Delta_AUPR"] = improved_aupr - base_aupr

    frame = frame.reindex(columns=RESULT_COLUMNS)
    frame.to_csv(path, index=False)
    return path

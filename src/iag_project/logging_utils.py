from __future__ import annotations

from dataclasses import asdict
import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .config import RunConfig
from .optimizers import IterationMetrics


def make_run_id(config: RunConfig) -> str:
    if config.run_label:
        return f"{config.experiment_name}-{config.run_label}-seed{config.seed}"
    if config.workers != 1:
        return f"{config.experiment_name}-{config.method}-w{config.workers}-seed{config.seed}"
    return f"{config.experiment_name}-{config.method}-seed{config.seed}"


def ensure_run_dir(results_dir: str | Path, run_id: str) -> Path:
    run_dir = Path(results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_config_json(config: RunConfig, path: str | Path) -> None:
    write_json(config.to_dict(), path)


def write_json(payload: Any, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def write_heartbeat_json(
    path: str | Path,
    *,
    run_id: str,
    experiment_name: str,
    method: str,
    workers: int,
    seed: int,
    dataset_n: int,
    total_steps: int,
    status: str,
    metrics: IterationMetrics,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "method": method,
        "workers": workers,
        "seed": seed,
        "status": status,
        "step": metrics.step,
        "total_steps": total_steps,
        "epoch": metrics.step / dataset_n,
        "total_epochs": total_steps / dataset_n,
        "progress_fraction": metrics.step / total_steps if total_steps > 0 else 1.0,
        "wall_time_sec": metrics.elapsed_time_sec,
        "objective": metrics.objective,
        "full_grad_norm": metrics.full_grad_norm,
        "stale_grad_norm": metrics.stale_grad_norm,
        "norm_sum": metrics.norm_sum,
        "step_size": metrics.step_size,
    }
    if extra:
        payload.update(extra)
    heartbeat_path = Path(path)
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    with heartbeat_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def write_metrics_csv(
    path: str | Path,
    *,
    run_id: str,
    experiment_name: str,
    method: str,
    workers: int,
    seed: int,
    dataset_n: int,
    rows: Iterable[IterationMetrics],
) -> None:
    fieldnames = [
        "run_id",
        "experiment_name",
        "method",
        "workers",
        "seed",
        "step",
        "epoch",
        "wall_time_sec",
        "objective",
        "full_grad_norm",
        "stale_grad_norm",
        "norm_sum",
        "step_size",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "run_id": run_id,
                    "experiment_name": experiment_name,
                    "method": method,
                    "workers": workers,
                    "seed": seed,
                    "step": row.step,
                    "epoch": row.step / dataset_n,
                    "wall_time_sec": row.elapsed_time_sec,
                    "objective": row.objective,
                    "full_grad_norm": row.full_grad_norm,
                    "stale_grad_norm": row.stale_grad_norm,
                    "norm_sum": row.norm_sum,
                    "step_size": row.step_size,
                }
            )

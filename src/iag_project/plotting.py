from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

# Keep matplotlib cache inside a writable location in this environment.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


def _place_legend_above_grid(fig: plt.Figure, ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        fig.tight_layout()
        return

    ncols = min(3, len(handles))
    ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=ncols,
        frameon=False,
        fontsize="small",
        borderaxespad=0.0,
        columnspacing=1.0,
        handlelength=1.5,
    )
    legend_rows = (len(handles) + ncols - 1) // ncols
    top = max(0.78, 0.93 - 0.04 * (legend_rows - 1))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top))


def _resolve_results_dir(results_dir: str | Path) -> Path:
    path = Path(results_dir)
    if (path / "selected_params.json").exists() and (path / "final").is_dir():
        raise ValueError(
            f"benchmark root '{path}' mixes tuning and final artifacts; use '{path / 'final'}' for comparison plots"
        )
    return path


def load_metrics_rows(results_dir: str | Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for metrics_path in sorted(_resolve_results_dir(results_dir).glob("**/metrics.csv")):
        with metrics_path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def _load_runs(results_dir: str | Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for metrics_path in sorted(_resolve_results_dir(results_dir).glob("**/metrics.csv")):
        with metrics_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        config_path = metrics_path.with_name("config.json")
        config: dict[str, Any] = {}
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as handle:
                config = json.load(handle)
        runs.append(
            {
                "run_id": rows[0]["run_id"],
                "method": rows[0]["method"],
                "rows": rows,
                "config": config,
            }
        )
    return runs


def _method_label(method: str) -> str:
    labels = {
        "full_gradient_descent": "Full Gradient Descent",
        "fixed_step_iag": "Fixed-Step IAG",
        "normalized_iag": "Normalized IAG",
        "clipped_iag": "Clipped IAG",
        "serial_sgd": "Serial SGD",
        "mini_batch_sgd": "Mini-Batch SGD",
        "hogwild_sgd": "HOGWILD SGD",
        "async_fixed_step_iag": "Async Fixed-Step IAG",
        "async_fixed_step_iag_reduced_contention": "Async Fixed-Step IAG (Reduced Contention)",
        "async_fixed_step_iag_write_reduced_contention": "Async Fixed-Step IAG (Write-Reduced Contention)",
        "async_normalized_iag": "Async Normalized IAG",
        "async_clipped_iag": "Async Clipped IAG",
    }
    return labels.get(method, method)


def _metric_label(metric_key: str) -> str:
    return metric_key.replace("_", " ").title()


def _run_workers(run: dict[str, Any]) -> int:
    if "workers" in run["config"]:
        return int(run["config"]["workers"])
    if run["rows"]:
        return int(float(run["rows"][0].get("workers", 1)))
    return 1


def _filter_runs_by_workers(runs: list[dict[str, Any]], workers: set[int] | None) -> list[dict[str, Any]]:
    if workers is None:
        return runs
    return [
        run
        for run in runs
        if _run_workers(run) in workers or (run["method"] == "serial_sgd" and _run_workers(run) == 1)
    ]


def _series_label(method: str, workers: int, worker_counts_by_method: dict[str, set[int]]) -> str:
    if workers != 1 or len(worker_counts_by_method.get(method, {workers})) > 1:
        return f"{_method_label(method)} ({workers} workers)"
    return _method_label(method)


def _aggregate_by_step(
    results_dir: str | Path,
    metric_key: str,
    *,
    x_mode: str,
    workers: set[int] | None = None,
) -> dict[str, list[dict[str, float]]]:
    runs = _filter_runs_by_workers(_load_runs(results_dir), workers)
    worker_counts_by_method: dict[str, set[int]] = defaultdict(set)
    for run in runs:
        worker_counts_by_method[run["method"]].add(_run_workers(run))

    grouped: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: {"metric": [], "wall_time_sec": []})
    )

    for run in runs:
        series_label = _series_label(run["method"], _run_workers(run), worker_counts_by_method)
        for row in run["rows"]:
            step = int(float(row["step"]))
            grouped[series_label][step]["metric"].append(float(row[metric_key]))
            grouped[series_label][step]["wall_time_sec"].append(float(row["wall_time_sec"]))

    series: dict[str, list[dict[str, float]]] = {}
    for series_label, by_step in grouped.items():
        points: list[dict[str, float]] = []
        for step in sorted(by_step):
            metric_vals = by_step[step]["metric"]
            wall_vals = by_step[step]["wall_time_sec"]
            if not metric_vals:
                continue
            x_value = float(step if x_mode == "step" else mean(wall_vals))
            points.append(
                {
                    "x": x_value,
                    "y_mean": float(mean(metric_vals)),
                    "y_min": float(min(metric_vals)),
                    "y_max": float(max(metric_vals)),
                }
            )
        series[series_label] = points
    return series


def _run_metric_by_wall_time(run: dict[str, Any], metric_key: str) -> tuple[np.ndarray, np.ndarray]:
    values_by_time: dict[float, list[float]] = defaultdict(list)
    for row in run["rows"]:
        values_by_time[float(row["wall_time_sec"])].append(float(row[metric_key]))

    xs = np.asarray(sorted(values_by_time), dtype=float)
    ys = np.asarray([mean(values_by_time[x]) for x in xs], dtype=float)
    return xs, ys


def _aggregate_by_wall_time(
    results_dir: str | Path,
    metric_key: str,
    *,
    workers: set[int] | None = None,
) -> dict[str, list[dict[str, float]]]:
    runs = _filter_runs_by_workers(_load_runs(results_dir), workers)
    worker_counts_by_method: dict[str, set[int]] = defaultdict(set)
    for run in runs:
        worker_counts_by_method[run["method"]].add(_run_workers(run))

    runs_by_label: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for run in runs:
        series_label = _series_label(run["method"], _run_workers(run), worker_counts_by_method)
        xs, ys = _run_metric_by_wall_time(run, metric_key)
        if len(xs) == 0:
            continue
        runs_by_label[series_label].append((xs, ys))

    series: dict[str, list[dict[str, float]]] = {}
    for series_label, run_series in runs_by_label.items():
        common_x = np.unique(np.concatenate([xs for xs, _ in run_series]))
        interpolated = np.asarray(
            [
                np.interp(common_x, xs, ys, left=float(ys[0]), right=float(ys[-1]))
                for xs, ys in run_series
            ],
            dtype=float,
        )
        series[series_label] = [
            {
                "x": float(x),
                "y_mean": float(np.mean(interpolated[:, index])),
                "y_min": float(np.min(interpolated[:, index])),
                "y_max": float(np.max(interpolated[:, index])),
            }
            for index, x in enumerate(common_x)
        ]
    return series


def _smooth_series_points(
    points: list[dict[str, float]],
    *,
    window: int,
) -> list[dict[str, float]]:
    if window <= 1 or len(points) < window:
        return points

    smoothed: list[dict[str, float]] = []
    for index in range(len(points) - window + 1):
        window_points = points[index : index + window]
        smoothed.append(
            {
                "x": float(mean(point["x"] for point in window_points)),
                "y_mean": float(mean(point["y_mean"] for point in window_points)),
                "y_min": float(mean(point["y_min"] for point in window_points)),
                "y_max": float(mean(point["y_max"] for point in window_points)),
            }
        )
    return smoothed


def _plot_aggregate_series(
    series: dict[str, list[dict[str, float]]],
    output_path: str | Path,
    *,
    xlabel: str,
    metric_key: str,
    title: str,
    smooth_window: int = 1,
) -> Path:
    if smooth_window < 1:
        raise ValueError("smooth_window must be at least 1")

    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, points in sorted(series.items()):
        points = _smooth_series_points(points, window=smooth_window)
        xs = np.asarray([point["x"] for point in points], dtype=float)
        y_mean = np.asarray([point["y_mean"] for point in points], dtype=float)
        y_min = np.asarray([point["y_min"] for point in points], dtype=float)
        y_max = np.asarray([point["y_max"] for point in points], dtype=float)
        ax.plot(xs, y_mean, linewidth=2.0, label=label)
        ax.fill_between(xs, y_min, y_max, alpha=0.18)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(_metric_label(metric_key))
    if output_path.suffix.lower() != ".pdf":
        ax.set_title(title)
    if "norm" in metric_key:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    _place_legend_above_grid(fig, ax)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_metric_vs_updates(
    results_dir: str | Path,
    output_path: str | Path,
    *,
    metric_key: str = "full_grad_norm",
    smooth_window: int = 1,
    workers: set[int] | None = None,
) -> Path:
    series = _aggregate_by_step(results_dir, metric_key, x_mode="step", workers=workers)
    return _plot_aggregate_series(
        series,
        output_path,
        xlabel="Update Count",
        metric_key=metric_key,
        title=f"{_metric_label(metric_key)} vs Updates",
        smooth_window=smooth_window,
    )


def plot_metric_vs_wall_time(
    results_dir: str | Path,
    output_path: str | Path,
    *,
    metric_key: str = "full_grad_norm",
    smooth_window: int = 1,
    workers: set[int] | None = None,
) -> Path:
    series = _aggregate_by_wall_time(results_dir, metric_key, workers=workers)
    return _plot_aggregate_series(
        series,
        output_path,
        xlabel="Wall Time (sec)",
        metric_key=metric_key,
        title=f"{_metric_label(metric_key)} vs Wall Time",
        smooth_window=smooth_window,
    )


def write_runtime_summary(results_dir: str | Path, output_path: str | Path) -> Path:
    runs = _load_runs(results_dir)
    by_method: dict[tuple[str, int], list[float]] = defaultdict(list)
    for run in runs:
        final_row = run["rows"][-1]
        final_step = int(float(final_row["step"]))
        if final_step <= 0:
            continue
        workers = int(run["config"].get("workers", int(float(final_row.get("workers", 1)))))
        by_method[(run["method"], workers)].append(float(final_row["wall_time_sec"]) / final_step)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "workers", "mean_runtime_per_update_sec"])
        writer.writeheader()
        for method, workers in sorted(by_method):
            writer.writerow(
                {
                    "method": method,
                    "workers": workers,
                    "mean_runtime_per_update_sec": mean(by_method[(method, workers)]),
                }
            )
    return output_path


def write_speedup_summary(results_dir: str | Path, output_path: str | Path) -> Path:
    runs = _load_runs(results_dir)
    runtime_by_key: dict[tuple[str, int], list[float]] = defaultdict(list)
    for run in runs:
        final_row = run["rows"][-1]
        final_step = int(float(final_row["step"]))
        if final_step <= 0:
            continue
        workers = int(run["config"].get("workers", int(float(final_row.get("workers", 1)))))
        runtime_by_key[(run["method"], workers)].append(float(final_row["wall_time_sec"]) / final_step)

    baseline_key = ("serial_sgd", 1)
    if baseline_key not in runtime_by_key:
        raise ValueError("speedup summary requires a serial_sgd baseline with workers=1")
    baseline_runtime = mean(runtime_by_key[baseline_key])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "workers", "mean_runtime_per_update_sec", "speedup_vs_serial"],
        )
        writer.writeheader()
        for method, workers in sorted(runtime_by_key):
            runtime = mean(runtime_by_key[(method, workers)])
            writer.writerow(
                {
                    "method": method,
                    "workers": workers,
                    "mean_runtime_per_update_sec": runtime,
                    "speedup_vs_serial": baseline_runtime / runtime,
                }
            )
    return output_path


def plot_speedup_vs_workers(
    results_dir: str | Path,
    output_path: str | Path,
    *,
    workers: set[int] | None = None,
) -> Path:
    runs = _filter_runs_by_workers(_load_runs(results_dir), workers)
    runtime_by_key: dict[tuple[str, int], list[float]] = defaultdict(list)
    for run in runs:
        final_row = run["rows"][-1]
        final_step = int(float(final_row["step"]))
        if final_step <= 0:
            continue
        workers = int(run["config"].get("workers", int(float(final_row.get("workers", 1)))))
        runtime_by_key[(run["method"], workers)].append(float(final_row["wall_time_sec"]) / final_step)

    baseline_key = ("serial_sgd", 1)
    if baseline_key not in runtime_by_key:
        raise ValueError("speedup plot requires a serial_sgd baseline with workers=1")
    baseline_runtime = mean(runtime_by_key[baseline_key])

    output_path = Path(output_path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    points_by_method: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for method, workers in sorted(runtime_by_key):
        points_by_method[method].append((workers, baseline_runtime / mean(runtime_by_key[(method, workers)])))

    for method, points in sorted(points_by_method.items()):
        xs = np.asarray([workers for workers, _ in points], dtype=float)
        ys = np.asarray([speedup for _, speedup in points], dtype=float)
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=_method_label(method))

    ax.set_xlabel("Workers")
    ax.set_ylabel("Speedup vs Serial SGD")
    if output_path.suffix.lower() != ".pdf":
        ax.set_title("Speedup vs Workers")
    ax.grid(True, alpha=0.3)
    _place_legend_above_grid(fig, ax)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path

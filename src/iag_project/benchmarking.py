from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .config import BenchmarkConfig, DatasetConfig, RunConfig, _dataset_uses_seed_schedule
from .plotting import plot_metric_vs_updates, plot_metric_vs_wall_time, write_runtime_summary
from .runners import run_deterministic_experiment


@dataclass(frozen=True)
class BenchmarkCandidate:
    method: str
    candidate_index: int
    method_params: dict[str, float]


def _candidate_grids(config: BenchmarkConfig) -> dict[str, list[BenchmarkCandidate]]:
    candidates_by_method: dict[str, list[BenchmarkCandidate]] = {}

    for method_config in config.methods:
        method = method_config.method
        params = method_config.method_params
        candidates: list[BenchmarkCandidate] = []

        if method == "serial_sgd":
            batch_size = int(params.get("batch_size", 1))
            for index, alpha in enumerate(params["alpha_grid"]):
                candidates.append(
                    BenchmarkCandidate(
                        method=method,
                        candidate_index=index,
                        method_params={"alpha": float(alpha), "batch_size": batch_size},
                    )
                )
        elif method == "mini_batch_sgd":
            batch_size = int(params.get("batch_size", 1))
            for index, alpha in enumerate(params["alpha_grid"]):
                candidates.append(
                    BenchmarkCandidate(
                        method=method,
                        candidate_index=index,
                        method_params={"alpha": float(alpha), "batch_size": batch_size},
                    )
                )
        elif method == "full_gradient_descent":
            for index, alpha in enumerate(params["alpha_grid"]):
                candidates.append(
                    BenchmarkCandidate(
                        method=method,
                        candidate_index=index,
                        method_params={"alpha": float(alpha)},
                    )
                )
        elif method == "fixed_step_iag":
            for index, alpha in enumerate(params["alpha_grid"]):
                candidates.append(
                    BenchmarkCandidate(
                        method=method,
                        candidate_index=index,
                        method_params={"alpha": float(alpha)},
                    )
                )
        elif method == "normalized_iag":
            eps_norm = float(params.get("eps_norm", 1e-12))
            for index, eta_norm in enumerate(params["eta_norm_grid"]):
                candidates.append(
                    BenchmarkCandidate(
                        method=method,
                        candidate_index=index,
                        method_params={"eta_norm": float(eta_norm), "eps_norm": eps_norm},
                    )
                )
        elif method == "clipped_iag":
            l1_hat = float(params.get("l1_hat", 1.0))
            eps_stop = float(params.get("eps_stop", 1e-12))
            for index, (eta_cap, gamma_base) in enumerate(product(params["eta_cap_grid"], params["gamma_base_grid"])):
                method_params: dict[str, float] = {
                    "eta_cap": float(eta_cap),
                    "gamma_base": float(gamma_base),
                    "l1_hat": l1_hat,
                    "eps_stop": eps_stop,
                }
                if "l0_hat" in params:
                    method_params["l0_hat"] = float(params["l0_hat"])
                candidates.append(
                    BenchmarkCandidate(
                        method=method,
                        candidate_index=index,
                        method_params=method_params,
                    )
                )
        else:
            raise ValueError(f"unsupported benchmark method: {method}")

        candidates_by_method[method] = candidates

    return candidates_by_method


def _build_run_config(config: BenchmarkConfig, candidate: BenchmarkCandidate, seed_offset: int, *, phase: str) -> RunConfig:
    dataset_seed = (
        config.dataset.dataset_seed_base + seed_offset
        if _dataset_uses_seed_schedule(config.dataset.kind)
        else config.dataset.dataset_seed_base
    )
    return RunConfig(
        experiment_name=config.experiment_name,
        method=candidate.method,
        seed=config.init_seed_base + seed_offset,
        results_dir=str(Path(config.results_dir) / phase),
        dataset=DatasetConfig(
            n=config.dataset.n,
            d=config.dataset.d,
            kind=config.dataset.kind,
            factor_rank=config.dataset.factor_rank,
            rho=config.dataset.rho,
            sigma=config.dataset.sigma,
            init_radius=config.dataset.init_radius,
            dataset_seed=dataset_seed,
        ),
        budget=config.budget,
        run_label=(
            f"{phase}-{candidate.method}-s{seed_offset:02d}"
            if phase == "final"
            else f"{phase}-{candidate.method}-c{candidate.candidate_index:02d}-s{seed_offset:02d}"
        ),
        method_params=dict(candidate.method_params),
    )


def _load_run_rows(run_dir: Path) -> list[dict[str, str]]:
    metrics_path = run_dir / "metrics.csv"
    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _run_is_stable(run_config: RunConfig, rows: list[dict[str, str]]) -> bool:
    if not rows:
        return False
    numeric_keys = [
        "step",
        "epoch",
        "wall_time_sec",
        "objective",
        "full_grad_norm",
        "stale_grad_norm",
        "norm_sum",
        "step_size",
    ]
    for row in rows:
        values = np.asarray([float(row[key]) for key in numeric_keys], dtype=float)
        if not np.isfinite(values).all():
            return False

    final_row = rows[-1]
    final_step = int(float(final_row["step"]))
    final_grad = float(final_row["full_grad_norm"])
    return final_step == run_config.total_steps or final_grad <= run_config.budget.tol_grad


def _summarize_tuning_results(
    config: BenchmarkConfig,
    candidates_by_method: dict[str, list[BenchmarkCandidate]],
    tuning_runs: dict[tuple[str, int, int], Path],
) -> tuple[list[dict[str, Any]], dict[str, BenchmarkCandidate]]:
    summary_rows: list[dict[str, Any]] = []
    selected: dict[str, BenchmarkCandidate] = {}

    for method in sorted(candidates_by_method):
        method_rows: list[dict[str, Any]] = []
        for candidate in candidates_by_method[method]:
            final_grads: list[float] = []
            final_objectives: list[float] = []
            stable_runs = 0

            for seed_offset in range(config.num_seeds):
                run_dir = tuning_runs[(method, candidate.candidate_index, seed_offset)]
                run_config = RunConfig(
                    experiment_name=config.experiment_name,
                    method=candidate.method,
                    seed=config.init_seed_base + seed_offset,
                    results_dir=str(Path(config.results_dir) / "tuning"),
                    dataset=DatasetConfig(
                        n=config.dataset.n,
                        d=config.dataset.d,
                        kind=config.dataset.kind,
                        factor_rank=config.dataset.factor_rank,
                        rho=config.dataset.rho,
                        sigma=config.dataset.sigma,
                        init_radius=config.dataset.init_radius,
                        dataset_seed=(
                            config.dataset.dataset_seed_base + seed_offset
                            if _dataset_uses_seed_schedule(config.dataset.kind)
                            else config.dataset.dataset_seed_base
                        ),
                    ),
                    budget=config.budget,
                    run_label=f"tuning-{candidate.method}-c{candidate.candidate_index:02d}-s{seed_offset:02d}",
                    method_params=dict(candidate.method_params),
                )
                rows = _load_run_rows(run_dir)
                final_row = rows[-1]
                final_grads.append(float(final_row["full_grad_norm"]))
                final_objectives.append(float(final_row["objective"]))
                if _run_is_stable(run_config, rows):
                    stable_runs += 1

            summary_row = {
                "method": method,
                "candidate_index": candidate.candidate_index,
                "method_params": json.dumps(candidate.method_params, sort_keys=True),
                "num_runs": config.num_seeds,
                "num_stable_runs": stable_runs,
                "mean_final_full_grad_norm": mean(final_grads),
                "mean_final_objective": mean(final_objectives),
                "selected": False,
            }
            method_rows.append(summary_row)
            summary_rows.append(summary_row)

        stable_method_rows = [row for row in method_rows if row["num_stable_runs"] == config.num_seeds]
        if not stable_method_rows:
            raise RuntimeError(f"no stable hyperparameter setting found for {method}")

        best_row = min(stable_method_rows, key=lambda row: row["mean_final_full_grad_norm"])
        best_row["selected"] = True
        selected[method] = candidates_by_method[method][best_row["candidate_index"]]

    return summary_rows, selected


def _write_tuning_summary(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "candidate_index",
        "method_params",
        "num_runs",
        "num_stable_runs",
        "mean_final_full_grad_norm",
        "mean_final_objective",
        "selected",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output_path


def _write_selected_summary(selected: dict[str, BenchmarkCandidate], summary_rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    payload: dict[str, Any] = {}
    for method, candidate in selected.items():
        summary_row = next(
            row
            for row in summary_rows
            if row["method"] == method and row["candidate_index"] == candidate.candidate_index
        )
        payload[method] = {
            "candidate_index": candidate.candidate_index,
            "method_params": candidate.method_params,
            "mean_final_full_grad_norm": summary_row["mean_final_full_grad_norm"],
            "mean_final_objective": summary_row["mean_final_objective"],
        }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return output_path


def _write_comparison_summary(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "selected_method_params",
        "num_stable_runs",
        "mean_final_full_grad_norm",
        "mean_final_objective",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            if not row["selected"]:
                continue
            writer.writerow(
                {
                    "method": row["method"],
                    "selected_method_params": row["method_params"],
                    "num_stable_runs": row["num_stable_runs"],
                    "mean_final_full_grad_norm": row["mean_final_full_grad_norm"],
                    "mean_final_objective": row["mean_final_objective"],
                }
            )
    return output_path


def run_stage1_benchmark(config: BenchmarkConfig) -> Path:
    results_root = Path(config.results_dir)
    results_root.mkdir(parents=True, exist_ok=True)

    candidates_by_method = _candidate_grids(config)
    tuning_runs: dict[tuple[str, int, int], Path] = {}

    for method in sorted(candidates_by_method):
        for candidate in candidates_by_method[method]:
            for seed_offset in range(config.num_seeds):
                run_config = _build_run_config(config, candidate, seed_offset, phase="tuning")
                tuning_runs[(method, candidate.candidate_index, seed_offset)] = run_deterministic_experiment(run_config)

    summary_rows, selected = _summarize_tuning_results(config, candidates_by_method, tuning_runs)
    _write_tuning_summary(summary_rows, results_root / "tuning_summary.csv")
    _write_selected_summary(selected, summary_rows, results_root / "selected_params.json")
    _write_comparison_summary(summary_rows, results_root / "comparison_summary.csv")

    final_results_dir = results_root / "final"
    final_results_dir.mkdir(parents=True, exist_ok=True)
    for method in sorted(selected):
        for seed_offset in range(config.num_seeds):
            run_config = _build_run_config(config, selected[method], seed_offset, phase="final")
            run_deterministic_experiment(run_config)

    plots_dir = results_root / "plots"
    plot_metric_vs_updates(final_results_dir, plots_dir / "full_grad_vs_updates.pdf")
    plot_metric_vs_wall_time(final_results_dir, plots_dir / "full_grad_vs_time.pdf")
    plot_metric_vs_updates(final_results_dir, plots_dir / "objective_vs_updates.pdf", metric_key="objective")
    write_runtime_summary(final_results_dir, results_root / "runtime_per_update.csv")
    return results_root

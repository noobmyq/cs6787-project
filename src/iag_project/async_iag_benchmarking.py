from __future__ import annotations

import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any

from .config import AsyncIAGBenchmarkConfig, DatasetConfig, RunConfig, _dataset_uses_seed_schedule
from .plotting import (
    plot_metric_vs_updates,
    plot_metric_vs_wall_time,
    plot_speedup_vs_workers,
    write_runtime_summary,
    write_speedup_summary,
)
from .runners import run_experiment


def _build_run_config(
    config: AsyncIAGBenchmarkConfig,
    *,
    method: str,
    seed_offset: int,
    phase: str,
    workers: int = 1,
    method_params: dict[str, Any],
    run_label: str,
    profile_async_iag: bool = False,
) -> RunConfig:
    dataset_seed = (
        config.dataset.dataset_seed_base + seed_offset
        if _dataset_uses_seed_schedule(config.dataset.kind)
        else config.dataset.dataset_seed_base
    )
    return RunConfig(
        experiment_name=config.experiment_name,
        method=method,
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
        workers=workers,
        artificial_delay_sec=config.artificial_delay_sec,
        profile_async_iag=profile_async_iag,
        run_label=run_label,
        method_params=method_params,
    )


def _load_run_rows(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _run_is_stable(run_config: RunConfig, rows: list[dict[str, str]]) -> bool:
    if not rows:
        return False
    final_row = rows[-1]
    final_step = int(float(final_row["step"]))
    final_grad = float(final_row["full_grad_norm"])
    final_objective = float(final_row["objective"])
    return (
        final_step == run_config.total_steps or final_grad <= run_config.budget.tol_grad
    ) and math.isfinite(final_grad) and math.isfinite(final_objective)


def _write_tuning_summary(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "workers",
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


def _write_selected_summary(payload: dict[str, Any], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return output_path


def _write_comparison_summary(final_dir: Path, output_path: str | Path) -> Path:
    grouped: dict[tuple[str, int, str], list[dict[str, str]]] = {}
    for metrics_path in sorted(final_dir.glob("*/metrics.csv")):
        rows = _load_run_rows(metrics_path.parent)
        if not rows:
            continue
        with (metrics_path.parent / "config.json").open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        key = (
            rows[0]["method"],
            int(float(rows[0]["workers"])),
            json.dumps(config.get("method_params", {}), sort_keys=True),
        )
        grouped.setdefault(key, []).append(rows[-1])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "workers",
                "selected_method_params",
                "mean_final_full_grad_norm",
                "mean_final_objective",
                "mean_runtime_per_update_sec",
            ],
        )
        writer.writeheader()
        for (method, workers, method_params), final_rows in sorted(grouped.items()):
            writer.writerow(
                {
                    "method": method,
                    "workers": workers,
                    "selected_method_params": method_params,
                    "mean_final_full_grad_norm": mean(float(row["full_grad_norm"]) for row in final_rows),
                    "mean_final_objective": mean(float(row["objective"]) for row in final_rows),
                    "mean_runtime_per_update_sec": mean(
                        float(row["wall_time_sec"]) / max(1.0, float(row["step"])) for row in final_rows
                    ),
                }
            )
    return output_path


def _write_async_profile_summary(final_dir: Path, output_path: str | Path) -> Path | None:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for profile_path in sorted(final_dir.glob("*/async_profile.json")):
        with profile_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        with (profile_path.parent / "config.json").open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        worker_profiles = payload.get("worker_profiles", [])
        requested_workers = int(payload.get("workers", config["workers"]))
        if len(worker_profiles) != requested_workers:
            raise ValueError(
                f"incomplete async profile in {profile_path}: expected {requested_workers} worker profiles, "
                f"got {len(worker_profiles)}"
            )
        key = (config["method"], int(config["workers"]))
        grouped.setdefault(key, []).append(payload)

    if not grouped:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "workers",
        "num_runs",
        "mean_committed_updates",
        "mean_coordinator_runtime_per_update_sec",
        "mean_reserve_lock_wait_sec_per_update",
        "mean_reserve_lock_hold_sec_per_update",
        "mean_cache_read_wait_sec_per_update",
        "mean_cache_read_hold_sec_per_update",
        "mean_param_update_sec_per_update",
        "mean_grad_compute_sec_per_update",
        "mean_cache_refresh_wait_sec_per_update",
        "mean_cache_refresh_hold_sec_per_update",
        "mean_artificial_delay_sec_per_update",
        "mean_other_sec_per_update",
        "mean_cache_wait_fraction",
        "mean_cache_hold_fraction",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for (method, workers), payloads in sorted(grouped.items()):
            writer.writerow(
                {
                    "method": method,
                    "workers": workers,
                    "num_runs": len(payloads),
                    "mean_committed_updates": mean(float(item["committed_updates"]) for item in payloads),
                    "mean_coordinator_runtime_per_update_sec": mean(
                        float(item["coordinator_runtime_per_update_sec"]) for item in payloads
                    ),
                    "mean_reserve_lock_wait_sec_per_update": mean(
                        float(item["component_sec_per_update"]["reserve_lock_wait_sec"]) for item in payloads
                    ),
                    "mean_reserve_lock_hold_sec_per_update": mean(
                        float(item["component_sec_per_update"]["reserve_lock_hold_sec"]) for item in payloads
                    ),
                    "mean_cache_read_wait_sec_per_update": mean(
                        float(item["component_sec_per_update"]["cache_read_wait_sec"]) for item in payloads
                    ),
                    "mean_cache_read_hold_sec_per_update": mean(
                        float(item["component_sec_per_update"]["cache_read_hold_sec"]) for item in payloads
                    ),
                    "mean_param_update_sec_per_update": mean(
                        float(item["component_sec_per_update"]["param_update_sec"]) for item in payloads
                    ),
                    "mean_grad_compute_sec_per_update": mean(
                        float(item["component_sec_per_update"]["grad_compute_sec"]) for item in payloads
                    ),
                    "mean_cache_refresh_wait_sec_per_update": mean(
                        float(item["component_sec_per_update"]["cache_refresh_wait_sec"]) for item in payloads
                    ),
                    "mean_cache_refresh_hold_sec_per_update": mean(
                        float(item["component_sec_per_update"]["cache_refresh_hold_sec"]) for item in payloads
                    ),
                    "mean_artificial_delay_sec_per_update": mean(
                        float(item["component_sec_per_update"]["artificial_delay_sec"]) for item in payloads
                    ),
                    "mean_other_sec_per_update": mean(
                        float(item["component_sec_per_update"]["other_sec"]) for item in payloads
                    ),
                    "mean_cache_wait_fraction": mean(
                        float(item["component_fraction_of_profiled_worker_time"]["cache_read_wait_sec"])
                        + float(item["component_fraction_of_profiled_worker_time"]["cache_refresh_wait_sec"])
                        for item in payloads
                    ),
                    "mean_cache_hold_fraction": mean(
                        float(item["component_fraction_of_profiled_worker_time"]["cache_read_hold_sec"])
                        + float(item["component_fraction_of_profiled_worker_time"]["cache_refresh_hold_sec"])
                        for item in payloads
                    ),
                }
            )
    return output_path


def _tune_method_candidates(
    config: AsyncIAGBenchmarkConfig,
    *,
    method: str,
    workers: int,
    candidates: list[dict[str, Any]],
    tuning_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    best_summary: dict[str, Any] | None = None

    for candidate_index, method_params in enumerate(candidates):
        final_grads: list[float] = []
        final_objectives: list[float] = []
        stable_runs = 0
        for seed_offset in range(config.num_seeds):
            run_config = _build_run_config(
                config,
                method=method,
                seed_offset=seed_offset,
                phase="tuning",
                workers=workers,
                method_params=dict(method_params),
                run_label=f"tuning-{method}-w{workers}-c{candidate_index:02d}-s{seed_offset:02d}",
            )
            run_dir = run_experiment(run_config)
            rows = _load_run_rows(run_dir)
            final_row = rows[-1]
            final_grads.append(float(final_row["full_grad_norm"]))
            final_objectives.append(float(final_row["objective"]))
            if _run_is_stable(run_config, rows):
                stable_runs += 1

        summary_row = {
            "method": method,
            "workers": workers,
            "candidate_index": candidate_index,
            "method_params": json.dumps(method_params, sort_keys=True),
            "num_runs": config.num_seeds,
            "num_stable_runs": stable_runs,
            "mean_final_full_grad_norm": mean(final_grads),
            "mean_final_objective": mean(final_objectives),
            "selected": False,
        }
        tuning_rows.append(summary_row)
        if stable_runs == config.num_seeds and (
            best_summary is None or summary_row["mean_final_full_grad_norm"] < best_summary["mean_final_full_grad_norm"]
        ):
            best_summary = summary_row

    if best_summary is None:
        raise RuntimeError(f"no stable setting found for {method} with workers={workers}")

    best_summary["selected"] = True
    return {
        "candidate_index": best_summary["candidate_index"],
        "method_params": json.loads(best_summary["method_params"]),
        "mean_final_full_grad_norm": best_summary["mean_final_full_grad_norm"],
        "mean_final_objective": best_summary["mean_final_objective"],
    }


def run_stage3_async_iag_benchmark(config: AsyncIAGBenchmarkConfig) -> Path:
    results_root = Path(config.results_dir)
    results_root.mkdir(parents=True, exist_ok=True)
    tuning_rows: list[dict[str, Any]] = []

    serial_selected = _tune_method_candidates(
        config,
        method="serial_sgd",
        workers=1,
        candidates=[{"alpha": alpha, "batch_size": config.sgd_batch_size} for alpha in config.sgd_alpha_grid],
        tuning_rows=tuning_rows,
    )
    full_gd_selected = _tune_method_candidates(
        config,
        method="full_gradient_descent",
        workers=1,
        candidates=[{"alpha": alpha} for alpha in config.full_gd_alpha_grid],
        tuning_rows=tuning_rows,
    )

    selected_payload: dict[str, Any] = {
        "serial_sgd": {"workers": 1, **serial_selected},
        "full_gradient_descent": {"workers": 1, **full_gd_selected},
        "hogwild_sgd": {
            "shared_alpha_with_serial": True,
            "workers": {
                str(workers): {
                    "method_params": dict(serial_selected["method_params"]),
                }
                for workers in config.async_iag_workers
            },
        },
        "async_fixed_step_iag": {"workers": {}},
        "async_normalized_iag": {"workers": {}},
        "async_clipped_iag": {"workers": {}},
    }

    for workers in config.async_iag_workers:
        fixed_step_selected = _tune_method_candidates(
            config,
            method="async_fixed_step_iag",
            workers=workers,
            candidates=[{"alpha": alpha} for alpha in config.fixed_step_alpha_grid],
            tuning_rows=tuning_rows,
        )
        normalized_selected = _tune_method_candidates(
            config,
            method="async_normalized_iag",
            workers=workers,
            candidates=[{"eta_norm": eta_norm} for eta_norm in config.normalized_eta_grid],
            tuning_rows=tuning_rows,
        )
        clipped_selected = _tune_method_candidates(
            config,
            method="async_clipped_iag",
            workers=workers,
            candidates=[
                (
                    {
                        "eta_cap": eta_cap,
                        "gamma_base": gamma_base,
                        "l1_hat": config.l1_hat,
                        "eps_stop": config.eps_stop,
                    }
                    | ({"l0_hat": config.l0_hat} if config.l0_hat is not None else {})
                )
                for eta_cap, gamma_base in product(config.clipped_eta_cap_grid, config.clipped_gamma_base_grid)
            ],
            tuning_rows=tuning_rows,
        )
        selected_payload["async_fixed_step_iag"]["workers"][str(workers)] = fixed_step_selected
        selected_payload["async_normalized_iag"]["workers"][str(workers)] = normalized_selected
        selected_payload["async_clipped_iag"]["workers"][str(workers)] = clipped_selected

    _write_tuning_summary(tuning_rows, results_root / "tuning_summary.csv")
    _write_selected_summary(selected_payload, results_root / "selected_params.json")

    final_dir = results_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    for seed_offset in range(config.num_seeds):
        serial_run = _build_run_config(
            config,
            method="serial_sgd",
            seed_offset=seed_offset,
            phase="final",
            workers=1,
            method_params=dict(serial_selected["method_params"]),
            run_label=f"final-serial_sgd-w1-s{seed_offset:02d}",
        )
        run_experiment(serial_run)
        full_gd_run = _build_run_config(
            config,
            method="full_gradient_descent",
            seed_offset=seed_offset,
            phase="final",
            workers=1,
            method_params=dict(full_gd_selected["method_params"]),
            run_label=f"final-full_gradient_descent-w1-s{seed_offset:02d}",
        )
        run_experiment(full_gd_run)

        for workers in config.async_iag_workers:
            for method, method_params in (
                ("hogwild_sgd", dict(serial_selected["method_params"])),
                ("async_fixed_step_iag", dict(selected_payload["async_fixed_step_iag"]["workers"][str(workers)]["method_params"])),
                ("async_normalized_iag", dict(selected_payload["async_normalized_iag"]["workers"][str(workers)]["method_params"])),
                ("async_clipped_iag", dict(selected_payload["async_clipped_iag"]["workers"][str(workers)]["method_params"])),
            ):
                run_config = _build_run_config(
                    config,
                    method=method,
                    seed_offset=seed_offset,
                    phase="final",
                    workers=workers,
                    method_params=method_params,
                    run_label=f"final-{method}-w{workers}-s{seed_offset:02d}",
                    profile_async_iag=config.profile_final_async_iag and method.startswith("async_"),
                )
                run_experiment(run_config)

    plots_dir = results_root / "plots"
    plot_metric_vs_updates(final_dir, plots_dir / "full_grad_vs_updates.pdf")
    plot_metric_vs_wall_time(final_dir, plots_dir / "full_grad_vs_time.pdf")
    plot_metric_vs_updates(final_dir, plots_dir / "objective_vs_updates.pdf", metric_key="objective")
    plot_metric_vs_wall_time(final_dir, plots_dir / "objective_vs_time.pdf", metric_key="objective")
    plot_speedup_vs_workers(final_dir, plots_dir / "speedup_vs_workers.pdf")
    write_runtime_summary(final_dir, results_root / "runtime_per_update.csv")
    write_speedup_summary(final_dir, results_root / "speedup_summary.csv")
    _write_comparison_summary(final_dir, results_root / "comparison_summary.csv")
    _write_async_profile_summary(final_dir, results_root / "async_profile_summary.csv")
    return final_dir

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import RunConfig, SweepConfig
from .async_iag import (
    run_async_clipped_iag,
    run_async_fixed_step_iag,
    run_async_normalized_iag,
)
from .logging_utils import ensure_run_dir, make_run_id, write_config_json, write_json, write_metrics_csv
from .objectives import (
    SymmetricMatrixFactorizationObjective,
    derive_symmetric_factorization_l0,
    empirical_second_moment,
    generate_spiked_covariance_data,
    sample_frobenius_unit_matrix,
)
from .optimizers import run_clipped_iag, run_fixed_step_iag, run_normalized_iag
from .sgd import run_full_gradient_descent, run_hogwild_sgd, run_serial_sgd


RunMetricsCallback = Callable[[Path, Any], None]


def _build_objective_and_initial_point(config: RunConfig) -> tuple[Any, np.ndarray]:
    if config.dataset.kind == "symmetric_matrix_factorization":
        data = generate_spiked_covariance_data(
            n=config.dataset.n,
            d=config.dataset.d,
            rho=float(config.dataset.rho),
            sigma=float(config.dataset.sigma),
            seed=config.dataset.dataset_seed,
        )
        rank = int(config.dataset.factor_rank or 1)
        u0 = sample_frobenius_unit_matrix(rows=config.dataset.d, cols=rank, seed=config.seed)
        if config.dataset.init_radius is not None:
            u0 = float(config.dataset.init_radius) * u0
        return (
            SymmetricMatrixFactorizationObjective(samples=data.samples, target=empirical_second_moment(data.samples)),
            u0,
        )

    raise ValueError(f"unsupported dataset kind: {config.dataset.kind}")


def run_experiment(
    config: RunConfig,
    *,
    on_log_metrics: RunMetricsCallback | None = None,
) -> Path:
    run_id = make_run_id(config)
    run_dir = ensure_run_dir(config.results_dir, run_id)
    write_config_json(config, run_dir / "config.json")

    def emit_metrics(metrics: Any) -> None:
        if on_log_metrics is not None:
            on_log_metrics(run_dir, metrics)

    objective, w0 = _build_objective_and_initial_point(config)
    steps = config.total_steps
    eval_every = config.budget.eval_every
    tol_grad = config.budget.tol_grad

    if config.method == "fixed_step_iag":
        _, history = run_fixed_step_iag(
            objective,
            w0,
            alpha=float(config.method_params["alpha"]),
            steps=steps,
            eval_every=eval_every,
            tol_grad=tol_grad,
        )
    elif config.method == "normalized_iag":
        _, history = run_normalized_iag(
            objective,
            w0,
            eta_norm=float(config.method_params["eta_norm"]),
            steps=steps,
            eps_norm=float(config.method_params.get("eps_norm", 1e-12)),
            eval_every=eval_every,
            tol_grad=tol_grad,
        )
    elif config.method == "clipped_iag":
        l1_hat = float(config.method_params.get("l1_hat", 1.0))
        if isinstance(objective, SymmetricMatrixFactorizationObjective) and "l0_hat" not in config.method_params:
            l0_hat = derive_symmetric_factorization_l0(objective.target, w0.shape[1], l1_hat)
        else:
            l0_hat = float(config.method_params.get("l0_hat", 1.0))
        _, history = run_clipped_iag(
            objective,
            w0,
            eta_cap=float(config.method_params["eta_cap"]),
            gamma_base=float(config.method_params["gamma_base"]),
            l0_hat=l0_hat,
            l1_hat=l1_hat,
            steps=steps,
            eps_stop=float(config.method_params.get("eps_stop", 1e-12)),
            eval_every=eval_every,
            tol_grad=tol_grad,
        )
    elif config.method in {"serial_sgd", "mini_batch_sgd"}:
        _, history = run_serial_sgd(
            objective,
            w0,
            alpha=float(config.method_params["alpha"]),
            steps=steps,
            seed=config.seed,
            batch_size=int(config.method_params.get("batch_size", 1)),
            eval_every=eval_every,
            tol_grad=tol_grad,
            artificial_delay_sec=config.artificial_delay_sec,
            on_log_metrics=emit_metrics,
        )
    elif config.method == "full_gradient_descent":
        _, history = run_full_gradient_descent(
            objective,
            w0,
            alpha=float(config.method_params["alpha"]),
            steps=steps,
            eval_every=eval_every,
            tol_grad=tol_grad,
            on_log_metrics=emit_metrics,
        )
    elif config.method == "hogwild_sgd":
        _, history = run_hogwild_sgd(
            objective,
            w0,
            alpha=float(config.method_params["alpha"]),
            steps=steps,
            seed=config.seed,
            workers=config.workers,
            batch_size=int(config.method_params.get("batch_size", 1)),
            eval_every=eval_every,
            tol_grad=tol_grad,
            artificial_delay_sec=config.artificial_delay_sec,
            on_log_metrics=emit_metrics,
        )
    elif config.method == "async_fixed_step_iag":
        _, history = run_async_fixed_step_iag(
            objective,
            w0,
            alpha=float(config.method_params["alpha"]),
            steps=steps,
            seed=config.seed,
            workers=config.workers,
            eval_every=eval_every,
            tol_grad=tol_grad,
            artificial_delay_sec=config.artificial_delay_sec,
            on_profile=(
                lambda profile: write_json(profile.to_dict(), run_dir / "async_profile.json")
                if config.profile_async_iag
                else None
            ),
        )
    elif config.method == "async_normalized_iag":
        _, history = run_async_normalized_iag(
            objective,
            w0,
            eta_norm=float(config.method_params["eta_norm"]),
            steps=steps,
            seed=config.seed,
            workers=config.workers,
            eps_norm=float(config.method_params.get("eps_norm", 1e-12)),
            eval_every=eval_every,
            tol_grad=tol_grad,
            artificial_delay_sec=config.artificial_delay_sec,
            on_profile=(
                lambda profile: write_json(profile.to_dict(), run_dir / "async_profile.json")
                if config.profile_async_iag
                else None
            ),
        )
    elif config.method == "async_clipped_iag":
        l1_hat = float(config.method_params.get("l1_hat", 1.0))
        if isinstance(objective, SymmetricMatrixFactorizationObjective) and "l0_hat" not in config.method_params:
            l0_hat = derive_symmetric_factorization_l0(objective.target, w0.shape[1], l1_hat)
        else:
            l0_hat = float(config.method_params.get("l0_hat", 1.0))
        _, history = run_async_clipped_iag(
            objective,
            w0,
            eta_cap=float(config.method_params["eta_cap"]),
            gamma_base=float(config.method_params["gamma_base"]),
            l0_hat=l0_hat,
            l1_hat=l1_hat,
            steps=steps,
            seed=config.seed,
            workers=config.workers,
            eps_stop=float(config.method_params.get("eps_stop", 1e-12)),
            eval_every=eval_every,
            tol_grad=tol_grad,
            artificial_delay_sec=config.artificial_delay_sec,
            on_profile=(
                lambda profile: write_json(profile.to_dict(), run_dir / "async_profile.json")
                if config.profile_async_iag
                else None
            ),
        )
    else:
        raise ValueError(f"unsupported method: {config.method}")

    write_metrics_csv(
        run_dir / "metrics.csv",
        run_id=run_id,
        experiment_name=config.experiment_name,
        method=config.method,
        workers=config.workers,
        seed=config.seed,
        dataset_n=config.dataset.n,
        rows=history,
    )
    return run_dir


def run_deterministic_experiment(config: RunConfig) -> Path:
    return run_experiment(config)


def run_deterministic_sweep(config: SweepConfig) -> list[Path]:
    return [run_experiment(run_config) for run_config in config.expand_runs()]

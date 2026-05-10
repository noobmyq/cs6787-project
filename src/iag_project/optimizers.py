from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .objectives import Array, MatrixPCAObjective


@dataclass
class OptimizerState:
    w: Array
    cache: Array
    timestamps: Array
    aggregate_grad: Array
    norm_sum: float


@dataclass(frozen=True)
class IterationMetrics:
    step: int
    objective: float
    full_grad_norm: float
    stale_grad_norm: float
    norm_sum: float
    step_size: float
    elapsed_time_sec: float

    def is_finite(self) -> bool:
        return bool(
            np.isfinite(self.objective)
            and np.isfinite(self.full_grad_norm)
            and np.isfinite(self.stale_grad_norm)
            and np.isfinite(self.norm_sum)
            and np.isfinite(self.step_size)
            and np.isfinite(self.elapsed_time_sec)
        )


def initialize_state(objective: MatrixPCAObjective, w0: Array) -> OptimizerState:
    cache = np.stack([objective.component_grad(i, w0) for i in range(objective.n)], axis=0)
    aggregate_grad = cache.sum(axis=0)
    timestamps = np.zeros(objective.n, dtype=int)
    norm_sum = float(np.linalg.norm(cache, axis=1).sum())
    return OptimizerState(
        w=w0.copy(),
        cache=cache,
        timestamps=timestamps,
        aggregate_grad=aggregate_grad,
        norm_sum=norm_sum,
    )


def refresh_component(
    objective: MatrixPCAObjective,
    state: OptimizerState,
    component_index: int,
    step: int,
) -> None:
    old = state.cache[component_index].copy()
    new = objective.component_grad(component_index, state.w)
    state.cache[component_index] = new
    state.timestamps[component_index] = step
    state.aggregate_grad = state.aggregate_grad - old + new
    state.norm_sum = state.norm_sum - float(np.linalg.norm(old)) + float(np.linalg.norm(new))


def collect_metrics(
    objective: MatrixPCAObjective,
    state: OptimizerState,
    step: int,
    step_size: float,
    elapsed_time_sec: float,
) -> IterationMetrics:
    full_grad = objective.full_grad(state.w)
    return IterationMetrics(
        step=step,
        objective=objective.value(state.w),
        full_grad_norm=float(np.linalg.norm(full_grad)),
        stale_grad_norm=float(np.linalg.norm(state.aggregate_grad)),
        norm_sum=state.norm_sum,
        step_size=step_size,
        elapsed_time_sec=elapsed_time_sec,
    )


def _should_log(step: int, eval_every: int, total_steps: int) -> bool:
    return step == 0 or step == total_steps or step % eval_every == 0


def _run_iag(
    objective: MatrixPCAObjective,
    w0: Array,
    steps: int,
    eval_every: int,
    step_rule,
    tol_grad: float,
) -> tuple[OptimizerState, list[IterationMetrics]]:
    state = initialize_state(objective, w0)
    history: list[IterationMetrics] = []
    start_time = perf_counter()

    for k in range(steps):
        alpha, should_stop = step_rule(state=state, step=k)
        elapsed = perf_counter() - start_time
        metrics = collect_metrics(objective, state, k, alpha, elapsed)
        did_log = False
        if _should_log(k, eval_every, steps):
            history.append(metrics)
            did_log = True
        if not metrics.is_finite() or metrics.full_grad_norm <= tol_grad or should_stop:
            if not did_log:
                history.append(metrics)
            return state, history

        state.w = state.w - alpha * state.aggregate_grad
        refresh_component(objective, state, component_index=k % objective.n, step=k + 1)

    final_alpha, _ = step_rule(state=state, step=steps)
    final_elapsed = perf_counter() - start_time
    history.append(collect_metrics(objective, state, steps, final_alpha, final_elapsed))
    return state, history


def run_fixed_step_iag(
    objective: MatrixPCAObjective,
    w0: Array,
    alpha: float,
    steps: int,
    eval_every: int = 1,
    tol_grad: float = 0.0,
) -> tuple[OptimizerState, list[IterationMetrics]]:
    def step_rule(*, state: OptimizerState, step: int) -> tuple[float, bool]:
        return alpha, False

    return _run_iag(objective, w0, steps, eval_every, step_rule, tol_grad)


def run_normalized_iag(
    objective: MatrixPCAObjective,
    w0: Array,
    eta_norm: float,
    steps: int,
    eps_norm: float = 1e-12,
    eval_every: int = 1,
    tol_grad: float = 0.0,
) -> tuple[OptimizerState, list[IterationMetrics]]:
    def step_rule(*, state: OptimizerState, step: int) -> tuple[float, bool]:
        norm = float(np.linalg.norm(state.aggregate_grad))
        if norm <= eps_norm:
            return 0.0, True
        return eta_norm / max(norm, eps_norm), False

    return _run_iag(objective, w0, steps, eval_every, step_rule, tol_grad)


def run_clipped_iag(
    objective: MatrixPCAObjective,
    w0: Array,
    eta_cap: float,
    gamma_base: float,
    l0_hat: float,
    l1_hat: float,
    steps: int,
    eps_stop: float = 1e-12,
    eval_every: int = 1,
    tol_grad: float = 0.0,
) -> tuple[OptimizerState, list[IterationMetrics]]:
    prev_alpha: float | None = None
    prev_norm_sum: float | None = None

    def step_rule(*, state: OptimizerState, step: int) -> tuple[float, bool]:
        nonlocal prev_alpha, prev_norm_sum
        if state.norm_sum <= eps_stop:
            return 0.0, True
        if prev_alpha is None or prev_norm_sum is None:
            alpha = min(eta_cap, gamma_base / state.norm_sum)
        else:
            ratio = ((l0_hat + l1_hat * prev_norm_sum) ** 2) / ((l0_hat + l1_hat * state.norm_sum) ** 2)
            alpha = min(eta_cap, gamma_base / state.norm_sum, prev_alpha * ratio)
        prev_alpha = alpha
        prev_norm_sum = state.norm_sum
        return alpha, False

    return _run_iag(objective, w0, steps, eval_every, step_rule, tol_grad)

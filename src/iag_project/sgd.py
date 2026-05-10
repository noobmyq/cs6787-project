from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Event, RawArray, Value, get_context
from time import perf_counter, sleep
import ctypes
from typing import Callable

import numpy as np

from .objectives import Array, ComponentGradientStep, L2LogisticRegressionObjective, MatrixPCAObjective, SymmetricMatrixFactorizationObjective
from .optimizers import IterationMetrics


SGDObjective = MatrixPCAObjective | SymmetricMatrixFactorizationObjective | L2LogisticRegressionObjective
MetricsCallback = Callable[[IterationMetrics], None]
_COUNTER_BATCH_SIZE = 256


@dataclass(frozen=True)
class SharedObjectivePayload:
    kind: str
    lam: float
    sample_shape: tuple[int, int]
    parameter_shape: tuple[int, ...] | None = None
    target_shape: tuple[int, int] | None = None
    features_nnz: int = 0
    features_indptr_len: int = 0
    samples_raw: RawArray | None = None
    target_raw: RawArray | None = None
    features_data_raw: RawArray | None = None
    features_indices_raw: RawArray | None = None
    features_indptr_raw: RawArray | None = None
    labels_raw: RawArray | None = None


def _should_log(step: int, eval_every: int, total_steps: int) -> bool:
    return step == 0 or step == total_steps or step % eval_every == 0


def _collect_sgd_metrics(
    objective: SGDObjective,
    w: Array,
    step: int,
    step_size: float,
    elapsed_time_sec: float,
) -> IterationMetrics:
    full_grad = objective.full_grad(w)
    return IterationMetrics(
        step=step,
        objective=objective.value(w),
        full_grad_norm=float(np.linalg.norm(full_grad)),
        stale_grad_norm=0.0,
        norm_sum=0.0,
        step_size=step_size,
        elapsed_time_sec=elapsed_time_sec,
    )


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = float(np.exp(-value))
        return 1.0 / (1.0 + z)
    z = float(np.exp(value))
    return z / (1.0 + z)


def _materialize_logreg_weights(base_w: Array, scale: float) -> Array:
    if scale == 1.0:
        return np.array(base_w, copy=True)
    return scale * np.array(base_w, copy=True)


def _compute_logreg_sparse_step(
    objective: L2LogisticRegressionObjective,
    component_index: int,
    base_w: Array,
    scale: float,
) -> ComponentGradientStep:
    indices, values = objective._row_slice(component_index)
    margin = objective.labels[component_index] * scale * float(values @ base_w[indices])
    coeff = -objective.labels[component_index] * _sigmoid(-margin) / objective.n
    return ComponentGradientStep(sparse_indices=indices, sparse_values=coeff * values)


def _apply_lazy_logreg_step(
    target: Array,
    step_update: ComponentGradientStep,
    alpha: float,
    scale: float,
    reg_decay: float,
) -> float:
    new_scale = scale * reg_decay
    if new_scale <= 0.0:
        raise ValueError("regularization decay produced a non-positive lazy scale")
    if step_update.sparse_indices is not None and step_update.sparse_values is not None:
        target[step_update.sparse_indices] -= (alpha / new_scale) * step_update.sparse_values
    return new_scale


def _apply_lazy_logreg_sparse_update(
    target: Array,
    step_update: ComponentGradientStep,
    alpha: float,
    post_update_scale: float,
) -> None:
    if post_update_scale <= 0.0:
        raise ValueError("lazy scale must remain positive")
    if step_update.sparse_indices is not None and step_update.sparse_values is not None:
        target[step_update.sparse_indices] -= (alpha / post_update_scale) * step_update.sparse_values


def _run_serial_logreg_sgd(
    objective: L2LogisticRegressionObjective,
    w0: Array,
    alpha: float,
    steps: int,
    *,
    seed: int,
    eval_every: int,
    tol_grad: float,
    artificial_delay_sec: float,
    on_log_metrics: MetricsCallback | None,
) -> tuple[Array, list[IterationMetrics]]:
    base_w = w0.copy()
    lazy_scale = 1.0
    history: list[IterationMetrics] = []
    rng = np.random.default_rng(seed + 1_000_000)
    reg_decay = objective.regularization_decay(alpha)
    start_time = perf_counter()

    initial_metrics = _collect_sgd_metrics(objective, _materialize_logreg_weights(base_w, lazy_scale), 0, alpha, 0.0)
    history.append(initial_metrics)
    if on_log_metrics is not None:
        on_log_metrics(initial_metrics)
    if not initial_metrics.is_finite() or initial_metrics.full_grad_norm <= tol_grad:
        return _materialize_logreg_weights(base_w, lazy_scale), history

    for step in range(steps):
        if step > 0 and _should_log(step, eval_every, steps):
            metrics = _collect_sgd_metrics(
                objective,
                _materialize_logreg_weights(base_w, lazy_scale),
                step,
                alpha,
                perf_counter() - start_time,
            )
            history.append(metrics)
            if on_log_metrics is not None:
                on_log_metrics(metrics)
            if not metrics.is_finite() or metrics.full_grad_norm <= tol_grad:
                return _materialize_logreg_weights(base_w, lazy_scale), history

        component_index = int(rng.integers(objective.n))
        step_update = _compute_logreg_sparse_step(objective, component_index, base_w, lazy_scale)
        if artificial_delay_sec > 0.0:
            sleep(artificial_delay_sec)
        lazy_scale = _apply_lazy_logreg_step(base_w, step_update, alpha, lazy_scale, reg_decay)

    final_w = _materialize_logreg_weights(base_w, lazy_scale)
    final_metrics = _collect_sgd_metrics(objective, final_w, steps, alpha, perf_counter() - start_time)
    history.append(final_metrics)
    if on_log_metrics is not None:
        on_log_metrics(final_metrics)
    return final_w, history


def run_serial_sgd(
    objective: SGDObjective,
    w0: Array,
    alpha: float,
    steps: int,
    *,
    seed: int,
    batch_size: int = 1,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    artificial_delay_sec: float = 0.0,
    on_log_metrics: MetricsCallback | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if isinstance(objective, L2LogisticRegressionObjective) and batch_size == 1:
        return _run_serial_logreg_sgd(
            objective,
            w0,
            alpha,
            steps,
            seed=seed,
            eval_every=eval_every,
            tol_grad=tol_grad,
            artificial_delay_sec=artificial_delay_sec,
            on_log_metrics=on_log_metrics,
        )

    w = w0.copy()
    history: list[IterationMetrics] = []
    rng = np.random.default_rng(seed + 1_000_000)
    start_time = perf_counter()

    initial_metrics = _collect_sgd_metrics(objective, w, 0, alpha, 0.0)
    history.append(initial_metrics)
    if on_log_metrics is not None:
        on_log_metrics(initial_metrics)
    if not initial_metrics.is_finite() or initial_metrics.full_grad_norm <= tol_grad:
        return w, history

    for step in range(steps):
        if step > 0 and _should_log(step, eval_every, steps):
            metrics = _collect_sgd_metrics(objective, w, step, alpha, perf_counter() - start_time)
            history.append(metrics)
            if on_log_metrics is not None:
                on_log_metrics(metrics)
            if not metrics.is_finite() or metrics.full_grad_norm <= tol_grad:
                return w, history

        if batch_size == 1:
            component_index = int(rng.integers(objective.n))
            step_update = objective.component_step(component_index, w)
        else:
            batch_indices = rng.integers(objective.n, size=batch_size)
            step_update = ComponentGradientStep(dense_grad=_mini_batch_gradient(objective, w, batch_indices))
        if artificial_delay_sec > 0.0:
            sleep(artificial_delay_sec)
        _apply_component_step(w, step_update, alpha)

    final_metrics = _collect_sgd_metrics(objective, w, steps, alpha, perf_counter() - start_time)
    history.append(final_metrics)
    if on_log_metrics is not None:
        on_log_metrics(final_metrics)
    return w, history


def run_full_gradient_descent(
    objective: SGDObjective,
    w0: Array,
    alpha: float,
    steps: int,
    *,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    on_log_metrics: MetricsCallback | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    w = w0.copy()
    history: list[IterationMetrics] = []
    start_time = perf_counter()

    initial_metrics = _collect_sgd_metrics(objective, w, 0, alpha, 0.0)
    history.append(initial_metrics)
    if on_log_metrics is not None:
        on_log_metrics(initial_metrics)
    if not initial_metrics.is_finite() or initial_metrics.full_grad_norm <= tol_grad:
        return w, history

    for step in range(steps):
        if step > 0 and _should_log(step, eval_every, steps):
            metrics = _collect_sgd_metrics(objective, w, step, alpha, perf_counter() - start_time)
            history.append(metrics)
            if on_log_metrics is not None:
                on_log_metrics(metrics)
            if not metrics.is_finite() or metrics.full_grad_norm <= tol_grad:
                return w, history

        grad = _full_gradient_from_components(objective, w)
        w = w - alpha * grad

    final_metrics = _collect_sgd_metrics(objective, w, steps, alpha, perf_counter() - start_time)
    history.append(final_metrics)
    if on_log_metrics is not None:
        on_log_metrics(final_metrics)
    return w, history


def _shared_vector(raw: RawArray, size: int) -> Array:
    return np.frombuffer(raw, dtype=np.float64, count=size)


def _shared_matrix(raw: RawArray, shape: tuple[int, int]) -> Array:
    return np.frombuffer(raw, dtype=np.float64, count=shape[0] * shape[1]).reshape(shape)


def _shared_tensor(raw: RawArray, shape: tuple[int, ...]) -> Array:
    return np.frombuffer(raw, dtype=np.float64, count=int(np.prod(shape, dtype=np.int64))).reshape(shape)


def _shared_index_vector(raw: RawArray, size: int) -> Array:
    return np.frombuffer(raw, dtype=np.int64, count=size)


def _apply_component_step(
    target: Array,
    step_update: ComponentGradientStep,
    alpha: float,
    *,
    base_vector: Array | None = None,
) -> None:
    if step_update.dense_grad is not None:
        target -= alpha * step_update.dense_grad
        return

    if step_update.dense_scale != 0.0:
        dense_base = target if base_vector is None else base_vector
        target -= alpha * step_update.dense_scale * dense_base
    if step_update.sparse_indices is not None and step_update.sparse_values is not None:
        target[step_update.sparse_indices] -= alpha * step_update.sparse_values


def _mini_batch_gradient(
    objective: SGDObjective,
    w: Array,
    batch_indices: Array,
) -> Array:
    if batch_indices.size <= 0:
        raise ValueError("mini-batch must contain at least one sample")
    grad = np.zeros_like(w, dtype=float)
    for component_index in batch_indices:
        grad += objective.component_grad(int(component_index), w)
    return (objective.n / int(batch_indices.size)) * grad


def _full_gradient_from_components(
    objective: SGDObjective,
    w: Array,
) -> Array:
    grad = np.zeros_like(w, dtype=float)
    for component_index in range(objective.n):
        grad += objective.component_grad(component_index, w)
    return grad


def _build_shared_objective_payload(objective: SGDObjective, w0: Array) -> SharedObjectivePayload:
    if isinstance(objective, MatrixPCAObjective):
        return SharedObjectivePayload(
            kind="matrix_pca",
            lam=float(objective.lam),
            sample_shape=objective.samples.shape,
            parameter_shape=tuple(int(dim) for dim in w0.shape),
            samples_raw=RawArray(ctypes.c_double, objective.samples.ravel()),
        )

    if isinstance(objective, SymmetricMatrixFactorizationObjective):
        return SharedObjectivePayload(
            kind="symmetric_matrix_factorization",
            lam=0.0,
            sample_shape=objective.samples.shape,
            parameter_shape=tuple(int(dim) for dim in w0.shape),
            target_shape=objective.target.shape,
            samples_raw=RawArray(ctypes.c_double, objective.samples.ravel()),
            target_raw=RawArray(ctypes.c_double, objective.target.ravel()),
        )

    if isinstance(objective, L2LogisticRegressionObjective):
        features = objective.features
        return SharedObjectivePayload(
            kind="rcv1_ccat_logreg",
            lam=float(objective.lam),
            sample_shape=features.shape,
            features_nnz=int(features.nnz),
            features_indptr_len=int(features.indptr.size),
            features_data_raw=RawArray(ctypes.c_double, features.data.astype(np.float64, copy=False)),
            features_indices_raw=RawArray(ctypes.c_int64, features.indices.astype(np.int64, copy=False)),
            features_indptr_raw=RawArray(ctypes.c_int64, features.indptr.astype(np.int64, copy=False)),
            labels_raw=RawArray(ctypes.c_double, objective.labels.astype(np.float64, copy=False)),
        )

    raise TypeError(f"unsupported SGD objective type: {type(objective)!r}")


def _rebuild_objective(payload: SharedObjectivePayload) -> SGDObjective:
    if payload.kind == "matrix_pca":
        assert payload.samples_raw is not None
        samples = _shared_matrix(payload.samples_raw, payload.sample_shape)
        return MatrixPCAObjective(samples=samples, lam=payload.lam)

    if payload.kind == "symmetric_matrix_factorization":
        assert payload.samples_raw is not None
        assert payload.target_raw is not None
        assert payload.target_shape is not None
        samples = _shared_matrix(payload.samples_raw, payload.sample_shape)
        target = _shared_matrix(payload.target_raw, payload.target_shape)
        return SymmetricMatrixFactorizationObjective(samples=samples, target=target)

    if payload.kind == "rcv1_ccat_logreg":
        from scipy import sparse

        assert payload.features_data_raw is not None
        assert payload.features_indices_raw is not None
        assert payload.features_indptr_raw is not None
        assert payload.labels_raw is not None
        features = sparse.csr_matrix(
            (
                _shared_vector(payload.features_data_raw, payload.features_nnz),
                _shared_index_vector(payload.features_indices_raw, payload.features_nnz),
                _shared_index_vector(payload.features_indptr_raw, payload.features_indptr_len),
            ),
            shape=payload.sample_shape,
        )
        labels = _shared_vector(payload.labels_raw, payload.sample_shape[0])
        return L2LogisticRegressionObjective(features=features, labels=labels, lam=payload.lam)

    raise ValueError(f"unsupported shared objective kind: {payload.kind}")


def _hogwild_worker(
    *,
    objective_payload: SharedObjectivePayload,
    shared_w_raw: RawArray,
    total_steps: int,
    alpha: float,
    seed: int,
    batch_size: int,
    artificial_delay_sec: float,
    reservation_counter: Value,
    committed_counter: Value,
    stop_event: Event,
) -> None:
    objective = _rebuild_objective(objective_payload)
    assert objective_payload.parameter_shape is not None
    w_shared = _shared_tensor(shared_w_raw, objective_payload.parameter_shape)
    rng = np.random.default_rng(seed)
    local_reserved = 0
    local_committed = 0

    try:
        while not stop_event.is_set():
            if local_reserved == 0:
                with reservation_counter.get_lock():
                    remaining = total_steps - reservation_counter.value
                    if remaining <= 0:
                        return
                    take = min(_COUNTER_BATCH_SIZE, remaining)
                    reservation_counter.value += take
                local_reserved = take

            w_read = np.array(w_shared, copy=True)
            if batch_size == 1:
                component_index = int(rng.integers(objective.n))
                step_update = objective.component_step(component_index, w_read)
            else:
                batch_indices = rng.integers(objective.n, size=batch_size)
                step_update = ComponentGradientStep(dense_grad=_mini_batch_gradient(objective, w_read, batch_indices))
            if artificial_delay_sec > 0.0:
                sleep(artificial_delay_sec)

            # Deliberately update the shared vector without a global lock to preserve HOGWILD-style write races.
            _apply_component_step(w_shared, step_update, alpha, base_vector=w_read)
            local_reserved -= 1
            local_committed += 1

            if local_committed >= _COUNTER_BATCH_SIZE:
                with committed_counter.get_lock():
                    committed_counter.value += local_committed
                local_committed = 0
    finally:
        if local_committed > 0:
            with committed_counter.get_lock():
                committed_counter.value += local_committed


def _hogwild_logreg_worker(
    *,
    objective_payload: SharedObjectivePayload,
    shared_w_raw: RawArray,
    total_steps: int,
    alpha: float,
    seed: int,
    artificial_delay_sec: float,
    reservation_counter: Value,
    committed_counter: Value,
    lazy_scale_value: Value,
    stop_event: Event,
) -> None:
    objective = _rebuild_objective(objective_payload)
    assert isinstance(objective, L2LogisticRegressionObjective)
    base_w_shared = _shared_vector(shared_w_raw, objective.d)
    reg_decay = objective.regularization_decay(alpha)
    rng = np.random.default_rng(seed)
    local_reserved = 0
    local_committed = 0

    try:
        while not stop_event.is_set():
            if local_reserved == 0:
                with reservation_counter.get_lock():
                    remaining = total_steps - reservation_counter.value
                    if remaining <= 0:
                        return
                    take = min(_COUNTER_BATCH_SIZE, remaining)
                    reservation_counter.value += take
                local_reserved = take

            component_index = int(rng.integers(objective.n))
            with lazy_scale_value.get_lock():
                scale_read = float(lazy_scale_value.value)
            step_update = _compute_logreg_sparse_step(objective, component_index, base_w_shared, scale_read)
            if artificial_delay_sec > 0.0:
                sleep(artificial_delay_sec)
            with lazy_scale_value.get_lock():
                lazy_scale_value.value *= reg_decay
                committed_scale = float(lazy_scale_value.value)
            _apply_lazy_logreg_sparse_update(
                base_w_shared,
                step_update,
                alpha,
                committed_scale,
            )
            local_reserved -= 1
            local_committed += 1

            if local_committed >= _COUNTER_BATCH_SIZE:
                with committed_counter.get_lock():
                    committed_counter.value += local_committed
                local_committed = 0
    finally:
        if local_committed > 0:
            with committed_counter.get_lock():
                committed_counter.value += local_committed


def _run_hogwild_logreg_sgd(
    objective: L2LogisticRegressionObjective,
    w0: Array,
    alpha: float,
    steps: int,
    *,
    seed: int,
    workers: int,
    eval_every: int,
    tol_grad: float,
    artificial_delay_sec: float,
    on_log_metrics: MetricsCallback | None,
) -> tuple[Array, list[IterationMetrics]]:
    try:
        ctx = get_context("fork")
    except ValueError:
        ctx = get_context()
    shared_w_raw = RawArray(ctypes.c_double, np.asarray(w0, dtype=np.float64).ravel())
    objective_payload = _build_shared_objective_payload(objective, w0)
    reservation_counter = ctx.Value("i", 0)
    committed_counter = ctx.Value("i", 0)
    lazy_scale_value = ctx.Value("d", 1.0)
    stop_event = ctx.Event()

    history: list[IterationMetrics] = []
    start_time = perf_counter()
    base_w_shared = _shared_vector(shared_w_raw, objective.d)
    initial_metrics = _collect_sgd_metrics(
        objective,
        _materialize_logreg_weights(base_w_shared, float(lazy_scale_value.value)),
        0,
        alpha,
        0.0,
    )
    history.append(initial_metrics)
    if on_log_metrics is not None:
        on_log_metrics(initial_metrics)
    if not initial_metrics.is_finite() or initial_metrics.full_grad_norm <= tol_grad:
        stop_event.set()
        return _materialize_logreg_weights(base_w_shared, float(lazy_scale_value.value)), history

    processes = [
        ctx.Process(
            target=_hogwild_logreg_worker,
            kwargs={
                "objective_payload": objective_payload,
                "shared_w_raw": shared_w_raw,
                "total_steps": steps,
                "alpha": alpha,
                "seed": seed + 2_000_000 + worker_id,
                "artificial_delay_sec": artificial_delay_sec,
                "reservation_counter": reservation_counter,
                "committed_counter": committed_counter,
                "lazy_scale_value": lazy_scale_value,
                "stop_event": stop_event,
            },
        )
        for worker_id in range(workers)
    ]

    try:
        for process in processes:
            process.start()

        next_log_step = eval_every
        while True:
            current_step = committed_counter.value
            reached_budget = current_step >= steps
            should_snapshot = reached_budget or current_step >= next_log_step
            if should_snapshot:
                with lazy_scale_value.get_lock():
                    current_scale = float(lazy_scale_value.value)
                metrics = _collect_sgd_metrics(
                    objective,
                    _materialize_logreg_weights(base_w_shared, current_scale),
                    current_step,
                    alpha,
                    perf_counter() - start_time,
                )
                if history[-1].step != metrics.step:
                    history.append(metrics)
                    if on_log_metrics is not None:
                        on_log_metrics(metrics)
                if not metrics.is_finite() or metrics.full_grad_norm <= tol_grad:
                    stop_event.set()
                next_log_step = max(next_log_step + eval_every, ((current_step // eval_every) + 1) * eval_every)
            if stop_event.is_set() or reached_budget:
                break
            sleep(0.001)
    finally:
        stop_event.set()
        for process in processes:
            process.join()

    final_step = min(committed_counter.value, steps)
    with lazy_scale_value.get_lock():
        final_scale = float(lazy_scale_value.value)
    final_w = _materialize_logreg_weights(base_w_shared, final_scale)
    final_metrics = _collect_sgd_metrics(
        objective,
        final_w,
        final_step,
        alpha,
        perf_counter() - start_time,
    )
    if history[-1].step != final_metrics.step:
        history.append(final_metrics)
        if on_log_metrics is not None:
            on_log_metrics(final_metrics)
    elif history[-1].elapsed_time_sec < final_metrics.elapsed_time_sec:
        history[-1] = final_metrics
        if on_log_metrics is not None:
            on_log_metrics(final_metrics)
    return final_w, history


def run_hogwild_sgd(
    objective: SGDObjective,
    w0: Array,
    alpha: float,
    steps: int,
    *,
    seed: int,
    workers: int,
    batch_size: int = 1,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    artificial_delay_sec: float = 0.0,
    on_log_metrics: MetricsCallback | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if isinstance(objective, L2LogisticRegressionObjective) and batch_size == 1:
        return _run_hogwild_logreg_sgd(
            objective,
            w0,
            alpha,
            steps,
            seed=seed,
            workers=workers,
            eval_every=eval_every,
            tol_grad=tol_grad,
            artificial_delay_sec=artificial_delay_sec,
            on_log_metrics=on_log_metrics,
        )

    try:
        ctx = get_context("fork")
    except ValueError:
        ctx = get_context()
    shared_w_raw = RawArray(ctypes.c_double, np.asarray(w0, dtype=np.float64).ravel())
    objective_payload = _build_shared_objective_payload(objective, w0)
    reservation_counter = ctx.Value("i", 0)
    committed_counter = ctx.Value("i", 0)
    stop_event = ctx.Event()

    history: list[IterationMetrics] = []
    start_time = perf_counter()
    assert objective_payload.parameter_shape is not None
    w_shared = _shared_tensor(shared_w_raw, objective_payload.parameter_shape)
    initial_metrics = _collect_sgd_metrics(objective, np.array(w_shared, copy=True), 0, alpha, 0.0)
    history.append(initial_metrics)
    if on_log_metrics is not None:
        on_log_metrics(initial_metrics)
    if not initial_metrics.is_finite() or initial_metrics.full_grad_norm <= tol_grad:
        stop_event.set()
        return np.array(w_shared, copy=True), history

    processes = [
        ctx.Process(
            target=_hogwild_worker,
            kwargs={
                "objective_payload": objective_payload,
                "shared_w_raw": shared_w_raw,
                "total_steps": steps,
                "alpha": alpha,
                "seed": seed + 2_000_000 + worker_id,
                "batch_size": batch_size,
                "artificial_delay_sec": artificial_delay_sec,
                "reservation_counter": reservation_counter,
                "committed_counter": committed_counter,
                "stop_event": stop_event,
            },
        )
        for worker_id in range(workers)
    ]

    try:
        for process in processes:
            process.start()

        next_log_step = eval_every
        while True:
            current_step = committed_counter.value
            reached_budget = current_step >= steps
            should_snapshot = reached_budget or current_step >= next_log_step
            if should_snapshot:
                metrics = _collect_sgd_metrics(
                    objective,
                    np.array(w_shared, copy=True),
                    current_step,
                    alpha,
                    perf_counter() - start_time,
                )
                if history[-1].step != metrics.step:
                    history.append(metrics)
                    if on_log_metrics is not None:
                        on_log_metrics(metrics)
                if not metrics.is_finite() or metrics.full_grad_norm <= tol_grad:
                    stop_event.set()
                next_log_step = max(next_log_step + eval_every, ((current_step // eval_every) + 1) * eval_every)
            if stop_event.is_set() or reached_budget:
                break
            sleep(0.001)
    finally:
        stop_event.set()
        for process in processes:
            process.join()

    final_step = min(committed_counter.value, steps)
    final_metrics = _collect_sgd_metrics(
        objective,
        np.array(w_shared, copy=True),
        final_step,
        alpha,
        perf_counter() - start_time,
    )
    if history[-1].step != final_metrics.step:
        history.append(final_metrics)
        if on_log_metrics is not None:
            on_log_metrics(final_metrics)
    elif history[-1].elapsed_time_sec < final_metrics.elapsed_time_sec:
        history[-1] = final_metrics
        if on_log_metrics is not None:
            on_log_metrics(final_metrics)
    return np.array(w_shared, copy=True), history

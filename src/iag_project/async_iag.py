from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Event, RawArray, Value, get_context
from queue import Empty
from time import perf_counter, sleep
import ctypes
from typing import Any, Callable

import numpy as np

from .objectives import Array, MatrixPCAObjective, SymmetricMatrixFactorizationObjective
from .optimizers import IterationMetrics, initialize_state


_COUNTER_BATCH_SIZE = 64
AsyncIAGObjective = MatrixPCAObjective | SymmetricMatrixFactorizationObjective


@dataclass(frozen=True)
class AsyncIAGWorkerProfile:
    worker_id: int
    reserved_updates: int
    committed_updates: int
    worker_wall_time_sec: float
    reserve_lock_wait_sec: float
    reserve_lock_hold_sec: float
    cache_read_wait_sec: float
    cache_read_hold_sec: float
    param_update_sec: float
    grad_compute_sec: float
    cache_refresh_wait_sec: float
    cache_refresh_hold_sec: float
    artificial_delay_sec: float
    other_sec: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "worker_id": self.worker_id,
            "reserved_updates": self.reserved_updates,
            "committed_updates": self.committed_updates,
            "worker_wall_time_sec": self.worker_wall_time_sec,
            "reserve_lock_wait_sec": self.reserve_lock_wait_sec,
            "reserve_lock_hold_sec": self.reserve_lock_hold_sec,
            "cache_read_wait_sec": self.cache_read_wait_sec,
            "cache_read_hold_sec": self.cache_read_hold_sec,
            "param_update_sec": self.param_update_sec,
            "grad_compute_sec": self.grad_compute_sec,
            "cache_refresh_wait_sec": self.cache_refresh_wait_sec,
            "cache_refresh_hold_sec": self.cache_refresh_hold_sec,
            "artificial_delay_sec": self.artificial_delay_sec,
            "other_sec": self.other_sec,
        }


@dataclass(frozen=True)
class AsyncIAGProfile:
    workers: int
    committed_updates: int
    coordinator_wall_time_sec: float
    worker_profiles: list[AsyncIAGWorkerProfile]

    def to_dict(self) -> dict[str, Any]:
        component_totals = {
            "worker_wall_time_sec": sum(profile.worker_wall_time_sec for profile in self.worker_profiles),
            "reserve_lock_wait_sec": sum(profile.reserve_lock_wait_sec for profile in self.worker_profiles),
            "reserve_lock_hold_sec": sum(profile.reserve_lock_hold_sec for profile in self.worker_profiles),
            "cache_read_wait_sec": sum(profile.cache_read_wait_sec for profile in self.worker_profiles),
            "cache_read_hold_sec": sum(profile.cache_read_hold_sec for profile in self.worker_profiles),
            "param_update_sec": sum(profile.param_update_sec for profile in self.worker_profiles),
            "grad_compute_sec": sum(profile.grad_compute_sec for profile in self.worker_profiles),
            "cache_refresh_wait_sec": sum(profile.cache_refresh_wait_sec for profile in self.worker_profiles),
            "cache_refresh_hold_sec": sum(profile.cache_refresh_hold_sec for profile in self.worker_profiles),
            "artificial_delay_sec": sum(profile.artificial_delay_sec for profile in self.worker_profiles),
            "other_sec": sum(profile.other_sec for profile in self.worker_profiles),
        }
        denominator = max(1, self.committed_updates)
        per_update = {key: value / denominator for key, value in component_totals.items()}
        profiled_worker_time_sec = max(
            component_totals["worker_wall_time_sec"] - component_totals["other_sec"],
            0.0,
        )
        fractions = {
            key: (value / profiled_worker_time_sec if profiled_worker_time_sec > 0.0 else 0.0)
            for key, value in component_totals.items()
            if key not in {"worker_wall_time_sec", "other_sec"}
        }
        return {
            "workers": self.workers,
            "committed_updates": self.committed_updates,
            "coordinator_wall_time_sec": self.coordinator_wall_time_sec,
            "coordinator_runtime_per_update_sec": self.coordinator_wall_time_sec / denominator,
            "profiled_worker_time_sec": profiled_worker_time_sec,
            "component_totals_sec": component_totals,
            "component_sec_per_update": per_update,
            "component_fraction_of_profiled_worker_time": fractions,
            "worker_profiles": [profile.to_dict() for profile in self.worker_profiles],
        }


def _make_empty_async_profile(
    *,
    workers: int,
    committed_updates: int,
    coordinator_wall_time_sec: float,
) -> AsyncIAGProfile:
    return AsyncIAGProfile(
        workers=workers,
        committed_updates=committed_updates,
        coordinator_wall_time_sec=coordinator_wall_time_sec,
        worker_profiles=[
            AsyncIAGWorkerProfile(
                worker_id=worker_id,
                reserved_updates=0,
                committed_updates=0,
                worker_wall_time_sec=0.0,
                reserve_lock_wait_sec=0.0,
                reserve_lock_hold_sec=0.0,
                cache_read_wait_sec=0.0,
                cache_read_hold_sec=0.0,
                param_update_sec=0.0,
                grad_compute_sec=0.0,
                cache_refresh_wait_sec=0.0,
                cache_refresh_hold_sec=0.0,
                artificial_delay_sec=0.0,
                other_sec=0.0,
            )
            for worker_id in range(workers)
        ],
    )


@dataclass(frozen=True)
class AsyncIAGSharedState:
    shared_w_raw: RawArray
    shared_cache_raw: RawArray
    shared_aggregate_raw: RawArray
    shared_timestamps_raw: RawArray
    parameter_shape: tuple[int, ...]
    cache_shape: tuple[int, ...]
    norm_sum_value: Value
    last_step_size_value: Value
    reservation_counter: Value
    committed_counter: Value
    stop_event: Event
    cache_lock: Any
    aggregate_lock: Any | None = None
    cache_row_locks: tuple[Any, ...] | None = None
    prev_alpha_value: Value | None = None
    prev_norm_sum_value: Value | None = None


def _shared_vector(raw: RawArray, size: int) -> Array:
    return np.frombuffer(raw, dtype=np.float64, count=size)


def _shared_tensor(raw: RawArray, shape: tuple[int, ...]) -> Array:
    size = int(np.prod(shape, dtype=np.int64))
    return np.frombuffer(raw, dtype=np.float64, count=size).reshape(shape)


def _shared_matrix(raw: RawArray, shape: tuple[int, int]) -> Array:
    return np.frombuffer(raw, dtype=np.float64, count=shape[0] * shape[1]).reshape(shape)


def _shared_index_vector(raw: RawArray, size: int) -> Array:
    return np.frombuffer(raw, dtype=np.int64, count=size)


def _should_log(step: int, eval_every: int, total_steps: int) -> bool:
    return step == 0 or step == total_steps or step % eval_every == 0


def _collect_async_iag_metrics(
    objective: AsyncIAGObjective,
    w: Array,
    aggregate_grad: Array,
    norm_sum: float,
    step: int,
    step_size: float,
    elapsed_time_sec: float,
) -> IterationMetrics:
    full_grad = objective.full_grad(w)
    return IterationMetrics(
        step=step,
        objective=objective.value(w),
        full_grad_norm=float(np.linalg.norm(full_grad)),
        stale_grad_norm=float(np.linalg.norm(aggregate_grad)),
        norm_sum=norm_sum,
        step_size=step_size,
        elapsed_time_sec=elapsed_time_sec,
    )


def _make_shared_state(
    objective: AsyncIAGObjective,
    w0: Array,
    *,
    alpha: float,
    clipped: bool,
    split_refresh_locks: bool = False,
) -> AsyncIAGSharedState:
    state = initialize_state(objective, w0)
    parameter_shape = tuple(int(dim) for dim in state.w.shape)
    cache_shape = tuple(int(dim) for dim in state.cache.shape)
    try:
        ctx = get_context("fork")
    except ValueError:
        ctx = get_context()
    return AsyncIAGSharedState(
        shared_w_raw=RawArray(ctypes.c_double, state.w.ravel()),
        shared_cache_raw=RawArray(ctypes.c_double, state.cache.ravel()),
        shared_aggregate_raw=RawArray(ctypes.c_double, state.aggregate_grad.ravel()),
        shared_timestamps_raw=RawArray(ctypes.c_int64, [int(value) for value in state.timestamps]),
        parameter_shape=parameter_shape,
        cache_shape=cache_shape,
        norm_sum_value=ctx.Value("d", state.norm_sum),
        last_step_size_value=ctx.Value("d", alpha),
        reservation_counter=ctx.Value("i", 0),
        committed_counter=ctx.Value("i", 0),
        stop_event=ctx.Event(),
        cache_lock=ctx.Lock(),
        aggregate_lock=ctx.Lock() if split_refresh_locks else None,
        cache_row_locks=tuple(ctx.Lock() for _ in range(objective.n)) if split_refresh_locks else None,
        prev_alpha_value=ctx.Value("d", -1.0) if clipped else None,
        prev_norm_sum_value=ctx.Value("d", -1.0) if clipped else None,
    )


def _reserve_work(
    total_steps: int,
    reservation_counter: Value,
    profile: dict[str, float | int] | None = None,
) -> tuple[int, int] | None:
    wait_start = perf_counter()
    lock = reservation_counter.get_lock()
    lock.acquire()
    acquired_at = perf_counter()
    try:
        remaining = total_steps - reservation_counter.value
        if remaining <= 0:
            return None
        take = min(_COUNTER_BATCH_SIZE, remaining)
        start = reservation_counter.value
        reservation_counter.value += take
        return start, take
    finally:
        released_at = perf_counter()
        lock.release()
        if profile is not None:
            profile["reserve_lock_wait_sec"] += acquired_at - wait_start
            profile["reserve_lock_hold_sec"] += released_at - acquired_at


def _read_shared_snapshot(
    objective: AsyncIAGObjective,
    shared_state: AsyncIAGSharedState,
) -> tuple[Array, Array, float, float]:
    w_shared = _shared_tensor(shared_state.shared_w_raw, shared_state.parameter_shape)
    aggregate_shared = _shared_tensor(shared_state.shared_aggregate_raw, shared_state.parameter_shape)
    aggregate_lock = shared_state.aggregate_lock if shared_state.cache_row_locks is not None else shared_state.cache_lock
    with aggregate_lock:
        aggregate = np.array(aggregate_shared, copy=True)
        norm_sum = float(shared_state.norm_sum_value.value)
    with shared_state.last_step_size_value.get_lock():
        step_size = float(shared_state.last_step_size_value.value)
    return np.array(w_shared, copy=True), aggregate, norm_sum, step_size


def _new_worker_profile(worker_id: int) -> dict[str, float | int]:
    return {
        "worker_id": worker_id,
        "reserved_updates": 0,
        "committed_updates": 0,
        "reserve_lock_wait_sec": 0.0,
        "reserve_lock_hold_sec": 0.0,
        "cache_read_wait_sec": 0.0,
        "cache_read_hold_sec": 0.0,
        "param_update_sec": 0.0,
        "grad_compute_sec": 0.0,
        "cache_refresh_wait_sec": 0.0,
        "cache_refresh_hold_sec": 0.0,
        "artificial_delay_sec": 0.0,
    }


def _finalize_worker_profile(profile: dict[str, float | int], worker_wall_time_sec: float) -> AsyncIAGWorkerProfile:
    profiled_time_sec = (
        float(profile["reserve_lock_wait_sec"])
        + float(profile["reserve_lock_hold_sec"])
        + float(profile["cache_read_wait_sec"])
        + float(profile["cache_read_hold_sec"])
        + float(profile["param_update_sec"])
        + float(profile["grad_compute_sec"])
        + float(profile["cache_refresh_wait_sec"])
        + float(profile["cache_refresh_hold_sec"])
        + float(profile["artificial_delay_sec"])
    )
    return AsyncIAGWorkerProfile(
        worker_id=int(profile["worker_id"]),
        reserved_updates=int(profile["reserved_updates"]),
        committed_updates=int(profile["committed_updates"]),
        worker_wall_time_sec=worker_wall_time_sec,
        reserve_lock_wait_sec=float(profile["reserve_lock_wait_sec"]),
        reserve_lock_hold_sec=float(profile["reserve_lock_hold_sec"]),
        cache_read_wait_sec=float(profile["cache_read_wait_sec"]),
        cache_read_hold_sec=float(profile["cache_read_hold_sec"]),
        param_update_sec=float(profile["param_update_sec"]),
        grad_compute_sec=float(profile["grad_compute_sec"]),
        cache_refresh_wait_sec=float(profile["cache_refresh_wait_sec"]),
        cache_refresh_hold_sec=float(profile["cache_refresh_hold_sec"]),
        artificial_delay_sec=float(profile["artificial_delay_sec"]),
        other_sec=max(worker_wall_time_sec - profiled_time_sec, 0.0),
    )


def _worker_fixed_step_iag(
    *,
    objective: AsyncIAGObjective,
    total_steps: int,
    alpha: float,
    worker_id: int,
    seed: int,
    artificial_delay_sec: float,
    shared_state: AsyncIAGSharedState,
    profile_queue: Any | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    w_shared = _shared_tensor(shared_state.shared_w_raw, shared_state.parameter_shape)
    cache_shared = _shared_tensor(shared_state.shared_cache_raw, shared_state.cache_shape)
    aggregate_shared = _shared_tensor(shared_state.shared_aggregate_raw, shared_state.parameter_shape)
    timestamps_shared = _shared_index_vector(shared_state.shared_timestamps_raw, objective.n)
    local_reserved = 0
    local_committed = 0
    reservation_start = 0
    batch_used = 0
    profile = _new_worker_profile(worker_id) if profile_queue is not None else None
    worker_start_time = perf_counter()

    try:
        while not shared_state.stop_event.is_set():
            if local_reserved == 0:
                reservation = _reserve_work(total_steps, shared_state.reservation_counter, profile)
                if reservation is None:
                    return
                reservation_start, local_reserved = reservation
                batch_used = 0
                if profile is not None:
                    profile["reserved_updates"] += local_reserved

            reserved_index = reservation_start + batch_used
            batch_used += 1
            component_index = int(rng.integers(objective.n))
            w_read = np.array(w_shared, copy=True)
            cache_read_wait_start = perf_counter()
            shared_state.cache_lock.acquire()
            cache_read_acquired_at = perf_counter()
            try:
                g_read = np.array(aggregate_shared, copy=True)
                with shared_state.last_step_size_value.get_lock():
                    shared_state.last_step_size_value.value = alpha
            finally:
                cache_read_released_at = perf_counter()
                shared_state.cache_lock.release()
                if profile is not None:
                    profile["cache_read_wait_sec"] += cache_read_acquired_at - cache_read_wait_start
                    profile["cache_read_hold_sec"] += cache_read_released_at - cache_read_acquired_at
            if artificial_delay_sec > 0.0:
                delay_start = perf_counter()
                sleep(artificial_delay_sec)
                if profile is not None:
                    profile["artificial_delay_sec"] += perf_counter() - delay_start

            update_start = perf_counter()
            w_shared -= alpha * g_read
            if profile is not None:
                profile["param_update_sec"] += perf_counter() - update_start
            local_w_after = w_read - alpha * g_read
            grad_start = perf_counter()
            new_grad = objective.component_grad(component_index, local_w_after)
            if profile is not None:
                profile["grad_compute_sec"] += perf_counter() - grad_start
            new_grad_norm = float(np.linalg.norm(new_grad))

            refresh_wait_start = perf_counter()
            shared_state.cache_lock.acquire()
            refresh_acquired_at = perf_counter()
            try:
                old = np.array(cache_shared[component_index], copy=True)
                cache_shared[component_index] = new_grad
                aggregate_shared[:] = aggregate_shared - old + new_grad
                shared_state.norm_sum_value.value += new_grad_norm - float(np.linalg.norm(old))
                timestamps_shared[component_index] = reserved_index + 1
            finally:
                refresh_released_at = perf_counter()
                shared_state.cache_lock.release()
                if profile is not None:
                    profile["cache_refresh_wait_sec"] += refresh_acquired_at - refresh_wait_start
                    profile["cache_refresh_hold_sec"] += refresh_released_at - refresh_acquired_at

            local_reserved -= 1
            local_committed += 1
            if profile is not None:
                profile["committed_updates"] += 1
            if local_committed >= _COUNTER_BATCH_SIZE:
                with shared_state.committed_counter.get_lock():
                    shared_state.committed_counter.value += local_committed
                local_committed = 0
    finally:
        if local_committed > 0:
            with shared_state.committed_counter.get_lock():
                shared_state.committed_counter.value += local_committed
        if profile_queue is not None and profile is not None:
            profile_queue.put(_finalize_worker_profile(profile, perf_counter() - worker_start_time).to_dict())


def _worker_fixed_step_iag_reduced_contention(
    *,
    objective: AsyncIAGObjective,
    total_steps: int,
    alpha: float,
    worker_id: int,
    seed: int,
    artificial_delay_sec: float,
    shared_state: AsyncIAGSharedState,
    profile_queue: Any | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    w_shared = _shared_tensor(shared_state.shared_w_raw, shared_state.parameter_shape)
    cache_shared = _shared_tensor(shared_state.shared_cache_raw, shared_state.cache_shape)
    aggregate_shared = _shared_tensor(shared_state.shared_aggregate_raw, shared_state.parameter_shape)
    timestamps_shared = _shared_index_vector(shared_state.shared_timestamps_raw, objective.n)
    local_reserved = 0
    local_committed = 0
    reservation_start = 0
    batch_used = 0
    profile = _new_worker_profile(worker_id) if profile_queue is not None else None
    worker_start_time = perf_counter()

    try:
        while not shared_state.stop_event.is_set():
            if local_reserved == 0:
                reservation = _reserve_work(total_steps, shared_state.reservation_counter, profile)
                if reservation is None:
                    return
                reservation_start, local_reserved = reservation
                batch_used = 0
                if profile is not None:
                    profile["reserved_updates"] += local_reserved

            reserved_index = reservation_start + batch_used
            batch_used += 1
            component_index = int(rng.integers(objective.n))
            w_read = np.array(w_shared, copy=True)
            read_start = perf_counter()
            g_read = np.array(aggregate_shared, copy=True)
            if profile is not None:
                profile["cache_read_hold_sec"] += perf_counter() - read_start
            if artificial_delay_sec > 0.0:
                delay_start = perf_counter()
                sleep(artificial_delay_sec)
                if profile is not None:
                    profile["artificial_delay_sec"] += perf_counter() - delay_start

            update_start = perf_counter()
            w_shared -= alpha * g_read
            if profile is not None:
                profile["param_update_sec"] += perf_counter() - update_start
            local_w_after = w_read - alpha * g_read
            grad_start = perf_counter()
            new_grad = objective.component_grad(component_index, local_w_after)
            if profile is not None:
                profile["grad_compute_sec"] += perf_counter() - grad_start
            new_grad_norm = float(np.linalg.norm(new_grad))

            refresh_wait_start = perf_counter()
            shared_state.cache_lock.acquire()
            refresh_acquired_at = perf_counter()
            try:
                old = np.array(cache_shared[component_index], copy=True)
                cache_shared[component_index] = new_grad
                aggregate_shared[:] = aggregate_shared - old + new_grad
                shared_state.norm_sum_value.value += new_grad_norm - float(np.linalg.norm(old))
                timestamps_shared[component_index] = reserved_index + 1
            finally:
                refresh_released_at = perf_counter()
                shared_state.cache_lock.release()
                if profile is not None:
                    profile["cache_refresh_wait_sec"] += refresh_acquired_at - refresh_wait_start
                    profile["cache_refresh_hold_sec"] += refresh_released_at - refresh_acquired_at

            local_reserved -= 1
            local_committed += 1
            if profile is not None:
                profile["committed_updates"] += 1
            if local_committed >= _COUNTER_BATCH_SIZE:
                with shared_state.committed_counter.get_lock():
                    shared_state.committed_counter.value += local_committed
                local_committed = 0
    finally:
        if local_committed > 0:
            with shared_state.committed_counter.get_lock():
                shared_state.committed_counter.value += local_committed
        if profile_queue is not None and profile is not None:
            profile_queue.put(_finalize_worker_profile(profile, perf_counter() - worker_start_time).to_dict())


def _worker_fixed_step_iag_write_reduced_contention(
    *,
    objective: AsyncIAGObjective,
    total_steps: int,
    alpha: float,
    worker_id: int,
    seed: int,
    artificial_delay_sec: float,
    shared_state: AsyncIAGSharedState,
    profile_queue: Any | None = None,
) -> None:
    assert shared_state.aggregate_lock is not None
    assert shared_state.cache_row_locks is not None
    rng = np.random.default_rng(seed)
    w_shared = _shared_tensor(shared_state.shared_w_raw, shared_state.parameter_shape)
    cache_shared = _shared_tensor(shared_state.shared_cache_raw, shared_state.cache_shape)
    aggregate_shared = _shared_tensor(shared_state.shared_aggregate_raw, shared_state.parameter_shape)
    timestamps_shared = _shared_index_vector(shared_state.shared_timestamps_raw, objective.n)
    local_reserved = 0
    local_committed = 0
    reservation_start = 0
    batch_used = 0
    profile = _new_worker_profile(worker_id) if profile_queue is not None else None
    worker_start_time = perf_counter()

    try:
        while not shared_state.stop_event.is_set():
            if local_reserved == 0:
                reservation = _reserve_work(total_steps, shared_state.reservation_counter, profile)
                if reservation is None:
                    return
                reservation_start, local_reserved = reservation
                batch_used = 0
                if profile is not None:
                    profile["reserved_updates"] += local_reserved

            reserved_index = reservation_start + batch_used
            batch_used += 1
            component_index = int(rng.integers(objective.n))
            w_read = np.array(w_shared, copy=True)
            read_start = perf_counter()
            g_read = np.array(aggregate_shared, copy=True)
            if profile is not None:
                profile["cache_read_hold_sec"] += perf_counter() - read_start
            if artificial_delay_sec > 0.0:
                delay_start = perf_counter()
                sleep(artificial_delay_sec)
                if profile is not None:
                    profile["artificial_delay_sec"] += perf_counter() - delay_start

            update_start = perf_counter()
            w_shared -= alpha * g_read
            if profile is not None:
                profile["param_update_sec"] += perf_counter() - update_start
            local_w_after = w_read - alpha * g_read
            grad_start = perf_counter()
            new_grad = objective.component_grad(component_index, local_w_after)
            if profile is not None:
                profile["grad_compute_sec"] += perf_counter() - grad_start
            new_grad_norm = float(np.linalg.norm(new_grad))

            row_lock = shared_state.cache_row_locks[component_index]
            row_wait_start = perf_counter()
            row_lock.acquire()
            row_acquired_at = perf_counter()
            try:
                old = np.array(cache_shared[component_index], copy=True)
                old_grad_norm = float(np.linalg.norm(old))
                cache_shared[component_index] = new_grad
                timestamps_shared[component_index] = reserved_index + 1
            finally:
                row_released_at = perf_counter()
                row_lock.release()

            aggregate_wait_start = perf_counter()
            shared_state.aggregate_lock.acquire()
            aggregate_acquired_at = perf_counter()
            try:
                aggregate_shared[:] = aggregate_shared - old + new_grad
                shared_state.norm_sum_value.value += new_grad_norm - old_grad_norm
            finally:
                aggregate_released_at = perf_counter()
                shared_state.aggregate_lock.release()
                if profile is not None:
                    profile["cache_refresh_wait_sec"] += (
                        row_acquired_at - row_wait_start
                    ) + (
                        aggregate_acquired_at - aggregate_wait_start
                    )
                    profile["cache_refresh_hold_sec"] += (
                        row_released_at - row_acquired_at
                    ) + (
                        aggregate_released_at - aggregate_acquired_at
                    )

            local_reserved -= 1
            local_committed += 1
            if profile is not None:
                profile["committed_updates"] += 1
            if local_committed >= _COUNTER_BATCH_SIZE:
                with shared_state.committed_counter.get_lock():
                    shared_state.committed_counter.value += local_committed
                local_committed = 0
    finally:
        if local_committed > 0:
            with shared_state.committed_counter.get_lock():
                shared_state.committed_counter.value += local_committed
        if profile_queue is not None and profile is not None:
            profile_queue.put(_finalize_worker_profile(profile, perf_counter() - worker_start_time).to_dict())


def _worker_clipped_iag(
    *,
    objective: AsyncIAGObjective,
    total_steps: int,
    eta_cap: float,
    gamma_base: float,
    l0_hat: float,
    l1_hat: float,
    eps_stop: float,
    worker_id: int,
    seed: int,
    artificial_delay_sec: float,
    shared_state: AsyncIAGSharedState,
    profile_queue: Any | None = None,
) -> None:
    assert shared_state.prev_alpha_value is not None
    assert shared_state.prev_norm_sum_value is not None
    rng = np.random.default_rng(seed)
    w_shared = _shared_tensor(shared_state.shared_w_raw, shared_state.parameter_shape)
    cache_shared = _shared_tensor(shared_state.shared_cache_raw, shared_state.cache_shape)
    aggregate_shared = _shared_tensor(shared_state.shared_aggregate_raw, shared_state.parameter_shape)
    timestamps_shared = _shared_index_vector(shared_state.shared_timestamps_raw, objective.n)
    local_reserved = 0
    local_committed = 0
    reservation_start = 0
    batch_used = 0
    profile = _new_worker_profile(worker_id) if profile_queue is not None else None
    worker_start_time = perf_counter()

    try:
        while not shared_state.stop_event.is_set():
            if local_reserved == 0:
                reservation = _reserve_work(total_steps, shared_state.reservation_counter, profile)
                if reservation is None:
                    return
                reservation_start, local_reserved = reservation
                batch_used = 0
                if profile is not None:
                    profile["reserved_updates"] += local_reserved

            reserved_index = reservation_start + batch_used
            batch_used += 1
            component_index = int(rng.integers(objective.n))
            w_read = np.array(w_shared, copy=True)
            cache_read_wait_start = perf_counter()
            shared_state.cache_lock.acquire()
            cache_read_acquired_at = perf_counter()
            try:
                current_norm_sum = float(shared_state.norm_sum_value.value)
                if current_norm_sum <= eps_stop:
                    shared_state.stop_event.set()
                    return
                prev_alpha = float(shared_state.prev_alpha_value.value)
                prev_norm_sum = float(shared_state.prev_norm_sum_value.value)
                if prev_alpha < 0.0 or prev_norm_sum < 0.0:
                    alpha = min(eta_cap, gamma_base / current_norm_sum)
                else:
                    ratio = ((l0_hat + l1_hat * prev_norm_sum) ** 2) / ((l0_hat + l1_hat * current_norm_sum) ** 2)
                    alpha = min(eta_cap, gamma_base / current_norm_sum, prev_alpha * ratio)
                shared_state.prev_alpha_value.value = alpha
                shared_state.prev_norm_sum_value.value = current_norm_sum
                with shared_state.last_step_size_value.get_lock():
                    shared_state.last_step_size_value.value = alpha
                g_read = np.array(aggregate_shared, copy=True)
            finally:
                cache_read_released_at = perf_counter()
                shared_state.cache_lock.release()
                if profile is not None:
                    profile["cache_read_wait_sec"] += cache_read_acquired_at - cache_read_wait_start
                    profile["cache_read_hold_sec"] += cache_read_released_at - cache_read_acquired_at
            if artificial_delay_sec > 0.0:
                delay_start = perf_counter()
                sleep(artificial_delay_sec)
                if profile is not None:
                    profile["artificial_delay_sec"] += perf_counter() - delay_start

            update_start = perf_counter()
            w_shared -= alpha * g_read
            if profile is not None:
                profile["param_update_sec"] += perf_counter() - update_start
            local_w_after = w_read - alpha * g_read
            grad_start = perf_counter()
            new_grad = objective.component_grad(component_index, local_w_after)
            if profile is not None:
                profile["grad_compute_sec"] += perf_counter() - grad_start
            new_grad_norm = float(np.linalg.norm(new_grad))

            refresh_wait_start = perf_counter()
            shared_state.cache_lock.acquire()
            refresh_acquired_at = perf_counter()
            try:
                old = np.array(cache_shared[component_index], copy=True)
                cache_shared[component_index] = new_grad
                aggregate_shared[:] = aggregate_shared - old + new_grad
                shared_state.norm_sum_value.value += new_grad_norm - float(np.linalg.norm(old))
                timestamps_shared[component_index] = reserved_index + 1
            finally:
                refresh_released_at = perf_counter()
                shared_state.cache_lock.release()
                if profile is not None:
                    profile["cache_refresh_wait_sec"] += refresh_acquired_at - refresh_wait_start
                    profile["cache_refresh_hold_sec"] += refresh_released_at - refresh_acquired_at

            local_reserved -= 1
            local_committed += 1
            if profile is not None:
                profile["committed_updates"] += 1
            if local_committed >= _COUNTER_BATCH_SIZE:
                with shared_state.committed_counter.get_lock():
                    shared_state.committed_counter.value += local_committed
                local_committed = 0
    finally:
        if local_committed > 0:
            with shared_state.committed_counter.get_lock():
                shared_state.committed_counter.value += local_committed
        if profile_queue is not None and profile is not None:
            profile_queue.put(_finalize_worker_profile(profile, perf_counter() - worker_start_time).to_dict())


def _worker_normalized_iag(
    *,
    objective: AsyncIAGObjective,
    total_steps: int,
    eta_norm: float,
    eps_norm: float,
    worker_id: int,
    seed: int,
    artificial_delay_sec: float,
    shared_state: AsyncIAGSharedState,
    profile_queue: Any | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    w_shared = _shared_tensor(shared_state.shared_w_raw, shared_state.parameter_shape)
    cache_shared = _shared_tensor(shared_state.shared_cache_raw, shared_state.cache_shape)
    aggregate_shared = _shared_tensor(shared_state.shared_aggregate_raw, shared_state.parameter_shape)
    timestamps_shared = _shared_index_vector(shared_state.shared_timestamps_raw, objective.n)
    local_reserved = 0
    local_committed = 0
    reservation_start = 0
    batch_used = 0
    profile = _new_worker_profile(worker_id) if profile_queue is not None else None
    worker_start_time = perf_counter()

    try:
        while not shared_state.stop_event.is_set():
            if local_reserved == 0:
                reservation = _reserve_work(total_steps, shared_state.reservation_counter, profile)
                if reservation is None:
                    return
                reservation_start, local_reserved = reservation
                batch_used = 0
                if profile is not None:
                    profile["reserved_updates"] += local_reserved

            reserved_index = reservation_start + batch_used
            batch_used += 1
            component_index = int(rng.integers(objective.n))
            w_read = np.array(w_shared, copy=True)
            cache_read_wait_start = perf_counter()
            shared_state.cache_lock.acquire()
            cache_read_acquired_at = perf_counter()
            try:
                g_read = np.array(aggregate_shared, copy=True)
                grad_norm = float(np.linalg.norm(g_read))
                if grad_norm <= eps_norm:
                    shared_state.stop_event.set()
                    return
                alpha = eta_norm / max(grad_norm, eps_norm)
                with shared_state.last_step_size_value.get_lock():
                    shared_state.last_step_size_value.value = alpha
            finally:
                cache_read_released_at = perf_counter()
                shared_state.cache_lock.release()
                if profile is not None:
                    profile["cache_read_wait_sec"] += cache_read_acquired_at - cache_read_wait_start
                    profile["cache_read_hold_sec"] += cache_read_released_at - cache_read_acquired_at
            if artificial_delay_sec > 0.0:
                delay_start = perf_counter()
                sleep(artificial_delay_sec)
                if profile is not None:
                    profile["artificial_delay_sec"] += perf_counter() - delay_start

            update_start = perf_counter()
            w_shared -= alpha * g_read
            if profile is not None:
                profile["param_update_sec"] += perf_counter() - update_start
            local_w_after = w_read - alpha * g_read
            grad_start = perf_counter()
            new_grad = objective.component_grad(component_index, local_w_after)
            if profile is not None:
                profile["grad_compute_sec"] += perf_counter() - grad_start
            new_grad_norm = float(np.linalg.norm(new_grad))

            refresh_wait_start = perf_counter()
            shared_state.cache_lock.acquire()
            refresh_acquired_at = perf_counter()
            try:
                old = np.array(cache_shared[component_index], copy=True)
                cache_shared[component_index] = new_grad
                aggregate_shared[:] = aggregate_shared - old + new_grad
                shared_state.norm_sum_value.value += new_grad_norm - float(np.linalg.norm(old))
                timestamps_shared[component_index] = reserved_index + 1
            finally:
                refresh_released_at = perf_counter()
                shared_state.cache_lock.release()
                if profile is not None:
                    profile["cache_refresh_wait_sec"] += refresh_acquired_at - refresh_wait_start
                    profile["cache_refresh_hold_sec"] += refresh_released_at - refresh_acquired_at

            local_reserved -= 1
            local_committed += 1
            if profile is not None:
                profile["committed_updates"] += 1
            if local_committed >= _COUNTER_BATCH_SIZE:
                with shared_state.committed_counter.get_lock():
                    shared_state.committed_counter.value += local_committed
                local_committed = 0
    finally:
        if local_committed > 0:
            with shared_state.committed_counter.get_lock():
                shared_state.committed_counter.value += local_committed
        if profile_queue is not None and profile is not None:
            profile_queue.put(_finalize_worker_profile(profile, perf_counter() - worker_start_time).to_dict())


def _run_async_iag(
    objective: AsyncIAGObjective,
    w0: Array,
    *,
    workers: int,
    eval_every: int,
    tol_grad: float,
    total_steps: int,
    artificial_delay_sec: float,
    process_target: Callable[..., None],
    process_kwargs_factory: Callable[[int], dict[str, Any]],
    initial_step_size: float,
    shared_state: AsyncIAGSharedState,
    on_profile: Callable[[AsyncIAGProfile], None] | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    try:
        ctx = get_context("fork")
    except ValueError:
        ctx = get_context()

    history: list[IterationMetrics] = []
    start_time = perf_counter()
    profile_queue = ctx.Queue() if on_profile is not None else None
    w_snapshot, aggregate_snapshot, norm_sum_snapshot, _ = _read_shared_snapshot(objective, shared_state)
    initial_metrics = _collect_async_iag_metrics(
        objective,
        w_snapshot,
        aggregate_snapshot,
        norm_sum_snapshot,
        0,
        initial_step_size,
        0.0,
    )
    history.append(initial_metrics)
    if not initial_metrics.is_finite() or initial_metrics.full_grad_norm <= tol_grad:
        shared_state.stop_event.set()
        if on_profile is not None:
            on_profile(
                _make_empty_async_profile(
                    workers=workers,
                    committed_updates=0,
                    coordinator_wall_time_sec=initial_metrics.elapsed_time_sec,
                )
            )
        return w_snapshot, history

    processes = [
        ctx.Process(
            target=process_target,
            kwargs=process_kwargs_factory(worker_id)
            | (
                {
                    "worker_id": worker_id,
                    "profile_queue": profile_queue,
                }
                if profile_queue is not None
                else {"worker_id": worker_id}
            ),
        )
        for worker_id in range(workers)
    ]

    try:
        for process in processes:
            process.start()

        next_log_step = eval_every
        while True:
            current_step = shared_state.committed_counter.value
            reached_budget = current_step >= total_steps
            if reached_budget or current_step >= next_log_step:
                w_snapshot, aggregate_snapshot, norm_sum_snapshot, step_size_snapshot = _read_shared_snapshot(
                    objective,
                    shared_state,
                )
                metrics = _collect_async_iag_metrics(
                    objective,
                    w_snapshot,
                    aggregate_snapshot,
                    norm_sum_snapshot,
                    current_step,
                    step_size_snapshot,
                    perf_counter() - start_time,
                )
                if history[-1].step != metrics.step:
                    history.append(metrics)
                if not metrics.is_finite() or metrics.full_grad_norm <= tol_grad:
                    shared_state.stop_event.set()
                next_log_step = max(next_log_step + eval_every, ((current_step // eval_every) + 1) * eval_every)
            if shared_state.stop_event.is_set() or reached_budget:
                break
            sleep(0.001)
    finally:
        shared_state.stop_event.set()
        for process in processes:
            process.join()

    failed_processes = [process for process in processes if process.exitcode not in (0, None)]
    if failed_processes:
        raise RuntimeError(
            "async IAG worker processes failed: "
            + ", ".join(f"worker_id={worker_id} exitcode={process.exitcode}" for worker_id, process in enumerate(processes) if process.exitcode not in (0, None))
        )

    final_step = min(shared_state.committed_counter.value, total_steps)
    w_snapshot, aggregate_snapshot, norm_sum_snapshot, step_size_snapshot = _read_shared_snapshot(objective, shared_state)
    final_metrics = _collect_async_iag_metrics(
        objective,
        w_snapshot,
        aggregate_snapshot,
        norm_sum_snapshot,
        final_step,
        step_size_snapshot,
        perf_counter() - start_time,
    )
    if history[-1].step != final_metrics.step:
        history.append(final_metrics)
    elif history[-1].elapsed_time_sec < final_metrics.elapsed_time_sec:
        history[-1] = final_metrics
    if profile_queue is not None and on_profile is not None:
        worker_profiles: list[AsyncIAGWorkerProfile] = []
        while True:
            try:
                payload = profile_queue.get_nowait()
            except Empty:
                break
            worker_profiles.append(AsyncIAGWorkerProfile(**payload))
        worker_profiles.sort(key=lambda profile: profile.worker_id)
        if len(worker_profiles) != workers:
            raise RuntimeError(
                f"expected {workers} async IAG worker profiles, got {len(worker_profiles)}"
            )
        on_profile(
            AsyncIAGProfile(
                workers=workers,
                committed_updates=final_step,
                coordinator_wall_time_sec=final_metrics.elapsed_time_sec,
                worker_profiles=worker_profiles,
            )
        )
    return w_snapshot, history


def run_async_fixed_step_iag(
    objective: AsyncIAGObjective,
    w0: Array,
    *,
    alpha: float,
    steps: int,
    seed: int,
    workers: int,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    artificial_delay_sec: float = 0.0,
    on_profile: Callable[[AsyncIAGProfile], None] | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    shared_state = _make_shared_state(objective, w0, alpha=alpha, clipped=False)

    return _run_async_iag(
        objective,
        w0,
        workers=workers,
        eval_every=eval_every,
        tol_grad=tol_grad,
        total_steps=steps,
        artificial_delay_sec=artificial_delay_sec,
        process_target=_worker_fixed_step_iag,
        process_kwargs_factory=lambda worker_id: {
            "objective": objective,
            "total_steps": steps,
            "alpha": alpha,
            "seed": seed + 3_000_000 + worker_id,
            "artificial_delay_sec": artificial_delay_sec,
            "shared_state": shared_state,
        },
        initial_step_size=alpha,
        shared_state=shared_state,
        on_profile=on_profile,
    )


def run_async_fixed_step_iag_reduced_contention(
    objective: AsyncIAGObjective,
    w0: Array,
    *,
    alpha: float,
    steps: int,
    seed: int,
    workers: int,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    artificial_delay_sec: float = 0.0,
    on_profile: Callable[[AsyncIAGProfile], None] | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    shared_state = _make_shared_state(objective, w0, alpha=alpha, clipped=False)

    return _run_async_iag(
        objective,
        w0,
        workers=workers,
        eval_every=eval_every,
        tol_grad=tol_grad,
        total_steps=steps,
        artificial_delay_sec=artificial_delay_sec,
        process_target=_worker_fixed_step_iag_reduced_contention,
        process_kwargs_factory=lambda worker_id: {
            "objective": objective,
            "total_steps": steps,
            "alpha": alpha,
            "seed": seed + 5_000_000 + worker_id,
            "artificial_delay_sec": artificial_delay_sec,
            "shared_state": shared_state,
        },
        initial_step_size=alpha,
        shared_state=shared_state,
        on_profile=on_profile,
    )


def run_async_fixed_step_iag_write_reduced_contention(
    objective: AsyncIAGObjective,
    w0: Array,
    *,
    alpha: float,
    steps: int,
    seed: int,
    workers: int,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    artificial_delay_sec: float = 0.0,
    on_profile: Callable[[AsyncIAGProfile], None] | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    shared_state = _make_shared_state(objective, w0, alpha=alpha, clipped=False, split_refresh_locks=True)

    return _run_async_iag(
        objective,
        w0,
        workers=workers,
        eval_every=eval_every,
        tol_grad=tol_grad,
        total_steps=steps,
        artificial_delay_sec=artificial_delay_sec,
        process_target=_worker_fixed_step_iag_write_reduced_contention,
        process_kwargs_factory=lambda worker_id: {
            "objective": objective,
            "total_steps": steps,
            "alpha": alpha,
            "seed": seed + 7_000_000 + worker_id,
            "artificial_delay_sec": artificial_delay_sec,
            "shared_state": shared_state,
        },
        initial_step_size=alpha,
        shared_state=shared_state,
        on_profile=on_profile,
    )


def run_async_clipped_iag(
    objective: AsyncIAGObjective,
    w0: Array,
    *,
    eta_cap: float,
    gamma_base: float,
    l0_hat: float,
    l1_hat: float,
    steps: int,
    seed: int,
    workers: int,
    eps_stop: float = 1e-12,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    artificial_delay_sec: float = 0.0,
    on_profile: Callable[[AsyncIAGProfile], None] | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    shared_state = _make_shared_state(objective, w0, alpha=min(eta_cap, gamma_base / max(1e-12, initialize_state(objective, w0).norm_sum)), clipped=True)

    return _run_async_iag(
        objective,
        w0,
        workers=workers,
        eval_every=eval_every,
        tol_grad=tol_grad,
        total_steps=steps,
        artificial_delay_sec=artificial_delay_sec,
        process_target=_worker_clipped_iag,
        process_kwargs_factory=lambda worker_id: {
            "objective": objective,
            "total_steps": steps,
            "eta_cap": eta_cap,
            "gamma_base": gamma_base,
            "l0_hat": l0_hat,
            "l1_hat": l1_hat,
            "eps_stop": eps_stop,
            "seed": seed + 4_000_000 + worker_id,
            "artificial_delay_sec": artificial_delay_sec,
            "shared_state": shared_state,
        },
        initial_step_size=float(shared_state.last_step_size_value.value),
        shared_state=shared_state,
        on_profile=on_profile,
    )


def run_async_normalized_iag(
    objective: AsyncIAGObjective,
    w0: Array,
    *,
    eta_norm: float,
    steps: int,
    seed: int,
    workers: int,
    eps_norm: float = 1e-12,
    eval_every: int = 1,
    tol_grad: float = 0.0,
    artificial_delay_sec: float = 0.0,
    on_profile: Callable[[AsyncIAGProfile], None] | None = None,
) -> tuple[Array, list[IterationMetrics]]:
    initial_norm = float(np.linalg.norm(initialize_state(objective, w0).aggregate_grad))
    initial_alpha = 0.0 if initial_norm <= eps_norm else eta_norm / max(initial_norm, eps_norm)
    shared_state = _make_shared_state(objective, w0, alpha=initial_alpha, clipped=False)

    return _run_async_iag(
        objective,
        w0,
        workers=workers,
        eval_every=eval_every,
        tol_grad=tol_grad,
        total_steps=steps,
        artificial_delay_sec=artificial_delay_sec,
        process_target=_worker_normalized_iag,
        process_kwargs_factory=lambda worker_id: {
            "objective": objective,
            "total_steps": steps,
            "eta_norm": eta_norm,
            "eps_norm": eps_norm,
            "seed": seed + 6_000_000 + worker_id,
            "artificial_delay_sec": artificial_delay_sec,
            "shared_state": shared_state,
        },
        initial_step_size=initial_alpha,
        shared_state=shared_state,
        on_profile=on_profile,
    )

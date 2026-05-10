from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


def _dataset_uses_seed_schedule(kind: str) -> bool:
    return kind == "symmetric_matrix_factorization"


@dataclass(frozen=True)
class DatasetConfig:
    n: int
    d: int
    kind: str = "symmetric_matrix_factorization"
    factor_rank: int | None = None
    rho: float | None = None
    sigma: float | None = None
    init_radius: float | None = None
    dataset_seed: int = 0


@dataclass(frozen=True)
class BudgetConfig:
    epochs_max: int
    eval_every: int
    tol_grad: float


@dataclass(frozen=True)
class MethodConfig:
    method: str
    method_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    experiment_name: str
    method: str
    seed: int
    results_dir: str
    dataset: DatasetConfig
    budget: BudgetConfig
    workers: int = 1
    artificial_delay_sec: float = 0.0
    profile_async_iag: bool = False
    run_label: str | None = None
    method_params: dict[str, Any] = field(default_factory=dict)

    @property
    def total_steps(self) -> int:
        return self.dataset.n * self.budget.epochs_max

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SweepDatasetConfig:
    n: int
    d: int
    kind: str = "symmetric_matrix_factorization"
    factor_rank: int | None = None
    rho: float | None = None
    sigma: float | None = None
    init_radius: float | None = None
    dataset_seed_base: int = 0


@dataclass(frozen=True)
class SweepConfig:
    experiment_name: str
    results_dir: str
    num_seeds: int
    init_seed_base: int
    dataset: SweepDatasetConfig
    budget: BudgetConfig
    methods: list[MethodConfig]

    def expand_runs(self) -> list[RunConfig]:
        runs: list[RunConfig] = []
        for seed_offset in range(self.num_seeds):
            dataset_seed = (
                self.dataset.dataset_seed_base + seed_offset
                if _dataset_uses_seed_schedule(self.dataset.kind)
                else self.dataset.dataset_seed_base
            )
            dataset = DatasetConfig(
                n=self.dataset.n,
                d=self.dataset.d,
                kind=self.dataset.kind,
                factor_rank=self.dataset.factor_rank,
                rho=self.dataset.rho,
                sigma=self.dataset.sigma,
                init_radius=self.dataset.init_radius,
                dataset_seed=dataset_seed,
            )
            init_seed = self.init_seed_base + seed_offset
            for method_index, method in enumerate(self.methods):
                runs.append(
                    RunConfig(
                        experiment_name=self.experiment_name,
                        method=method.method,
                        seed=init_seed,
                        results_dir=self.results_dir,
                        dataset=dataset,
                        budget=self.budget,
                        run_label=f"{method.method}-{seed_offset:02d}-{method_index:02d}",
                        method_params=dict(method.method_params),
                    )
                )
        return runs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_run_config(path: str | Path) -> RunConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return run_config_from_dict(payload)


def load_sweep_config(path: str | Path) -> SweepConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return sweep_config_from_dict(payload)


BenchmarkConfig = SweepConfig


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    return load_sweep_config(path)


@dataclass(frozen=True)
class AsyncIAGBenchmarkConfig:
    experiment_name: str
    results_dir: str
    num_seeds: int
    init_seed_base: int
    dataset: SweepDatasetConfig
    budget: BudgetConfig
    sgd_alpha_grid: list[float]
    async_iag_workers: list[int]
    fixed_step_alpha_grid: list[float]
    normalized_eta_grid: list[float]
    clipped_eta_cap_grid: list[float]
    clipped_gamma_base_grid: list[float]
    full_gd_alpha_grid: list[float]
    sgd_batch_size: int = 1
    l0_hat: float | None = None
    l1_hat: float = 1.0
    eps_stop: float = 1e-12
    artificial_delay_sec: float = 0.0
    profile_final_async_iag: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_async_iag_benchmark_config(path: str | Path) -> AsyncIAGBenchmarkConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return async_iag_benchmark_config_from_dict(payload)


def run_config_from_dict(payload: dict[str, Any]) -> RunConfig:
    dataset = DatasetConfig(**payload["dataset"])
    budget = BudgetConfig(**payload["budget"])
    return RunConfig(
        experiment_name=payload["experiment_name"],
        method=payload["method"],
        seed=payload["seed"],
        results_dir=payload["results_dir"],
        dataset=dataset,
        budget=budget,
        workers=int(payload.get("workers", 1)),
        artificial_delay_sec=float(payload.get("artificial_delay_sec", 0.0)),
        profile_async_iag=bool(payload.get("profile_async_iag", False)),
        run_label=payload.get("run_label"),
        method_params=dict(payload.get("method_params", {})),
    )


def sweep_config_from_dict(payload: dict[str, Any]) -> SweepConfig:
    dataset = SweepDatasetConfig(**payload["dataset"])
    budget = BudgetConfig(**payload["budget"])
    methods = [MethodConfig(**item) for item in payload["methods"]]
    return SweepConfig(
        experiment_name=payload["experiment_name"],
        results_dir=payload["results_dir"],
        num_seeds=payload["num_seeds"],
        init_seed_base=payload["init_seed_base"],
        dataset=dataset,
        budget=budget,
        methods=methods,
    )


def async_iag_benchmark_config_from_dict(payload: dict[str, Any]) -> AsyncIAGBenchmarkConfig:
    dataset = SweepDatasetConfig(**payload["dataset"])
    budget = BudgetConfig(**payload["budget"])
    return AsyncIAGBenchmarkConfig(
        experiment_name=payload["experiment_name"],
        results_dir=payload["results_dir"],
        num_seeds=payload["num_seeds"],
        init_seed_base=payload["init_seed_base"],
        dataset=dataset,
        budget=budget,
        sgd_alpha_grid=[float(alpha) for alpha in payload["sgd_alpha_grid"]],
        full_gd_alpha_grid=[float(alpha) for alpha in payload.get("full_gd_alpha_grid", payload["sgd_alpha_grid"])],
        sgd_batch_size=int(payload.get("sgd_batch_size", 1)),
        async_iag_workers=[int(workers) for workers in payload["async_iag_workers"]],
        fixed_step_alpha_grid=[float(alpha) for alpha in payload["fixed_step_alpha_grid"]],
        normalized_eta_grid=[float(value) for value in payload["normalized_eta_grid"]],
        clipped_eta_cap_grid=[float(value) for value in payload["clipped_eta_cap_grid"]],
        clipped_gamma_base_grid=[float(value) for value in payload["clipped_gamma_base_grid"]],
        l0_hat=(float(payload["l0_hat"]) if "l0_hat" in payload and payload["l0_hat"] is not None else None),
        l1_hat=float(payload.get("l1_hat", 1.0)),
        eps_stop=float(payload.get("eps_stop", 1e-12)),
        artificial_delay_sec=float(payload.get("artificial_delay_sec", 0.0)),
        profile_final_async_iag=bool(payload.get("profile_final_async_iag", False)),
    )

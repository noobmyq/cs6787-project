from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .async_iag_benchmarking import run_stage3_async_iag_benchmark
from .benchmarking import run_stage1_benchmark
from .config import (
    load_async_iag_benchmark_config,
    load_benchmark_config,
    load_run_config,
    load_sweep_config,
)
from .plotting import (
    plot_metric_vs_updates,
    plot_metric_vs_wall_time,
    plot_speedup_vs_workers,
    write_runtime_summary,
    write_speedup_summary,
)
from .runners import run_deterministic_experiment, run_deterministic_sweep, run_experiment


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IAG project workflow entrypoints.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run one experiment from a run config.")
    run_parser.add_argument("config", help="Path to a run config JSON file.")

    sweep_parser = subparsers.add_parser("sweep", help="Run a deterministic multi-seed sweep from a sweep config.")
    sweep_parser.add_argument("config", help="Path to a sweep config JSON file.")

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run the deterministic benchmark workflow: tune, select, rerun, and plot.",
    )
    benchmark_parser.add_argument("config", help="Path to a benchmark config JSON file.")

    async_iag_benchmark_parser = subparsers.add_parser(
        "async-iag-benchmark",
        help="Run the async symmetric-factorization workflow: tune baselines and async IAG variants, rerun, and plot.",
    )
    async_iag_benchmark_parser.add_argument("config", help="Path to an async IAG benchmark config JSON file.")

    plot_parser = subparsers.add_parser("plot", help="Generate standard comparison plots from run artifacts.")
    plot_parser.add_argument("results_dir", help="Directory containing run artifacts.")
    plot_parser.add_argument("output_dir", help="Directory where plots and summaries should be written.")
    plot_parser.add_argument(
        "--include-objective",
        action="store_true",
        help="Also generate the objective-versus-updates figure.",
    )
    plot_parser.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Apply a moving average over this many neighboring points for metric plots.",
    )
    plot_parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        help="Only include runs with these worker counts in generated plots.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        run_dir = run_experiment(load_run_config(args.config))
        print(run_dir)
        return 0

    if args.command == "sweep":
        config = load_sweep_config(args.config)
        run_dirs = run_deterministic_sweep(config)
        print(f"{len(run_dirs)} runs written under {config.results_dir}")
        return 0

    if args.command == "benchmark":
        results_dir = run_stage1_benchmark(load_benchmark_config(args.config))
        print(Path(results_dir) / "final")
        return 0

    if args.command == "async-iag-benchmark":
        results_dir = run_stage3_async_iag_benchmark(load_async_iag_benchmark_config(args.config))
        print(results_dir)
        return 0

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    workers = set(args.workers) if args.workers is not None else None
    plot_metric_vs_updates(
        results_dir,
        output_dir / "full_grad_vs_updates.pdf",
        smooth_window=args.smooth_window,
        workers=workers,
    )
    plot_metric_vs_wall_time(
        results_dir,
        output_dir / "full_grad_vs_time.pdf",
        smooth_window=args.smooth_window,
        workers=workers,
    )
    if args.include_objective:
        plot_metric_vs_updates(
            results_dir,
            output_dir / "objective_vs_updates.pdf",
            metric_key="objective",
            smooth_window=args.smooth_window,
            workers=workers,
        )
    write_runtime_summary(results_dir, output_dir / "runtime_per_update.csv")
    try:
        plot_speedup_vs_workers(results_dir, output_dir / "speedup_vs_workers.pdf", workers=workers)
        write_speedup_summary(results_dir, output_dir / "speedup_summary.csv")
    except ValueError:
        pass
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# CS6787 IAG Project

This repository contains source code and experiment configurations for evaluating incremental aggregated gradient methods on nonconvex symmetric matrix factorization.

## Repository Layout

```text
experiments/
  symmetric_factorization_benchmark.json
  symmetric_factorization_async_benchmark_v1_original.json

src/iag_project/
  cli.py                         Command-line entrypoints
  config.py                      Experiment config dataclasses and loaders
  runners.py                     Run dispatch and objective setup
  objectives.py                  Symmetric factorization objective and data generation
  optimizers.py                  Deterministic IAG optimizers
  sgd.py                         SGD, full-gradient descent, and HOGWILD! SGD
  async_iag.py                   Shared-memory async IAG implementations
  benchmarking.py                Deterministic benchmark workflow
  async_iag_benchmarking.py      Async benchmark workflow
  plotting.py                    Summary and plotting utilities
```

Generated files are written under `results/`, which is ignored by git.

## Requirements

The code expects a scientific Python environment with:

- Python 3.10+
- NumPy
- Matplotlib

The asynchronous experiments use Python multiprocessing and shared memory.

## CLI Usage

Run commands from the repository root:

```bash
python3 -m src.iag_project --help
```

Available workflows:

```bash
python3 -m src.iag_project benchmark <config.json>
python3 -m src.iag_project async-iag-benchmark <config.json>
python3 -m src.iag_project plot <results/final-dir> <output-dir>
```

## Running Experiments

### Deterministic Symmetric Factorization

```bash
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
python3 -m src.iag_project benchmark experiments/symmetric_factorization_benchmark.json
```

This writes results under:

```text
results/symmetric-factorization-benchmark/
```

Important outputs include:

```text
results/symmetric-factorization-benchmark/comparison_summary.csv
results/symmetric-factorization-benchmark/runtime_per_update.csv
results/symmetric-factorization-benchmark/selected_params.json
results/symmetric-factorization-benchmark/tuning_summary.csv
results/symmetric-factorization-benchmark/final/
results/symmetric-factorization-benchmark/plots/
```

### Asynchronous Symmetric Factorization

```bash
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
python3 -m src.iag_project async-iag-benchmark experiments/symmetric_factorization_async_benchmark_v1_original.json
```

This writes results under:

```text
results/symmetric-factorization-async-benchmark-v1-original/
```

Important outputs include:

```text
results/symmetric-factorization-async-benchmark-v1-original/comparison_summary.csv
results/symmetric-factorization-async-benchmark-v1-original/runtime_per_update.csv
results/symmetric-factorization-async-benchmark-v1-original/speedup_summary.csv
results/symmetric-factorization-async-benchmark-v1-original/selected_params.json
results/symmetric-factorization-async-benchmark-v1-original/tuning_summary.csv
results/symmetric-factorization-async-benchmark-v1-original/final/
results/symmetric-factorization-async-benchmark-v1-original/plots/
```

## Plotting Existing Results

To regenerate comparison plots from final run artifacts:

```bash
python3 -m src.iag_project plot \
  results/symmetric-factorization-benchmark/final \
  results/symmetric-factorization-benchmark/replots \
  --smooth-window 2
```

For async 2-worker curves:

```bash
python3 -m src.iag_project plot \
  results/symmetric-factorization-async-benchmark-v1-original/final \
  results/symmetric-factorization-async-benchmark-v1-original/replots-w2 \
  --smooth-window 2 \
  --workers 2
```

## Runtime

The full benchmark workflows perform hyperparameter tuning, select the best stable setting, rerun final experiments, and generate plots and summaries.

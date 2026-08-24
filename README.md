# OGAPRR

OGAPRR is a Python simulation and optimization project for **Online Resource Allocation**. It supports synthetic instance generation, arrival-sequence generation and replay, multiple online allocation algorithms, and LP/offline optimization benchmarks solved with Gurobi. The experiments compare algorithm reward, resource utilization, acceptance rate, and competitive ratio (CR).

## Main Files

| File | Description |
| --- | --- |
| `parameter.py` | Defines, generates, and updates parameters, including item and resource classification. |
| `solver.py` | Solves GAP-RR LP, offline OPT, and related optimization models using Gurobi. |
| `resource_allocator.py` | Implements the online resource allocation algorithms. |
| `sequence.py` | Generates random arrival sequences and real-trace sequences. |
| `simulation.py` | Core simulation module containing `Simulation` and `Experiment`. |
| `parameter_generate.py` | Generates synthetic experiment parameters in batches. |
| `experiment.py` | Runs batch experiments. |
| `test_experiment.py` | Runs fixed-parameter and parameter-sweep experiments. |
| `test_experiment_known_unknown_lambda.py` | Compares experiments with known and estimated arrival rates. |
| `test_experiment_LSM_composition.py` | Compares different small / medium / large item compositions. |
| `data_process.py` | Processes real job data, including aggregation, statistics, and clustering. |
| `data_analyse.py` | Post-processes experimental results and compares empirical and theoretical gaps. |
| `real_trace_loader.py` | Converts real-trace data into experiment parameters. |
| `test_real_trace.py` | Runs the online algorithms directly on a real trace. |
| `test_instances_from_real_trace_empirical.py` | Generates multiple sequences from real-trace-based parameters and computes empirical competitive ratios. |
| `plot_sweep.py` | Plots results from parameter-sweep experiments. |

## Requirements

Python 3.10+ is recommended.

Main dependencies:

```text
numpy
pandas
tqdm
gurobipy
matplotlib
seaborn
scipy
sympy
scikit-learn
```

Example installation:

```bash
pip install numpy pandas tqdm gurobipy matplotlib seaborn scipy sympy scikit-learn
```

This project uses Gurobi, so a working Gurobi installation and a valid license are required.

## Basic Usage

### Generate synthetic parameters

```bash
python parameter_generate.py
```

### Run batch experiments

```bash
python experiment.py
```

### Run fixed-parameter / sweep experiments

```bash
python test_experiment.py
```

### Known vs. unknown arrival rates

```bash
python test_experiment_known_unknown_lambda.py
```

### Small / medium / large composition experiment

```bash
python test_experiment_LSM_composition.py
```

## Real-Trace Experiments

The repository includes the following raw and processed job-trace files:

```text
jobs.csv
jobs_clustered.csv
aggregated_jobs.csv
aggregated_jobs_stats.csv
```

To process the raw data again:

```bash
python data_process.py
```

To run the online algorithms directly on the real trace:

```bash
python test_real_trace.py
```

To run the empirical competitive-ratio experiment using parameters derived from the real trace:

```bash
python test_instances_from_real_trace_empirical.py
```

## Algorithms

The current simulations mainly compare the following algorithms:

- `greedy-bp`
- `lp`
- `/gamma-threshold`
- `large-small`
- `large-small-modified`

## Results

Experimental results are typically saved as CSV files. The `result/` directory and large generated result files do not need to be committed to GitHub. The source code, required input data, and configurations needed to reproduce the experiments are sufficient.

To make the real-trace experiments reproducible, keep the required input data (for example, `aggregated_jobs.csv`) in the repository or provide instructions for obtaining and generating it.

## Notes

- Experiment parameters are mainly configured through constants near the top of the Python scripts.
- Fixed random seeds are recommended for reproducible experiments.
- The runtime and quality of offline optimization results may depend on the Gurobi time limit.
- Some output directories may need to be created before running the corresponding experiments.

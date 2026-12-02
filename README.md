# DaLC — Difficulty-aware Label Completion

DaLC completes missing crowd responses before aggregating them into object labels. This release provides the v3 implementation and the commands for running it on five real-world and 34 simulated datasets.

## Install

```bash
python3.11 -m pip install -r requirements.txt
```

TiReMGE uses the same file in a separate Python 3.8 environment. Some baselines also need Java or MATLAB. See the [baseline setup](docs/REPRODUCIBILITY.md#baseline-dependencies).

## Run

| Task | Command | Default scope |
| --- | --- | --- |
| Table 2 · Aggregation baselines | `python experiments/aggregation_experiment.py` | Ten aggregators on the original annotations of the five real-world datasets |
| Single dataset | `python -m dalc.pipeline --dataset-dir labelme` | DaLC completion and MV evaluation on LabelMe |
| Table 3 · Real-world results | `python experiments/main_experiment.py` | DaLC with MV, DS, GLAD, GOVERN, and KFNN on five datasets |
| Table 4 · Simulation results | `python experiments/simulation_experiment.py` | DaLC with ten aggregators on 34 fixed simulated datasets |

To run one batch case, select a dataset, seed, and aggregator.

```bash
python experiments/simulation_experiment.py --datasets anneal --seed 42 --aggregators MV --output-root outputs/anneal
```

The batch commands default to seeds 42, 43, and 44. The per-run scores and mean/sample standard deviation summaries will be saved under `outputs/reproduction/`. For input formats, evaluation, dependencies, and optional completion baselines, see the [reproduction guide](docs/REPRODUCIBILITY.md).

# Reproducing DaLC experiments

## Baseline dependencies

Install the Python dependencies from the repository root. The CPU reference run uses Python 3.11 for DaLC and the baselines. TiReMGE uses Python 3.8 because its TensorFlow version requires an older NumPy. Both interpreters use the same `requirements.txt`. Pip selects the packages for the active Python version.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Methods | Additional setup |
| --- | --- |
| DS, GTIC, IWBVT, KFNN, WSLC, LDPLC | JDK 17 or later with `java` and `javac` on `PATH` or `JAVA_HOME` set. The repository supplies the CEKA runtime and JARs. |
| TiReMGE | Install the same requirements file in a Python 3.8 environment as shown below. |
| LDPLC | A matching MATLAB installation and the compiled `myqpmatlab.jar` solver in addition to the JDK |

When a run includes TiReMGE, pass `--tf-python` with the path to the Python 3.8 executable or set `DALC_TF_PYTHON`.

```bash
python3.8 -m venv .venv-tiremge
.venv-tiremge/bin/python -m pip install -r requirements.txt
export DALC_TF_PYTHON="$PWD/.venv-tiremge/bin/python"
```

The ten supported aggregators are MV, DS, GTIC, IWBVT, HyperLM, TiReMGE, GOVERN, CrowdFM, GLAD, and KFNN. The default roots are `outputs/reproduction/raw`, `outputs/reproduction/main`, and `outputs/reproduction/simulation`. Use `--resume` to reuse matching verified outputs in an existing run directory.

Table 2 and Table 4 support all ten aggregators. Table 3 supports MV, DS, GLAD, GOVERN, and KFNN. The default Table 3 and Table 4 runs use DaLC. To include the other completion methods in each table, use the commands below. For LDPLC, set `MATLAB_ROOT` to a matching installation and `LDPLC_QP_JAR` to the compiled MyQP solver.

```bash
python experiments/main_experiment.py --methods DaLC WSLC TLLC LDPLC PMF --output-root outputs/real-comparison
python experiments/simulation_experiment.py --methods DaLC LDPLC --output-root outputs/simulation-comparison
```

Each batch run writes `runs.csv` with per-seed scores, `mean_std.csv` with per-dataset statistics, and `macro_mean_std.csv` with cross
"""Memory-efficient array evaluation of Crowd-Kit 1.4.2 GLAD.

Only the storage of the class-expanded annotation table changes.
The inherited EM loop, CG optimizer, initialization, priors, and signed stopping
criterion follow the upstream implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import io
import math
import platform
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats
from crowdkit.aggregation import GLAD as UpstreamGLAD


@dataclass
class CompactData:
    task: np.ndarray
    worker: np.ndarray
    label: np.ndarray
    n_classes: int
    alpha: np.ndarray
    beta: np.ndarray
    posterior_correct: np.ndarray
    task_expanded: np.ndarray
    worker_expanded: np.ndarray
    delta: np.ndarray
    posterior: np.ndarray

    def __len__(self) -> int:
        # Crowd-Kit divides Q by the length of its class-expanded frame.
        return len(self.task) * self.n_classes


class CompactGLAD(UpstreamGLAD):
    def _join_all(self, data, alphas, betas, priors):
        task = pd.Index(self.tasks_).get_indexer(data.task)
        worker = pd.Index(self.workers_).get_indexer(data.worker)
        label = pd.Index(self.prior_labels_).get_indexer(data.label)
        if min(task.min(), worker.min(), label.min()) < 0:
            raise ValueError("Undeclared compact GLAD index")
        return CompactData(task, worker, label, len(priors),
                           alphas.to_numpy()[worker], betas.to_numpy()[task],
                           np.zeros(len(task)), np.tile(task, len(priors)),
                           np.tile(worker, len(priors)),
                           np.arange(len(priors))[:, None] == label[None, :],
                           np.zeros((len(priors), len(task))))

    def _e_step(self, data):
        product = data.alpha * np.exp(data.beta)
        correct = -self._softplus(-product)
        incorrect = -self._softplus(product) - np.log(data.n_classes - 1)
        # Preserve class-major melt order and pandas' compensated grouped sums.
        # Collapsing correct/wrong sums changes CG's numerical trajectory on
        # some inputs, so the initial sufficient-statistic probe was rejected.
        n_tasks = len(self.tasks_)
        logits = np.empty((n_tasks, data.n_classes))
        for c in range(data.n_classes):
            values = data.delta[c] * correct + (1 - data.delta[c]) * incorrect
            logits[:, c] = pd.Series(values).groupby(data.task, sort=True).sum().reindex(np.arange(n_tasks)).to_numpy()
        logits += np.log(self.priors_.to_numpy())[None, :]
        posterior = np.exp(logits - scipy.special.logsumexp(logits, axis=1, keepdims=True))
        data.posterior_correct = posterior[data.task, data.label]
        data.posterior = posterior[data.task].T.copy()
        self.probas_ = pd.DataFrame(posterior, index=self.tasks_, columns=self.prior_labels_).sort_index().sort_index(axis=1)
        self.probas_.index.name = "task"
        self.probas_.columns.name = "variable"
        return data

    def _compute_Q(self, data):
        product = data.alpha * np.exp(data.beta)
        correct = -self._softplus(-product)
        incorrect = -self._softplus(product) - np.log(data.n_classes - 1)
        expectation = data.posterior * (data.delta * correct + (1 - data.delta) * incorrect)
        result = expectation.ravel().sum()
        # Preserve upstream norm.pdf followed by log, including its underflow
        # behavior; logpdf would silently alter the actual numerical objective.
        result += np.log(scipy.stats.norm.pdf(self.alphas_ - self.alphas_priors_mean_)).sum()
        result += np.log(scipy.stats.norm.pdf(self.betas_ - self.betas_priors_mean_)).sum()
        return -np.inf if np.isnan(result) else float(result)

    def _gradient_Q(self, data):
        exp_beta = np.exp(data.beta)
        residual = data.posterior * (data.delta - scipy.special.expit(data.alpha * exp_beta))
        # Match the exact upstream multiplication and class-major group order.
        b_values = (residual * data.alpha * exp_beta).ravel()
        b = pd.Series(b_values).groupby(data.task_expanded, sort=True).sum().reindex(np.arange(len(self.tasks_))).to_numpy()
        a_values = (residual * exp_beta).ravel()
        a = pd.Series(a_values).groupby(data.worker_expanded, sort=True).sum().reindex(np.arange(len(self.workers_))).to_numpy()
        a = a - (self.alphas_ - self.alphas_priors_mean_).reindex(self.workers_).to_numpy()
        b = b - (self.betas_ - self.betas_priors_mean_).reindex(self.tasks_).to_numpy()
        return pd.Series(a, index=self.workers_), pd.Series(b, index=self.tasks_)

    def _update_alphas_betas(self, alphas, betas):
        self.alphas_, self.betas_ = alphas, betas
        self._current_data.alpha = alphas.to_numpy()[self._current_data.worker]
        self._current_data.beta = betas.to_numpy()[self._current_data.task]


PINNED_CROWD_KIT = "1.4.2"
OUTPUT_NAMES = ("object_predictions.csv", "probabilities.csv", "inference.json")
CONFIG = {
    "n_iter": 100,
    "tol": 1e-5,
    "m_step_max_iter": 25,
    "m_step_tol": 1e-2,
    "silent": True,
}


def _integer_id(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{context}: boolean IDs are not allowed")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        token = value.strip()
        if token and (token.isdigit() or (token[0] in "+-" and token[1:].isdigit())):
            return int(token)
    raise ValueError(f"{context}: expected an integer ID, got {value!r}")


def _declared_ids(schema: dict[str, Any], key: str) -> list[int]:
    values = schema.get(key)
    if not isinstance(values, list) or not values:
        raise ValueError(f"schema.{key} must be a nonempty list of integer IDs")
    ids = [_integer_id(value, f"schema.{key}[{i}]") for i, value in enumerate(values)]
    if len(set(ids)) != len(ids):
        raise ValueError(f"schema.{key} contains duplicate IDs")
    return sorted(ids)


def read_schema(path: Path) -> tuple[list[int], list[int]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        schema = json.load(handle)
    if not isinstance(schema, dict):
        raise ValueError("schema must be a JSON object")
    objects = _declared_ids(schema, "objects")
    classes = _declared_ids(schema, "classes")
    class_num = _integer_id(schema.get("class_num"), "schema.class_num")
    if class_num != len(classes):
        raise ValueError("schema.class_num does not equal the number of declared classes")
    if class_num < 2:
        raise ValueError("GLAD requires at least two declared classes")
    return objects, classes


def read_annotations(path: Path, objects: list[int], classes: list[int]) -> list[tuple[int, int, int]]:
    object_set, class_set = set(objects), set(classes)
    pairs: set[tuple[int, int]] = set()
    annotated: set[int] = set()
    rows: list[tuple[int, int, int]] = []
    first_record = True
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_num, row in enumerate(csv.reader(handle), start=1):
            if not row or not any(token.strip() for token in row):
                continue
            if first_record:
                first_record = False
                header = tuple(token.strip().lower() for token in row)
                if header in {("task", "worker", "label"), ("object", "worker", "label"), ("object_id", "worker_id", "label")}:
                    continue
            if len(row) != 3:
                raise ValueError(f"answer line {line_num}: expected exactly task,worker,label")
            task, worker, label = (
                _integer_id(token, f"answer line {line_num} column {i + 1}")
                for i, token in enumerate(row)
            )
            if task not in object_set:
                raise ValueError(f"answer line {line_num}: object {task} is not declared")
            if label not in class_set:
                raise ValueError(f"answer line {line_num}: label {label} is not declared")
            pair = (task, worker)
            if pair in pairs:
                raise ValueError(f"answer line {line_num}: duplicate object-worker pair {pair}")
            pairs.add(pair)
            annotated.add(task)
            rows.append((task, worker, label))
    missing = sorted(object_set - annotated)
    if missing:
        raise ValueError(f"declared objects without annotations: {missing[:20]} (total {len(missing)})")
    return sorted(rows)


def _file_reference(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _csv_bytes(header: list[Any], rows: list[list[Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def run(answer: Path, schema: Path, output_dir: Path, seed: int) -> dict[str, Any]:
    started = time.perf_counter()
    if not answer.is_file() or not schema.is_file():
        raise ValueError("--answer and --schema must identify existing files")
    for name in OUTPUT_NAMES:
        if (output_dir / name).exists():
            raise ValueError(f"refusing to overwrite existing output: {output_dir / name}")
    objects, classes = read_schema(schema)
    rows = read_annotations(answer, objects, classes)
    version = importlib.metadata.version("crowd-kit")
    if version != PINNED_CROWD_KIT:
        raise RuntimeError(f"expected crowd-kit {PINNED_CROWD_KIT}, found {version}")

    data = pd.DataFrame(rows, columns=["task", "worker", "label"])
    prior = pd.Series([1.0 / len(classes)] * len(classes), index=classes)
    model = CompactGLAD(labels_priors=prior, **CONFIG)
    fit_started = time.perf_counter()
    model.fit(data)
    fit_seconds = time.perf_counter() - fit_started

    if model.probas_ is None:
        raise RuntimeError("GLAD produced no probability matrix")
    probabilities = model.probas_.reindex(index=objects, columns=classes)
    values = probabilities.to_numpy(dtype=float)
    loss = [float(value) for value in model.loss_history_]
    if not loss or not all(math.isfinite(value) for value in loss):
        raise RuntimeError("GLAD loss history is empty or contains non-finite values")
    if not np.isfinite(values).all():
        raise RuntimeError("GLAD probabilities are non-finite or lack declared objects/classes")
    if not np.isfinite(model.alphas_.to_numpy(dtype=float)).all() or not np.isfinite(model.betas_.to_numpy(dtype=float)).all():
        raise RuntimeError("GLAD ability/difficulty parameters contain non-finite values")
    if np.any(values < 0.0) or np.any(values > 1.0) or not np.allclose(values.sum(axis=1), 1.0, rtol=0, atol=1e-8):
        raise RuntimeError("GLAD probabilities are outside [0,1] or do not sum to one")
    predictions = [classes[int(index)] for index in np.argmax(values, axis=1)]
    # Explicit sorted schema order defines deterministic argmax ties.
    upstream_predictions = model.labels_.reindex(objects).to_numpy()
    if not np.array_equal(np.asarray(predictions), upstream_predictions):
        raise RuntimeError("GLAD labels disagree with probabilities under declared class order")

    prediction_bytes = _csv_bytes(["object", "pred"], [[obj, pred] for obj, pred in zip(objects, predictions)])
    probability_header = ["object"] + [f"probability_{label}" for label in classes]
    probability_bytes = _csv_bytes(probability_header, [[obj] + [format(float(p), ".17g") for p in row] for obj, row in zip(objects, values)])
    implementation = Path(inspect.getsourcefile(CompactGLAD) or "")
    metadata = {
        "status": "success",
        "method": "GLAD",
        "implementation": "Crowd-Kit 1.4.2 multiclass GLAD with compact array storage",
        "gold_access": False,
        "features_access": False,
        "deterministic": True,
        "seed": int(seed),
        "seed_usage": "recorded only; pinned GLAD has no random initialization",
        "schema": {"objects": objects, "classes": classes, "class_num": len(classes)},
        "input_annotations": len(rows),
        "workers": len({worker for _, worker, _ in rows}),
        "observed_classes": sorted({label for _, _, label in rows}),
        "prediction_class_counts": {str(label): predictions.count(label) for label in classes},
        "single_class_prediction": len(set(predictions)) == 1,
        "config": {**CONFIG, "labels_priors": {str(label): 1.0 / len(classes) for label in classes}, "class_prior_source": "declared class vocabulary, uniform", "alpha_initial": 1.0, "log_inverse_difficulty_initial": 1.0, "alpha_prior_mean": 1.0, "log_inverse_difficulty_prior_mean": 1.0, "prior_variance": 1.0},
        "iterations": len(loss),
        "final_loss": loss[-1],
        "loss_history": loss,
        "finiteness": {"loss_history": True, "probabilities": True, "ability_parameters": True, "log_inverse_difficulty_parameters": True},
        "upstream_stopping": "maximum iterations" if len(loss) == CONFIG["n_iter"] else "upstream signed Q improvement criterion",
        "cg_optimizer_success_exposed_by_upstream": False,
        "timing_seconds": {"fit": fit_seconds, "before_output_write": time.perf_counter() - started},
        "packages": {name: importlib.metadata.version(name) for name in ["crowd-kit", "numpy", "pandas", "scipy", "attrs", "tqdm"]},
        "python": platform.python_version(),
        "references": {"answer": _file_reference(answer), "schema": _file_reference(schema), "adapter": _file_reference(Path(__file__)), "glad_implementation": _file_reference(implementation), "paper_url": "https://proceedings.nips.cc/paper/2009/file/f899139df5e1059396431415e770c6dd-Paper.pdf", "implementation_url": "https://github.com/Toloka/crowd-kit/blob/v1.4.2/crowdkit/aggregation/classification/glad.py"},
        "output_sha256": {"object_predictions.csv": hashlib.sha256(prediction_bytes).hexdigest(), "probabilities.csv": hashlib.sha256(probability_bytes).hexdigest()},
        "probability_columns": {str(label): f"probability_{label}" for label in classes},
        "coverage": {"objects_expected": len(objects), "objects_predicted": len(predictions), "complete": True},
    }
    metadata["references"]["upstream_glad_implementation"] = _file_reference(Path(inspect.getsourcefile(UpstreamGLAD)))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in [("object_predictions.csv", prediction_bytes), ("probabilities.csv", probability_bytes), ("inference.json", (json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))]:
        # Exclusive creation also prevents overwrites if another process races us.
        with (output_dir / name).open("xb") as handle:
            handle.write(content)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run(args.answer, args.schema, args.output_dir, args.seed)
    print(json.dumps({"status": result["status"], "iterations": result["iterations"],
                      "fit_seconds": result["timing_seconds"]["fit"]}))

"""Training and completion protocol"""
from __future__ import annotations

from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ._data_utils import (assign_semantic_clusters, build_global_neighbor_map,
                          find_arff_path, load_feature_space, load_records, load_truth, majority_one_hot)
from .core import RoundOutput, bucket_metrics_rows, build_train_val_masks, set_seed, write_csv

VALIDATION_FRACTION = 0.15
TORCH_THREADS = 2
PROTOCOL_SETTINGS = {
    "neighbor_metric": "cosine",
    "bucket_strategy": "fixed",
    "neighbor_support_weighting": "positive_cosine",
    "validation_protocol": "annotation_entry_holdout",
    "validation_fraction": VALIDATION_FRACTION,
    "validation_loss": "omega_weighted_hidden_annotation_CE",
}


def read_annotations(path):
    """Preserve source row order for the seeded annotation split."""
    result, seen = [], set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.reader(handle)):
            if not row:
                continue
            if index == 0 and row in (["object", "worker", "label"], ["object", "worker", "response"]):
                continue
            if len(row) != 3:
                raise ValueError("Expected object, worker, label annotation columns")
            obj, worker, label = map(int, row)
            if label < 0 or (obj, worker) in seen:
                raise ValueError("Negative annotation label or duplicate worker-object pair")
            result.append((obj, worker, label))
            seen.add((obj, worker))
    if not result:
        raise ValueError("No observed crowd annotations")
    return result


def declared_num_classes(dataset_dir, explicit=None):
    """Use public task metadata; never inspect truth.csv or ARFF target values."""
    schema_path = Path(dataset_dir) / "schema.json"
    declared = None
    if schema_path.exists():
        schema = json.loads(schema_path.read_text())
        declared = schema.get("class_num", schema.get("num_classes"))
        if declared is None and isinstance(schema.get("classes"), list):
            declared = len(schema["classes"])
    if declared is None:
        last_attribute = ""
        with find_arff_path(Path(dataset_dir)).open() as handle:
            for raw in handle:
                line = raw.strip()
                if line.lower().startswith("@data"):
                    break
                if line.lower().startswith("@attribute"):
                    last_attribute = line
        if "{" in last_attribute and "}" in last_attribute:
            names = last_attribute.split("{", 1)[1].rsplit("}", 1)[0].split(",")
            declared = len([name for name in names if name.strip()])
    if explicit is not None:
        if declared is not None and int(explicit) != int(declared):
            raise ValueError("--num-classes disagrees with the public task declaration")
        declared = explicit
    if declared is None or int(declared) < 2:
        raise ValueError("Provide a public schema/class declaration or --num-classes >= 2")
    return int(declared)


def split_annotations(rows, seed):
    """Entry membership depends only on pair IDs, counts, row order and seed."""
    objects = Counter(o for o, _, _ in rows)
    workers = Counter(w for _, w, _ in rows)
    target = int(round(VALIDATION_FRACTION * len(rows)))
    if target < 1:
        raise ValueError("Too few annotations for nonempty 15% annotation validation")
    hidden = set()
    for index in np.random.default_rng(seed).permutation(len(rows)).tolist():
        obj, worker, _ = rows[index]
        if objects[obj] <= 1 or workers[worker] <= 1:
            continue
        hidden.add(index)
        objects[obj] -= 1
        workers[worker] -= 1
        if len(hidden) == target:
            break
    if len(hidden) != target:
        raise ValueError("Cannot reserve 15% entries while retaining a visible vote for every object and worker")
    return ([row for index, row in enumerate(rows) if index not in hidden],
            [row for index, row in enumerate(rows) if index in hidden], sorted(hidden))


def neighbor_modes(context, missing_objects, missing_workers):
    """Original target-worker support; no predicted/validation votes are inputs."""
    workers, classes = context["workers"], context["classes"]
    worker_index = {worker: index for index, worker in enumerate(workers)}
    mass = np.zeros((len(missing_objects), classes), np.float64)
    for target in context["objects"]:
        support = np.zeros((len(workers), classes), np.float64)
        for similarity, source in context["neighbors"][target]:
            weight = max(float(similarity), 0)
            if weight > 0:
                for worker, label in context["votes"][source]:
                    support[worker_index[worker], label] += weight
        indices = np.flatnonzero(missing_objects == target)
        worker_positions = np.asarray([worker_index[int(w)] for w in missing_workers[indices]], dtype=int)
        mass[indices] = support[worker_positions]
    mode = mass.argmax(axis=1)
    maximum = mass.max(axis=1)
    unique = (mass.sum(axis=1) > 0) & ((mass == maximum[:, None]).sum(axis=1) == 1)
    mode[~unique] = -1
    return mode


def build_visible_context(visible_rows, object_ids, workers, validation_pairs, features_dir, num_classes, args):
    """The graph/statistics/initializer boundary accepts no validation values."""
    from .pipeline import build_completion_data
    args = copy.copy(args)
    set_seed(args.seed)
    votes = {obj: [] for obj in object_ids}
    for obj, worker, label in visible_rows:
        if obj not in votes or worker not in workers or not 0 <= label < num_classes or (obj, worker) in validation_pairs:
            raise ValueError("Invalid or heldout annotation entered the visible context")
        votes[obj].append((worker, label))
    if any(not value for value in votes.values()) or set(workers) != {w for _, w, _ in visible_rows}:
        raise ValueError("The visible graph lost an object or worker")
    space = load_feature_space(Path(features_dir), object_ids)
    neighbors = build_global_neighbor_map(object_ids, space, args.top_k)
    records = load_records({}, votes, num_classes, neighbors, args.easy_threshold, args.ambiguous_threshold,
        object_ids=object_ids)
    if any(record.truth != -1 for record in records.values()):
        raise ValueError("Evaluation truth reached training context")
    clusters = assign_semantic_clusters(object_ids, space.vectors, args.seed)
    # Calibrate features independently of the annotation labels.
    # This mask does not select training or validation objects for the losses.
    args.feature_normalization_mask = build_train_val_masks(len(object_ids), .15, args.seed)[0]
    train_mask = np.ones(len(object_ids), bool)
    zero_mask = np.zeros(len(object_ids), bool)
    prior = np.vstack([majority_one_hot(records[obj].majority, num_classes) for obj in object_ids])
    data = build_completion_data(records, votes, neighbors, neighbors, clusters, object_ids,
        train_mask, zero_mask, zero_mask, args, num_classes, prior, feature_space=space)
    if data.worker_id.tolist() != list(workers):
        raise ValueError("Worker indexing changed")
    missing_objects = data.object_id[data.missing_object_idx].numpy()
    missing_workers = data.worker_id[data.missing_worker_idx].numpy()
    is_validation = np.asarray([(int(o), int(w)) in validation_pairs for o, w in zip(missing_objects, missing_workers)])
    context = dict(rows=visible_rows, objects=list(object_ids), workers=list(workers), classes=num_classes,
        votes=votes, records=records, neighbors=neighbors, args=args, data=data,
        conditioned_profiles=data.conditioned_worker_profiles, validation_pairs=set(validation_pairs),
        missing_objects=missing_objects, missing_workers=missing_workers, is_validation=is_validation)
    mode = neighbor_modes(context, missing_objects, missing_workers)
    selected = (mode == data.missing_q_init.numpy().argmax(axis=1)) & ~is_validation
    data.missing_init_selected = torch.from_numpy(selected.copy())
    context.update(neighbor_mode=mode, selected=selected)
    return context


def prepare_training_context(dataset_dir, args):
    original = read_annotations(Path(dataset_dir) / "answer.csv")
    num_classes = declared_num_classes(dataset_dir, getattr(args, "num_classes", None))
    if any(not 0 <= label < num_classes for _, _, label in original):
        raise ValueError("Annotation value is outside the public class schema")
    visible, validation, hidden_indices = split_annotations(original, args.seed)
    objects = sorted({o for o, _, _ in original})
    workers = sorted({w for _, w, _ in original})
    pairs = {(o, w) for o, w, _ in validation}
    context = build_visible_context(visible, objects, workers, pairs, dataset_dir, num_classes, args)
    object_index = {obj: index for index, obj in enumerate(objects)}
    worker_index = {worker: index for index, worker in enumerate(workers)}
    omega = [context["conditioned_profiles"].get(worker, {}).get("omega_" + context["records"][obj].bucket, .5)
             for obj, worker, _ in validation]
    # This private payload is used solely by no-grad validation in model.train.
    context.update(original_rows=original, validation_rows=validation, hidden_indices=hidden_indices,
        validation=dict(object_idx=np.asarray([object_index[o] for o, _, _ in validation]),
            worker_idx=np.asarray([worker_index[w] for _, w, _ in validation]),
            label=np.asarray([c for _, _, c in validation]), omega=np.asarray(omega, np.float32)))
    return context


def complete_from_probabilities(context, probability):
    data = context["data"]
    if probability.shape != (len(context["missing_objects"]), context["classes"]) or not np.isfinite(probability).all() or not np.allclose(probability.sum(axis=1), 1, atol=1e-5) or (probability < 0).any():
        raise ValueError("Invalid decoder probabilities")
    labels = probability.argmax(axis=1)
    accepted = (context["neighbor_mode"] >= 0) & (context["neighbor_mode"] == labels) & ~context["is_validation"]
    additions = [(int(o), int(w), int(c)) for o, w, c in zip(context["missing_objects"][accepted],
        context["missing_workers"][accepted], labels[accepted])]
    completed = list(context["original_rows"]) + additions
    if len(completed) != len({(o, w) for o, w, _ in completed}):
        raise ValueError("A completion overwrote an original or validation annotation")
    counts = np.zeros((len(context["objects"]), context["classes"]), np.float32)
    index = {obj: position for position, obj in enumerate(context["objects"])}
    for obj, _, label in completed:
        counts[index[obj], label] += 1
    distribution = counts / counts.sum(axis=1, keepdims=True)
    context.update(accepted=accepted, added_rows=additions, completed_rows=completed)
    return distribution, distribution.argmax(axis=1).astype(np.int64)


def run_round(context, args, device) -> RoundOutput:
    from .model import train
    history = []
    _, probability, missing_indices = train(context["data"], args, device, args.seed,
        annotation_validation=context["validation"], validation_history=history)
    context["validation_history"] = history
    distribution, prediction = complete_from_probabilities(context, probability)
    return RoundOutput(distribution, prediction, probability, missing_indices, context["data"])


def _write_rows(path, fields, entries):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(entries)


def _reference(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def verify_run_manifest(path):
    """Verify the recorded protocol settings and the input and output checksums."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Missing DaLC run manifest: {path}")
    manifest = json.loads(path.read_text())
    for setting, expected in PROTOCOL_SETTINGS.items():
        if manifest.get(setting) != expected:
            raise ValueError(f"Unexpected {setting} in {path}: expected {expected!r}, got {manifest.get(setting)!r}")
    for entry in (manifest["metrics"], manifest["predictions"],
                  *manifest["prediction_seal"].values(), *manifest["inputs"].values()):
        if _reference(entry["path"]) != entry:
            raise ValueError(f"Changed output in {path}; rerun DaLC.")
    return manifest


def run_pipeline(args):
    from . import pipeline
    if args.epochs < 1:
        raise ValueError("Training requires at least one epoch")
    torch.set_num_threads(TORCH_THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    dataset_dir = pipeline.resolve_dataset_dir(args.dataset_dir)
    metrics_path, predictions_path = pipeline.output_paths(dataset_dir, args)
    output = predictions_path.parent
    prefix = f"{args.output_prefix}_" if args.output_prefix else ""
    completed_path = args.completed_answer_path or output / f"{prefix}completed_answers.csv"
    if Path(completed_path).resolve() == (dataset_dir / "answer.csv").resolve():
        raise ValueError("Completion output must differ from the original annotation input")
    context = prepare_training_context(dataset_dir, args)
    args = context["args"]
    result = run_round(context, args, torch.device(args.device))
    _write_rows(completed_path, ["object", "worker", "label"], sorted(context["completed_rows"]))
    inference = output / f"{prefix}inference.npz"
    np.savez_compressed(inference, object_ids=np.asarray(context["objects"]),
        prediction=result.completion_mv_pred, missing_object=context["missing_objects"],
        missing_worker=context["missing_workers"], accepted=context["accepted"],
        initial_selected=context["selected"], is_validation=context["is_validation"],
        missing_probability=result.missing_prob, neighbor_mode=context["neighbor_mode"])
    _write_rows(output / f"{prefix}validation_pairs.csv", ["object", "worker"], [(o, w) for o, w, _ in context["validation_rows"]])
    _write_rows(output / "validation" / f"{prefix}labels.csv", ["object", "worker", "label"], context["validation_rows"])
    (output / f"{prefix}validation_history.json").write_text(json.dumps(context["validation_history"], indent=2) + "\n")
    # Fix predictions and support decisions before opening any evaluation truth.
    prediction_seal = dict(inference=_reference(inference), completed_annotations=_reference(completed_path))
    (output / f"{prefix}prediction_seal.json").write_text(json.dumps(prediction_seal, indent=2) + "\n")
    truth_path = dataset_dir / "truth.csv"
    truth = load_truth(truth_path) if truth_path.exists() else {}
    objects, classes = context["objects"], context["classes"]
    y_true = np.asarray([truth.get(obj, -1) for obj in objects], np.int64)
    valid = y_true != -1
    if any(value < 0 or value >= classes for value in y_true[valid]):
        raise ValueError("Evaluation truth is outside the public schema")
    original_votes = {obj: [] for obj in objects}
    for obj, worker, label in context["original_rows"]:
        original_votes[obj].append((worker, label))
    # Evaluation strata describe the original input and never feed training.
    evaluation_records = load_records({}, original_votes, classes, context["neighbors"],
        args.easy_threshold, args.ambiguous_threshold, object_ids=objects)
    mv = np.asarray([evaluation_records[obj].majority for obj in objects])
    score = np.vstack([majority_one_hot(label, classes) for label in mv])
    metric_rows = []
    if valid.any():
        metric_rows += bucket_metrics_rows("mv", objects, evaluation_records, y_true, mv, score, classes, valid)
        metric_rows += bucket_metrics_rows("completion_mv", objects, evaluation_records, y_true,
            result.completion_mv_pred, result.completion_vote_dist, classes, valid)
    if metric_rows:
        write_csv(metrics_path, metric_rows)
    else:
        _write_rows(metrics_path, ["method", "subset", "n", "accuracy", "f1", "auc"], [])
    predictions = []
    data = context["data"]
    for index, obj in enumerate(objects):
        predictions.append(dict(object=obj, truth=int(y_true[index]) if valid[index] else "", has_truth=int(valid[index]),
            split="transductive", bucket=evaluation_records[obj].bucket, ncs=evaluation_records[obj].ncs,
            training_bucket=context["records"][obj].bucket, training_ncs=context["records"][obj].ncs,
            majority=evaluation_records[obj].majority, teacher_label=int(data.difficulty_teacher_label[index]),
            teacher_confident=int(data.difficulty_teacher_confident[index]), teacher_margin=float(data.difficulty_teacher_margin[index]),
            teacher_easy_neighbor_count=int(data.difficulty_easy_neighbor_count[index]), mv_pred=int(mv[index]),
            completion_mv_pred=int(result.completion_mv_pred[index]), completion_mv_conf=float(result.completion_vote_dist[index].max())))
    write_csv(predictions_path, predictions)
    code_names = (Path(__file__).name, "pipeline.py", "model.py", "core.py", "_data_utils.py")
    manifest = dict(**PROTOCOL_SETTINGS,
        seed=args.seed, classes=classes, objects=objects, original_annotations=len(context["original_rows"]),
        visible_annotations=len(context["rows"]), validation_annotations=len(context["validation_rows"]),
        selected_training_targets=int(context["selected"].sum()), added_annotations=len(context["added_rows"]),
        epochs_run=len(context["validation_history"]),
        arguments={key: _plain(value) for key, value in vars(args).items()},
        runtime=dict(torch=torch.__version__, numpy=np.__version__, torch_threads=torch.get_num_threads()),
        code={name: _reference(Path(__file__).with_name(name)) for name in code_names},
        inputs=dict(annotations=_reference(dataset_dir / "answer.csv"), features=_reference(find_arff_path(dataset_dir))),
        prediction_seal=prediction_seal, predictions=_reference(predictions_path), metrics=_reference(metrics_path),
        inference_gold="none", evaluation_truth_loaded_after_predictions_fixed=True,
        validation_labels_used_for_graph_statistics_initializer_or_support=False,
        original_votes_restored_only_for_final_aggregation=True)
    if truth_path.exists():
        manifest["evaluation_truth"] = _reference(truth_path)
    if (dataset_dir / "schema.json").exists():
        manifest["inputs"]["public_schema"] = _reference(dataset_dir / "schema.json")
    (output / f"{prefix}run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Training finished at epoch {manifest['epochs_run']}. NEIGHBOR additions = {manifest['added_annotations']}.", flush=True)
    print(f"wrote predictions to {predictions_path}; completed answers to {completed_path}", flush=True)
    return result

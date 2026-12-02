"""
Run ``python -m dalc.pipeline --dataset-dir labelme``. Evaluation truth is
optional and is loaded only after predictions and support decisions are fixed.
See ``docs/REPRODUCIBILITY.md`` for the training protocol.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch_geometric.data import HeteroData

from dalc._data_utils import (
    FeatureSpace, ObjectRecord, build_worker_backoff_stats, build_worker_features,
    compute_ambiguous_worker_backoff_pseudo_labels, compute_hard_bootstrap_pseudo_target,
    compute_neighbor_targets,
    profile_workers_conditioned, profile_workers_easy,
)
from dalc.core import (
    RoundOutput, build_completion_initializer, build_object_object_edges,
    build_vote_edge_features, build_worker_similarity_matrix, compute_difficulty_info,
)
from dalc.model import train
from dalc.protocol import run_pipeline, run_round
from dalc._io_paths import DATA_ROOT as PROJECT_DATA_ROOT, result_path_for_dataset

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Difficulty-aware label completion for truth inference.")
    parser.add_argument("--dataset-dir", required=True, help="Dataset directory path or dataset name under data/.")
    parser.add_argument("--num-classes", type=int, default=None, help="Public task class count; must agree with schema/ARFF declaration when available.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Separate output directory for this run.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--easy-threshold", type=float, default=0.8)
    parser.add_argument("--ambiguous-threshold", type=float, default=0.6)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-easy", type=float, default=0.9)
    parser.add_argument("--lambda-ambiguous", type=float, default=0.6)
    parser.add_argument("--lambda-hard", type=float, default=0.2)
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--completion-observed-weight", type=float, default=1.0)
    parser.add_argument("--completion-prior-weight", type=float, default=0.6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-prefix", default="dalc", help=argparse.SUPPRESS)
    parser.add_argument("--completed-answer-path", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    if args.easy_threshold <= args.ambiguous_threshold:
        parser.error("--easy-threshold must be greater than --ambiguous-threshold")
    return args


def resolve_dataset_dir(dataset_dir: str) -> Path:
    dataset_path = Path(dataset_dir).expanduser()
    if dataset_path.exists():
        return dataset_path.resolve()

    search_roots = (
        PROJECT_DATA_ROOT,
        PROJECT_DATA_ROOT / "simulation",
    )
    for root in search_roots:
        candidate = root / dataset_path
        if candidate.exists():
            return candidate.resolve()

    searched = ", ".join(str(root) for root in search_roots)
    raise FileNotFoundError(
        f"Dataset path '{dataset_dir}' does not exist and was not found under any supported root: {searched}"
    )

def output_paths(dataset_dir: Path, args: argparse.Namespace) -> Tuple[Path, Path]:
    prefix = f"{args.output_prefix}_" if args.output_prefix else ""
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        return args.output_dir / f"{prefix}metrics.csv", args.output_dir / f"{prefix}predictions.csv"
    return (
        result_path_for_dataset(dataset_dir, f"{prefix}metrics.csv"),
        result_path_for_dataset(dataset_dir, f"{prefix}predictions.csv"),
    )

def build_completion_data(
    records: Dict[int, ObjectRecord],
    votes: Dict[int, List[Tuple[int, int]]],
    neighbors: Dict[int, List[Tuple[float, int]]],
    hard_bootstrap_neighbors: Dict[int, List[Tuple[float, int]]],
    cluster_of: Dict[int, int],
    object_ids: List[int],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    args: argparse.Namespace,
    num_classes: int,
    object_prior: np.ndarray,
    feature_space: FeatureSpace | None = None,
) -> HeteroData:
    workers, worker_to_idx, worker_similarity = build_worker_similarity_matrix(
        records,
        votes,
        object_ids,
        cluster_of,
        num_classes,
    )
    difficulty = compute_difficulty_info(records, hard_bootstrap_neighbors, object_ids, num_classes)
    neighbor_target, self_lambda = compute_neighbor_targets(records, neighbors, object_ids, args, num_classes)
    y_majority = np.asarray([records[obj].majority for obj in object_ids], dtype=np.int64)
    hard_pseudo_target = np.asarray(
        [compute_hard_bootstrap_pseudo_target(obj, records, hard_bootstrap_neighbors, num_classes) for obj in object_ids],
        dtype=np.float32,
    )
    worker_backoff_stats = build_worker_backoff_stats(
        records=records,
        votes=votes,
        object_ids=object_ids,
        train_mask=train_mask,
        cluster_of=cluster_of,
        hard_pseudo_target=hard_pseudo_target,
    )
    base_profiles = profile_workers_easy(records, votes, train_mask, object_ids, num_classes)
    ambiguous_worker_backoff_target = compute_ambiguous_worker_backoff_pseudo_labels(
        records=records,
        votes=votes,
        object_ids=object_ids,
        train_mask=train_mask,
        cluster_of=cluster_of,
        hard_pseudo_target=hard_pseudo_target,
        num_classes=num_classes,
        stats=worker_backoff_stats,
    )
    q_init, _ = build_completion_initializer(
        records,
        votes,
        object_ids,
        workers,
        worker_to_idx,
        worker_similarity,
        difficulty,
        object_prior,
        num_classes,
        ambiguous_worker_backoff_target=ambiguous_worker_backoff_target,
    )
    # Worker conditioning target: self_lambda-weighted blend of MV and neighbor signal
    # (paper's self-neighbor fusion).
    conditioning_target = (
        self_lambda[:, None] * object_prior + (1.0 - self_lambda[:, None]) * neighbor_target
    ).astype(np.float32)

    conditioned_profiles = profile_workers_conditioned(
        records=records,
        votes=votes,
        train_mask=train_mask,
        object_ids=object_ids,
        pseudo_target=conditioning_target,
        base_profiles=base_profiles,
    )
    use_mixed_encoder = False
    if feature_space is not None:
        nominal_idx = np.where(feature_space.is_nominal)[0]
        use_mixed_encoder = nominal_idx.size > 0
    object_x = np.zeros((len(object_ids), 0), dtype=np.float32)
    if feature_space is not None and not use_mixed_encoder:
        raw_x = np.vstack([feature_space.vectors[obj] for obj in object_ids]).astype(np.float32)
        train_raw = raw_x[getattr(args, "feature_normalization_mask", train_mask)]
        mean = train_raw.mean(axis=0, keepdims=True)
        std = train_raw.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        object_x = (raw_x - mean) / std
    if feature_space is not None and use_mixed_encoder:
        raw_x = np.vstack([feature_space.vectors[obj] for obj in object_ids]).astype(np.float32)
        numeric_idx = np.where(~feature_space.is_nominal)[0]
        if numeric_idx.size:
            object_numeric_x = raw_x[:, numeric_idx].astype(np.float32)
            train_numeric = object_numeric_x[getattr(args, "feature_normalization_mask", train_mask)]
            mean = train_numeric.mean(axis=0, keepdims=True)
            std = train_numeric.std(axis=0, keepdims=True)
            std[std < 1e-6] = 1.0
            object_numeric_x = (object_numeric_x - mean) / std
        else:
            object_numeric_x = np.zeros((len(object_ids), 0), dtype=np.float32)
        if nominal_idx.size:
            object_nominal_x = raw_x[:, nominal_idx].astype(np.int64)
            nominal_cardinalities = feature_space.nominal_cardinalities[nominal_idx].astype(np.int64)
        else:
            object_nominal_x = np.zeros((len(object_ids), 0), dtype=np.int64)
            nominal_cardinalities = np.zeros(0, dtype=np.int64)
    else:
        object_numeric_x = np.zeros((len(object_ids), 0), dtype=np.float32)
        object_nominal_x = np.zeros((len(object_ids), 0), dtype=np.int64)
        nominal_cardinalities = np.zeros(0, dtype=np.int64)
    train_workers = sorted({worker for idx, obj in enumerate(object_ids) if train_mask[idx] for worker, _ in votes[obj]})
    worker_x = build_worker_features(workers, conditioned_profiles, train_workers)
    obj_obj_edge_index, obj_obj_edge_attr = build_object_object_edges(
        records,
        neighbors,
        object_ids,
        difficulty,
    )
    worker_obj_edge_index, obj_worker_edge_index, worker_obj_edge_attr, obj_worker_edge_attr = build_vote_edge_features(
        workers,
        worker_to_idx,
        conditioned_profiles,
        records,
        votes,
        object_ids,
        num_classes,
    )

    observed_worker_idx: List[int] = []
    observed_object_idx: List[int] = []
    observed_label: List[int] = []
    observed_omega: List[float] = []
    missing_worker_idx: List[int] = []
    missing_object_idx: List[int] = []
    missing_q_init: List[np.ndarray] = []
    for obj_idx, obj in enumerate(object_ids):
        observed_workers = {worker_to_idx[worker] for worker, _ in votes[obj]}
        for worker, label in votes[obj]:
            observed_worker_idx.append(worker_to_idx[worker])
            observed_object_idx.append(obj_idx)
            observed_label.append(label)
            observed_omega.append(float(conditioned_profiles.get(worker, {}).get("omega_" + records[obj].bucket, 0.5)))
        for widx in range(len(workers)):
            if widx in observed_workers:
                continue
            missing_worker_idx.append(widx)
            missing_object_idx.append(obj_idx)
            missing_q_init.append(q_init[obj_idx, widx])

    data = HeteroData()
    data["object"].x = torch.tensor(object_x, dtype=torch.float32)
    data["object"].x_numeric = torch.tensor(object_numeric_x, dtype=torch.float32)
    data["object"].x_nominal = torch.tensor(object_nominal_x, dtype=torch.long)
    data["object"].y_majority = torch.tensor(y_majority, dtype=torch.long)
    data["object"].bucket_id = torch.tensor(
        [0 if records[obj].bucket == "easy" else 1 if records[obj].bucket == "ambiguous" else 2 for obj in object_ids],
        dtype=torch.long,
    )
    data["object"].train_mask = torch.tensor(train_mask, dtype=torch.bool)
    data["object"].val_mask = torch.tensor(val_mask, dtype=torch.bool)
    data["object"].test_mask = torch.tensor(test_mask, dtype=torch.bool)

    data["worker"].x = torch.tensor(worker_x, dtype=torch.float32)

    data["object", "similar", "object"].edge_index = torch.tensor(obj_obj_edge_index, dtype=torch.long)
    data["object", "similar", "object"].edge_attr = torch.tensor(obj_obj_edge_attr, dtype=torch.float32)
    data["worker", "votes", "object"].edge_index = torch.tensor(worker_obj_edge_index, dtype=torch.long)
    data["worker", "votes", "object"].edge_attr = torch.tensor(worker_obj_edge_attr, dtype=torch.float32)
    data["object", "rev_votes", "worker"].edge_index = torch.tensor(obj_worker_edge_index, dtype=torch.long)
    data["object", "rev_votes", "worker"].edge_attr = torch.tensor(obj_worker_edge_attr, dtype=torch.float32)

    data.observed_worker_idx = torch.tensor(observed_worker_idx, dtype=torch.long)
    data.observed_object_idx = torch.tensor(observed_object_idx, dtype=torch.long)
    data.observed_label = torch.tensor(observed_label, dtype=torch.long)
    data.observed_omega = torch.tensor(observed_omega, dtype=torch.float32)
    data.missing_worker_idx = torch.tensor(missing_worker_idx, dtype=torch.long)
    data.missing_object_idx = torch.tensor(missing_object_idx, dtype=torch.long)
    # reshape(-1, num_classes) keeps a 2D shape when missing_q_init is empty (fully-dense matrix),
    # otherwise np.asarray([]) yields shape (0,) and breaks downstream broadcasting in soft_cross_entropy.
    data.missing_q_init = torch.tensor(
        np.asarray(missing_q_init, dtype=np.float32).reshape(-1, num_classes),
        dtype=torch.float32,
    )
    data.object_id = torch.tensor(object_ids, dtype=torch.long)
    data.worker_id = torch.tensor(workers, dtype=torch.long)
    data.num_classes = num_classes
    data.object_nominal_cardinalities = torch.tensor(nominal_cardinalities, dtype=torch.long)
    data.difficulty_teacher_confident = torch.tensor([int(row.teacher_confident) for row in difficulty], dtype=torch.long)
    data.difficulty_teacher_label = torch.tensor([row.teacher_label for row in difficulty], dtype=torch.long)
    data.difficulty_teacher_margin = torch.tensor([row.teacher_margin for row in difficulty], dtype=torch.float32)
    data.difficulty_easy_neighbor_count = torch.tensor([row.easy_neighbor_count for row in difficulty], dtype=torch.long)
    data.conditioned_worker_profiles = conditioned_profiles
    return data


def main() -> None:
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()

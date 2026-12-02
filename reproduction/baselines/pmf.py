"""Gold-free Gaussian PMF on nominal class indicators, filling missing pairs.

The Gaussian PMF objective follows Ruslan Salakhutdinov and Andriy Mnih.
Reference implementation: https://www.cs.toronto.edu/~rsalakhu/BPMF.html
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

CONFIG = {
    "ranks": [10, 30, 50], "regularization": [.001, .01, .1, .3, .5],
    "validation_fraction": .15, "max_epochs": 300, "patience": 30,
    "relative_improvement": 1e-5, "learning_rate": .01,
    "adam_betas": [.9, .999], "adam_eps": 1e-8, "initial_std": .1,
    "dtype": "float64", "objective": "observed Gaussian MAP with global factor prior",
    "selection": "held-out crowd indicator MSE; no evaluation truth",
    "output": "all missing pairs; original observed labels preserved",
    "multiclass": "independent one-vs-rest indicators for all declared classes",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_csv(path, header, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def read_public(answer, schema):
    data = json.loads(Path(schema).read_text())
    if set(data) != {"objects", "workers", "classes", "class_num"}:
        raise ValueError("Use the minimal public schema, with no evaluation references")
    objects, workers, classes = [data[k] for k in ("objects", "workers", "classes")]
    for ids in (objects, workers, classes):
        if not ids or ids != sorted(set(ids)) or any(type(v) is not int for v in ids):
            raise ValueError("Nonunique/unsorted/noninteger public IDs")
    if len(classes) != data["class_num"] or len(classes) < 2:
        raise ValueError("Class vocabulary mismatch")
    oi, wi, ci = [{v: i for i, v in enumerate(ids)} for ids in (objects, workers, classes)]
    with Path(answer).open(newline="", encoding="utf-8-sig") as f:
        raw = [tuple(int(r[k]) for k in ("object", "worker", "label")) for r in csv.DictReader(f)]
    if len({(o, w) for o, w, _ in raw}) != len(raw):
        raise ValueError("Duplicate observed pair")
    if {o for o, _, _ in raw} != set(objects) or {w for _, w, _ in raw} != set(workers):
        raise ValueError("Unobserved schema objects/workers")
    pairs = np.array([(oi[o], wi[w], ci[c]) for o, w, c in raw], dtype=np.int64)
    return data, raw, pairs


def holdout(pairs, n, w, seed):
    # Withhold an annotation pair as a unit, not separate one-hot coordinates.
    left_o = np.bincount(pairs[:, 0], minlength=n)
    left_w = np.bincount(pairs[:, 1], minlength=w)
    count = max(1, int(math.floor(len(pairs) * CONFIG["validation_fraction"])))
    valid = []
    for idx in np.random.default_rng(seed + 1000003).permutation(len(pairs)):
        o, worker = pairs[idx, :2]
        if left_o[o] > 1 and left_w[worker] > 1:
            valid.append(int(idx))
            left_o[o] -= 1
            left_w[worker] -= 1
            if len(valid) == count:
                break
    if not valid:
        raise ValueError("Cannot create gold-free observed-annotation validation")
    valid = np.array(sorted(valid), dtype=np.int64)
    keep = np.ones(len(pairs), dtype=bool)
    keep[valid] = False
    return pairs[keep], pairs[valid], valid


def initial(n, w, c, d, seed):
    rng = np.random.default_rng(seed)
    u = rng.normal(0., CONFIG["initial_std"], size=(n, d))
    v = rng.normal(0., CONFIG["initial_std"], size=(w, d))
    # No arbitrary class-specific RNG stream: class permutation equivariant.
    return (torch.tensor(np.broadcast_to(u, (c, n, d)).copy(), requires_grad=True),
            torch.tensor(np.broadcast_to(v, (c, w, d)).copy(), requires_grad=True))


def indicators(pairs, n, w, c):
    mask = torch.zeros((n, w), dtype=torch.float64)
    mask[pairs[:, 0], pairs[:, 1]] = 1.
    target = torch.zeros((c, n, w), dtype=torch.float64)
    target[pairs[:, 2], pairs[:, 0], pairs[:, 1]] = 1.
    mean = torch.tensor(np.bincount(pairs[:, 2], minlength=c) / len(pairs), dtype=torch.float64)
    return mask, target, mean


def objective(u, v, mean, mask, target, regularization):
    score = torch.bmm(u, v.transpose(1, 2)) + mean[:, None, None]
    residual = (score - target) * mask[None, :, :]
    return .5 * residual.square().sum() + .5 * regularization * (u.square().sum() + v.square().sum())


def fit(pairs, n, w, c, rank, reg, seed, *, validation=None, epochs=None):
    mask, target, mean = indicators(pairs, n, w, c)
    u, v = initial(n, w, c, rank, seed)
    opt = torch.optim.Adam([u, v], lr=CONFIG["learning_rate"], betas=tuple(CONFIG["adam_betas"]), eps=CONFIG["adam_eps"])
    best_mse, best_epoch, stale, significant_best = float("inf"), 0, 0, float("inf")
    log = []
    if validation is not None:
        target_valid = torch.zeros((c, len(validation)), dtype=torch.float64)
        target_valid[validation[:, 2], np.arange(len(validation))] = 1.
    maximum = CONFIG["max_epochs"] if epochs is None else epochs
    for epoch in range(1, maximum + 1):
        opt.zero_grad(set_to_none=True)
        loss = objective(u, v, mean, mask, target, reg)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite PMF objective")
        loss.backward()
        opt.step()
        with torch.no_grad():
            if validation is not None:
                score = (u[:, validation[:, 0], :] * v[:, validation[:, 1], :]).sum(dim=-1) + mean[:, None]
                mse = float((score - target_valid).square().mean())
                if not math.isfinite(mse):
                    raise ValueError("Nonfinite PMF validation score")
                if mse < best_mse:
                    best_mse, best_epoch = mse, epoch
                if mse < significant_best * (1 - CONFIG["relative_improvement"]):
                    significant_best, stale = mse, 0
                else:
                    stale += 1
            else:
                mse = None
            log.append({"epoch": epoch, "objective_before_update": float(loss.detach()), "validation_mse": mse})
        if validation is not None and stale >= CONFIG["patience"]:
            break
    with torch.no_grad():
        final_loss = float(objective(u, v, mean, mask, target, reg))
    return {"rank": rank, "regularization": reg, "best_validation_mse": best_mse if validation is not None else None,
            "best_epoch": best_epoch if validation is not None else maximum, "epochs_run": len(log),
            "final_objective": final_loss, "history": log}, (u.detach().numpy(), v.detach().numpy(), mean.numpy())


def run(answer, schema, output, seed):
    output = Path(output)
    if (output / "answer.csv").exists() or (output / "inference.json").exists():
        raise FileExistsError("Do not overwrite a sealed completion")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, raw, pairs = read_public(answer, schema)
    objects, workers, classes = [data[k] for k in ("objects", "workers", "classes")]
    n, w, c = len(objects), len(workers), len(classes)
    training, validation, indices = holdout(pairs, n, w, seed)
    write_csv(output / "validation_pairs.csv", ["original_row", "object", "worker", "label"],
              [(int(idx), *raw[idx]) for idx in indices])
    results = []
    for rank in CONFIG["ranks"]:
        for reg in CONFIG["regularization"]:
            record, _ = fit(training, n, w, c, rank, reg, seed, validation=validation)
            results.append(record)
            dump(output / "tuning.json", {"gold_access": False, "trials": results})
            print(json.dumps({"seed": seed, "rank": rank, "lambda": reg, "best_epoch": record["best_epoch"],
                              "validation_mse": record["best_validation_mse"]}), flush=True)
    best = min(results, key=lambda r: (r["best_validation_mse"], r["rank"], -r["regularization"], r["best_epoch"]))
    full, (u, v, mean) = fit(pairs, n, w, c, best["rank"], best["regularization"], seed, epochs=best["best_epoch"])
    scores = np.matmul(u, np.swapaxes(v, 1, 2)) + mean[:, None, None]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite PMF completion scores")
    predicted = np.argmax(scores, axis=0)
    observed = {(o, worker): label for o, worker, label in raw}
    added = [(o, worker, classes[int(predicted[oi, wi])]) for oi, o in enumerate(objects) for wi, worker in enumerate(workers)
             if (o, worker) not in observed]
    completed = raw + added
    visible = {(o, worker): label for o, worker, label in completed}
    assert len(visible) == n * w and all(visible[pair] == label for pair, label in observed.items())
    np.savez_compressed(output / "factors_scores.npz", U=u, V=v, means=mean, scores=scores, objects=objects, workers=workers, classes=classes)
    write_csv(output / "answer.csv", ["object", "worker", "label"], completed)
    dump(output / "refit_history.json", full)
    metadata = {"status": "success", "method": "PMF-OvR", "completion_seed": seed,
                "gold_access": False, "feature_access": False, "observed_annotations_preserved": True,
                "original_votes": len(raw), "added_votes": len(added), "total_votes": len(completed),
                "missing_completion_fraction": 1., "class_score_tie_policy": "smallest declared class ID",
                "exact_score_ties": int(np.sum(np.sum(scores == scores.max(axis=0)[None, :, :], axis=0) > 1)),
                "selection": {k: best[k] for k in ("rank", "regularization", "best_epoch", "best_validation_mse")},
                "config": CONFIG, "validation_n": len(validation), "validation_fraction_actual": len(validation)/len(pairs),
                "all_objects_workers_retained_in_validation_training": True, "refit_on_all_original_annotations": True,
                "input": {"answer": ref(answer), "public_schema": ref(schema)}, "code": ref(__file__),
                "output": {k: ref(output / k) for k in ("answer.csv", "factors_scores.npz", "validation_pairs.csv", "tuning.json", "refit_history.json")},
                "versions": {"numpy": np.__version__, "torch": torch.__version__, "python": sys.version},
                "threads": 2, "wall_seconds": time.monotonic() - started}
    dump(output / "inference.json", metadata)
    print(json.dumps({"status": "success", "seed": seed, "selection": metadata["selection"], "seconds": metadata["wall_seconds"]}), flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.answer, args.schema, args.output_dir, args.seed)

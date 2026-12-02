"""KFNN implementation acceleration: same author state, metric, ranking and cap.

Java retains author covariance/LDE and Weka tie ordering. BLAS replaces repeated
dense quadratic products; near ties and cancellation are recomputed in the
author's Java summation order. Final output contains no gold.
"""
from __future__ import annotations
import argparse
import sys
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reproduction.baselines import kfnn_inputs
OUT = ROOT / ".cache/reproduction"
FAST_CODE = OUT / "kfnn_fast_code"
BRIDGE = ROOT / "examples/java/AdditionalKFNNFastBridge.java"


def compile_bridge() -> tuple[str, dict]:
    base, author = kfnn_inputs.prepare_code()
    FAST_CODE.mkdir(parents=True, exist_ok=True)
    fingerprint = kfnn_inputs.digest(BRIDGE) + ":" + author["compile_fingerprint"]
    classes = FAST_CODE / "classes"
    classes.mkdir(exist_ok=True)
    stamp = FAST_CODE / "compile_fingerprint.txt"
    if not stamp.exists() or stamp.read_text().strip() != fingerprint:
        cmd = [kfnn_inputs.binary("javac"), "-encoding", "UTF-8", "-cp", base, "-d", str(classes), str(BRIDGE)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        (FAST_CODE / "compile.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise RuntimeError("Fast Java bridge compilation failed")
        stamp.write_text(fingerprint + "\n")
    provenance = {"author": author, "python_fast_adapter": kfnn_inputs.file_record(Path(__file__)),
                  "java_bridge": kfnn_inputs.file_record(BRIDGE),
                  "java_classes": [kfnn_inputs.file_record(p) for p in sorted(classes.rglob("*.class"))]}
    snap = FAST_CODE / "snapshots" / kfnn_inputs.digest(BRIDGE)
    snap.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BRIDGE, snap / BRIDGE.name)
    shutil.copyfile(Path(__file__), snap / Path(__file__).name)
    (FAST_CODE / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return os.pathsep.join([str(classes), base]), provenance


def java(cp: str, args: list[str], output_dir: Path, label: str) -> float:
    start = time.monotonic()
    command = [kfnn_inputs.binary("java"), "-Xmx6g", "-cp", cp, "AdditionalKFNNFastBridge", *args]
    r = subprocess.run(command, capture_output=True, text=True)
    (output_dir / (label + ".log")).write_text(r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(f"Fast bridge {label} failed; see {label}.log")
    return time.monotonic() - start


def distance_blocks(state: Path, cp: str, run_dir: Path, threads: int, block: int,
                    tolerance: float) -> dict:
    import numpy as np
    from threadpoolctl import threadpool_limits, threadpool_info
    meta = json.loads((state / "state.json").read_text())
    n, p, c = [meta[k] for k in ["N", "P", "C"]]
    x = np.fromfile(state / "features.bin", dtype=">f8").reshape(n, p).astype(np.float64)
    inverse = np.fromfile(state / "inverse.bin", dtype=">f8").reshape(c, p, p).astype(np.float64)
    # Identical feature rows have exactly identical author pair distances. Their
    # separate objects/votes remain present in the full Weka ranking.
    u, mapping = np.unique(x, axis=0, return_inverse=True)
    m = len(u)
    (state / "unique_map.tsv").write_text("\n".join(map(str, mapping.tolist())) + "\n")
    u.astype(">f8").tofile(state / "unique_features.bin")
    destination = state / "distances.bin"
    distance = np.memmap(destination, dtype=">f8", mode="w+", shape=(m, m))
    marker_path = state / "refinement_markers.bin"
    markers = np.memmap(marker_path, dtype=np.bool_, mode="w+", shape=(m, m))
    markers[:] = False
    start = time.monotonic()
    with threadpool_limits(limits=threads, user_api="blas"):
        products = [u @ a for a in inverse]
        diagonal = [np.einsum("ij,ij->i", u, product) for product in products]
        for lo in range(0, m, block):
            hi = min(lo + block, m)
            total = np.zeros((hi - lo, m), dtype=np.float64)
            for a, transformed, diag in zip(inverse, products, diagonal):
                cross = transformed[lo:hi] @ u.T
                cross += u[lo:hi] @ transformed.T
                q = diag[lo:hi, None] + diag[None, :] - cross
                if not np.all(np.isfinite(q)):
                    raise ValueError("Non-finite BLAS quadratic distance")
                suspect = q <= tolerance * (1 + np.abs(diag[lo:hi, None]) + np.abs(diag[None, :]))
                for local, row in enumerate(range(lo, hi)):
                    ids = np.flatnonzero(suspect[local, row + 1:]) + row + 1
                    markers[row, ids] = True
                # Placeholder only: every negative/small quadratic pair is
                # overwritten by exact Java recomputation before final ranking.
                np.maximum(q, 0, out=q)
                np.sqrt(q, out=q)
                total += q
            for local, row in enumerate(range(lo, hi)):
                values = total[local, row + 1:]
                distance[row, row + 1:] = values
                distance[row + 1:, row] = values
                distance[row, row] = 0
        blas_info = threadpool_info()
    blas_seconds = time.monotonic() - start
    start = time.monotonic()
    # Refine the whole distance order, including far ties: Weka's quicksort is
    # unstable, so changed tail comparisons can affect a prefix tie permutation.
    for row in range(m):
        values = np.asarray(distance[row], dtype=np.float64)
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        near = np.diff(sorted_values) <= tolerance * (1 + np.maximum(np.abs(sorted_values[:-1]), np.abs(sorted_values[1:])))
        touched = np.unique(np.r_[order[:-1][near], order[1:][near]])
        touched = touched[touched != row]
        for j in touched:
            if j > row:
                markers[row, j] = True
            else:
                markers[j, row] = True
    candidate_seconds = time.monotonic() - start
    pairs = state / "refinement_pairs.tsv"
    count = 0
    with pairs.open("w") as stream:
        for row in range(m):
            ids = np.flatnonzero(markers[row, row + 1:]) + row + 1
            count += len(ids)
            stream.writelines(f"{row}\t{j}\n" for j in ids)
    distance.flush(); del distance
    markers.flush(); del markers
    marker_path.unlink()
    refine_seconds = 0.0
    if count:
        refine_seconds = java(cp, ["refine", str(state / "unique_features.bin"), str(state / "inverse.bin"),
                                   str(m), str(p), str(c), str(pairs), str(destination)], run_dir, "refine")
    return {"N": n, "unique_feature_rows": m, "duplicates_preserved_in_ranking": n - m,
            "blas_seconds": blas_seconds, "tie_candidate_seconds": candidate_seconds,
            "exact_java_refinement_seconds": refine_seconds, "exact_refined_pairs": count,
            "refinement_tolerance": tolerance, "block_rows": block, "blas_threads": threads,
            "blas_libraries": blas_info, "distance_matrix_bytes": m * m * 8,
            "symmetry": "upper triangle mirrored byte-for-byte",
            "negative_quadratic_policy": "temporary zero, then mandatory exact Java overwrite; no retained clipping"}


def run(answer: Path, schema: Path, features: Path, output_dir: Path, seed: int,
        *, threads: int = 2, block: int = 128, tolerance: float = 1e-10) -> dict:
    output_dir = output_dir.resolve()
    if (output_dir / "object_predictions.csv").exists():
        raise FileExistsError("Existing predictions preserved: use a fresh run directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = output_dir / "inference.json"
    config = {"method": "KFNN", "implementation": "author-state Java plus algebra-equivalent BLAS metric and exact Weka ranking",
              "status": "running", "seed": seed, "deterministic": True, "seed_policy": "record_only",
              "gold_access": False, "fallback": None,
              "input_files": {"answer": kfnn_inputs.file_record(answer), "schema": kfnn_inputs.file_record(schema), "features": kfnn_inputs.file_record(features)},
              "alpha": .1, "beta": 1, "ridge_initial": .1, "feature_encoding_and_scaling": "unchanged accepted Weka values; no added normalization or one-hot",
              "missing_values": "same original adapter Weka unsupervised mean/mode; existing zeros retained",
              "optimizations": ["BLAS X*A classwise quadratic distances", "exact duplicate feature-row metric sharing", "full Weka Utils.sort", "indexed worker lookup", "unused causal tail omitted after existing floor(N*.5/C)"],
              "numerical_policy": "distance float64; near ties/cancellation exact-refined in author Java summation order"}
    started = time.monotonic()
    try:
        cp, provenance = compile_bridge(); config["code_provenance"] = provenance
        staged = kfnn_inputs.prepare_inputs(answer, schema, features, output_dir / "inference_input")
        config["staged_input"] = staged
        common = [staged["feature_copy"], str(output_dir / "inference_input/objects.tsv"),
                  str(output_dir / "inference_input/classes.tsv"), str(output_dir / "inference_input/annotations.tsv")]
        state = output_dir / "state"; state.mkdir(exist_ok=True)
        prep_args = ["prepare", *common, str(state)]
        config["java_prepare_wall_seconds"] = java(cp, prep_args, output_dir, "prepare")
        config["author_state"] = json.loads((state / "state.json").read_text())
        metadata.write_text(json.dumps(config, indent=2) + "\n")
        config["distance"] = distance_blocks(state, cp, output_dir, threads, block, tolerance)
        prediction = output_dir / "object_predictions.csv"
        config["java_post_wall_seconds"] = java(cp, ["post", *common, str(state), str(state / "distances.bin"),
                                                       str(state / "unique_map.tsv"), str(prediction)], output_dir, "post")
        config["post_timing"] = json.loads(Path(str(prediction) + ".timing.json").read_text())
        public = json.loads(schema.read_text())
        import csv
        with prediction.open(newline="") as stream:
            predicted = list(csv.DictReader(stream))
        if [int(r["object"]) for r in predicted] != public["objects"] or any(int(r["pred"]) not in public["classes"] for r in predicted):
            raise ValueError("Prediction IDs/classes disagree with public schema")
        config["prediction_file"] = kfnn_inputs.file_record(prediction)
        config["status"] = "success"
    except Exception as error:
        config["status"] = "failed"; config["error"] = str(error); raise
    finally:
        config["wall_seconds"] = time.monotonic() - started
        metadata.write_text(json.dumps(config, indent=2) + "\n")
    return config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["answer", "schema", "features", "output-dir"]: p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--blas-threads", type=int, default=2)
    p.add_argument("--block-rows", type=int, default=128)
    a = p.parse_args(); result = run(a.answer, a.schema, a.features, a.output_dir, a.seed, threads=a.blas_threads, block=a.block_rows)
    print(json.dumps({"status": result["status"], "wall_seconds": result["wall_seconds"]}))


if __name__ == "__main__": main()

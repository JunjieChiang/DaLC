"""Independently verify a completed run and recount scores from saved predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from reproduction.common import ROOT, check_completion, evaluate, sha256, validate_data_manifest


def verify(output):
    output = Path(output).resolve()
    summary = json.loads((output / "summary.json").read_text())
    if not summary["complete"] or json.loads((output / "failures.json").read_text()):
        raise ValueError("The requested experiment matrix is incomplete")
    if summary["successful_aggregation_tasks"] != summary["aggregation_tasks"]:
        raise ValueError("Expected and successful task counts disagree")
    validate_data_manifest(summary["group"], summary["datasets"])
    with (output / "runs.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scores = {
        (r["dataset"], r["method"], r["aggregator"], int(r["seed"]), r["subset"]):
        (int(r["n"]), int(r["correct"]), float(r["accuracy_percent"]) if r["accuracy_percent"] else None)
        for r in rows
    }
    if len(scores) != len(rows):
        raise ValueError("Reported scores contain duplicate rows")
    checked = 0
    for dataset in summary["datasets"]:
        inputs = output / "inputs" / dataset
        schema = json.loads((inputs / "schema.json").read_text())
        truth = ROOT / "data" / ("simulation" if summary["group"] == "simulation" else "") / dataset / "truth.csv"
        buckets = ROOT / "reproduction/reference/buckets" / summary["group"] / (dataset + ".csv")
        for method in summary["methods"]:
            for seed in summary["seeds"]:
                completion = output / "completion" / method / f"seed{seed}" / dataset
                check_completion(inputs / "answer.csv", completion / "answer.csv", schema)
                tasks = [(None, completion)] + [(agg, output / "aggregation" / method / f"seed{seed}" / agg / dataset) for agg in summary["aggregators"]]
                for aggregator, task in tasks:
                    record = json.loads((task / "result.json").read_text())
                    if record["status"] != "success":
                        raise ValueError(f"Unsuccessful task: {task}")
                    for name, digest in record["outputs"].items():
                        if sha256(task / name) != digest:
                            raise ValueError(f"Changed output: {task / name}")
                    for name, digest in record["fingerprint"]["input_files"].items():
                        if sha256(inputs / name) != digest:
                            raise ValueError(f"Changed inference input: {inputs / name}")
                    digest = record["fingerprint"]["code_sha256"]
                    code = json.loads((output / "code_manifests" / (digest + ".json")).read_text())
                    if hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest() != digest:
                        raise ValueError("Code manifest checksum mismatch")
                    if aggregator is not None:
                        if record["fingerprint"]["answer_sha256"] != sha256(completion / "answer.csv"):
                            raise ValueError("Aggregation is not bound to this completion matrix")
                        metrics = evaluate(task / "object_predictions.csv", truth, buckets, schema)
                        for subset, values in metrics.items():
                            key = (dataset, method, aggregator, seed, subset)
                            if scores.pop(key, None) != (values["n"], values["correct"], values["accuracy_percent"]):
                                raise ValueError(f"Reported score differs from predictions: {key}")
                        checked += 1
    if scores or checked != summary["aggregation_tasks"]:
        raise ValueError("Reported scores do not match the requested experiment matrix")
    print(f"Verified {checked} aggregation tasks, inference inputs, output hashes and original-vote preservation.")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.output)

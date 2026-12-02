"""Run the DaLC experiments on real-world and simulated datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from reproduction.common import (AGGREGATORS, BASELINES, CACHE, REAL, ROOT, SIMULATION,
    SUBSETS, check_completion, dump, evaluate, majority, prepare_input, sha256, validate_data_manifest, write_rows)

REAL_AGGREGATORS = ("MV", "DS", "GLAD", "GOVERN", "KFNN")


def parse_args(group, argv=None, raw_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = REAL if group == "main" else SIMULATION
    parser.add_argument("--datasets", nargs="+", choices=datasets, default=list(datasets))
    methods = ("RAW",) if raw_only else ("DaLC", "LDPLC")
    if group == "main" and not raw_only:
        methods += ("WSLC", "TLLC", "PMF")
    parser.add_argument("--methods", nargs="+", choices=methods, default=[methods[0]])
    aggregators = REAL_AGGREGATORS if group == "main" and not raw_only else AGGREGATORS
    parser.add_argument("--aggregators", nargs="+", choices=aggregators, default=list(aggregators))
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", nargs="+", type=int, default=None)
    seeds.add_argument("--seed", type=int, default=None, help="Single-seed convenience alias")
    parser.add_argument("--python", default=sys.executable, help="Python 3.11 executable for DaLC/PyTorch baselines")
    parser.add_argument("--tf-python", default=os.environ.get("DALC_TF_PYTHON"), help="Python executable in the separate TiReMGE environment (Python 3.8)")
    parser.add_argument("--matlab-root", type=Path, default=os.environ.get("MATLAB_ROOT"))
    parser.add_argument("--ldplc-qp-jar", type=Path, default=os.environ.get("LDPLC_QP_JAR"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "reproduction" / ("raw" if raw_only else group))
    parser.add_argument("--device", choices=["cpu"], default="cpu", help="The reference protocol uses CPU")
    parser.add_argument("--stage", choices=["prepare", "completion", "aggregation", "all"], default="all")
    parser.add_argument("--resume", action="store_true", help="Reuse only verified matching successful tasks")
    parser.add_argument("--dry-run", action="store_true", help="Print the task matrix without modifying files or importing ML libraries")
    parser.add_argument("--aggregate-only", action="store_true", help="Alias for --stage aggregation --resume")
    args = parser.parse_args(argv)
    args.seeds = [args.seed] if args.seed is not None else args.seeds or [42, 43, 44]
    for name in ["datasets", "methods", "aggregators", "seeds"]:
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error(f"--{name} must be unique")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be in [0, 2**32)")
    if args.aggregate_only:
        args.stage, args.resume = "aggregation", True
    args.output_root = args.output_root.expanduser().resolve()
    # Do not permit a run directory to overlap the immutable inputs or sources.
    protected = [ROOT / name for name in ["data", "dalc", "examples", "experiments", "reproduction"]]
    if args.output_root == ROOT or any(args.output_root == p or p in args.output_root.parents or args.output_root in p.parents for p in protected):
        parser.error("--output-root must be separate from the repository sources and original data")
    return args


def runtime(python, packages):
    script = """import json, sys, importlib.metadata as m
result = {'python': sys.version, 'packages': {}}
for name in sys.argv[1:]:
    try: result['packages'][name] = m.version(name)
    except m.PackageNotFoundError: result['packages'][name] = None
print(json.dumps(result))
"""
    value = json.loads(subprocess.check_output([python, "-c", script, *packages], text=True))
    missing = [name for name, version in value["packages"].items() if version is None]
    if missing:
        raise RuntimeError(f"Missing packages in {python}: {', '.join(missing)}; see docs/REPRODUCIBILITY.md")
    return value


def preflight(args):
    names = set(args.methods + args.aggregators)
    packages = set()
    if names & {"DaLC", "TLLC", "PMF", "HyperLM", "CrowdFM", "GOVERN"}:
        packages |= {"numpy", "scipy", "scikit-learn", "torch", "torch-geometric"}
    if names & {"TLLC", "CrowdFM", "GLAD"}:
        packages.add("pandas")
    if "GLAD" in names:
        packages |= {"numpy", "scipy"}
    if "HyperLM" in names:
        packages.add("hyperlm")
    if "GLAD" in names:
        packages.add("crowd-kit")
    if "GOVERN" in names:
        packages |= {"torch-scatter", "torch-sparse"}
    result = {"main": runtime(args.python, sorted(packages))}
    if names & {"DS", "GTIC", "IWBVT", "WSLC", "LDPLC", "KFNN"}:
        from reproduction.java import binary
        result["java"] = subprocess.check_output([binary("java"), "-version"], stderr=subprocess.STDOUT, text=True)
        binary("javac")
    if "LDPLC" in names:
        from reproduction.java import matlab_paths
        _, qp, builder = matlab_paths(args.matlab_root, args.ldplc_qp_jar)
        result["ldplc"] = {"qp_jar": sha256(qp), "javabuilder": sha256(builder)}
    if "TiReMGE" in names:
        if not args.tf_python:
            raise ValueError("TiReMGE requires --tf-python pointing to the separate reference environment")
        result["tensorflow"] = runtime(args.tf_python, ["tensorflow", "numpy", "scipy", "tf-geometric", "keras"])
        if result["tensorflow"]["packages"]["tensorflow"] != "2.13.0":
            raise ValueError("TiReMGE requires TensorFlow 2.13.0. Install requirements.txt in the Python 3.8 environment.")
    asset_names = names & {"TLLC", "HyperLM", "CrowdFM", "GOVERN"}
    if asset_names:
        subprocess.run([args.python, str(ROOT / "reproduction/assets.py"), "--methods", *sorted(asset_names)], check=True, cwd=ROOT)
    return result


def source_hashes():
    paths = []
    for folder in ["dalc", "reproduction", "examples", "experiments"]:
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".java", ".jar", ".class", ".pt", ".m", ".json"}:
                paths.append(path)
    # Assets obtained on demand and pretrained packages are also bound to the run.
    vendor = CACHE / "vendor"
    if vendor.exists():
        paths.extend(p for p in vendor.rglob("*") if p.is_file() and p.suffix in {".py", ".pt"})
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths))}


def execute_task(output, fingerprint, cmd=None, env=None, action=None, resume=False):
    """Never silently accept stale, partial, failed or modified predictions."""
    output = Path(output)
    record_path = output / "result.json"
    if record_path.exists() and resume:
        record = json.loads(record_path.read_text())
        if record.get("status") != "success" or record.get("fingerprint") != fingerprint:
            raise ValueError(f"Incompatible or failed task: {output}; use a fresh output root")
        for name, digest in record["outputs"].items():
            if not (output / name).is_file() or sha256(output / name) != digest:
                raise ValueError(f"Changed or missing task output: {output / name}")
        return record
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Nonempty task directory: {output}; use --resume or a fresh output root")
    output.mkdir(parents=True, exist_ok=True)
    record = dict(status="running", fingerprint=fingerprint, command=None)
    dump(record_path, record)
    started = time.monotonic()
    try:
        if callable(cmd):
            cmd, env = cmd()
        record["command"] = cmd
        dump(record_path, record)
        if cmd:
            environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                TF_NUM_INTEROP_THREADS="1", TF_NUM_INTRAOP_THREADS="2", CUDA_VISIBLE_DEVICES="")
            if env:
                environment.update(env)
            # Env passed by the Java adapter must not undo these thread limits.
            environment.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
            with (output / "run.log").open("w") as handle:
                subprocess.run(cmd, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
        if action:
            action()
        record.update(status="success", elapsed_seconds=time.monotonic() - started,
            outputs={str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*"))
                     if p.is_file() and p not in {record_path, output / "run.log"}})
        dump(record_path, record)
        return record
    except BaseException as error:
        record.update(status="failed", elapsed_seconds=time.monotonic() - started, error=repr(error))
        dump(record_path, record)
        raise


def completion_command(args, method, seed, inputs, output, classes):
    if method == "DaLC":
        return [args.python, "-m", "dalc.pipeline", "--dataset-dir", str(inputs / "dalc"),
            "--seed", str(seed), "--device", "cpu",
            "--output-dir", str(output), "--completed-answer-path", str(output / "answer.csv")], None
    if method == "TLLC":
        return [args.python, str(BASELINES / "python_baselines.py"), "--kind", "TLLC",
            "--answer", str(inputs / "answer.csv"), "--features", str(inputs / "cohort.arff"),
            "--code-root", str(CACHE / "vendor"), "--class-num", str(classes), "--seed", str(seed),
            "--output", str(output / "answer.csv")], None
    if method == "PMF":
        return [args.python, str(BASELINES / "pmf.py"), "--answer", str(inputs / "answer.csv"),
            "--schema", str(inputs / "schema.json"), "--output-dir", str(output), "--seed", str(seed)], None
    from reproduction.java import command
    return command(method, inputs / "answer.csv", inputs, output, classes, seed, args.matlab_root, args.ldplc_qp_jar)


def aggregation_command(args, aggregator, answer, inputs, output, classes, seed):
    if aggregator in {"DS", "GTIC", "IWBVT"}:
        from reproduction.java import command
        return command(aggregator, answer, inputs, output, classes, seed)
    if aggregator in {"HyperLM", "CrowdFM"}:
        return [args.python, str(BASELINES / "python_baselines.py"), "--kind", aggregator,
            "--answer", str(answer), "--code-root", str(CACHE / "vendor"), "--class-num", str(classes),
            "--seed", str(seed), "--output", str(output / "object_predictions.csv")], None
    if aggregator == "TiReMGE":
        return [args.tf_python, str(BASELINES / "tiremge_fixed_step.py"), "--answer", str(answer),
            "--core-root", str(ROOT / "examples/TiReMGE"), "--output-dir", str(output),
            "--class-num", str(classes), "--seed", str(seed), "--steps", "150", "--learning-rate", ".01"], None
    if aggregator == "GOVERN":
        return [args.python, str(ROOT / "reproduction/worker.py"), "govern", "--input", str(answer),
            "--output", str(output), "--classes", str(classes), "--seed", str(seed)], None
    name = "glad.py" if aggregator == "GLAD" else "kfnn.py"
    cmd = [args.python, str(BASELINES / name), "--answer", str(answer),
        "--schema", str(inputs / "schema.json"), "--output-dir", str(output), "--seed", str(seed)]
    if aggregator == "KFNN":
        cmd += ["--features", str(inputs / "cohort.arffx")]
    return cmd, None


def summarize(args, rows):
    output = args.output_root
    fields = ["dataset", "method", "aggregator", "seed", "subset", "n", "correct", "accuracy_percent"]
    write_rows(output / "runs.csv", fields, [[row[key] for key in fields] for row in rows])
    grouped = []
    macro = []
    for method in args.methods:
        for aggregator in args.aggregators:
            for subset in SUBSETS:
                per_dataset = {}
                for dataset in args.datasets:
                    selected = [row for row in rows if (row["dataset"], row["method"], row["aggregator"], row["subset"]) == (dataset, method, aggregator, subset)]
                    complete = len(selected) == len(args.seeds) and all(row["accuracy_percent"] is not None for row in selected)
                    if not complete:
                        continue
                    per_dataset[dataset] = {row["seed"]: row["accuracy_percent"] for row in selected}
                    values = list(per_dataset[dataset].values())
                    grouped.append([dataset, method, aggregator, subset, len(values), statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None])
                if len(per_dataset) == len(args.datasets):
                    values = [statistics.mean(per_dataset[d][seed] for d in args.datasets) for seed in args.seeds]
                    macro.append([method, aggregator, subset, len(args.datasets), len(values), statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None])
    write_rows(output / "mean_std.csv", ["dataset", "method", "aggregator", "subset", "successful_seeds", "mean_percent", "sample_sd_pp"], grouped)
    write_rows(output / "macro_mean_std.csv", ["method", "aggregator", "subset", "datasets", "successful_seeds", "mean_percent", "sample_sd_pp"], macro)


def main(group="main", argv=None, raw_only=False):
    args = parse_args(group, argv, raw_only)
    planned = dict(group=group, datasets=args.datasets,
        methods=args.methods, aggregators=args.aggregators, seeds=args.seeds,
        completion_tasks=len(args.datasets) * len(args.methods) * len(args.seeds),
        aggregation_tasks=len(args.datasets) * len(args.methods) * len(args.seeds) * len(args.aggregators))
    print(json.dumps(planned, indent=2), flush=True)
    if args.dry_run:
        return 0
    # Reject changed original data before rewriting any prepared inputs on resume.
    validate_data_manifest(group, args.datasets)
    schemas = {ds: prepare_input(group, ds, args.output_root / "inputs" / ds) for ds in args.datasets}
    dump(args.output_root / "plan.json", planned)
    if args.stage == "prepare":
        print(f"Prepared {len(schemas)} inference inputs without evaluation truth: {args.output_root}")
        return 0
    versions = preflight(args)
    code = source_hashes()
    code_sha = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
    code_path = args.output_root / "code_manifests" / (code_sha + ".json")
    dump(code_path, code)
    dump(args.output_root / "environment.json", versions)
    rows, failures = [], []
    for dataset, schema in schemas.items():
        inputs = args.output_root / "inputs" / dataset
        input_hashes = {str(p.relative_to(inputs)): sha256(p) for p in inputs.rglob("*") if p.is_file()}
        for method in args.methods:
            for seed in args.seeds:
                completion = args.output_root / "completion" / method / f"seed{seed}" / dataset
                identity = dict(dataset=dataset, method=method, seed=seed)
                fingerprint = dict(identity=identity, input_files=input_hashes, code_sha256=code_sha, runtime=versions)
                try:
                    if args.stage != "aggregation":
                        print(f"[completion] {dataset} {method} seed={seed}", flush=True)
                        cmd = None if method == "RAW" else lambda: completion_command(args, method, seed, inputs, completion, schema["class_num"])
                        def finish_completion():
                            if method == "RAW":
                                shutil.copyfile(inputs / "answer.csv", completion / "answer.csv")
                            check_completion(inputs / "answer.csv", completion / "answer.csv", schema)
                        execute_task(completion, fingerprint, cmd, action=finish_completion, resume=args.resume)
                    else:
                        if not (completion / "result.json").is_file():
                            raise FileNotFoundError(f"Missing completed task: {completion}")
                        execute_task(completion, fingerprint, resume=True)
                except Exception as error:
                    failures.append(dict(stage="completion", **identity, error=repr(error)))
                    print(f"FAILED {dataset}/{method}/{seed}: {error}", flush=True)
                    continue
                if args.stage == "completion":
                    continue
                answer = completion / "answer.csv"
                for aggregator in args.aggregators:
                    output = args.output_root / "aggregation" / method / f"seed{seed}" / aggregator / dataset
                    try:
                        print(f"[aggregation] {dataset} {method}+{aggregator} seed={seed}", flush=True)
                        agg_fingerprint = dict(fingerprint, aggregator=aggregator, answer_sha256=sha256(answer))
                        cmd = None if aggregator == "MV" else lambda: aggregation_command(args, aggregator, answer, inputs, output, schema["class_num"], seed)
                        prediction = output / "object_predictions.csv"
                        def finish_aggregation():
                            if aggregator == "MV":
                                majority(answer, prediction)
                            from reproduction.common import prediction_map
                            prediction_map(prediction, schema["objects"], schema["class_num"])
                        execute_task(output, agg_fingerprint, cmd, action=finish_aggregation, resume=args.resume)
                        # Evaluation happens in the parent after inference has exited.
                        truth = ROOT / "data" / ("simulation" if group == "simulation" else "") / dataset / "truth.csv"
                        buckets = ROOT / "reproduction/reference/buckets" / group / (dataset + ".csv")
                        metrics = evaluate(prediction, truth, buckets, schema)
                        for subset, values in metrics.items():
                            rows.append(dict(dataset=dataset, method=method, aggregator=aggregator, seed=seed, subset=subset, **values))
                        print(f"  accuracy={metrics['all']['accuracy_percent']:.4f}%", flush=True)
                    except Exception as error:
                        failures.append(dict(stage="aggregation", **identity, aggregator=aggregator, error=repr(error)))
                        print(f"FAILED {dataset}/{method}/{aggregator}/{seed}: {error}", flush=True)
                summarize(args, rows)
    summarize(args, rows)
    dump(args.output_root / "failures.json", failures)
    successful = len(rows) // len(SUBSETS)
    expected = planned["aggregation_tasks"] if args.stage in {"all", "aggregation"} else 0
    dump(args.output_root / "summary.json", dict(planned, successful_aggregation_tasks=successful,
        failures=len(failures), complete=not failures and successful == expected))
    print(f"Saved results to {args.output_root}; {len(failures)} failures", flush=True)
    return 1 if failures or successful != expected else 0

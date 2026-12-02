"""Shared, dependency-free input validation and experiment bookkeeping."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL = ("labelme", "income", "leaves", "music_genre", "ruters")
SIMULATION = (
    "anneal", "audiology", "autos", "balance-scale", "biodeg", "breast-cancer",
    "breast-w", "car", "credit-a", "credit-g", "diabetes", "heart-c", "heart-h",
    "heart-statlog", "hepatitis", "horse-colic", "hypothyroid", "ionosphere",
    "iris", "kr-vs-kp", "labor", "letter", "lymph", "mushroom", "segment",
    "sick", "sonar", "spambase", "tic-tac-toe", "vehicle", "vote", "vowel",
    "waveform", "zoo",
)
AGGREGATORS = ("MV", "DS", "GTIC", "IWBVT", "HyperLM", "TiReMGE", "GOVERN", "CrowdFM", "GLAD", "KFNN")
SUBSETS = ("easy", "ambiguous", "hard", "all")
BASELINES = ROOT / "reproduction" / "baselines"
CACHE = ROOT / ".cache" / "reproduction"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_data_manifest(group, datasets):
    manifest = json.loads((ROOT / "reproduction/data_manifest.json").read_text())
    for dataset in datasets:
        files = manifest[group][dataset]
        schema = Path("data") / ("simulation" if group == "simulation" else "") / dataset / "schema.json"
        if (ROOT / schema).is_file() and schema.as_posix() not in files:
            raise ValueError(f"Unexpected public schema: {schema}")
        for name, digest in files.items():
            path = ROOT / name
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f"Original data changed: {path}")


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def write_rows(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def integer_rows(path, columns):
    result = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for index, row in enumerate(csv.reader(handle)):
            if not row:
                continue
            if index == 0 and not row[0].lstrip("-").isdigit():
                continue
            if len(row) != columns:
                raise ValueError(f"{path}: expected {columns} columns")
            result.append(tuple(map(int, row)))
    if not result:
        raise ValueError(f"{path}: empty input")
    return result


def annotations(path, classes=None):
    rows = integer_rows(path, 3)
    pairs = {(o, w): c for o, w, c in rows}
    if len(pairs) != len(rows):
        raise ValueError(f"{path}: duplicate annotation pair")
    if any(c < 0 or (classes is not None and c >= classes) for c in pairs.values()):
        raise ValueError(f"{path}: label outside the public class schema")
    return rows


def prediction_map(path, objects, classes):
    rows = integer_rows(path, 2)
    result = dict(rows)
    if len(rows) != len(result) or set(result) != set(objects):
        raise ValueError(f"{path}: predictions must cover exactly the annotated object cohort")
    if any(c < 0 or c >= classes for c in result.values()):
        raise ValueError(f"{path}: prediction outside the public class schema")
    return result


def arff_parts(path):
    """Erase target VALUES, retaining headers, feature row order and optional IDs."""
    header, values, ids = [], [], []
    state = "header"
    for line in Path(path).read_text().splitlines():
        token = line.strip()
        if token.lower().startswith("@id-map"):
            state = "ids"
        elif state == "ids":
            if token and not token.startswith("%"):
                ids.append(int(token))
        elif token.lower().startswith("@data"):
            state = "data"
        elif state == "header":
            header.append(line)
        elif token and not token.startswith("%"):
            if "," not in line:
                raise ValueError(f"{path}: unsupported ARFF row")
            values.append(line.rsplit(",", 1)[0] + ",?")
    if not values or (ids and len(ids) != len(values)):
        raise ValueError(f"{path}: ARFF feature/ID mapping mismatch")
    attribute = next(line for line in reversed(header) if line.strip().lower().startswith("@attribute"))
    if "{" not in attribute or "}" not in attribute:
        raise ValueError(f"{path}: class count must be declared in the ARFF header")
    classes = len(attribute.split("{", 1)[1].split("}", 1)[0].split(","))
    return header, values, ids, classes


def prepare_input(group, dataset, destination):
    """No truth.csv or ARFF target values enter the inference directory."""
    source = ROOT / "data" / ("simulation" if group == "simulation" else "") / dataset
    candidates = list(source.glob("*.arff"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one ARFF feature file in {source}")
    arff = candidates[0]
    header, features, ids, classes = arff_parts(arff)
    declared = source / "schema.json"
    if declared.is_file():
        classes = json.loads(declared.read_text())["class_num"]
        if type(classes) is not int or classes < 2:
            raise ValueError(f"{declared}: expected an integer class_num of at least 2")
        last = max(i for i, line in enumerate(header) if line.strip().lower().startswith("@attribute"))
        header[last] = "@attribute class {" + ",".join(map(str, range(classes))) + "}"
    rows = annotations(source / "answer.csv", classes)
    objects = sorted({o for o, _, _ in rows})
    workers = sorted({w for _, w, _ in rows})
    mapping = dict(zip(ids or range(len(features)), features))
    if not set(objects) <= mapping.keys() or len(mapping) != len(features):
        raise ValueError(f"{dataset}: invalid feature/object mapping")
    schema = dict(objects=objects, workers=workers, classes=list(range(classes)), class_num=classes)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "answer.csv", ["object", "worker", "label"], rows)
    dump(destination / "schema.json", schema)
    # DaLC uses the full feature context; other baselines use the annotated cohort.
    dalc = destination / "dalc"
    dalc.mkdir(exist_ok=True)
    write_rows(dalc / "answer.csv", ["object", "worker", "label"], rows)
    dump(dalc / "schema.json", schema)
    full = "\n".join(header + ["@data"] + features)
    if ids:
        full += "\n@ID-MAP\n" + "\n".join(map(str, ids))
    (dalc / "source.arff").write_text(full + "\n")
    last = max(i for i, line in enumerate(header) if line.strip().lower().startswith("@attribute"))
    header[last] = "@attribute class {" + ",".join(map(str, range(classes))) + "}"
    cohort = "\n".join(header + ["@data"] + [mapping[o] for o in objects]) + "\n"
    (destination / "cohort.arff").write_text(cohort)
    (destination / "cohort.arffx").write_text(cohort + "@ID-MAP\n" + "\n".join(map(str, objects)) + "\n")
    provenance = {"answer.csv": sha256(source / "answer.csv"), arff.name: sha256(arff)}
    metadata = source / "metadata.json"
    if metadata.exists():
        provenance[metadata.name] = sha256(metadata)
    if declared.is_file():
        provenance[declared.name] = sha256(declared)
    dump(destination / "input_manifest.json", {"dataset": dataset, "group": group, "sources": provenance})
    return schema


def check_completion(original, completed, schema):
    raw = {(o, w): c for o, w, c in annotations(original, schema["class_num"])}
    rows = annotations(completed, schema["class_num"])
    result = {(o, w): c for o, w, c in rows}
    if any(result.get(pair) != label for pair, label in raw.items()):
        raise ValueError("Completion removed or changed an original observation")
    if {o for o, _, _ in rows} != set(schema["objects"]) or {w for _, w, _ in rows} != set(schema["workers"]):
        raise ValueError("Completion changed the object/worker cohort")


def majority(answer, prediction):
    counts = {}
    for obj, _, label in annotations(answer):
        counts.setdefault(obj, Counter())[label] += 1
    write_rows(prediction, ["object", "pred"], [(obj, max(votes, key=lambda c: (votes[c], -c))) for obj, votes in sorted(counts.items())])


def evaluate(predictions, truth_path, buckets_path, schema):
    pred = prediction_map(predictions, schema["objects"], schema["class_num"])
    truth_rows = integer_rows(truth_path, 2)
    truth = dict(truth_rows)
    if len(truth) != len(truth_rows) or not set(pred) <= truth.keys():
        raise ValueError("Evaluation truth does not cover the annotated cohort uniquely")
    if any(not 0 <= truth[obj] < schema["class_num"] for obj in pred):
        raise ValueError("Evaluation truth is outside the public class schema")
    with Path(buckets_path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    buckets = {int(row["object"]): row["bucket"] for row in rows}
    if len(buckets) != len(rows) or set(buckets) != set(pred) or set(buckets.values()) - set(SUBSETS[:-1]):
        raise ValueError("Reference buckets must partition exactly the evaluation cohort")
    result = {}
    for subset in SUBSETS:
        objects = [o for o in pred if subset == "all" or buckets[o] == subset]
        correct = sum(pred[o] == truth[o] for o in objects)
        result[subset] = {"n": len(objects), "correct": correct, "accuracy_percent": 100 * correct / len(objects) if objects else None}
    return result

"""Prepare the pinned Java KFNN classes and their public annotation and feature inputs."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CODE_ROOT = ROOT / ".cache/reproduction/kfnn_code"
COMMIT = "4addd75e3fcbd02e07c6aa67140db63d0009cabb"
ZIP_URL = f"https://raw.githubusercontent.com/jiangliangxiao/KFNN/{COMMIT}/Code%20and%20Datasets.zip"
ZIP_SHA256 = "ad3d118f52ef01383691101357e3dec4c8431ddf0cd912753ba49e900333b589"
PAPER_URL = "https://proceedings.neurips.cc/paper_files/paper/2024/file/d354fcb1ce9b10580b1e14a529e8bf6f-Paper-Conference.pdf"
SOURCE_FILES = ("KFNN.java", "Mdistance.java", "Kalman.java")
WRAPPER = ROOT / "examples/java/AdditionalKFNNPrediction.java"
CEKA = ROOT / "examples/Ceka-v1.0.1"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": digest(path)}


def binary(name: str) -> str:
    from reproduction.java import binary as resolve
    return resolve(name)


def prepare_code() -> tuple[str, dict]:
    """Extract raw GBK source bytes; compile without modifying author source."""
    CODE_ROOT.mkdir(parents=True, exist_ok=True)
    archive = CODE_ROOT / "Code and Datasets.zip"
    if not archive.exists():
        data = urllib.request.urlopen(ZIP_URL, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != ZIP_SHA256:
            raise ValueError("Pinned KFNN archive checksum mismatch")
        archive.write_bytes(data)
    if digest(archive) != ZIP_SHA256:
        raise ValueError("Stored KFNN archive checksum mismatch")
    source_root = CODE_ROOT / "source/ceka/KFNN"
    source_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for name in SOURCE_FILES:
            expected = zipped.read("code/" + name)
            target = source_root / name
            if target.exists() and target.read_bytes() != expected:
                raise ValueError(f"Author source was changed: {target}")
            if not target.exists():
                target.write_bytes(expected)
    class_root = CODE_ROOT / "classes"
    class_root.mkdir(exist_ok=True)
    ceka_classes = CEKA / "build/classes"
    if not (ceka_classes / "ceka/core/Dataset.class").exists():
        raise FileNotFoundError("Compiled local CEKA classes are required")
    libraries = sorted((CEKA / "lib").glob("*.jar"))
    if not (CEKA / "lib/weka.jar").is_file():
        raise FileNotFoundError("The accepted local Weka library is unavailable")
    ceka_records = [
        {"relative_path": str(path.relative_to(ceka_classes)), "sha256": digest(path)}
        for path in sorted(ceka_classes.rglob("*.class"))
    ]
    inputs = {
        "author_sources": [file_record(source_root / name) for name in SOURCE_FILES],
        "wrapper": file_record(WRAPPER),
        "python_adapter": file_record(Path(__file__)),
        "ceka_classes": ceka_records,
        "libraries": [file_record(path) for path in libraries],
    }
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    stamp = CODE_ROOT / "compile_fingerprint.txt"
    base_classpath = os.pathsep.join([str(ceka_classes), *map(str, libraries)])
    classpath = os.pathsep.join([str(class_root), base_classpath])
    compilation_log = CODE_ROOT / "compilation.log"
    if not stamp.exists() or stamp.read_text().strip() != fingerprint:
        commands = [
            [binary("javac"), "-encoding", "GBK", "-cp", base_classpath, "-d", str(class_root),
             *[str(source_root / name) for name in SOURCE_FILES]],
            [binary("javac"), "-encoding", "UTF-8", "-cp", classpath, "-d", str(class_root), str(WRAPPER)],
        ]
        with compilation_log.open("w", encoding="utf-8") as log:
            for command in commands:
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
                log.write(json.dumps(command) + "\n" + result.stdout + result.stderr)
                if result.returncode:
                    raise RuntimeError(f"KFNN compilation failed; see {compilation_log}")
        stamp.write_text(fingerprint + "\n")
    provenance = {
        "repository_url": "https://github.com/jiangliangxiao/KFNN",
        "paper_url": PAPER_URL,
        "commit": COMMIT,
        "archive_url": ZIP_URL,
        "archive": file_record(archive),
        "author_sources_unchanged": True,
        "compile_fingerprint": fingerprint,
        "dependencies": inputs,
        "compiled_classes": [file_record(p) for p in sorted(class_root.rglob("*.class"))],
        "java_version": subprocess.run([binary("java"), "-version"], capture_output=True, text=True).stderr.strip(),
    }
    snapshot = CODE_ROOT / "adapter_snapshots" / fingerprint
    snapshot.mkdir(parents=True, exist_ok=True)
    for adapter_file in [WRAPPER, Path(__file__)]:
        shutil.copyfile(adapter_file, snapshot / adapter_file.name)
    (snapshot / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (CODE_ROOT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return classpath, provenance


def prepare_inputs(answer: Path, schema: Path, features: Path, destination: Path) -> dict:
    public = json.loads(schema.read_text(encoding="utf-8"))
    objects = [int(x) for x in public["objects"]]
    classes = [int(x) for x in public["classes"]]
    if not objects or len(objects) != len(set(objects)):
        raise ValueError("Public object schema must contain unique IDs")
    if len(classes) < 2 or classes != list(range(len(classes))):
        raise ValueError("KFNN requires schema classes [0, ..., C-1], with C >= 2")
    if int(len(objects) * 0.5 / len(classes)) < 1:
        raise ValueError("Official KFNN's neighborhood search prefix would be empty")
    rows = []
    pairs = set()
    counts = {obj: 0 for obj in objects}
    with answer.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        for lineno, row in enumerate(reader, 1):
            if not row:
                continue
            if lineno == 1 and row[:3] == ["object", "worker", "label"]:
                continue
            if len(row) != 3:
                raise ValueError(f"Expected object,worker,label at answer line {lineno}")
            obj, worker, label = map(int, row)
            if obj not in counts or label not in classes:
                raise ValueError(f"Annotation is outside the public schema at line {lineno}")
            if (obj, worker) in pairs:
                raise ValueError(f"Repeated object-worker annotation at line {lineno}")
            pairs.add((obj, worker))
            counts[obj] += 1
            rows.append((obj, worker, label))
    if any(count == 0 for count in counts.values()):
        raise ValueError("Official KFNN requires at least one visible vote per object")
    if features.suffix.lower() not in {".arff", ".arffx"}:
        raise ValueError("Features must be a gold-erased ARFF or ARFFX")
    destination.mkdir(parents=True, exist_ok=True)
    feature_copy = destination / ("features" + features.suffix.lower())
    shutil.copyfile(features, feature_copy)
    (destination / "objects.tsv").write_text("\n".join(map(str, objects)) + "\n")
    (destination / "classes.tsv").write_text("\n".join(map(str, classes)) + "\n")
    (destination / "annotations.tsv").write_text(
        "".join(f"{worker}\t{obj}\t{label}\n" for obj, worker, label in rows)
    )
    return {"objects": len(objects), "classes": len(classes), "visible_votes": len(rows),
            "workers": len({worker for _, worker, _ in rows}), "feature_copy": str(feature_copy)}

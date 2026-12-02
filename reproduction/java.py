"""Compile portable adapters; never replace the published LDPLC QP solver."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from reproduction.common import BASELINES, CACHE, ROOT, annotations, dump, sha256

CEKA = ROOT / "examples" / "Ceka-v1.0.1"


def binary(name):
    home = os.environ.get("JAVA_HOME")
    candidate = Path(home) / "bin" / name if home else None
    if candidate and candidate.is_file():
        return str(candidate)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} is required; install JDK 17+ and set JAVA_HOME or PATH")
    return found


def matlab_paths(matlab_root, qp_jar):
    if not matlab_root or not qp_jar:
        raise ValueError("LDPLC requires --matlab-root and --ldplc-qp-jar; see docs/REPRODUCIBILITY.md")
    root, qp = Path(matlab_root).resolve(), Path(qp_jar).resolve()
    builder = root / "toolbox/javabuilder/jar/javabuilder.jar"
    if not builder.is_file() or not qp.is_file():
        raise ValueError("LDPLC needs a valid MATLAB javabuilder.jar and compiled MyQP jar")
    return root, qp, builder


def compile_adapter(method, matlab_root=None, qp_jar=None):
    sources = [BASELINES / "DSExample.java", BASELINES / "CompletionPilotDS.java", BASELINES / "PaperJava.java"]
    sources += [BASELINES / "java" / name for name in ["IWBVT.java", "LinearRegression.java", "GTIC.java", "SimpleKMeansEx.java", "MajorityVote.java"]]
    optional = []
    if method == "WSLC":
        sources.append(BASELINES / "java/wslc.java")
    if method == "LDPLC":
        _, qp, builder = matlab_paths(matlab_root, qp_jar)
        optional = [qp, builder]
        sources += [BASELINES / "java" / name for name in ["LDPLC.java", "WorkerSimilarity.java"]]
    # Bind compiled caches to sources, all bundled dependencies and the JDK.
    java_version = subprocess.check_output([binary("javac"), "-version"], stderr=subprocess.STDOUT, text=True).strip()
    libraries = sorted((CEKA / "lib").glob("*.jar"))
    dependencies = libraries + sorted((CEKA / "build/classes").rglob("*.class"))
    fingerprint = dict(sources={str(p): sha256(p) for p in sources + optional + dependencies}, java=java_version)
    output = CACHE / "java" / method
    output.mkdir(parents=True, exist_ok=True)
    stamp = output / "compiled.json"
    classpath = os.pathsep.join(map(str, [output, CEKA / "build/classes", *libraries, *optional]))
    if not stamp.exists() or json.loads(stamp.read_text()) != fingerprint:
        utf8 = [p for p in sources if p.name not in {"LDPLC.java", "WorkerSimilarity.java"}]
        subprocess.run([binary("javac"), "-encoding", "UTF-8", "-cp", classpath, "-d", str(output), *map(str, utf8)], check=True)
        encoded = [p for p in sources if p not in utf8]
        if encoded:
            subprocess.run([binary("javac"), "-encoding", "windows-1252", "-cp", classpath, "-d", str(output), *map(str, encoded)], check=True)
        dump(stamp, fingerprint)
    return classpath


def command(method, answer, inputs, output, classes, seed, matlab_root=None, qp_jar=None):
    cp = compile_adapter(method, matlab_root, qp_jar)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prediction = output / ("answer.csv" if method in {"WSLC", "LDPLC"} else "object_predictions.csv")
    env = dict(os.environ)
    if method == "DS":
        return [binary("java"), "-Xmx8g", "-cp", cp, "CompletionPilotDS", str(answer), str(prediction), str(classes), str(seed)], env
    # Match the frozen Table 3/4 Java job's isolated inference inputs.
    inference_input = output / "inference_input"
    inference_input.mkdir(exist_ok=True)
    features = inference_input / "features.arffx"
    shutil.copyfile(inputs / "cohort.arffx", features)
    response = inference_input / "annotations.response.txt"
    response.write_text("".join(f"{w}\t{o}\t{c}\n" for o, w, c in annotations(answer, classes)))
    cmd = [binary("java"), "--add-opens=java.base/java.lang=ALL-UNNAMED", "-Xmx8g",
           "-Djava.util.Arrays.useLegacyMergeSort=true", "-cp", cp, "PaperJava", method,
           str(response), str(features), str(prediction), str(seed)]
    if method == "LDPLC":
        root, _, _ = matlab_paths(matlab_root, qp_jar)
        arch = "maca64" if platform.system() == "Darwin" and platform.machine() == "arm64" else "maci64" if platform.system() == "Darwin" else "glnxa64"
        variable = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
        env[variable] = os.pathsep.join(str(root / part / arch) for part in ["runtime", "bin", "sys/os"])
        for key, name in [("MCR_CACHE_ROOT", "matlab_cache"), ("MATLAB_PREFDIR", "matlab_preferences")]:
            directory = output / name
            directory.mkdir(exist_ok=True)
            env[key] = str(directory)
        env["XAPPLRESDIR"] = str(root / "X11/app-defaults")
    return cmd, env

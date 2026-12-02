"""Fetch pinned upstream sources and locate the published pretrained weights."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.common import CACHE, sha256

TLLC_COMMIT = "7106e6af7625f08aea5e03f65f98bec9fc8f67a5"
TLLC_URL = f"https://raw.githubusercontent.com/jiangliangxiao/TLLC/{TLLC_COMMIT}/Code%20and%20Datasets.zip"
TLLC_SHA = "8daa1d56e1cdd2fde9318969254de6935032c763051c58d2b030981c595bd94a"


def fetch(url, expected):
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Upstream checksum mismatch: {url}")
    return data


def prepare(names):
    code = CACHE / "vendor"
    code.mkdir(parents=True, exist_ok=True)
    if "TLLC" in names:
        target = code / "tllc_upstream"
        expected = {"TLLC.py": "7f8de6ca2350d64bc96f1e64ec3cc52671af1fca4bd936f1007be32282a6c5ca",
                    "utils.py": "17a5d51a5eeab212f085d4a1f9f302a3a515ba3c1c9026a74cb67040cd005315"}
        target.mkdir(exist_ok=True)
        if any(not (target / name).exists() for name in expected):
            archive = zipfile.ZipFile(io.BytesIO(fetch(TLLC_URL, TLLC_SHA)))
            for name in expected:
                (target / name).write_bytes(archive.read(name))
        for name, digest in expected.items():
            if sha256(target / name) != digest:
                raise ValueError(f"Changed TLLC source: {target / name}")
    if "HyperLM" in names:
        if importlib.metadata.version("hyperlm") != "0.0.5":
            raise ValueError("The reference HyperLM adapter requires hyperlm==0.0.5")
        package = Path(importlib.util.find_spec("hyperlm").origin).parent
        shutil.copytree(package, code / "hyperlm", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if not (code / "hyperlm/checkpoint.pt").is_file():
            raise FileNotFoundError("The HyperLM distribution is missing its published checkpoint.pt")
    if "CrowdFM" in names:
        source = ROOT / "examples/CrowdFM/source"
        shutil.copytree(source / "src", code / "CrowdFM/src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(source / "checkpoint.pt", code / "CrowdFM/checkpoint.pt")
    if "GOVERN" in names:
        provenance = json.loads((ROOT / "examples/GOVERN/UPSTREAM.json").read_text())
        destination = ROOT / "examples/GOVERN/source"
        for name, digest in provenance["files_sha256"].items():
            path = destination / name
            if not path.exists():
                url = f"https://raw.githubusercontent.com/liiuhaao/GOVERN/{provenance['commit']}/{name}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(fetch(url, digest))
            if sha256(path) != digest:
                raise ValueError(f"Changed GOVERN upstream source: {path}")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["TLLC", "HyperLM", "CrowdFM", "GOVERN"])
    args = parser.parse_args()
    print(prepare(set(args.methods)))

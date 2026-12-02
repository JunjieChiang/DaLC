"""Gold-free adapters for the original TLLC, HyperLM and CrowdFM cores."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
import sys
from pathlib import Path


def ref(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_annotations(path, classes):
    with Path(path).open(newline="") as handle:
        rows = [(int(r["object"]), int(r["worker"]), int(r["label"])) for r in csv.DictReader(handle)]
    seen = set()
    for obj, worker, label in rows:
        if (obj, worker) in seen or not 0 <= label < classes:
            raise ValueError("Duplicate annotation or label outside public schema")
        seen.add((obj, worker))
    return rows, sorted({r[0] for r in rows}), sorted({r[1] for r in rows})


def import_definitions(path, namespace, names=None):
    """Import unchanged upstream definitions without dataset-loading main blocks."""
    tree = ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                 and (names is None or n.name in names)]
    exec(compile(tree, str(path), "exec"), namespace)


def tllc(args, rows, objects, workers):
    import copy
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from scipy.io import arff
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from torch.utils.data import DataLoader, Dataset

    # Upstream worker order is np.unique on string IDs, rather than numeric sort.
    workers = sorted(workers, key=str)
    ns = dict(np=np, pd=pd, torch=torch, nn=nn, F=F, optim=optim, copy=copy,
              DataLoader=DataLoader, Dataset=Dataset, random=random,
              SimpleImputer=SimpleImputer, LabelEncoder=LabelEncoder,
              StandardScaler=StandardScaler, device=torch.device("cpu"),
              trueLabels=np.full(len(objects), -1, dtype=np.int32))
    upstream = args.code_root / "tllc_upstream"
    import_definitions(upstream / "utils.py", ns, {"preprocess", "set_seed", "MV"})
    import_definitions(upstream / "TLLC.py", ns)
    ns["set_seed"](args.seed)
    frame = pd.DataFrame(arff.loadarff(args.features)[0])
    if len(frame) != len(objects) or frame.columns[-1] != "class":
        raise ValueError("TLLC feature/cohort mismatch")
    # Erased targets never enter preprocess; class is explicitly dropped upstream.
    X = ns["preprocess"](frame)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite TLLC features")
    oi, wi = {o: i for i, o in enumerate(objects)}, {w: i for i, w in enumerate(workers)}
    adj = np.full((len(objects), len(workers)), -1, dtype=np.int32)
    for o, w, c in rows:
        adj[oi[o], wi[w]] = c
    clean_X, clean_y, _ = ns["cl_filter"](X, adj, args.class_num)
    base = ns["SimpleNetwork"](X.shape[1], 2).float()
    model = ns["SiameseNetworkRegression"](base)
    histories = []

    def fit(network, features, labels, stage):
        pairs, distances = ns["makeSiameseRegressionDataset"](features, labels)
        dataset = ns["SiameseRegressionDataset"](pairs, distances)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        tensor = torch.tensor(features).float()
        criterion = ns["RegressionLoss"]()
        optimizer = optim.Adam(network.parameters(), lr=.001)
        losses = []
        for epoch in range(args.class_num):
            for left, right, target in loader:
                optimizer.zero_grad()
                loss = criterion(network(tensor[left], tensor[right]).float(), target.float())
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite TLLC training loss")
                loss.backward(); optimizer.step()
            losses.append(float(loss.item()))
            print(stage, "epoch", epoch + 1, "loss", losses[-1], flush=True)
        histories.append({"stage": stage, "examples": len(features), "pairs": len(pairs), "last_batch_losses": losses})

    fit(model, clean_X, clean_y, "source")
    ns["set_seed"](args.seed)
    Dr, Lr, _ = ns["makeDatasets"](X, adj, ns["trueLabels"])
    trained, centers, radii = [], [], []
    weights = {"source": model.state_dict(), "workers": {}}
    for i, worker in enumerate(workers):
        worker_model = copy.deepcopy(model)
        fit(worker_model, Dr[i], Lr[i], "worker " + str(worker))
        trained.append(worker_model)
        weights["workers"][str(worker)] = worker_model.state_dict()
        transformed = worker_model.base_model(torch.tensor(Dr[i]).float()).detach().numpy()
        df = pd.DataFrame(transformed); df["class"] = Lr[i]
        centroid, radius = {}, {}
        for label, row in df.groupby("class").mean().iterrows():
            centroid[label] = np.array(row)
            # Same summation order as the upstream radius calculation.
            total = 0.; count = 0
            for j in range(len(transformed)):
                if Lr[i][j] == label:
                    total += np.sqrt(np.sum((transformed[j] - np.array(row)) ** 2)); count += 1
            radius[label] = total / count
        centers.append(centroid); radii.append(radius)
    tensor = torch.tensor(X).float()
    for i in range(len(workers)):
        transformed = trained[i].base_model(tensor).detach().numpy()
        for j in range(len(objects)):
            if adj[j, i] != -1:
                continue
            keys = list(centers[i])
            distance = [np.sqrt(np.sum((transformed[j] - centers[i][c]) ** 2)) for c in keys]
            closest = np.argsort(distance)[0]
            if distance[closest] < radii[i][keys[closest]] and len(Lr[i]) > 2 * args.class_num:
                adj[j, i] = keys[closest]
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["object", "worker", "label"])
        writer.writerows((o, w, int(adj[oi[o], wi[w]])) for w in workers for o in objects if adj[oi[o], wi[w]] != -1)
    checkpoint = args.output.parent / "model_weights.pt"
    torch.save(weights, checkpoint)
    return {"epochs": args.class_num, "batch_size": 32, "learning_rate": .001,
            "embedding_dim": 2, "worker_id_order": "lexical, as upstream",
            "support": "closest class; distance < mean within-class radius; observed count > 2C",
            "model": ref(checkpoint), "training": histories, "gold_argument": "absent"}


def aggregate(args, rows, objects, workers):
    import numpy as np
    import torch
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    oi, wi = {o: i for i, o in enumerate(objects)}, {w: i for i, w in enumerate(workers)}
    # New PyTorch defaults reject metadata in published checkpoints; preserve loader semantics.
    torch_load = torch.load
    def legacy_load(*positional, **kwargs):
        kwargs.setdefault("weights_only", False)
        return torch_load(*positional, **kwargs)
    torch.load = legacy_load
    if args.kind == "HyperLM":
        sys.path.insert(0, str(args.code_root))
        from hyperlm import HyperLabelModel
        matrix = np.full((len(objects), len(workers)), -1, dtype=np.int32)
        for o, w, c in rows:
            matrix[oi[o], wi[w]] = c
        if int(matrix.max()) + 1 != args.class_num:
            raise ValueError("HyperLM's original observed-class schema differs from public schema")
        checkpoint = args.code_root / "hyperlm/checkpoint.pt"
        model = HyperLabelModel(device="cpu", checkpoint_path=str(checkpoint))
        probabilities = model.unsupervised_HyperLM.predict_prob(matrix)
        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite HyperLM output")
        labels = np.argmax(probabilities, axis=1).flatten()
        metadata = {"model": ref(checkpoint), "mode": "published pretrained unsupervised infer", "gold_argument": "absent"}
    else:
        sys.path.insert(0, str(args.code_root / "CrowdFM/src"))
        from cfm.data.crowd_data import CrowdData
        from cfm.model.CFM import CFM
        data = CrowdData(dim=32)
        data.triple = torch.tensor([[wi[w] for o, w, c in rows], [c for o, w, c in rows],
                                    [oi[o] for o, w, c in rows]], dtype=torch.long)
        data.num_worker, data.num_task, data.num_option = len(workers), len(objects), args.class_num
        data.setup()
        if data.task_y is not None:
            raise ValueError("CrowdFM adapter supplied gold")
        model = CFM(dim=32, device="cpu", layer=10, head=4, dropout=.1)
        checkpoint = args.code_root / "CrowdFM/checkpoint.pt"
        loaded = model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise ValueError("CrowdFM checkpoint does not fully match frozen model: " + str(loaded))
        model.eval()
        with torch.no_grad():
            logits = model(data)["hat_task_option"].detach().numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite CrowdFM output")
        labels = np.argmax(logits, axis=1)
        metadata = {"model": ref(checkpoint), "mode": "published pretrained forward",
                    "dim": 32, "layer": 10, "head": 4, "dropout": .1, "gold_argument": "absent"}
    if len(labels) != len(objects) or not all(0 <= int(c) < args.class_num for c in labels):
        raise ValueError("Invalid aggregate predictions")
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["object", "pred"])
        writer.writerows((o, int(labels[i])) for i, o in enumerate(objects))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("TLLC", "HyperLM", "CrowdFM"), required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--class-num", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows, objects, workers = read_annotations(args.answer, args.class_num)
    metadata = tllc(args, rows, objects, workers) if args.kind == "TLLC" else aggregate(args, rows, objects, workers)
    metadata.update(kind=args.kind, seed=args.seed, device="cpu", threads=2, torch=torch.__version__,
                    annotations=ref(args.answer), predictions=ref(args.output), objects=len(objects), workers=len(workers))
    dump(args.output.parent / "adapter_config.json", metadata)


if __name__ == "__main__":
    main()

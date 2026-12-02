"""Inference-only subprocesses. These entry points never open evaluation truth."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.common import annotations, dump, write_rows


def govern(args):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from examples.GOVERN.adapter import build_graph, train_govern
    rows = annotations(args.input, args.classes)
    labels = list(range(args.classes))
    data, objects, workers = build_graph(rows, labels, sparse=True)
    encoded, history = train_govern(data, seed=args.seed, epochs=100, edge_epochs=500,
        pseudo_epoch=60, pairwise_chunk_size=1024, log_every=25)
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "object_predictions.csv", ["object", "pred"], zip(objects, [labels[int(c)] for c in encoded]))
    dump(args.output / "training_history.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["govern"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    govern(args)

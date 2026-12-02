"""GOVERN's official model with gold-free training and exact memory adapters.

The vendored files remain unchanged. Sparse identity matrices and row-wise
pairwise calculations preserve the upstream objective and graph architecture.
"""

from __future__ import annotations

import random
import importlib
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Parameter
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import HeteroData
from torch_geometric.nn.conv import MessagePassing

SOURCE_ROOT = Path(__file__).with_name("source") / "codes"
sys.path.insert(0, str(SOURCE_ROOT))
from models.EdgePredictor import EdgePredictor  # noqa: E402
from models.GOVERN import GOVERN  # noqa: E402
from models.GOVERNConv import GOVERNConv  # noqa: E402


class CompatibleGOVERNConv(GOVERNConv):
    """Same constructor, without passing model/training options to PyG >=2.4."""
    def __init__(self, num_class, in_channels, out_channels, heads, **kwargs):
        MessagePassing.__init__(self, aggr="mean")
        # PyG's generated propagate caches the initial direction. GOVERN changes
        # self.flow for the two passes, so retain the dynamic upstream behavior.
        self.propagate = MessagePassing.propagate.__get__(self, type(self))
        self.in_channels, self.out_channels, self.heads = in_channels, out_channels, heads
        self.negative_slope = kwargs.get("negative_slope", 0.2)
        self.dropout = kwargs.get("dropout", 0.5)
        self.dropmessage = kwargs.get("dropmessage", 0.001)
        self.maskfeature = kwargs.get("maskfeature", 0.3)
        self.weight = Parameter(torch.Tensor(in_channels, heads * out_channels))
        self.weight_edge = Parameter(torch.Tensor(num_class, heads * out_channels))
        self.att_j2i = Parameter(torch.Tensor(1, heads, 3 * out_channels))
        self.att_i2j = Parameter(torch.Tensor(1, heads, 3 * out_channels))
        self.message_j2i = torch.nn.Linear(3 * out_channels, out_channels)
        self.message_i2j = torch.nn.Linear(3 * out_channels, out_channels)
        self.lin_update = torch.nn.Linear(heads * out_channels, heads * out_channels)


importlib.import_module("models.GOVERN").GOVERNConv = CompatibleGOVERNConv

UPSTREAM_COMMIT = "4a4e0abba91d4d3d543214416a93f504605921d2"
DEFAULT_PARAMS = dict(
    out_channels=5, proj_channels=5, heads=5, hiddens=2,
    lr=0.3, epochs=100, weight_decay=1e-4, negative_slope=0.2,
    dropout=0.5, dropmessage=0.001, dropedge=0.3, addedge=0.3,
    maskfeature=0.3, tau=0.5, k=5, pseudo_epoch=60,
    loss_weight={"loss_cw": 0.1, "loss_ct": 1, "loss_cc": 0.1, "loss_pl": 0.8},
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def unique_votes(rows: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
    """Match upstream drop_duplicates; reject ambiguous worker/object pairs."""
    votes: Dict[Tuple[int, int], int] = {}
    for obj, worker, label in rows:
        key = (obj, worker)
        if key in votes and votes[key] != label:
            raise ValueError(f"Conflicting labels for object={obj}, worker={worker}")
        votes[key] = label
    if not votes:
        raise ValueError("answer.csv contains no votes")
    return [(obj, worker, label) for (obj, worker), label in votes.items()]


def identity_features(count: int, width: int, sparse: bool) -> torch.Tensor:
    if not sparse:
        return torch.eye(width)[:count]
    ids = torch.arange(count)
    return torch.sparse_coo_tensor(torch.stack((ids, ids)), torch.ones(count),
                                   (count, width)).coalesce()


def build_graph(rows: Sequence[Tuple[int, int, int]], label_values: Sequence[int],
                sparse: bool = True) -> Tuple[HeteroData, List[int], List[int]]:
    """Build only from annotations; ground truth is deliberately not an input."""
    rows = unique_votes(rows)
    objects = list(dict.fromkeys(obj for obj, _, _ in rows))
    workers = list(dict.fromkeys(worker for _, worker, _ in rows))
    labels = list(label_values)
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Class vocabulary must be nonempty and unique")
    obj_idx = {obj: i for i, obj in enumerate(objects)}
    worker_idx = {worker: i for i, worker in enumerate(workers)}
    label_idx = {label: i for i, label in enumerate(labels)}
    unknown = {label for _, _, label in rows} - set(labels)
    if unknown:
        raise ValueError(f"Input has labels outside the reference vote schema: {sorted(unknown)}")
    edge_index = torch.tensor([[worker_idx[w] for _, w, _ in rows],
                               [obj_idx[o] for o, _, _ in rows]], dtype=torch.long)
    edge_y = torch.tensor([label_idx[label] for _, _, label in rows], dtype=torch.long)
    edge_attr = F.one_hot(edge_y, num_classes=len(labels)).float()
    mv = torch.zeros(len(objects), len(labels))
    mv.index_add_(0, edge_index[1], edge_attr)
    mv = F.normalize(mv, p=1, dim=1)
    width = max(len(objects), len(workers))
    data = HeteroData()
    data["worker"].num_nodes = len(workers)
    data["task"].num_nodes = len(objects)
    if sparse:
        data["worker"].x = identity_features(len(workers), width, True)
        data["task"].x = identity_features(len(objects), width, True)
    else:
        identity = torch.eye(width)
        data["worker"].x = identity[:len(workers)]
        data["task"].x = identity[:len(objects)]
    data["task"].mv = mv
    edge = data["worker", "answer", "task"]
    edge.edge_index, edge.edge_attr, edge.y = edge_index, edge_attr, edge_y
    edge.num_class = len(labels)
    return data, objects, workers


class MemoryEfficientGOVERN(GOVERN):
    def __init__(self, *args, pairwise_chunk_size: int = 1024, **kwargs):
        self.pairwise_chunk_size = pairwise_chunk_size
        super().__init__(*args, **kwargs)

    def loss_inst(self, z_q: torch.Tensor, z_k: torch.Tensor) -> torch.Tensor:
        n = z_q.shape[0]
        chunk = self.pairwise_chunk_size
        if chunk == 0 or n <= chunk:
            return super().loss_inst(z_q, z_k)

        def chunk_loss(query, all_q, all_k, indices):
            # tau is outside exp in the upstream implementation; preserve it.
            sim_qq = torch.exp(query @ all_q.t()) / self.tau
            sim_qk = torch.exp(query @ all_k.t()) / self.tau
            row = torch.arange(query.shape[0], device=query.device)
            return -torch.log(sim_qk[row, indices] /
                              (sim_qq.sum(1) + sim_qk.sum(1) - sim_qq[row, indices])).sum()

        loss = z_q.new_zeros(())
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            indices = torch.arange(start, stop, device=z_q.device)
            inputs = (z_q[start:stop], z_q, z_k, indices)
            # Recompute chunks in backward to avoid retaining all N^2 activations.
            value = checkpoint(chunk_loss, *inputs, use_reentrant=False) if torch.is_grad_enabled() else chunk_loss(*inputs)
            loss = loss + value
        return loss / n

    def pseudo(self, data, z, pseudo_mode="knn"):
        chunk = self.pairwise_chunk_size
        if pseudo_mode != "knn" or chunk == 0 or z.shape[0] <= chunk:
            return super().pseudo(data, z, pseudo_mode)
        label = F.normalize(data["task"].mv.clone(), p=1, dim=1)
        z_item = F.normalize(z.detach(), dim=1)
        k = min(self.k, z_item.shape[0])
        parts = []
        for start in range(0, z_item.shape[0], chunk):
            sim, index = torch.topk(z_item[start:start + chunk] @ z_item.t(), k=k, dim=1)
            neighbors = label[index.flatten()].view(-1, k, self.num_class)
            parts.append(torch.bmm(sim.unsqueeze(1), neighbors).squeeze(1))
        return F.normalize(torch.cat(parts), p=1, dim=1)


def train_govern(data: HeteroData, seed: int = 42, epochs: int = 100,
                 edge_epochs: int = 500, pseudo_epoch: int = 60,
                 pairwise_chunk_size: int = 1024, log_every: int = 25):
    """Return final-epoch predictions and losses, without reading any task gold."""
    if epochs < 1 or edge_epochs < 1 or pseudo_epoch < 1 or pairwise_chunk_size < 0:
        raise ValueError("Epochs must be positive and chunk size nonnegative")
    if data["task"].x.device.type != "cpu":
        raise ValueError("The official GOVERN training/augmentation protocol uses CPU")
    params = dict(DEFAULT_PARAMS, epochs=epochs, pseudo_epoch=pseudo_epoch)
    relation = data["worker", "answer", "task"]
    history = []
    set_seed(seed)
    edge_predictor = EdgePredictor(data["task"].x.shape[1], 64, relation.num_class)
    optimizer = torch.optim.Adam(edge_predictor.parameters(), lr=0.01, weight_decay=5e-4)
    for epoch in range(1, edge_epochs + 1):
        edge_predictor.train()
        optimizer.zero_grad()
        _, _, log_probs = edge_predictor(data["worker"].x, data["task"].x, relation.edge_index)
        loss = F.nll_loss(log_probs, relation.y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite edge loss at epoch {epoch}")
        loss.backward()
        optimizer.step()
        history.append({"stage": "edge", "epoch": epoch, "loss": loss.item()})
    edge_predictor.eval()
    edge_predictor.requires_grad_(False)

    # Upstream resets the seed after loading/training the edge predictor, then
    # resets GOVERN once in its constructor and again before optimization.
    set_seed(seed)
    model = MemoryEfficientGOVERN(relation.num_class, data["task"].x.shape[1],
                                  pairwise_chunk_size=pairwise_chunk_size, **params)
    model.reset_parameters()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        mode = "mv" if epoch < pseudo_epoch else "knn"
        losses = model(data, mode, edge_predictor)
        loss = torch.stack([v * params["loss_weight"][k] for k, v in losses.items()]).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite GOVERN loss at epoch {epoch}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        history.append({"stage": "govern", "epoch": epoch, "pseudo_mode": mode,
                        "loss": loss.item(), **{k: v.item() for k, v in losses.items()}})
        if log_every and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
            print(f"[GOVERN] epoch={epoch}/{epochs} pseudo={mode} loss={loss.item():.6f}", flush=True)
    model.eval()
    return model.predict(data).cpu().tolist(), history

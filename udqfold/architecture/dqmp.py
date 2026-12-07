"""Full graph-neighborhood PI-UDQMP: manuscript Sec. 3.4."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from .dq_ops import dq_relative, dq_conj, dq_mul, dq_normalize, dq_sign_align, se3_log_exact
from .scatter import scatter_softmax, scatter_sum


def lie_bracket(a, b):
    wa, va, wb, vb = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return torch.cat([torch.cross(wa, wb, dim=-1), torch.cross(wa, vb, dim=-1) - torch.cross(wb, va, dim=-1)], -1)


@dataclass
class MotifGeometry:
    central: torch.Tensor
    neighbor: torch.Tensor
    nodes: torch.Tensor
    descriptors: torch.Tensor
    count: torch.Tensor
    active: torch.Tensor


def prepare_motifs(qhat, edge_index):
    """Cache only static geometry; all hidden states are encoded per layer.

    The graph must be simple and bidirectional. Motifs enumerate its full real
    neighborhoods; no Top-K, learned ranking, or adjacency-position sampling.
    """
    n, e = len(qhat), edge_index.shape[1]
    src, dst = edge_index
    ordered, permutation = (src * n + dst).sort()
    if len(ordered) > 1 and bool((ordered[1:] == ordered[:-1]).any()):
        raise ValueError('PI-UDQMP requires a simple graph without duplicate edges')
    reverse_keys = dst * n + src
    reverse_position = torch.searchsorted(ordered, reverse_keys)
    if e and (bool((reverse_position == e).any()) or not torch.equal(ordered[reverse_position.clamp_max(e - 1)], reverse_keys)):
        raise ValueError('The paper graph requires a reverse edge for every real edge')
    reverse = permutation[reverse_position]
    order = torch.argsort(src, stable=True)
    degree = torch.bincount(src, minlength=n)
    offsets = degree.cumsum(0) - degree
    qhat = dq_normalize(qhat.double())
    relative = dq_sign_align(dq_normalize(dq_relative(qhat[src], qhat[dst])))
    logs = se3_log_exact(relative)
    branches = []
    for central in [torch.arange(e, device=src.device), reverse]:
        c, o = src[central], dst[central]
        repeats = degree[c]
        row = torch.arange(e, device=src.device).repeat_interleave(repeats)
        begin = repeats.cumsum(0) - repeats
        slot = torch.arange(len(row), device=src.device) - begin.repeat_interleave(repeats)
        neighbor = order[offsets[c[row]] + slot]
        k = dst[neighbor]
        valid = (c[row] != o[row]) & (k != c[row]) & (k != o[row])
        row, neighbor, k = row[valid], neighbor[valid], k[valid]
        ce = central[row]
        gamma = dq_sign_align(dq_normalize(dq_mul(dq_conj(relative[neighbor]), relative[ce])))
        xi, eta = logs[ce], logs[neighbor]
        descriptors = torch.cat([xi, eta, se3_log_exact(gamma), lie_bracket(-eta, xi)], -1)
        branches.append(MotifGeometry(row, neighbor, torch.stack([src[ce], dst[ce], k]), descriptors,
                                      torch.bincount(row, minlength=e),src!=dst))
    return branches, reverse


class DualQuaternionMessagePassing(nn.Module):
    """Independent branch encoders, multihead set attention, counts, vector gate.

    Exact implementation of the manuscript's gated geometric residual including
    LayerNorm; both branch messages are zero when their motif sets are empty.
    """
    def __init__(self, d_hidden, n_heads=4, temperature=1., dropout=0., chunk_size=4096):
        super().__init__()
        if n_heads < 1 or d_hidden % n_heads or not math.isfinite(temperature) or temperature <= 0 or chunk_size < 1:
            raise ValueError('Width must divide into a positive head count; temperature must be positive')
        self.d, self.heads, self.temperature, self.chunk = d_hidden, n_heads, temperature, chunk_size
        self.motif = nn.ModuleList([nn.Sequential(nn.Linear(5 * d_hidden + 24, d_hidden), nn.GELU(),
                                                 nn.Linear(d_hidden, d_hidden)) for _ in range(2)])
        self.score = nn.ModuleList([nn.Linear(d_hidden, n_heads) for _ in range(2)])
        self.value = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in range(2)])
        self.residual = nn.Sequential(nn.Linear(3 * d_hidden + 4, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden))
        self.gate = nn.Sequential(nn.Linear(3 * d_hidden, d_hidden), nn.Sigmoid())
        self.norm, self.drop = nn.LayerNorm(d_hidden), nn.Dropout(dropout)
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)

    def forward(self, node_attr, edge_attr, geometry, reverse):
        e, messages = len(edge_attr), []
        for branch, g in enumerate(geometry):
            encoded, scores = [], []
            for rows in torch.arange(len(g.central), device=edge_attr.device).split(self.chunk):
                central = g.central[rows]
                ce = central if branch == 0 else reverse[central]
                c, o, k = g.nodes[:, rows]
                x = torch.cat([edge_attr[ce], edge_attr[g.neighbor[rows]], node_attr[c], node_attr[o], node_attr[k],
                               g.descriptors[rows].to(edge_attr.dtype)], -1)
                h = self.motif[branch](x)
                encoded.append(self.value[branch](h)); scores.append(self.score[branch](h) / self.temperature)
            if encoded:
                values, score = torch.cat(encoded), torch.cat(scores)
                ids = g.central[:, None] * self.heads + torch.arange(self.heads, device=edge_attr.device)[None, :]
                alpha = scatter_softmax(score.flatten(), ids.flatten(), dim_size=e * self.heads).view(-1, self.heads, 1)
                values = values.view(-1, self.heads, self.d // self.heads)
                message = scatter_sum((alpha * values).flatten(1), g.central, dim_size=e)
            else:
                message = torch.zeros_like(edge_attr)
            messages.append(message)
        src, tgt = messages
        counts = torch.stack([torch.log1p(geometry[0].count), torch.log1p(geometry[1].count),
                              (geometry[0].count == 0).to(edge_attr.dtype), (geometry[1].count == 0).to(edge_attr.dtype)], -1).to(edge_attr.dtype)
        joint = torch.cat([edge_attr, src, tgt], -1)
        delta = self.residual(torch.cat([joint, counts], -1))
        updated=self.norm(edge_attr + self.drop(self.gate(joint) * delta))
        return torch.where(geometry[0].active[:,None],updated,edge_attr)

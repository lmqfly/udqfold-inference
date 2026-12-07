"""Common-atom serialization and the manuscript's bidirectional block graph."""
from __future__ import annotations
import numpy as np
import torch

PROTEIN_ATOMS = ('N', 'CA', 'C', 'O')
RNA_ATOMS = ('P', "O5'", "C5'", "C4'", "C3'", "O3'", "C1'")
ATOM_VOCAB = {name: i + 1 for i, name in enumerate(PROTEIN_ATOMS + RNA_ATOMS)}
ATOM_VOCAB['<PAD>'] = 0
AA_ALPHABET, RNA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY', 'AUGC'
EDGE_TYPE_KNN, EDGE_TYPE_SEQ, EDGE_TYPE_BOTH = 0, 1, 2
EDGE_TYPE_VIRTUAL_OUT, EDGE_TYPE_VIRTUAL_IN = 3, 4
EDGE_TYPE_SELF = 5
N_EDGE_TYPES = 6


def frame_validity(coords, task, axis_eps=1e-6, sine_eps=1e-6):
    """Rigid-motion-invariant nondegeneracy predicate, independent of labels."""
    origin, first, plane = (1, 0, 2) if task == 'protein' else (3, 0, 6)
    finite = torch.isfinite(coords).all(dim=-1).all(dim=-1)
    x = torch.nan_to_num(coords.double())
    a, b = x[:, first] - x[:, origin], x[:, plane] - x[:, origin]
    na, nb = a.norm(dim=-1), b.norm(dim=-1)
    sine = torch.cross(a, b, dim=-1).norm(dim=-1) / (na * nb).clamp_min(axis_eps ** 2)
    return finite & (na > axis_eps) & (nb > axis_eps) & (sine > sine_eps)


def build_block_edges(origins, seq_pos, chain_id, batch=None, segment_id=None, k=30, add_self_loops=False):
    """Symmetric spatial kNN (all cutoff ties) plus consecutive sequence edges.

    Spatial edges can cross chains, never molecules. Sequential edges require
    equal chain/segment IDs and consecutive sequence positions. Overlaps get a
    combined edge type, not duplicate messages.
    """
    if k < 1:
        raise ValueError('The spatial neighbor count must be positive')
    n = len(origins)
    batch = torch.zeros(n, dtype=torch.long, device=origins.device) if batch is None else batch
    segment_id = torch.zeros_like(chain_id) if segment_id is None else segment_id
    pairs, flags = [], []
    for molecule in batch.unique():
        ids = (batch == molecule).nonzero().flatten()
        if len(ids) < 2:
            continue
        distance = torch.cdist(origins[ids].double(), origins[ids].double())
        distance.fill_diagonal_(torch.inf)
        cutoff = distance.kthvalue(min(k, len(ids) - 1), dim=1).values
        near = distance <= cutoff[:, None] + 1e-10 * cutoff[:, None].abs().clamp_min(1)
        near.fill_diagonal_(False)
        near = near | near.T
        s, t = near.nonzero(as_tuple=True)
        pairs.append(torch.stack([ids[s], ids[t]])); flags.append(torch.ones(len(s), device=ids.device, dtype=torch.long))
        local = ((seq_pos[ids, None] - seq_pos[ids][None, :]).abs() == 1)
        local &= chain_id[ids, None] == chain_id[ids][None, :]
        local &= segment_id[ids, None] == segment_id[ids][None, :]
        s, t = local.nonzero(as_tuple=True)
        pairs.append(torch.stack([ids[s], ids[t]])); flags.append(torch.full((len(s),), 2, device=ids.device, dtype=torch.long))
    if add_self_loops and n:
        ids=torch.arange(n,device=origins.device)
        pairs.append(torch.stack([ids,ids]));flags.append(torch.full((n,),4,device=ids.device,dtype=torch.long))
    if not pairs:
        return torch.empty(2, 0, dtype=torch.long, device=origins.device), torch.empty(0, dtype=torch.long, device=origins.device)
    edges, bits = torch.cat(pairs, 1), torch.cat(flags)
    keys, inverse = torch.unique(edges[0] * n + edges[1], sorted=True, return_inverse=True)
    spatial = torch.zeros(len(keys), device=edges.device, dtype=torch.long)
    sequential = torch.zeros_like(spatial)
    self_loop = torch.zeros_like(spatial)
    spatial.scatter_reduce_(0, inverse, bits & 1, reduce='amax', include_self=True)
    sequential.scatter_reduce_(0, inverse, (bits & 2) // 2, reduce='amax', include_self=True)
    self_loop.scatter_reduce_(0, inverse, (bits & 4) // 4, reduce='amax', include_self=True)
    types = torch.where(spatial.bool(), torch.where(sequential.bool(), EDGE_TYPE_BOTH, EDGE_TYPE_KNN), EDGE_TYPE_SEQ)
    types=torch.where(self_loop.bool(),EDGE_TYPE_SELF,types)
    return torch.stack([keys // n, keys % n]), types


def from_sample(sample, task, k=None):
    if task not in ('protein', 'rna'):
        raise ValueError('Expected protein or rna')
    atoms = PROTEIN_ATOMS if task == 'protein' else RNA_ATOMS
    coords = torch.as_tensor(np.asarray(sample['coords']), dtype=torch.float64)
    if coords.ndim != 3 or tuple(coords.shape[1:]) != (len(atoms), 3):
        raise ValueError(f'{task} requires coordinates [N,{len(atoms)},3] in order {atoms}; supply real measured atoms')
    n = len(coords)
    def vector(key, default):
        result = torch.as_tensor(sample.get(key, default), dtype=torch.long)
        if result.shape != (n,):
            raise ValueError(f'{key} must contain one value per input block')
        return result
    pos = vector('seq_pos', torch.arange(n))
    chain = vector('chain_id', sample.get('chain', torch.zeros(n)))
    batch = vector('batch', torch.zeros(n))
    segment = vector('segment_id', torch.zeros(n))
    keep = frame_validity(coords, task).nonzero().flatten()
    if not len(keep):
        raise ValueError('No complete, nondegenerate common-atom blocks remain')
    coords, pos, chain, batch, segment = (v[keep] for v in (coords, pos, chain, batch, segment))
    origin = 1 if task == 'protein' else 3
    edges, edge_type = build_block_edges(coords[:, origin], pos, chain, batch, segment, k or (30 if task == 'protein' else 29),add_self_loops=task=='rna')
    graph = dict(coords=coords, atom_types=torch.tensor([ATOM_VOCAB[a] for a in atoms]).expand(len(keep), -1).clone(),
                 atom_mask=torch.ones(len(keep), len(atoms), dtype=torch.bool), edge_index=edges, edge_type=edge_type,
                 seq_pos=pos, chain_id=chain, batch=batch, input_index=keep)
    if 'seq' in sample:
        seq = sample['seq']
        if len(seq) != n:
            raise ValueError('Sequence targets and coordinates must have equal lengths')
        alphabet = AA_ALPHABET if task == 'protein' else RNA_ALPHABET
        target = torch.tensor([alphabet.find(str(c)) for c in seq], dtype=torch.long)[keep]
        graph.update(target=target, target_mask=target >= 0)
    return graph


def from_cath_sample(sample, k=30, **kwargs):
    if kwargs:
        raise ValueError('Paper graph construction has no legacy self-loop or sequence-radius switches')
    return from_sample(sample, 'protein', k)


def from_rna_sample(sample, k=29, **kwargs):
    if kwargs:
        raise ValueError('Paper graph construction has no legacy self-loop or sequence-radius switches')
    return from_sample(sample, 'rna', k)


def collate_graphs(graphs):
    if not graphs:
        raise ValueError('Cannot batch an empty graph list')
    result, offset, edges = {}, 0, []
    for key in ['coords', 'atom_types', 'atom_mask', 'seq_pos', 'chain_id']:
        result[key] = torch.cat([g[key] for g in graphs])
    for g in graphs:
        edges.append(g['edge_index'] + offset); offset += len(g['coords'])
    result['edge_index'] = torch.cat(edges, 1)
    result['edge_type'] = torch.cat([g['edge_type'] for g in graphs])
    result['batch'] = torch.cat([torch.full((len(g['coords']),), i, dtype=torch.long) for i, g in enumerate(graphs)])
    for key in ['target', 'target_mask']:
        if all(key in g for g in graphs):
            result[key] = torch.cat([g[key] for g in graphs])
    return result

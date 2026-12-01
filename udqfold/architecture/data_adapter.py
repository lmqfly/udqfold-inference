# -*- coding: utf-8 -*-
"""
data_adapter.py
---------------
Turn a raw data dictionary (CATH4.3 for proteins, RDesign for RNA, or a
general atom-level dict) into the flat, concatenated batch expected by
DQUniIFModule.

It does three things:
    1. Build the atom-type tensor and mask.
    2. Build the kNN edge_index from block origins.
    3. Encode the target sequence as integer ids.

Two vocabularies are provided:
    AA_VOCAB  : 20-letter protein alphabet (single-letter codes, in ACDEF... order)
    RNA_VOCAB : ProteinInvBench-compatible RNA labels (20 + A, U, G, C)

and one atom-type vocab covering both backbones::

    ATOM_VOCAB = {pad=0, N=1, CA=2, C=3, O=4,
                  P=5, O5'=6, C5'=7, C4'=8, C3'=9, O3'=10}

Feel free to extend it.  The n_atom_types passed to DQUniIFConfig must match
len(ATOM_VOCAB).
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch

# -----------------------------------------------------------------------------
AA_VOCAB = {aa: i for i, aa in enumerate(
    "ACDEFGHIKLMNPQRSTVWY")}
INV_AA_VOCAB = {i: aa for aa, i in AA_VOCAB.items()}

RNA_ALPHABET = "AUGC"
RNA_LABEL_OFFSET = 20
RNA_N_CLASSES = 33
RNA_VOCAB = {nt: RNA_LABEL_OFFSET + i for i, nt in enumerate(RNA_ALPHABET)}
INV_RNA_VOCAB = {i: nt for nt, i in RNA_VOCAB.items()}

ATOM_VOCAB = {"<PAD>": 0, "N": 1, "CA": 2, "C": 3, "O": 4,
              "P": 5, "O5'": 6, "C5'": 7, "C4'": 8, "C3'": 9, "O3'": 10}
EDGE_TYPE_KNN = 0
EDGE_TYPE_SELF = 1
EDGE_TYPE_SEQ = 2
EDGE_TYPE_VIRTUAL = 3
N_EDGE_TYPES = 4
DEFAULT_ADD_SELF_LOOPS = False
DEFAULT_SEQ_LOCAL_RADIUS = 2

# minimal sets used to build local frames, must match frames.py
PROTEIN_ATOMS = ("N", "CA", "C", "O")
# RDesign release only ships six backbone atoms; UniIF maps them like protein N/CA/C.
RNA_ATOMS = ("P", "O5'", "C5'", "C4'", "C3'", "O3'")
RNA_KNN_ORIGIN = "O5'"


def rna_residue_valid_mask(coords) -> "np.ndarray | torch.Tensor":
    """True when all six RDesign backbone atoms are finite."""
    if isinstance(coords, np.ndarray):
        return np.isfinite(coords).all(axis=(1, 2))
    return torch.isfinite(coords).all(dim=-1).all(dim=-1)


# =============================================================================
def encode_sequence(seq: str, mol_type: str) -> torch.Tensor:
    """Encode a sequence string as a LongTensor of class indices."""
    vocab = AA_VOCAB if mol_type == "protein" else RNA_VOCAB
    # unknown -> 0 (user should also mark target_mask=False for those)
    return torch.tensor([vocab.get(ch, 0) for ch in seq], dtype=torch.long)


def sequence_known_mask(seq: str, mol_type: str) -> torch.Tensor:
    """True for supervised letters present in the task vocabulary."""
    vocab = AA_VOCAB if mol_type == "protein" else RNA_VOCAB
    return torch.tensor([ch in vocab for ch in seq], dtype=torch.bool)


def atom_ids_for(mol_type: str, atom_names: Tuple[str, ...]) -> torch.Tensor:
    """Look up per-atom ids via ATOM_VOCAB.  Unknown names get 0 (pad)."""
    return torch.tensor([ATOM_VOCAB.get(n, 0) for n in atom_names],
                        dtype=torch.long)


# =============================================================================
def knn_edge_index(origins: torch.Tensor,
                   k: int = 30,
                   exclude_self: bool = True) -> torch.Tensor:
    """
    Build a directed kNN graph from block origins.

    Args:
        origins : (N, 3)
        k       : neighbours per node
    Returns:
        edge_index : (2, E=N*k)
    """
    N = origins.size(0)
    d = torch.cdist(origins, origins)
    if exclude_self:
        d.fill_diagonal_(float("inf"))
    k_ = min(k, max(1, N - 1))
    _, nn_idx = d.topk(k_, dim=-1, largest=False)         # (N, k_)
    src = torch.arange(N, device=origins.device).repeat_interleave(k_)
    dst = nn_idx.reshape(-1)
    return torch.stack([src, dst], dim=0)


def edge_cache_key(k: int,
                   add_self_loops: bool = DEFAULT_ADD_SELF_LOOPS,
                   seq_local_radius: int = DEFAULT_SEQ_LOCAL_RADIUS) -> str:
    return f"edge_index_k{k}_self{int(add_self_loops)}_seq{max(0, seq_local_radius)}"


def edge_type_cache_key(k: int,
                        add_self_loops: bool = DEFAULT_ADD_SELF_LOOPS,
                        seq_local_radius: int = DEFAULT_SEQ_LOCAL_RADIUS) -> str:
    return edge_cache_key(k, add_self_loops=add_self_loops,
                          seq_local_radius=seq_local_radius).replace("edge_index", "edge_type")


def _self_loop_edge_index(num_nodes: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(num_nodes, device=device, dtype=torch.long)
    return torch.stack([idx, idx], dim=0)


def _sequence_local_edge_index(seq_pos: torch.Tensor,
                               chain_id: torch.Tensor,
                               radius: int) -> torch.Tensor:
    if radius <= 0 or seq_pos.numel() == 0:
        return seq_pos.new_zeros((2, 0))
    seq_delta = (seq_pos[:, None] - seq_pos[None, :]).abs()
    same_chain = chain_id[:, None] == chain_id[None, :]
    local_mask = same_chain & (seq_delta > 0) & (seq_delta <= radius)
    src, dst = local_mask.nonzero(as_tuple=True)
    if src.numel() == 0:
        return seq_pos.new_zeros((2, 0))
    return torch.stack([src, dst], dim=0)


def _merge_edge_sets(num_nodes: int,
                     *edge_sets: torch.Tensor) -> torch.Tensor:
    edge_index, _ = _merge_typed_edge_sets(
        num_nodes,
        *((edges, EDGE_TYPE_KNN) for edges in edge_sets),
    )
    return edge_index


def _merge_typed_edge_sets(num_nodes: int,
                           *edge_sets: tuple[torch.Tensor, Any]
                           ) -> tuple[torch.Tensor, torch.Tensor]:
    non_empty = [(edges, edge_type) for edges, edge_type in edge_sets if edges.numel() > 0]
    if not non_empty:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, dtype=torch.long)

    merged_edges = torch.cat([edges for edges, _ in non_empty], dim=1)
    type_chunks = []
    for edges, edge_type in non_empty:
        if torch.is_tensor(edge_type):
            type_chunks.append(edge_type.to(device=edges.device, dtype=torch.long))
        else:
            type_chunks.append(torch.full((edges.size(1),), int(edge_type),
                                          device=edges.device, dtype=torch.long))
    merged_types = torch.cat(type_chunks, dim=0)
    if num_nodes <= 0:
        return merged_edges, merged_types

    edge_ids = merged_edges[0] * max(1, num_nodes) + merged_edges[1]
    uniq, inverse = torch.unique(edge_ids, sorted=True, return_inverse=True)
    edge_type = torch.zeros(uniq.size(0), dtype=torch.long, device=merged_edges.device)
    for type_value in range(N_EDGE_TYPES):
        present = torch.zeros_like(edge_type, dtype=torch.bool)
        present.scatter_(0, inverse[merged_types == type_value], True)
        edge_type = torch.where(present, torch.full_like(edge_type, type_value), edge_type)

    src = torch.div(uniq, max(1, num_nodes), rounding_mode="floor")
    dst = uniq % max(1, num_nodes)
    return torch.stack([src, dst], dim=0), edge_type


def build_block_edges(origins: torch.Tensor,
                      seq_pos: torch.Tensor,
                      chain_id: torch.Tensor,
                      k: int = 30,
                      add_self_loops: bool = DEFAULT_ADD_SELF_LOOPS,
                      seq_local_radius: int = DEFAULT_SEQ_LOCAL_RADIUS
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    num_nodes = origins.size(0)
    typed_edges = [(knn_edge_index(origins, k=k, exclude_self=True), EDGE_TYPE_KNN)]
    if add_self_loops:
        typed_edges.append((_self_loop_edge_index(num_nodes, origins.device), EDGE_TYPE_SELF))
    if seq_local_radius > 0:
        typed_edges.append((_sequence_local_edge_index(seq_pos, chain_id, seq_local_radius),
                            EDGE_TYPE_SEQ))
    return _merge_typed_edge_sets(num_nodes, *typed_edges)


def build_block_edge_index(origins: torch.Tensor,
                           seq_pos: torch.Tensor,
                           chain_id: torch.Tensor,
                           k: int = 30,
                           add_self_loops: bool = DEFAULT_ADD_SELF_LOOPS,
                           seq_local_radius: int = DEFAULT_SEQ_LOCAL_RADIUS) -> torch.Tensor:
    edge_index, _ = build_block_edges(
        origins,
        seq_pos,
        chain_id,
        k=k,
        add_self_loops=add_self_loops,
        seq_local_radius=seq_local_radius,
    )
    return edge_index


def _maybe_cached_edges(sample: Dict[str, Any],
                        k: int,
                        add_self_loops: bool,
                        seq_local_radius: int) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    key = edge_cache_key(k, add_self_loops=add_self_loops,
                         seq_local_radius=seq_local_radius)
    type_key = edge_type_cache_key(k, add_self_loops=add_self_loops,
                                   seq_local_radius=seq_local_radius)
    cached_index = sample.get(key)
    cached_type = sample.get(type_key)
    if cached_index is None and not add_self_loops and seq_local_radius <= 0:
        cached_index = sample.get(f"edge_index_k{k}")
        cached_type = None
    if cached_index is None:
        return None
    cached_index = torch.as_tensor(cached_index, dtype=torch.long)
    if cached_type is None:
        if add_self_loops or seq_local_radius > 0:
            return None
        cached_type = torch.full((cached_index.size(1),), EDGE_TYPE_KNN, dtype=torch.long)
    else:
        cached_type = torch.as_tensor(cached_type, dtype=torch.long)
    return cached_index, cached_type


def _get_teacher_member_logits(sample: Dict[str, Any]) -> Any:
    for key in ("teacher_member_logits", "teacher_logits_members", "teacher_ensemble_logits"):
        if key in sample:
            return sample[key]
    return None


def _get_teacher_member_features(sample: Dict[str, Any]) -> Any:
    for key in ("teacher_member_features", "teacher_features_members", "teacher_ensemble_features"):
        if key in sample:
            return sample[key]
    return None


# =============================================================================
def from_cath_sample(sample: Dict[str, Any],
                     k: int = 30,
                     add_self_loops: bool = DEFAULT_ADD_SELF_LOOPS,
                     seq_local_radius: int = DEFAULT_SEQ_LOCAL_RADIUS) -> Dict[str, Any]:
    """
    Convert one CATH4.3-style sample::

        sample = {
            "coords": ndarray/tensor (L, 4, 3)   # N, CA, C, O
            "seq":    str                         # length L, 1-letter AA
            "mask":   bool (L,)                   # resolved residues
            "chain":  optional (L,) int           # default zeros
        }

    into the flat batch schema (still for a single molecule; stack externally).
    """
    coords = torch.as_tensor(sample["coords"], dtype=torch.float32)
    if coords.dim() == 4:                # [B, L, A, 3] with B=1
        coords = coords.squeeze(0)
    L, A, _ = coords.shape
    assert A == 4, f"expected 4 protein backbone atoms, got {A}"

    mask = torch.as_tensor(sample.get("mask", torch.ones(L)), dtype=torch.bool)
    seq_pos_full = torch.as_tensor(sample.get("seq_pos", torch.arange(L)), dtype=torch.long)
    chain_full = torch.as_tensor(sample.get("chain", sample.get("chain_id", torch.zeros(L))),
                                 dtype=torch.long)
    assert seq_pos_full.numel() == L, "seq_pos must have the same length as coords"
    assert chain_full.numel() == L, "chain must have the same length as coords"
    finite_residue = torch.isfinite(coords).all(dim=-1).all(dim=-1)
    keep = mask & finite_residue
    if not bool(keep.any()):
        raise ValueError("protein sample has no valid residues after filtering")

    coords = coords[keep]
    seq = sample["seq"]
    target = encode_sequence(seq, "protein")[keep]
    target_mask = sequence_known_mask(seq, "protein")[keep]

    atom_types = atom_ids_for("protein", PROTEIN_ATOMS).unsqueeze(0).expand(coords.size(0), A)
    atom_mask = torch.isfinite(coords).all(dim=-1)

    cached_edges = _maybe_cached_edges(
        sample,
        k,
        add_self_loops=add_self_loops,
        seq_local_radius=seq_local_radius,
    )
    if cached_edges is not None and bool(keep.all()):
        edge_index, edge_type = cached_edges
    else:
        origins = coords[:, PROTEIN_ATOMS.index("CA"), :]
        edge_index, edge_type = build_block_edges(
            origins,
            seq_pos_full[keep],
            chain_full[keep],
            k=k,
            add_self_loops=add_self_loops,
            seq_local_radius=seq_local_radius,
        )

    qhat = sample.get("qhat")
    if qhat is not None:
        qhat = torch.as_tensor(qhat, dtype=torch.float32)
        qhat = qhat[keep]
    teacher_logits = sample.get("teacher_logits")
    if teacher_logits is not None:
        teacher_logits = torch.as_tensor(teacher_logits, dtype=torch.float32)
        if teacher_logits.dim() != 2 or teacher_logits.size(0) != L:
            raise ValueError("teacher_logits must have shape (L, n_classes)")
        teacher_logits = teacher_logits[keep]
    teacher_member_logits = _get_teacher_member_logits(sample)
    if teacher_member_logits is not None:
        teacher_member_logits = torch.as_tensor(teacher_member_logits, dtype=torch.float32)
        if teacher_member_logits.dim() != 3 or teacher_member_logits.size(0) != L:
            raise ValueError(
                "teacher_member_logits must have shape (L, n_teachers, n_classes)"
            )
        teacher_member_logits = teacher_member_logits[keep]
    teacher_member_features = _get_teacher_member_features(sample)
    if teacher_member_features is not None:
        teacher_member_features = torch.as_tensor(teacher_member_features, dtype=torch.float32)
        if teacher_member_features.dim() != 3 or teacher_member_features.size(0) != L:
            raise ValueError(
                "teacher_member_features must have shape (L, n_teachers, d_feature)"
            )
        teacher_member_features = teacher_member_features[keep]

    seq_pos = seq_pos_full[keep]
    chain_id = chain_full[keep]
    batch = torch.zeros(coords.size(0), dtype=torch.long)

    out = {
        "coords": coords,
        "atom_types": atom_types,
        "atom_mask": atom_mask,
        "target": target,
        "target_mask": target_mask,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "seq_pos": seq_pos,
        "chain_id": chain_id,
        "batch": batch,
        "mol_type": "protein",
    }
    if qhat is not None:
        out["qhat"] = qhat
    if teacher_logits is not None:
        out["teacher_logits"] = teacher_logits
    if teacher_member_logits is not None:
        out["teacher_member_logits"] = teacher_member_logits
    if teacher_member_features is not None:
        out["teacher_member_features"] = teacher_member_features
    return out


# =============================================================================
def from_rna_sample(sample: Dict[str, Any],
                    k: int = 30,
                    add_self_loops: bool = DEFAULT_ADD_SELF_LOOPS,
                    seq_local_radius: int = DEFAULT_SEQ_LOCAL_RADIUS) -> Dict[str, Any]:
    """
    Convert one RDesign-style sample.

        sample = {
            "coords": (L, 6, 3)    # atoms in order of RNA_ATOMS
            "seq":    str          # A/U/G/C
            "mask":   (L,) bool
        }
    """
    coords = torch.as_tensor(sample["coords"], dtype=torch.float32)
    if coords.dim() == 4:
        coords = coords.squeeze(0)
    L, A, _ = coords.shape
    assert A == len(RNA_ATOMS), f"expected {len(RNA_ATOMS)} RNA atoms, got {A}"

    mask = torch.as_tensor(sample.get("mask", torch.ones(L)), dtype=torch.bool)
    seq_pos_full = torch.as_tensor(sample.get("seq_pos", torch.arange(L)), dtype=torch.long)
    chain_full = torch.as_tensor(sample.get("chain", sample.get("chain_id", torch.zeros(L))),
                                 dtype=torch.long)
    assert seq_pos_full.numel() == L, "seq_pos must have the same length as coords"
    assert chain_full.numel() == L, "chain must have the same length as coords"
    finite_residue = rna_residue_valid_mask(coords)
    keep = mask & finite_residue
    if not bool(keep.any()):
        raise ValueError("rna sample has no valid residues after filtering")

    coords = coords[keep]
    seq = sample["seq"]
    target = encode_sequence(seq, "rna")[keep]
    target_mask = sequence_known_mask(seq, "rna")[keep]

    atom_types = atom_ids_for("rna", RNA_ATOMS).unsqueeze(0).expand(coords.size(0), A)
    atom_mask = torch.isfinite(coords).all(dim=-1)

    cached_edges = _maybe_cached_edges(
        sample,
        k,
        add_self_loops=add_self_loops,
        seq_local_radius=seq_local_radius,
    )
    if cached_edges is not None and bool(keep.all()):
        edge_index, edge_type = cached_edges
    else:
        origins = coords[:, RNA_ATOMS.index(RNA_KNN_ORIGIN), :]
        edge_index, edge_type = build_block_edges(
            origins,
            seq_pos_full[keep],
            chain_full[keep],
            k=k,
            add_self_loops=add_self_loops,
            seq_local_radius=seq_local_radius,
        )

    qhat = sample.get("qhat")
    if qhat is not None:
        qhat = torch.as_tensor(qhat, dtype=torch.float32)
        qhat = qhat[keep]
    teacher_logits = sample.get("teacher_logits")
    if teacher_logits is not None:
        teacher_logits = torch.as_tensor(teacher_logits, dtype=torch.float32)
        if teacher_logits.dim() != 2 or teacher_logits.size(0) != L:
            raise ValueError("teacher_logits must have shape (L, n_classes)")
        teacher_logits = teacher_logits[keep]
    teacher_member_logits = _get_teacher_member_logits(sample)
    if teacher_member_logits is not None:
        teacher_member_logits = torch.as_tensor(teacher_member_logits, dtype=torch.float32)
        if teacher_member_logits.dim() != 3 or teacher_member_logits.size(0) != L:
            raise ValueError(
                "teacher_member_logits must have shape (L, n_teachers, n_classes)"
            )
        teacher_member_logits = teacher_member_logits[keep]
    teacher_member_features = _get_teacher_member_features(sample)
    if teacher_member_features is not None:
        teacher_member_features = torch.as_tensor(teacher_member_features, dtype=torch.float32)
        if teacher_member_features.dim() != 3 or teacher_member_features.size(0) != L:
            raise ValueError(
                "teacher_member_features must have shape (L, n_teachers, d_feature)"
            )
        teacher_member_features = teacher_member_features[keep]

    seq_pos = seq_pos_full[keep]
    chain_id = chain_full[keep]
    batch = torch.zeros(coords.size(0), dtype=torch.long)

    out = {
        "coords": coords,
        "atom_types": atom_types,
        "atom_mask": atom_mask,
        "target": target,
        "target_mask": target_mask,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "seq_pos": seq_pos,
        "chain_id": chain_id,
        "batch": batch,
        "mol_type": "rna",
    }
    if qhat is not None:
        out["qhat"] = qhat
    if teacher_logits is not None:
        out["teacher_logits"] = teacher_logits
    if teacher_member_logits is not None:
        out["teacher_member_logits"] = teacher_member_logits
    if teacher_member_features is not None:
        out["teacher_member_features"] = teacher_member_features
    return out


# =============================================================================
def collate(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Concatenate per-sample dicts into one flat batch, fixing up batch ids and
    edge-index offsets.  All samples in a collated batch must share mol_type.
    """
    mol_type = samples[0]["mol_type"]
    assert all(s["mol_type"] == mol_type for s in samples), \
        "mixed mol_type in one batch is not supported yet"

    out: Dict[str, Any] = {"mol_type": mol_type}
    offset = 0
    coords_l, at_l, am_l = [], [], []
    tgt_l, tmask_l, sp_l, ch_l, b_l, ei_l, et_l = [], [], [], [], [], [], []
    qhat_l = []
    have_qhat = all("qhat" in s for s in samples)
    teacher_l = []
    have_teacher = all("teacher_logits" in s for s in samples)
    teacher_member_l = []
    have_teacher_members = all("teacher_member_logits" in s for s in samples)
    teacher_feature_l = []
    have_teacher_features = all("teacher_member_features" in s for s in samples)
    for g, s in enumerate(samples):
        n = s["coords"].size(0)
        coords_l.append(s["coords"])
        at_l.append(s["atom_types"])
        am_l.append(s["atom_mask"])
        tgt_l.append(s["target"])
        tmask_l.append(s["target_mask"])
        sp_l.append(s["seq_pos"])
        ch_l.append(s["chain_id"])
        b_l.append(torch.full((n,), g, dtype=torch.long))
        ei_l.append(s["edge_index"] + offset)
        et_l.append(s.get("edge_type", torch.full((s["edge_index"].size(1),),
                                                  EDGE_TYPE_KNN, dtype=torch.long)))
        if have_qhat:
            qhat_l.append(s["qhat"])
        if have_teacher:
            teacher_l.append(s["teacher_logits"])
        if have_teacher_members:
            teacher_member_l.append(s["teacher_member_logits"])
        if have_teacher_features:
            teacher_feature_l.append(s["teacher_member_features"])
        offset += n

    out["coords"] = torch.cat(coords_l, dim=0)
    out["atom_types"] = torch.cat(at_l, dim=0)
    out["atom_mask"] = torch.cat(am_l, dim=0)
    out["target"] = torch.cat(tgt_l, dim=0)
    out["target_mask"] = torch.cat(tmask_l, dim=0)
    out["seq_pos"] = torch.cat(sp_l, dim=0)
    out["chain_id"] = torch.cat(ch_l, dim=0)
    out["batch"] = torch.cat(b_l, dim=0)
    out["edge_index"] = torch.cat(ei_l, dim=1)
    out["edge_type"] = torch.cat(et_l, dim=0)
    if have_qhat:
        out["qhat"] = torch.cat(qhat_l, dim=0)
    if have_teacher:
        out["teacher_logits"] = torch.cat(teacher_l, dim=0)
    if have_teacher_members:
        out["teacher_member_logits"] = torch.cat(teacher_member_l, dim=0)
    if have_teacher_features:
        out["teacher_member_features"] = torch.cat(teacher_feature_l, dim=0)
    return out

# UDQFold: manuscript architecture

Structure-conditioned sequence prediction for protein and RNA backbones.

This branch implements the manuscript architecture and its operator contracts.
Compatible trained format-3 parameters are not yet available. The default `main`
branch retains the preceding compatible inference release. Format-2 parameters
cannot be loaded into this architecture, and previous-release benchmark scores
are not attributed to this branch.

## Architecture

```mermaid
flowchart LR
    A[Protein 4 slots / RNA 7 slots] --> B[Valid blocks and local UDQ frames]
    B --> C[Symmetric spatial + sequence graph]
    C --> D[Initial node and edge encoders]
    D --> E[PI-UDQMP with current states]
    E --> F[BlockGAT]
    F -->|Repeat for each layer| E
    F --> G[Last-layer real-node head]
    G --> H[20 protein / 4 RNA classes]
```

Protein blocks use `(N, CA, C, O)`. RNA blocks use all seven common slots
`(P, O5', C5', C4', C3', O3', C1')`. Local frames use `(origin, axis, plane)`
atoms `(CA, N, C)` for protein and `(C4', P, C1')` for RNA. Missing, nonfinite,
or degenerate blocks are filtered before graph construction. C1' must be measured
in the input structure; it is never estimated from six-slot coordinates.

Spatial kNN contacts are symmetrized and combined with consecutive sequence
edges inside each valid chain segment. All distance-cutoff ties are retained.
Overlapping spatial and sequential contacts have a combined edge type.
RNA self-loops follow the explicit setting in the manuscript's efficiency section;
they participate only in BlockGAT, never as motif centers or motif neighbors.
Selected chains are modeled jointly: spatial contacts may cross chains, while sequence
edges never cross chains or invalid segments. Different molecules in a batch
remain isolated.

Every layer performs **PI-UDQMP followed by BlockGAT**, using that layer's current
node and edge states. Source- and target-centered motifs enumerate the full real
graph neighborhoods, excluding the central edge's other endpoint and self-loops.
No motif Top-K truncation, score-ranked neighbor product, or adjacency-position
sampling is used. Relative poses, exact role-ordered compositions, SE(3) logs,
and Lie brackets are computed from canonical projected unit dual quaternions.
Static geometry can be cached once; learned motif messages are recomputed at
every layer.

Independent source/target motif encoders feed shared-within-set multihead
score/value maps. Softmax-weighted aggregation removes motif enumeration order.
Branch cardinalities and empty-branch flags enter the geometric residual MLP.
An edge-dependent **vector** sigmoid gate is predicted from the central edge and
both branch messages, followed by the residual **LayerNorm** in the manuscript.
Feature-only virtual nodes and their learned incident-edge constants participate
only in BlockGAT. They have no geometric poses and never enter PI-UDQMP.

The prediction head consumes the last-layer real-node states, producing 20
protein or **4 RNA logits**. The provided supervised objective is the manuscript's
mean cross-entropy over valid real blocks. Native sequence identities are never
encoder inputs.

See [the formula-to-code mapping](docs/PAPER_ALIGNMENT.md) for the implemented
equations, explicit configuration choices and numerical qualifications.

## Installation and inference

Use Python 3.10+ and an appropriate PyTorch build:

```bash
python -m pip install -r requirements.txt
```

After compatible format-3 parameters have been installed and listed with their
SHA256 checksums in `weights/manifest.json`:

```bash
python predict.py --task protein --input complex.pdb --chains A B --output designs.fasta --metadata mapping.json
python predict.py --task rna --input backbone.cif --output rna.fasta --metadata mapping.json
python predict.py --help
```

Default inference averages the raw logits of all installed members before
decoding. `--member`, `--temperature`, `--num-sequences`, `--seed`, `--device`,
and `--threads` control member selection, sampling and execution. The first
structural model is used. Incomplete or degenerate residues are omitted with
mapping metadata; `--strict-structure` turns these omissions into errors.
Residues absent from coordinates are not reconstructed from SEQRES. Author
numbering breaks and removed blocks split sequence-edge segments. Metadata
records author residue identifiers; those identifiers are not neural features.

## CPU verification

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p 'test_*.py' -v
CUDA_VISIBLE_DEVICES="" python tests/test_invariance.py
```

Tests exercise graph symmetry and sequence breaks, exact rigid-motion composition,
Lie brackets against homogeneous-matrix commutators, full motif neighborhoods,
per-layer hidden-state updates, count features and vector gates, four-class RNA
heads, batching isolation, finite backward gradients and checkpointing parity.
The invariance checks use nonzero geometric residuals and 100 random trials for
each transformation/property and modality in float64; a separate 100-trial check
uses float32 neural parameters with float64 input geometry. Finite checks are not a
universal error bound for every input or dtype. Coordinates and rigid geometry
retain float64 precision before projection into neural feature dtype.

No training run or benchmark-reproduction claim is bundled with this branch.

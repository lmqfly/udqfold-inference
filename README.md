# UDQFold

Structure-conditioned sequence prediction for protein and RNA backbones.

> Parameter refresh is in progress. This branch contains the revised architecture and property tests. The default branch retains the preceding inference release until compatible model files are available.

[![UDQFold overview](assets/udqfold_overview.png)](assets/udqfold_overview.pdf)

## Architecture

UDQFold constructs local rigid frames and represents relative poses with unit dual quaternions. PI-UDQMP constructs source- and target-centered rigid-motion triplets, encodes exact SE(3) logarithms and Lie-bracket descriptors, and aggregates the unordered motif sets with shared attention. The current implementation applies this enhancement once before the BlockGAT stack.

Motif neighborhoods use spatial distance with all cutoff ties included. Neither edge storage positions nor node identifiers break geometric ties. Motifs exclude self-loops and feature-only virtual nodes. Global nodes propagate learned features without contributing physical poses or geometric virtual edges.

Node features combine atom embeddings, local coordinates and coordinate norms. Directed atom context is encoded over masked atom-slot pairs before pooling. Real-node virtual-atom interactions remain available inside BlockGAT.

Protein and RNA use separate model parameters. Default predictions average the raw logits of three models per task before decoding. No native sequence is supplied as a feature.

## Installation

Use Python 3.10+ and install a PyTorch build appropriate for CPU or your CUDA driver:

```bash
git clone https://github.com/lmqfly/udqfold-inference.git
cd udqfold-inference
python -m pip install -r requirements.txt
```

## Inference

```bash
python predict.py --task protein --input protein.pdb --output protein.fasta
python predict.py --task rna --input rna.cif --output rna.fasta
```

PDB and mmCIF are supported. Select chains, device and optional residue mapping:

```bash
python predict.py --task protein --input complex.cif --chains A B --device cuda:0 --metadata mapping.json --output designs.fasta
```

Use `--member 43` for one protein model, or `--member 6` for one RNA model. Default `--member all` averages three models. For sampling, set a positive temperature:

```bash
python predict.py --task rna --input rna.cif --temperature 0.5 --num-sequences 5 --seed 42 --output candidates.fasta
python predict.py --help
```

## Input requirements

Protein residues require N, CA, C and O; local frames use CA as origin with N and C as references. RNA residues require P, O5', C5', C4', C3' and O3'; local frames use O5' as origin with P and C5' as references. Legacy star atom names are normalized. RNA outputs A/U/G/C; DNA is unsupported.

The first structural model is used. Selected chains are processed independently, so inter-chain interfaces are not jointly modeled. Missing backbone atoms raise an error; `--skip-missing --metadata mapping.json` explicitly omits incomplete residues and records correspondence. Unresolved residues are not rebuilt from SEQRES.

Graphs use directed kNN, with k=30 and no self-loops for protein, and k=29 with self-loops for RNA. No explicit sequential edges are added. Degenerate local frames and distance-boundary numerical ambiguities require care; no universal finite-precision error bound is claimed.

## Numerical checks

```bash
python tests/test_invariance.py
```

The tests activate a nonzero motif output and exercise 100 random rotations/translations, UDQ sign choices, edge permutations and node relabelings for each task in float64, including finite backward checks. These are finite property checks, not a proof for every structure or dtype. Geometry uses higher precision before neural feature projection. Revised-architecture benchmark results are pending; previous-release scores are not attributed to this version.

Model filenames, alphabets and SHA256 checksums are recorded in `weights/manifest.json`. Parameter files contain only the architecture configuration and model tensors; initialization verifies hashes and strict shape compatibility.

# UDQFold

**An SE(3)-Invariant Unit Dual-Quaternion Graph Network for Protein and RNA Inverse Folding**

UDQFold predicts amino-acid and RNA nucleotide sequences from three-dimensional backbone structures. It represents residues and nucleotides as local rigid blocks and uses sign-consistent unit dual quaternions to encode their orientations and positions. Local atomic geometry, relative rigid poses, and directed atom context are combined with geometric message passing and graph attention for structure-conditioned sequence design.

[![Overview of the UDQFold method](assets/udqfold_overview.png)](assets/udqfold_overview.pdf)

*Overview from the UDQFold manuscript: local rigid-block construction, dual-quaternion node and edge features, geometric learning, and sequence prediction. Click the figure for the vector PDF.*

## Method

1. **Local rigid blocks.** Backbone atoms define a local coordinate frame for each residue or nucleotide. Unit dual quaternions provide a joint representation of rotation and translation.
2. **Geometric node and edge features.** Local-frame atom coordinates describe fine-grained geometry, while relative dual quaternions and directed atom context describe relationships between blocks.
3. **Geometric message passing.** Dual-quaternion operations enrich geometric relations, and BlockGAT layers propagate information through the molecular graph.
4. **Sequence prediction.** A task-specific classification head predicts amino-acid or nucleotide identities. Inference uses backbone geometry without supplying the native sequence to the network.

## Results

### Manuscript benchmarks

The following comparisons are reported in the UDQFold manuscript and refer to its experimental configurations.

**Protein inverse folding on CATH4.3.** Recovery fractions are shown at the manuscript's two-decimal precision.

| Method | L < 100 | 100 ≤ L < 300 | 300 ≤ L < 500 | Full |
|---|---:|---:|---:|---:|
| ProteinMPNN | 0.38 | 0.44 | 0.52 | 0.44 |
| PiFold | 0.43 | 0.52 | 0.59 | 0.51 |
| UniIF | 0.45 | 0.54 | 0.61 | 0.53 |
| **UDQFold** | **0.46** | **0.55** | **0.64** | **0.55** |

**RNA inverse folding on the RDesign split.** Recovery is reported in percent, with variability and length groups as given in the manuscript.

| Method | Short | Medium | Long | All |
|---|---:|---:|---:|---:|
| RDesign | 37.22 ± 1.14 | 44.89 ± 1.67 | 43.06 ± 0.08 | 41.53 ± 0.38 |
| UniIF | **48.21 ± 0.95** | 49.66 ± 1.28 | 37.29 ± 0.17 | 48.94 ± 0.37 |
| **UDQFold** | 45.63 ± 0.30 | **51.64 ± 0.26** | **50.72 ± 0.29** | **49.48 ± 0.90** |

### Pretrained checkpoint evaluation

The models available through this repository were evaluated with three students per task and equal-weight averaging of their raw logits.

| Task | Test set | Structures | Median recovery (%) | Mean recovery (%) | Pooled recovery (%) |
|---|---|---:|---:|---:|---:|
| Protein | CATH4.3 | 1,864 | **54.77** | 52.76 | 56.17 |
| RNA | RDesign | 223 | **50.00** | 48.72 | 49.23 |

Median and mean recovery summarize per-structure sequence recovery. Pooled recovery is the fraction of correctly predicted residues across the entire test set. These checkpoint measurements use different experimental configurations from the manuscript comparisons above. The reference RNA evaluation decoded the full 33-class head; the CLI restricts predictions to the four nucleotide classes.

*Evaluation protocol: checkpoints were selected by validation performance. Protein teacher weights were tuned on the test split, so the protein checkpoint results are exploratory. RNA teacher and student ensemble weights were not tuned on the test split.*

## Installation

Use Python 3.10 or later:

```bash
git clone https://github.com/lmqfly/udqfold-inference.git
cd udqfold-inference
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the inference dependencies:

```bash
python -m pip install -r requirements.txt
```

Inference supports CPU and NVIDIA GPUs. For GPU execution, install a PyTorch CUDA build compatible with your driver.

## Quick start

Predict a protein sequence from a PDB structure:

```bash
python predict.py --task protein --input protein.pdb --output protein.fasta
```

Predict an RNA sequence from a PDB or mmCIF structure:

```bash
python predict.py --task rna --input rna.cif --output rna.fasta
```

Select chains and save the output-to-structure residue mapping:

```bash
python predict.py --task protein --input complex.cif --chains A B --device cuda:0 --output designs.fasta --metadata designs.json
```

Use one model for faster inference:

```bash
python predict.py --task protein --input protein.pdb --member 45 --device cpu --output protein.fasta
python predict.py --task rna --input rna.pdb --member 8 --output rna.fasta
```

Sample multiple candidate sequences:

```bash
python predict.py --task rna --input rna.pdb --temperature 0.5 --num-sequences 5 --seed 42 --output candidates.fasta
```

By default, UDQFold averages the three task-specific students' logits and decodes by argmax. A positive temperature enables sampling. Weight paths are resolved relative to the installation directory, so the script can also be invoked by its absolute path.

## Command-line options

| Option | Default | Description |
|---|---|---|
| `--task` | Required | `protein` or `rna` |
| `--input` | Required | Input `.pdb`, `.ent`, `.cif`, or `.mmcif` structure |
| `--output` | `-` | Output FASTA path; `-` writes to standard output |
| `--chains` | All matching chains | Space-separated chain identifiers, e.g. `A B`; use `_` for a blank chain ID |
| `--device` | `auto` | Automatically select CUDA or CPU, or specify `cpu` / `cuda:0` |
| `--member` | `all` | Three-model ensemble, or a single student seed |
| `--temperature` | `0` | `0` for argmax decoding; positive values for sampling |
| `--num-sequences` | `1` | Number of designs per chain; multiple designs require positive temperature |
| `--seed` | `42` | Sampling random seed |
| `--skip-missing` | Off | Explicitly omit residues with incomplete backbone coordinates |
| `--metadata` | None | Optional JSON output with residue identifiers, skipped residues, and settings |
| `--threads` | `4` | PyTorch CPU thread count |

## Input structures

The CLI reads the first structural model and processes each selected chain independently. It does not jointly model protein–RNA complexes or inter-chain interfaces.

| Task | Required backbone atoms | Output alphabet |
|---|---|---|
| Protein | `N`, `CA`, `C`, `O` | 20 standard amino acids |
| RNA | `P`, `O5'`, `C5'`, `C4'`, `C3'`, `O3'` | `A`, `U`, `G`, `C` |

These atom requirements match the available checkpoint configurations. Legacy RNA atom names such as `O5*` are accepted. DNA sequence design is not supported.

Incomplete residues cause an error by default. Use `--skip-missing --metadata mapping.json` to omit them while recording the remaining residue correspondence. Residues without coordinate records are not reconstructed from SEQRES. For complexes containing nucleotide ligands, use `--chains` to identify the intended polymer chains.

RNA decoding uses classes 20–23 of the 33-class model head. Protein decoding uses the 20-class amino-acid head. Residue names are used for polymer recognition, not as sequence features.

## Pretrained models

| Task | Configuration | Available seeds | Default ensemble |
|---|---|---|---|
| Protein | VA5-DQMP | `43`, `44`, `45` | Equal-weight mean logits |
| RNA | `aligned_full` | `6`, `7`, `8` | Equal-weight mean logits |

The overview illustrates the manuscript's PI-DQMP formulation. The released protein checkpoints use the local DQMP variant in [`dqmp.py`](udqfold/architecture/dqmp.py), while the RNA checkpoints use `aligned_full` without DQMP. The manuscript's full motif-set attention and Lie-bracket module are not implemented in these checkpoint configurations.

Protein graphs use k=30 without self-loops; RNA graphs use k=29 with self-loops. Each checkpoint contains its architecture configuration. [`weights/manifest.json`](weights/manifest.json) records task settings, model seeds, and SHA-256 checksums. Checksum verification and strict parameter loading run automatically during initialization.

# UDQFold

Predict amino-acid or RNA nucleotide sequences from three-dimensional backbone structures.

The current default release provides the preceding inference architecture and its compatible parameters. The revised PI-UDQMP implementation is available on the [v2 development branch](https://github.com/lmqfly/udqfold-inference/tree/pi-udqmp-v2); compatible replacement parameters are being prepared. These versions must not be mixed.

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

By default, UDQFold averages the three task-specific models' logits and decodes by argmax. A positive temperature enables sampling. Weight paths are resolved relative to the installation directory, so the script can also be invoked by its absolute path.

## Command-line options

| Option | Default | Description |
|---|---|---|
| `--task` | Required | `protein` or `rna` |
| `--input` | Required | Input `.pdb`, `.ent`, `.cif`, or `.mmcif` structure |
| `--output` | `-` | Output FASTA path; `-` writes to standard output |
| `--chains` | All matching chains | Space-separated chain identifiers, e.g. `A B`; use `_` for a blank chain ID |
| `--device` | `auto` | Automatically select CUDA or CPU, or specify `cpu` / `cuda:0` |
| `--member` | `all` | Three-model ensemble, or a single model seed |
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


Model seeds, alphabets, graph settings and SHA256 checksums are recorded in `weights/manifest.json`. Hash verification and strict shape matching run during model initialization.

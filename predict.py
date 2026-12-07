#!/usr/bin/env python3
"""Predict a protein or RNA sequence from a PDB/mmCIF backbone."""

import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["protein", "rna"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="PDB or mmCIF, first model only")
    parser.add_argument("--output", type=Path, default=Path("-"), help="FASTA path; - for stdout (default)")
    parser.add_argument("--chains", nargs="+", help="Chain IDs, e.g. --chains A B; modeled jointly with spatial cross-chain contacts")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--member", default="all", help="all (default ensemble), or a task-specific seed")
    parser.add_argument("--temperature", type=float, default=0.0, help="0: argmax; positive: sample from softmax(logits/T)")
    parser.add_argument("--num-sequences", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-structure", action="store_true", help="Error on incomplete/degenerate blocks instead of filtering them")
    parser.add_argument("--metadata", type=Path, help="Optional JSON with residue numbering and skipped residues")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    args = parser.parse_args()
    if args.temperature < 0 or args.num_sequences < 1 or args.threads < 1:
        parser.error("temperature must be >=0; num-sequences and threads must be >=1")
    if args.temperature == 0 and args.num_sequences != 1:
        parser.error("Use --temperature >0 when requesting multiple sequences")
    if args.metadata and args.output != Path("-") and args.metadata.resolve() == args.output.resolve():
        parser.error("FASTA and metadata output must be different paths")
    if args.output != Path("-") and args.output.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the input structure")
    if args.metadata and args.metadata.resolve() == args.input.resolve():
        parser.error("Metadata must not overwrite the input structure")
    try:
        import torch
        from udqfold.engine import Predictor
        from udqfold.structure import read_structure

        torch.set_num_threads(args.threads)
        if not torch.isfinite(torch.tensor(args.temperature)):
            parser.error("temperature must be finite")
        structures = read_structure(args.input, args.task, chains=args.chains, skip_missing=not args.strict_structure)
        for chain in structures:
            if chain.skipped_residues:
                print(f"Warning: chain {chain.chain_id}: omitted {len(chain.skipped_residues)} incomplete residues; use --metadata for residue mapping.", file=sys.stderr)
        predictor = Predictor(args.task, args.member, args.device)
        fasta, metadata = predictor.predict(structures, args.input, args.temperature, args.num_sequences, args.seed)
        if args.output == Path("-"):
            sys.stdout.write(fasta)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(fasta, encoding="utf-8")
        if args.metadata:
            args.metadata.parent.mkdir(parents=True, exist_ok=True)
            args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

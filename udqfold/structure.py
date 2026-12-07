"""Read the first PDB/mmCIF model into joint, sequence-free chain inputs.

Residue names are used only to identify polymer type; native sequence identities
are never supplied to the network. Coordinates retain the training atom order.
``seq_pos`` is the zero-based order of target-polymer records before filtering:
explicitly skipped incomplete residues leave gaps. Residues absent from the
structure altogether cannot be reconstructed from this coordinate-only reader.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote
import warnings

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.PDBExceptions import PDBException
from Bio.PDB.Polypeptide import is_aa


PROTEIN_ATOMS = ("N", "CA", "C", "O")
RNA_ATOMS = ("P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'")
_RNA_NAMES = {
    "A", "U", "G", "C", "I", "RA", "RU", "RG", "RC", "RI",
    "ADE", "URA", "URI", "GUA", "CYT", "PSU", "H2U", "5MU",
    "5MC", "OMC", "OMG", "1MA", "2MA", "M2G", "7MG", "1MG",
}
_DNA_NAMES = {"DA", "DC", "DG", "DT", "DI", "DU", "THY"}
_WATERS = {"HOH", "WAT", "DOD", "H2O"}


@dataclass
class ChainStructure:
    """One independently designed chain; mapping fields follow output order.

    ``chain_id`` is the input author chain identifier (blank becomes ``_``).
    ``residue_ids`` contains author residue numbers plus insertion codes.
    ``skipped_residues`` records incomplete residues omitted with permission.
    All returned ``coords`` are finite and ``mask`` is consequently all true.
    """

    chain_id: str
    coords: np.ndarray
    seq_pos: np.ndarray
    residue_ids: list[str]
    skipped_residues: list[dict]
    segment_id: np.ndarray | None = None

    @property
    def mask(self) -> np.ndarray:
        return np.ones(len(self.coords), dtype=bool)

    @property
    def name(self) -> str:
        """A chain label safe for a whitespace-delimited FASTA header."""
        return quote(self.chain_id, safe="-_.~")


def _atom_name(name: str) -> str:
    return name.strip().replace("*", "'").replace("\u2032", "'")


def _atoms(residue) -> dict:
    # Biopython selects the highest-occupancy conformer for disordered atoms.
    # If both prime and legacy star spellings occur, prefer higher occupancy.
    atoms = {}
    for atom in residue.get_atoms():
        key = _atom_name(atom.get_name())
        if key not in atoms or (atom.get_occupancy() or 0) > (atoms[key].get_occupancy() or 0):
            atoms[key] = atom
    return atoms


def _belongs(residue, atoms: dict, task: str) -> bool:
    name = residue.get_resname().strip().upper()
    if name in _WATERS or residue.id[0] == "W":
        return False
    amino = is_aa(residue, standard=False)
    dna = name in _DNA_NAMES
    rna = name in _RNA_NAMES
    if task == "protein":
        if dna or rna:
            return False
        # Allow unlisted modified amino acids with an unambiguous backbone.
        return amino or ("CA" in atoms and ("N" in atoms or "C" in atoms))
    if amino or dna:
        return False
    # A sugar backbone identifies modified RNA residues not in our name list.
    sugar = {"C4'", "C3'", "O3'"}
    return rna or len(sugar.intersection(atoms)) >= 2


def _chain_selection(chains: str | Iterable[str] | None) -> list[str] | None:
    if chains is None:
        return None
    if isinstance(chains, str):
        selected = [x.strip() for x in chains.split(",")]
    else:
        selected = [str(x).strip() for x in chains]
    if not selected or any(not x for x in selected):
        raise ValueError("Chain selection must contain nonempty IDs; use '_' for a blank chain.")
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate chain IDs in chain selection.")
    return selected


def read_structure(
    path: str | Path,
    task: str,
    chains: str | Iterable[str] | None = None,
    skip_missing: bool = True,
) -> list[ChainStructure]:
    """Parse PDB/mmCIF and return one input for each requested polymer chain.

    Parameters
    ----------
    path: PDB/ENT or mmCIF/CIF coordinate file; only the first model is used.
    task: ``protein`` or ``rna``; DNA and opposite-polymer records are excluded.
    chains: Comma-separated chain IDs or an iterable; default is all compatible
        chains. Use ``_`` for an otherwise blank author chain ID.
    skip_missing: Omit incomplete or degenerate common-atom blocks (default).
        False requests a strict error instead of filtering with residue mapping.

    Selected chains are combined by Predictor into one spatial interaction graph.
    PDB alternate atom locations use Biopython's selected highest occupancy.
    """
    if task not in {"protein", "rna"}:
        raise ValueError("task must be 'protein' or 'rna'.")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Structure does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
    elif suffix in {".pdb", ".ent"}:
        # Strict parsing avoids silently discarding duplicate residue records.
        parser = PDBParser(QUIET=True, PERMISSIVE=False)
    else:
        raise ValueError("Expected a .pdb, .ent, .cif or .mmcif structure file.")
    try:
        structure = parser.get_structure(path.stem, str(path))
    except (PDBException, KeyError, ValueError) as exc:
        raise ValueError(f"Cannot parse structure {path.name}: {exc}") from exc
    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError("The structure contains no models.")
    selection = _chain_selection(chains)
    chain_map = {}
    for chain in model:
        chain_id = str(chain.id).strip() or "_"
        if chain_id in chain_map:
            raise ValueError(f"Ambiguous duplicate chain identifier {chain_id!r}.")
        chain_map[chain_id] = chain
    if selection:
        unknown = [x for x in selection if x not in chain_map]
        if unknown:
            raise ValueError(f"Chain ID(s) not found: {', '.join(unknown)}; available: {', '.join(chain_map)}")
    required = PROTEIN_ATOMS if task == "protein" else RNA_ATOMS
    results = []
    incomplete = []
    for chain_id in selection if selection is not None else chain_map:
        chain = chain_map[chain_id]
        coords, positions, ids, skipped = [], [], [], []
        position = 0
        segment = 0
        segments = []
        previous = None
        pending_break = False
        seen_ids = set()
        for residue in chain:
            atoms = _atoms(residue)
            if not _belongs(residue, atoms, task):
                continue
            rid = f"{residue.id[1]}{str(residue.id[2]).strip()}"
            if rid in seen_ids:
                raise ValueError(f"Duplicate polymer residue ID {chain_id}:{rid}.")
            seen_ids.add(rid)
            missing = [name for name in required if name not in atoms]
            invalid = [name for name in required if name in atoms and not np.isfinite(atoms[name].get_coord()).all()]
            degenerate = False
            xyz = None
            if not missing and not invalid:
                xyz = np.stack([atoms[name].get_coord() for name in required]).astype(np.float64)
                oi, ai, bi = (1, 0, 2) if task == 'protein' else (3, 0, 6)
                a, b = xyz[ai] - xyz[oi], xyz[bi] - xyz[oi]
                na, nb = np.linalg.norm(a), np.linalg.norm(b)
                sine = np.linalg.norm(np.cross(a, b)) / max(na * nb, 1e-12)
                degenerate = na <= 1e-6 or nb <= 1e-6 or sine <= 1e-6
            if missing or invalid or degenerate:
                issue = dict(residue_id=rid, residue_name=residue.get_resname().strip(),
                             missing_atoms=missing, nonfinite_atoms=invalid, degenerate_frame=bool(degenerate))
                skipped.append(issue)
                incomplete.append((chain_id, issue))
                position += 1
                pending_break = True
                continue
            # Author numbering detects absent records without encoding numbering
            # itself as a neural feature. Explicitly removed blocks also break segments.
            number, insertion = int(residue.id[1]), str(residue.id[2]).strip()
            contiguous = previous is None or number == previous[0] + 1 or (number == previous[0] and insertion != previous[1])
            if coords and (pending_break or not contiguous):
                segment += 1
            segments.append(segment)
            previous, pending_break = (number, insertion), False
            coords.append(xyz)
            positions.append(position)
            ids.append(rid)
            position += 1
        if coords:
            results.append(ChainStructure(chain_id=chain_id, coords=np.asarray(coords, dtype=np.float64),
                seq_pos=np.asarray(positions, dtype=np.int64), residue_ids=ids, skipped_residues=skipped,
                segment_id=np.asarray(segments, dtype=np.int64)))
        elif skip_missing and skipped and selection is None:
            warnings.warn(
                f"Skipping chain {chain_id!r}: all {len(skipped)} {task} residues lack complete finite backbone atoms.",
                UserWarning,
                stacklevel=2,
            )
        elif selection is not None and not skipped:
            raise ValueError(f"Selected chain {chain_id!r} has no {task} backbone residues.")
    if incomplete and not skip_missing:
        examples = []
        for chain_id, issue in incomplete[:5]:
            details = []
            if issue["missing_atoms"]:
                details.append("missing " + ",".join(issue["missing_atoms"]))
            if issue["nonfinite_atoms"]:
                details.append("nonfinite " + ",".join(issue["nonfinite_atoms"]))
            if issue.get('degenerate_frame'):
                details.append('degenerate local frame')
            examples.append(f"{chain_id}:{issue['residue_id']} ({'; '.join(details)})")
        raise ValueError(f"{len(incomplete)} incomplete {task} residue(s): {'; '.join(examples)}. "
                         "Provide complete backbone coordinates or omit --strict-structure to filter these residues.")
    if not results:
        raise ValueError(f"No complete {task} residues remain in the selected structure chains.")
    if selection is not None:
        empty = [cid for cid in selection if not any(x.chain_id == cid for x in results)]
        if empty:
            raise ValueError(f"No complete {task} residues remain in requested chain(s): {', '.join(empty)}")
    return results

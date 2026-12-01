"""Inference-only student loading and sequence decoding."""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch

from .architecture.data_adapter import from_cath_sample, from_rna_sample
from .architecture.frames import build_protein_frames, build_rna_frames
from .architecture.model import DQUniIF, DQUniIFConfig

ROOT = Path(__file__).resolve().parent.parent


class Predictor:
    def __init__(self, task, member="all", device="auto"):
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Supported devices are cpu and cuda[:index]")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available; use --device cpu")
        self.task = task
        manifest = json.loads((ROOT / "weights" / "manifest.json").read_text(encoding="utf-8"))
        self.spec = manifest["tasks"][task]
        entries = self.spec["members"]
        self.entries = entries if member == "all" else [x for x in entries if str(x["seed"]) == member]
        if not self.entries:
            raise ValueError(f"Unknown {task} member {member!r}; choose all or " + ", ".join(str(x["seed"]) for x in entries))
        self.models = []
        for entry in self.entries:
            path = ROOT / "weights" / entry["file"]
            with path.open("rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"Weight checksum failed: {path.name}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload["task"] != task or payload["format_version"] != 1:
                raise ValueError(f"Invalid weight format: {path.name}")
            model = DQUniIF(DQUniIFConfig(**payload["config"]))
            model.load_state_dict(payload["state_dict"], strict=True)
            self.models.append(model.eval().to(self.device))

    def graph(self, coords, seq_pos=None):
        """Build the same graph as training; sequence letters are dummy targets only."""
        sample = {
            "coords": coords,
            "seq": "A" * len(coords),
            "mask": np.ones(len(coords), dtype=bool),
        }
        if seq_pos is not None:
            sample["seq_pos"] = seq_pos
        convert = from_cath_sample if self.task == "protein" else from_rna_sample
        graph = convert(sample, k=self.spec["knn"], add_self_loops=self.spec["self_loops"], seq_local_radius=0)
        return {key: value.to(self.device) if torch.is_tensor(value) else value for key, value in graph.items()}

    @torch.inference_mode()
    def logits(self, graph):
        frame = build_protein_frames if self.task == "protein" else build_rna_frames
        _, _, qhat = frame(graph["coords"].unsqueeze(0))
        total = None
        for model in self.models:
            value = model(
                qhat=qhat.squeeze(0), atoms_xyz=graph["coords"],
                atoms_type=graph["atom_types"], atom_mask=graph["atom_mask"],
                edge_index=graph["edge_index"], seq_pos=graph["seq_pos"],
                chain_id=graph["chain_id"], batch=graph["batch"],
                edge_type=graph.get("edge_type"),
            )
            if not torch.isfinite(value).all():
                raise ValueError("Model returned nonfinite logits; check structure geometry")
            total = value if total is None else total + value
        return (total / len(self.models)).cpu()

    def predict(self, chains, source, temperature, num_sequences, seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        alphabet = self.spec["alphabet"]
        records, chain_metadata = [], []
        for chain in chains:
            graph = self.graph(chain.coords, chain.seq_pos)
            logits = self.logits(graph)[:, self.spec["classes"]]
            probabilities = (logits if temperature == 0 else logits / temperature).softmax(-1)
            for design in range(1, num_sequences + 1):
                if temperature == 0:
                    tokens = logits.argmax(-1)
                else:
                    tokens = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
                sequence = "".join(alphabet[index] for index in tokens.tolist())
                header = f"{quote(Path(source).stem, safe='-_.~')}|chain={chain.name}|task={self.task}|design={design}|seeds={','.join(str(x['seed']) for x in self.entries)}"
                records.append(">" + header + "\n" + sequence + "\n")
            chain_metadata.append({
                "chain": chain.chain_id,
                "length": len(chain.coords),
                "residues": chain.residue_ids,
                "skipped_residues": chain.skipped_residues,
                "seq_pos": chain.seq_pos.tolist(),
            })
        metadata = {
            "input": str(Path(source).resolve()), "task": self.task,
            "device": str(self.device), "models": [x["file"] for x in self.entries],
            "ensemble": "mean_raw_logits", "temperature": temperature,
            "num_sequences": num_sequences, "seed": seed,
            "chains_independent": True, "chains": chain_metadata,
            "teacher_weights_test_tuned": self.spec["teacher_weights_test_tuned"],
        }
        return "".join(records), metadata

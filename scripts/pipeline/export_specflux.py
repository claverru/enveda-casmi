import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.modeling.graph_encoder import GraphEncoderConfig
from enveda_casmi.specflux.data import load_channel_c_vocab
from enveda_casmi.specflux.inference import SpecFluxPredictor, _decode_vocab
from enveda_casmi.specflux.model import SpecFluxConfig


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _vocab_to_tensors(vc) -> dict[str, torch.Tensor]:
    decoded = _decode_vocab(vc)
    assert decoded is not None
    return {
        "frag_formulas": torch.from_numpy(
            np.asarray(decoded.frag_formulas, dtype=np.int16)
        ),
        "nl_formulas": torch.from_numpy(
            np.asarray(decoded.nl_formulas, dtype=np.int16)
        ),
        "frag_masses": torch.from_numpy(
            np.asarray(decoded.frag_masses, dtype=np.float64)
        ),
        "nl_masses": torch.from_numpy(np.asarray(decoded.nl_masses, dtype=np.float64)),
    }


class ExportSpecFluxCLI(CLISettings):
    model_config = describe(
        "Export 1-fold or 5-fold SpecFlux v2 weights in fp16 for Kaggle 2xT4 inference and verify reload round-trip"
    )

    checkpoints: list[Path] = Field(
        description="Input Stage-1/Stage-2 .pt checkpoints (1 or 5 folds)"
    )
    prep_dirs: list[Path] = Field(
        default_factory=list,
        description="Optional prep dirs per fold (if vocab_c/energy_clf not embedded)",
    )
    output_dir: Path = Field(description="Destination export bundle directory")
    dataset_slug: str = Field(
        default="specflux-v2-weights",
        description="Kaggle dataset slug for dataset-metadata.json",
    )
    fp16: bool = Field(default=True, description="Cast model weights to float16")
    verify: bool = Field(
        default=True,
        description="Verify exported bundle loads cleanly via SpecFluxPredictor",
    )

    def cli_cmd(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        files_meta = []
        exported_paths: list[Path] = []

        for fold_idx, ckpt_path in enumerate(self.checkpoints):
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            cfg = SpecFluxConfig.model_validate(payload["config"])
            graph_cfg = payload.get("graph_config")
            if graph_cfg is None:
                graph_cfg = GraphEncoderConfig(
                    dim=384, edge_dim=64, depth=6, heads=8, ffn_mult=2, rrwp_steps=8
                ).model_dump(mode="json")
            state = payload["state_dict"]
            if self.fp16:
                state = {
                    k: v.half() if v.is_floating_point() else v
                    for k, v in state.items()
                }
            vocab_c = payload.get("vocab_c")
            energy_clf = payload.get("energy_clf")
            if self.prep_dirs and fold_idx < len(self.prep_dirs):
                pdir = self.prep_dirs[fold_idx]
                if vocab_c is None and (pdir / "vocab_c.npz").exists():
                    vocab_c = load_channel_c_vocab(pdir / "vocab_c.npz")
                    vocab_c = {
                        "frag_formulas": vocab_c.frag_formulas,
                        "nl_formulas": vocab_c.nl_formulas,
                        "frag_masses": vocab_c.frag_masses,
                        "nl_masses": vocab_c.nl_masses,
                    }
                if energy_clf is None and (pdir / "energy_clf.pt").exists():
                    energy_clf = torch.load(
                        pdir / "energy_clf.pt", map_location="cpu", weights_only=True
                    )
            if vocab_c is None:
                raise ValueError(
                    f"Missing vocab_c for fold {fold_idx} in {ckpt_path} and prep_dirs"
                )

            out_file = self.output_dir / f"fold-{fold_idx}.pt"
            torch.save(
                {
                    "config": cfg.model_dump(mode="json"),
                    "graph_config": graph_cfg,
                    "state_dict": state,
                    "energy_clf": energy_clf,
                    "vocab_c": _vocab_to_tensors(vocab_c),
                    "tau_learn": payload.get("tau_learn"),
                },
                out_file,
            )
            exported_paths.append(out_file)
            files_meta.append(
                {
                    "fold": fold_idx,
                    "filename": out_file.name,
                    "size_mb": round(out_file.stat().st_size / (1024**2), 3),
                    "sha256": _sha256(out_file),
                }
            )

        manifest = {
            "fp16": self.fp16,
            "num_folds": len(exported_paths),
            "files": files_meta,
        }
        (self.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        (self.output_dir / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": self.dataset_slug,
                    "id": f"claverru/{self.dataset_slug}",
                    "licenses": [{"name": "CC0-1.0"}],
                },
                indent=2,
            )
            + "\n"
        )

        if self.verify:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            predictor = SpecFluxPredictor.load(
                exported_paths,
                device=dev,
                use_fp16=(self.fp16 and dev == "cuda"),
            )
            smis = ["COc1ccc(C(=O)O)cc1", "CC(=O)Oc1ccccc1C(=O)O"]
            test_queries = [
                {
                    "mzs": np.array([105.0335, 137.0597], dtype=np.float32),
                    "intensities": np.array([0.5, 1.0], dtype=np.float32),
                    "ce_steps": [20.0],
                    "adduct": "[M+H]+",
                    "activation": "CID",
                    "instrument": "timsTOF",
                    "timstof": True,
                    "precursor_mz": 181.086,
                },
                {
                    "mzs": np.array([105.0335, 137.0597], dtype=np.float32),
                    "intensities": np.array([0.9, 0.3], dtype=np.float32),
                    "ce_steps": [45.0],
                    "adduct": "[M+H]+",
                    "activation": "CID",
                    "instrument": "timsTOF",
                    "timstof": True,
                    "precursor_mz": 181.086,
                },
                {
                    "mzs": np.array([105.0335, 121.0284], dtype=np.float32),
                    "intensities": np.array([0.6, 1.0], dtype=np.float32),
                    "ce_steps": [-1.0],
                    "adduct": "[M+H]+",
                    "activation": "EAD",
                    "instrument": "QTOF",
                    "timstof": False,
                    "precursor_mz": 181.086,
                },
            ]
            raw_s, z_s = predictor.score_smiles_against_queries(smis, test_queries)
            assert np.all(np.isfinite(raw_s)) and np.all(np.isfinite(z_s))
            raw_m, z_m = predictor.score_smiles_against_queries(
                smis,
                [
                    {
                        **test_queries[0],
                        "ce_steps": [-1.0],
                    }
                ],
            )
            assert np.all(np.isfinite(raw_m)) and np.all(np.isfinite(z_m))
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    CliApp.run(ExportSpecFluxCLI)

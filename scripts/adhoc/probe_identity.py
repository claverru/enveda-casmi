import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import batch_to
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

POSITIVE = np.array([name.endswith("+") for name in ADDUCTS] + [True])
RELATIONS = ("same adduct", "other adduct, same polarity", "opposite polarity")


class IdentityCLI(CLISettings):
    model_config = describe(
        "Same-molecule identity among the fold-0 validation spectra of a finished "
        "encoder-only screen: every spectrum's embedding (the identity head when the "
        "model has one, else the normalised memory query) is ranked against every "
        "other validation spectrum; hit@1 when the nearest is a sibling (same structure), by the "
        "sibling's relation (same adduct, other adduct of the same polarity, opposite "
        "polarity: the query's best sibling of that relation against its best "
        "non-sibling). Writes summary.json"
    )

    run: Path = Field(description="Run folder of the screen")
    output: Path = Field(description="Folder to write")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: IdentityCLI) -> None:
    config = load_config(cli.run / "config.yaml")
    resolved = config.model_dump(mode="json")
    resolved["paths"]["encoder_weights"] = None
    resolved["paths"]["decoder_weights"] = None
    module = MoleculeModule(resolved)
    state = torch.load(
        cli.run / "fold-0" / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    loaded = module.load_state_dict(state, strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(f"checkpoint mismatch: {loaded}")
    device = torch.device("cuda")
    module = module.to(device).eval()
    encoder = module.model.encoder
    head = getattr(encoder, "identity", None)
    data = MoleculeDataModule(module.config, 0)
    data.setup("validate")
    vectors, molecules, adducts = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in tqdm(data.val_dataloader(), desc="embedding"):
            batch.pop("rank", None)
            batch = batch_to(batch, device)
            _, _, _, precursor = encoder.backbone_tokens(batch)
            embedded = head(precursor.float()) if head is not None else precursor
            vectors.append(F.normalize(embedded.float(), dim=-1).cpu())
            molecules.append(batch["spectrum_structures"].cpu())
            adducts.append(batch["adducts"].cpu())
    vectors = torch.cat(vectors).to(device)
    molecules = torch.cat(molecules).to(device)
    adducts = torch.cat(adducts).numpy()
    positive = torch.from_numpy(POSITIVE[adducts]).to(device)
    adduct_ids = torch.from_numpy(adducts).to(device)
    found = {name: [] for name in RELATIONS}
    for start in tqdm(range(0, len(vectors), 1024), desc="ranking"):
        rows = torch.arange(start, min(start + 1024, len(vectors)), device=device)
        scores = vectors[rows] @ vectors.T
        scores[torch.arange(len(rows)), rows] = -2.0
        siblings = molecules[rows].unsqueeze(1) == molecules.unsqueeze(0)
        siblings[torch.arange(len(rows)), rows] = False
        others = scores.masked_fill(siblings, -2.0).amax(dim=1)
        same_adduct = adduct_ids[rows].unsqueeze(1) == adduct_ids.unsqueeze(0)
        same_polarity = positive[rows].unsqueeze(1) == positive.unsqueeze(0)
        for name, relation in zip(
            RELATIONS,
            (same_adduct, same_polarity & ~same_adduct, ~same_polarity),
            strict=True,
        ):
            held = siblings & relation
            has = held.any(dim=1)
            best = scores.masked_fill(~held, -2.0).amax(dim=1)
            found[name].append((best > others)[has].float().cpu())
    summary = {
        name: {
            "queries": int(torch.cat(values).numel()),
            "hit_at_1": float(torch.cat(values).mean()),
        }
        for name, values in found.items()
    }
    summary["head"] = "identity" if head is not None else "memory query"
    cli.output.mkdir(parents=True, exist_ok=True)
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        pl.DataFrame([{"relation": k, **v} for k, v in summary.items() if k != "head"])
    )


if __name__ == "__main__":
    CliApp.run(IdentityCLI)

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import FINGERPRINTS

FOLDS = 5
STEPS = 300
LEARNING_RATE = 0.05
DECAY = 1e-4
CLIP = 9.0
CHUNK = 20_000
ADDUCTS = 13


class FusionCLI(CLISettings):
    model_config = describe(
        "I1, CPU: a learned per-bit fusion of the encoder's bits, MIST and the kNN "
        "prior, its weights conditioned on adduct, best-neighbour cosine and training "
        "bit frequency, fitted with 5-fold cross-validation over structures on the "
        "fold-0 validation outputs, against the fixed .5 blend; out-of-fold BCE, "
        "R-precision, recall, precision and Tanimoto at .5, all and novel; then the "
        "conditioned fusion refitted on all molecules (weights.npz) for a kernel"
    )

    config: Path = Field(description="Resolved config.yaml of the candidate tables")
    inputs: Path = Field(description="npz from export_fusion_inputs")
    mist: Path = Field(description="npz from joint_validation_mist")
    tables: Path = Field(description="Candidate tables parquet with the novel flag")
    output: Path = Field(description="Directory for the report and fused probabilities")

    def cli_cmd(self) -> None:
        run(self)


def fingerprints(config, structures: np.ndarray) -> np.ndarray:
    packed = np.load(config.structures_dir / FINGERPRINTS, mmap_mode="r")
    unpacked = np.unpackbits(np.asarray(packed[structures]), axis=1)
    return unpacked[:, : config.fingerprint.bits].astype(np.float32)


def bit_frequency(config, structures: np.ndarray) -> np.ndarray:
    total = np.zeros(config.fingerprint.bits)
    for start in range(0, len(structures), CHUNK):
        total += fingerprints(config, structures[start : start + CHUNK]).sum(axis=0)
    return total / len(structures)


def logit(values: np.ndarray) -> torch.Tensor:
    values = torch.from_numpy(np.clip(values.astype(np.float32), 1e-6, 1 - 1e-6))
    return torch.logit(values).clamp(-CLIP, CLIP)


class Fusion(torch.nn.Module):
    def __init__(self, sources: int, molecule_width: int, free: bool, bits: int):
        super().__init__()
        terms = sources + 1
        self.base = torch.nn.Parameter(torch.zeros(terms))
        with torch.no_grad():
            self.base[:2] = 0.5
        self.molecule = torch.nn.Linear(molecule_width, terms, bias=False)
        self.bit = torch.nn.Linear(1, terms, bias=False)
        torch.nn.init.zeros_(self.molecule.weight)
        torch.nn.init.zeros_(self.bit.weight)
        self.free = torch.nn.Parameter(torch.zeros(bits, terms)) if free else None

    def forward(self, x, molecule, bit):
        weights = self.base + self.molecule(molecule).unsqueeze(1) + self.bit(bit)
        if self.free is not None:
            weights = weights + self.free
        return (weights[..., :-1] * x).sum(-1) + weights[..., -1]


def fit(x, molecule, bit, truth, free: bool) -> Fusion:
    model = Fusion(x.shape[-1], molecule.shape[-1], free, x.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(STEPS):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(x, molecule, bit), truth
        )
        penalty = sum((p**2).sum() for n, p in model.named_parameters() if n != "base")
        (loss + DECAY * penalty).backward()
        optimiser.step()
    return model


def scores(probabilities: np.ndarray, truth: np.ndarray) -> dict:
    eps = 1e-6
    p = np.clip(probabilities, eps, 1 - eps)
    bce = -(truth * np.log(p) + (1 - truth) * np.log(1 - p)).mean()
    on = probabilities > 0.5
    hits = (on & (truth > 0)).sum(1)
    counts = truth.sum(1)
    order = np.argsort(-probabilities, axis=1)
    ranked = np.take_along_axis(truth, order, axis=1)
    rprecision = np.array(
        [ranked[i, : int(c)].mean() if c else 0.0 for i, c in enumerate(counts)]
    )
    union = (on | (truth > 0)).sum(1)
    return {
        "bce": round(float(bce), 5),
        "r_precision": round(float(rprecision.mean()), 4),
        "recall": round(float((hits / np.maximum(counts, 1)).mean()), 4),
        "precision": round(float((hits / np.maximum(on.sum(1), 1)).mean()), 4),
        "tanimoto": round(float((hits / np.maximum(union, 1)).mean()), 4),
    }


def run(cli: FusionCLI) -> None:
    from enveda_casmi.training.lightning import fold_rows

    torch.set_num_threads(4)
    torch.manual_seed(0)
    config = load_config(cli.config)
    inputs = np.load(cli.inputs)
    mist = np.load(cli.mist)
    places = {key: index for index, key in enumerate(mist["keys"].tolist())}
    rows = np.array([places[key] for key in inputs["key"].tolist()])
    s = mist["mist"][rows]
    e = 1 / (1 + np.exp(-inputs["final"].astype(np.float32)))
    p = inputs["prior"].astype(np.float32)
    h = inputs["head"].astype(np.float32)
    structures = inputs["structure"]
    truth = fingerprints(config, structures)
    train, _, _ = fold_rows(config, 0)
    frequency = bit_frequency(config, train["structure"].unique().sort().to_numpy())
    novel_table = pl.read_parquet(
        cli.tables, columns=["structure", "library", "novel"]
    ).unique(["structure", "library"])
    frame = pl.DataFrame({"structure": structures, "library": inputs["library"]}).join(
        novel_table, on=["structure", "library"], how="left", maintain_order="left"
    )
    novel = frame["novel"].fill_null(False).to_numpy()
    x = torch.stack(
        [logit(e), logit(s), logit(p), torch.from_numpy(h).clamp(-CLIP, CLIP)], dim=-1
    )
    adducts = torch.nn.functional.one_hot(
        torch.from_numpy(inputs["adduct"]).long(), ADDUCTS
    ).float()
    molecule = torch.cat(
        [adducts, torch.from_numpy(inputs["sim"]).float().unsqueeze(1)], dim=1
    )
    bit = torch.from_numpy(np.log(frequency + 1e-5)).float().unsqueeze(1)
    bit = (bit - bit.mean()) / bit.std()
    target = torch.from_numpy(truth)
    unique = np.unique(structures)
    folds = np.random.default_rng(0).permutation(len(unique)) % FOLDS
    fold_of = dict(zip(unique.tolist(), folds.tolist()))
    assigned = np.array([fold_of[value] for value in structures.tolist()])
    fused = {
        "conditioned": np.zeros_like(truth),
        "conditioned+free": np.zeros_like(truth),
    }
    weights = {}
    for fold in range(FOLDS):
        train_mask = torch.from_numpy(assigned != fold)
        test_mask = assigned == fold
        for name, free in (("conditioned", False), ("conditioned+free", True)):
            model = fit(
                x[train_mask], molecule[train_mask], bit, target[train_mask], free
            )
            with torch.no_grad():
                out = model(
                    x[torch.from_numpy(test_mask)],
                    molecule[torch.from_numpy(test_mask)],
                    bit,
                ).sigmoid()
            fused[name][test_mask] = out.numpy()
            if fold == 0:
                weights[name] = [round(v, 3) for v in model.base.tolist()]
        print(f"fold {fold} done", flush=True)
    arms = {
        "encoder": e,
        "mist": s,
        "prior": p,
        "blend .5": 0.5 * e + 0.5 * s,
        **fused,
    }
    report = {"base weights (encoder, mist, prior, head, bias), fold 0": weights}
    for subset, mask in (("all", np.ones(len(novel), bool)), ("novel", novel)):
        report[subset] = {
            "molecules": int(mask.sum()),
            **{
                name: scores(values[mask], truth[mask]) for name, values in arms.items()
            },
        }
    final = fit(x, molecule, bit, target, False)
    cli.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        cli.output / "weights.npz",
        base=final.base.detach().numpy(),
        molecule=final.molecule.weight.detach().numpy(),
        bit=final.bit.weight.detach().numpy(),
        bit_feature=bit.squeeze(1).numpy(),
        clip=np.array(CLIP),
        adducts=np.array(ADDUCTS),
    )
    report["base weights, all molecules"] = [round(v, 3) for v in final.base.tolist()]
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    np.savez(
        cli.output / "fused.npz",
        key=inputs["key"],
        structure=structures,
        library=inputs["library"],
        **{
            name.replace("+", "_"): values.astype(np.float16)
            for name, values in fused.items()
        },
    )
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(FusionCLI)

import json
from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.store import ENERGIES, PREDICTED_EACH
from enveda_casmi.evaluation.glacier_ood import (
    E180,
    E180_MOLECULES,
    PACK,
    PREPARED,
    SEED,
    GlacierOODEvaluator,
)
from enveda_casmi.glacier.training import ConditionedGlacier, load_finetuned
from enveda_casmi.training.splits import fold_roles

EXPORT = ".pt"


class ReadCLI(CLISettings):
    model_config = describe(
        "GLACIER forward-model OOD read of one checkpoint (evaluation/glacier_ood.py): "
        "on each molecule outside MassSpecGym training, the truth's reciprocal rank "
        "among the truth plus its top 24 same-formula class-2 candidates by bernoulli "
        "(--pack; molecules without one are left out, <suite>_list is the mean list "
        "size), by entropy similarity summed over its measured conditions of the store "
        "representation (by default the 16 strongest peaks at 20 and 40 eV; --peaks, "
        "--energies and --power change it), and the truth's share of "
        "query intensity explained within .01 Da. Suites: reframe_timstof (bench-ext), "
        "ext_np (bench-multims2, massbank-2026-np, casmi2022), e180_timstof (a seeded "
        "[M+H]+ / [M-H]- stratified sample of e180-replay); ood/glacier_score = .45, "
        ".35, .20 of their MRRs; per adduct group MRR; the same under ood/strict/ on "
        "molecules whose key matches no metric or raw key of a labelled structure that "
        "glacier-v14 trained on (outside its held-out record) or that has the role "
        "table's training role in the fold. "
        "--ead adds the bench-ead confirmation read. Writes the JSON to --output"
    )

    checkpoint: Path | None = Field(
        default=None,
        description="glacier.pt export, or a Lightning checkpoint read with --released; "
        "omit to read the released weights",
    )
    released: Path = Field(
        default=Path(
            "outputs/experiments/forward-models/weights/glacier-msg/best.ckpt"
        ),
        description="Released GLACIER best.ckpt (architecture of Lightning checkpoints)",
    )
    output: Path = Field(description="JSON file to write")
    pack: str = Field(default=PACK, description="Candidate pack of every set")
    prepared_root: Path = Field(default=PREPARED, description="Folder of bench-*")
    e180_root: Path = Field(default=E180, description="e180-replay ranker set")
    config: Path = Field(
        default=Path("configs/baseline.yaml"),
        description="Experiment YAML file (role table)",
    )
    fold: int = Field(
        default=0, ge=0, description="Role-table fold whose training rows were seen"
    )
    e180_molecules: int = Field(
        default=E180_MOLECULES, description="e180-replay molecules sampled"
    )
    seed: int = Field(default=SEED, description="e180-replay sampling seed")
    ead: bool = Field(default=False, description="Also read bench-ead")
    batch: int = Field(default=256, description="Prediction batch")
    workers: int = Field(default=8, description="Featurisation workers")
    peaks: int = Field(
        default=PREDICTED_EACH, description="Strongest predicted peaks kept per energy"
    )
    energies: list[float] = Field(
        default=list(ENERGIES), description="Collision energies predicted per pair"
    )
    power: float = Field(
        default=1.0,
        description="Exponent applied to the kept predicted heights (0.5 reads a "
        "linear-trained model in square-root space)",
    )

    def cli_cmd(self) -> None:
        device = torch.device("cuda")
        if self.checkpoint is not None and self.checkpoint.suffix == EXPORT:
            model = ConditionedGlacier.load(self.checkpoint, device)
        else:
            model = load_finetuned(self.checkpoint, self.released, device)
        evaluator = GlacierOODEvaluator(
            fold_roles(load_config(self.config), self.fold),
            self.pack,
            self.prepared_root,
            self.e180_root,
            e180_molecules=self.e180_molecules,
            seed=self.seed,
            batch=self.batch,
            workers=self.workers,
            peaks=self.peaks,
            energies=tuple(self.energies),
            power=self.power,
        )
        found = {"checkpoint": str(self.checkpoint)} | evaluator.evaluate(model, device)
        if self.ead:
            found |= evaluator.evaluate_ead(model, device)
        text = json.dumps(found, indent=2)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(text)
        print(text, flush=True)


if __name__ == "__main__":
    CliApp.run(ReadCLI)

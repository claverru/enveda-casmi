from pathlib import Path

import numpy as np
import polars as pl
import torch
from enveda_casmi.modeling.ranker import RANKED, CandidateRanker, on_bits
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import batch_to
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.inference.ranking import FEATURES
from enveda_casmi.training.lightning import NATURAL_PRODUCT_LIBRARY
from scripts.tools.fit_candidate_scorer import fit, network_scores, row_weights

GUESSES = 25
MOLECULES = 16
EPOCHS = 5
RATE = 2e-4
HOLDOUT_FOLDS = 5
RANKER = "ranker.pt"


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Stage 4: train the candidate ranker head on top of a frozen "
            "stage-3 checkpoint, from candidate tables of molecules that checkpoint held "
            "out (probe_candidate_tables.py tables.parquet and bits.parquet). A linear "
            "scorer fitted on the training molecules picks each row's top 96; the head "
            "(two decoder layers started from the bit detector, reading each candidate's "
            "on-bit tokens against the molecule's spectrum tokens, plus a wide linear part "
            "and a none logit) re-ranks them with the listwise loss. One fifth of the "
            "structures, and every enveda-np-examples molecule (the timsTOF set's natural "
            "products), are kept for validation: MRR@25 per class, weighted and board-like, "
            "head against the linear scorer on the same rows; writes ranker.pt and "
            "summary.md. Needs the stage-4 code copy on PYTHONPATH"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(
        description="Stage-3 checkpoint that held out the molecules"
    )
    tables: Path = Field(description="Run folder with tables.parquet and bits.parquet")


def ranked_rows(frame: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    return (
        frame.with_columns(linear=pl.Series(scores))
        .with_columns(
            place=pl.col("linear").rank("ordinal", descending=True).over("row")
        )
        .sort("row", "place")
    )


def reciprocal(order_truth: list[bool]) -> float:
    for position, truth in enumerate(order_truth[:GUESSES], start=1):
        if truth:
            return 1 / position
    return 0.0


class Rows:
    def __init__(self, frame: pl.DataFrame, bits: dict, groups: dict):
        self.rows = []
        for (row,), part in frame.group_by("row", maintain_order=True):
            first = part.row(0, named=True)
            top = part.head(RANKED)
            self.rows.append(
                {
                    "row": row,
                    "group": groups[(first["structure"], first["library"])],
                    "features": torch.from_numpy(
                        top.select(FEATURES).to_numpy().astype(np.float32)
                    ),
                    "bits": [
                        bits[(first["structure"], first["library"], key)]
                        for key in top["key"].to_list()
                    ],
                    "truth": top["truth"].to_list(),
                    "rest": part["truth"].to_list()[RANKED:],
                }
            )


def molecule_tokens(module, dataset, groups, device):
    batch = dataset.collate([dataset[group] for group in groups])
    batch = batch_to(batch, device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        tokens = module.model.encoder(batch)
    return (
        tokens.spectrum.values,
        tokens.spectrum.padding,
        tokens.logits.float().sigmoid(),
    )


def scores_of(ranker, module, dataset, rows, device):
    groups = sorted({item["group"] for item in rows})
    index = {group: position for position, group in enumerate(groups)}
    values, padding, probabilities = molecule_tokens(module, dataset, groups, device)
    owners = torch.cat(
        [
            torch.full((len(item["truth"]),), index[item["group"]], dtype=torch.long)
            for item in rows
        ]
    ).to(device)
    bits = on_bits([values for item in rows for values in item["bits"]]).to(device)
    features = torch.cat([item["features"] for item in rows]).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        scores = ranker(
            module.model.encoder.predictor,
            bits,
            probabilities[owners],
            values[owners],
            padding[owners],
            features,
        )
    return scores.split([len(item["truth"]) for item in rows])


def listwise(ranker, scores, rows, weights):
    losses = []
    for score, item in zip(scores, rows, strict=True):
        with_none = torch.cat([score, ranker.none.reshape(1)])
        target = item["truth"].index(True) if True in item["truth"] else len(score)
        losses.append(torch.logsumexp(with_none, 0) - with_none[target])
    stacked = torch.stack(losses)
    weight = torch.tensor(
        [weights[item["row"]] for item in rows], device=stacked.device
    )
    return (stacked * weight).sum() / weight.sum()


def evaluate(ranker, module, dataset, rows, per_row, device) -> pl.DataFrame:
    found = []
    with torch.no_grad():
        for start in range(0, len(rows), 4 * MOLECULES):
            part = rows[start : start + 4 * MOLECULES]
            for score, item in zip(
                scores_of(ranker, module, dataset, part, device), part, strict=True
            ):
                order = np.argsort(-score.float().cpu().numpy(), kind="stable")
                head = [item["truth"][index] for index in order]
                found.append(
                    (
                        item["row"],
                        reciprocal(head + item["rest"]),
                        reciprocal(item["truth"] + item["rest"]),
                    )
                )
    frame = pl.DataFrame(found, schema=["row", "head", "linear"], orient="row").join(
        per_row, on="row"
    )
    return frame


def summary(frame: pl.DataFrame, column: str) -> list[float]:
    means = [frame.filter(pl.col("class") == name)[column].mean() for name in CLASSES]
    return [*means, float(np.dot(CLASS_PRIOR, means)), board_like_mrr(frame, column)]


def main() -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    torch.manual_seed(config.seed)
    device = torch.device("cuda")
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    module.model.encoder.memory.load_structures(config.structures_dir)
    same.cached_banks(
        module.model.encoder, data.bank_set, args.checkpoint, config.paths.output_root
    )
    dataset = data.validation_set
    groups = {
        (int(structure), library): group
        for group, (structure, library) in enumerate(
            zip(dataset.group_structures, dataset.group_libraries, strict=True)
        )
    }
    frame = pl.read_parquet(args.tables / "tables.parquet").sort("row")
    table = pl.read_parquet(args.tables / "bits.parquet")
    bits = {
        (structure, library, key): values.to_numpy()
        for structure, library, key, values in zip(
            table["structure"].to_list(),
            table["library"].to_list(),
            table["key"].to_list(),
            table["bits"],
            strict=True,
        )
    }
    del table
    held = (
        (frame["structure"].hash(config.seed) % HOLDOUT_FOLDS == 0)
        | (frame["library"] == NATURAL_PRODUCT_LIBRARY)
    ).to_numpy()
    training, validation = frame.filter(~pl.Series(held)), frame.filter(pl.Series(held))
    inputs = training.select(FEATURES).to_numpy().astype(np.float64)
    mean, scale = inputs.mean(0), inputs.std(0) + 1e-9
    linear = fit(
        (inputs - mean) / scale,
        training["row"].to_numpy(),
        training["truth"].to_numpy().astype(np.float64),
        row_weights(training, CLASS_PRIOR),
    )

    def ranked(part):
        values = part.select(FEATURES).to_numpy().astype(np.float64)
        return ranked_rows(part, network_scores(linear, (values - mean) / scale))

    train_rows = Rows(ranked(training), bits, groups).rows
    validation_rows = Rows(ranked(validation), bits, groups).rows
    per_row = validation.group_by("row").agg(
        pl.col("class", "novel", "documented").first()
    )
    weights = dict(
        zip(
            training.group_by("row", maintain_order=True)
            .agg(pl.len())["row"]
            .to_list(),
            row_weights(training, CLASS_PRIOR).tolist(),
            strict=True,
        )
    )
    predictor = module.model.encoder.predictor
    ranker = CandidateRanker(config.model.dim, config.model.heads, len(FEATURES))
    ranker.mean.copy_(torch.from_numpy(mean).float())
    ranker.scale.copy_(torch.from_numpy(scale).float())
    ranker.start_from(predictor, linear.weight.detach()[0].float())
    ranker.to(device)
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=RATE, weight_decay=0.01)
    lines = [
        "# Stage-4 ranker",
        "",
        (
            f"checkpoint {args.checkpoint}; tables {args.tables}; training rows "
            f"{len(train_rows)}, validation rows {len(validation_rows)}; top {RANKED} "
            "by a linear scorer fitted on the training rows"
        ),
        "",
        "| Epoch | ranker | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |",
        "|---|---|---|---|---|---|---|",
    ]
    base = evaluate(ranker, module, dataset, validation_rows, per_row, device)
    lines.append(
        "| — | linear | "
        + " | ".join(f"{v:.3f}" for v in summary(base, "linear"))
        + " |"
    )
    lines.append(
        "| 0 | head at start | "
        + " | ".join(f"{v:.3f}" for v in summary(base, "head"))
        + " |"
    )
    print("\n".join(lines[-2:]), flush=True)
    for epoch in range(1, EPOCHS + 1):
        ranker.train()
        order = np.random.default_rng(config.seed + epoch).permutation(len(train_rows))
        for start in tqdm(range(0, len(order), MOLECULES), desc=f"epoch {epoch}"):
            part = [train_rows[index] for index in order[start : start + MOLECULES]]
            loss = listwise(
                ranker, scores_of(ranker, module, dataset, part, device), part, weights
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ranker.parameters(), 1.0)
            optimizer.step()
        ranker.eval()
        result = evaluate(ranker, module, dataset, validation_rows, per_row, device)
        lines.append(
            f"| {epoch} | head | "
            + " | ".join(f"{v:.3f}" for v in summary(result, "head"))
            + " |"
        )
        print(lines[-1], flush=True)
    torch.save(
        {
            "state": {key: value.cpu() for key, value in ranker.state_dict().items()},
            "linear": {
                "mean": mean.tolist(),
                "scale": scale.tolist(),
                "weights": linear.weight.detach()[0].tolist(),
            },
            "ranked": RANKED,
            "features": list(FEATURES),
        },
        run_dir / RANKER,
    )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

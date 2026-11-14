import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc.build_comparator_tokens import FLAG, SUMMARY
from scripts.adhoc.probe_fragment_tokens import TOKENS

HELD = 512
HEADS = 4
LAYERS = 2
DROPOUT = 0.1
DECAY = 0.01
SCORE_BATCH = 4096
FOLDS = 5
PENALTY = 1e-3
NOVEL = 0.7
STATISTICS = len(SUMMARY) - 1
SCALE_FLOOR = 0.05


class ComparatorCLI(CLISettings):
    model_config = describe(
        "Bet 2 of the forward-model bets, step 4 of 4, project environment, GPU: "
        "trains the learned spectrum comparator, the fragment scorer's form (two "
        "transformer layers, width 128, listwise softmax over a training molecule's "
        "truth and mined isomers, the last 512 molecules of a seeded permutation "
        "held out as a check) over the tokens of build_comparator_tokens.py: 128 "
        "measured peak tokens with their matches to the candidate's GLACIER spectra "
        "and 64 strongest-predicted-peak tokens, the five match statistics and the "
        "covered share added to the candidate token. Training lists keep the "
        "covered candidates of molecules whose truth is covered. Scores every "
        "--validation folder and writes, per folder, scores.parquet (the learned "
        "evidence), entropy.parquet (entropy similarity alone) and linear.parquet "
        "(listwise linear over the five statistics fitted on the training lists), "
        "uncovered candidates null, for probe_fragment_scorer_gate.py. For folders "
        "built from probe_forward_model_export.py (truth at slot 0) prints the "
        "isomer reciprocal rank among covered candidates of the learned score, "
        "entropy alone, the training-fitted linear and the 5-fold cross-fitted "
        "linear of the kill test, by novelty and MassSpecGym training membership. "
        "Writes report.json and scorer.pt under --output"
    )

    training: Path = Field(description="Token folder of the training molecules")
    validation: tuple[Path, ...] = Field(description="Token folders to score")
    output: Path = Field(description="Directory to write")
    epochs: int = Field(default=10, description="Training epochs")
    batch: int = Field(default=64, description="Molecules per step")
    width: int = Field(default=128, description="Token width")
    rate: float = Field(default=3e-4, description="Peak learning rate")
    seed: int = Field(default=20261101, description="Random seed")

    def cli_cmd(self) -> None:
        run(self)


class ComparatorScorer(torch.nn.Module):
    def __init__(self, inputs: int, summary: int, width: int):
        super().__init__()
        self.embed = torch.nn.Linear(inputs, width)
        self.candidate = torch.nn.Parameter(torch.zeros(width))
        self.summary = torch.nn.Linear(summary, width)
        layer = torch.nn.TransformerEncoderLayer(
            width,
            HEADS,
            2 * width,
            DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.reader = torch.nn.TransformerEncoder(
            layer, LAYERS, enable_nested_tensor=False
        )
        self.norm = torch.nn.LayerNorm(width)
        self.readout = torch.nn.Linear(width, 1)

    def forward(self, tokens, mask, summary) -> torch.Tensor:
        embedded = self.embed(tokens)
        first = (self.candidate + self.summary(summary)).unsqueeze(1)
        padded = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        read = self.reader(
            torch.cat([first.to(embedded.dtype), embedded], dim=1),
            src_key_padding_mask=padded,
        )
        with torch.autocast(read.device.type, enabled=False):
            return self.readout(self.norm(read[:, 0].float())).squeeze(1)


class Tokens:
    def __init__(self, directory: Path, device: torch.device):
        manifest = json.loads((directory / "manifest.json").read_text())
        queries = Path(manifest["queries"])
        self.name = directory.name
        self.molecules = pl.read_parquet(queries / "molecules.parquet")
        self.index = pl.read_parquet(queries / "index.parquet")
        peaks = torch.from_numpy(np.load(queries / "peaks.npy"))
        self.candidates = np.load(directory / "candidates.npy", mmap_mode="r")
        extra = self.candidates.shape[1] - TOKENS
        self.peaks = torch.nn.functional.pad(peaks, (0, 0, 0, extra)).to(device)
        self.mask = torch.from_numpy(np.load(queries / "mask.npy")).to(device)
        self.summary = np.load(directory / "statistics.npy")
        self.covered = self.summary[:, -1] > 0
        self.owners = torch.from_numpy(self.index["molecule"].to_numpy()).to(device)
        self.starts = self.molecules["start"].to_numpy()
        self.ends = self.molecules["end"].to_numpy()
        self.device = device

    def inputs(self, rows: np.ndarray, mean: np.ndarray, scale: np.ndarray):
        unique, inverse = np.unique(rows, return_inverse=True)
        values = torch.from_numpy(np.asarray(self.candidates[unique])[inverse])
        values = values.to(self.device)
        owners = self.owners[torch.from_numpy(rows).to(self.device)]
        tokens = torch.cat([self.peaks[owners], values], dim=-1).float()
        mask = torch.cat([self.mask[owners], values[:, TOKENS:, FLAG] > 0], dim=1)
        summary = torch.from_numpy((self.summary[rows] - mean) / scale).float()
        return tokens, mask, summary.to(self.device)

    def lists(self, truth_first: bool) -> list[np.ndarray]:
        found = []
        for start, end in zip(self.starts, self.ends, strict=True):
            rows = np.arange(start, end)
            rows = rows[self.covered[start:end]]
            if truth_first and (not len(rows) or rows[0] != start):
                found.append(np.zeros(0, dtype=np.int64))
                continue
            found.append(rows)
        return found


def padded(lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    width = max(len(item) for item in lists)
    rows = np.zeros((len(lists), width), dtype=np.int64)
    valid = np.zeros((len(lists), width), dtype=bool)
    for place, item in enumerate(lists):
        rows[place, : len(item)] = item
        valid[place, : len(item)] = True
    rows[~valid] = rows[:, :1].repeat(width, axis=1)[~valid]
    return rows, valid


def fit_linear(values: np.ndarray, valid: np.ndarray):
    stacked = values[valid]
    mean, scale = stacked.mean(axis=0), stacked.std(axis=0) + 1e-9
    inputs = torch.from_numpy((values - mean) / scale).double()
    keep = torch.from_numpy(valid)
    weights = torch.zeros(values.shape[-1], dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [weights], max_iter=500, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        scores = (inputs @ weights).masked_fill(~keep, -torch.inf)
        loss = -scores.log_softmax(dim=1)[:, 0].mean() + PENALTY * (weights**2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return mean, scale, weights.detach().numpy()


def linear_scores(values: np.ndarray, fitted) -> np.ndarray:
    mean, scale, weights = fitted
    return ((values - mean) / scale) @ weights


def reciprocal(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    above = (scores[:, 1:] >= scores[:, :1]) & valid[:, 1:]
    return 1.0 / (1 + above.sum(axis=1))


def network_scores(network, tokens: Tokens, mean, scale) -> np.ndarray:
    network.eval()
    found = []
    total = len(tokens.index)
    with torch.inference_mode():
        for start in tqdm(range(0, total, SCORE_BATCH), desc=f"scoring {tokens.name}"):
            rows = np.arange(start, min(start + SCORE_BATCH, total))
            inputs = tokens.inputs(rows, mean, scale)
            with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
                found.append(network(*inputs).float().cpu().numpy())
    return np.concatenate(found)


def trained(cli: ComparatorCLI, source: Tokens, device: torch.device):
    lists = [item for item in source.lists(truth_first=True) if len(item) >= 2]
    rows, valid = padded(lists)
    statistics = source.summary[rows]
    mean = source.summary[rows[valid]].mean(axis=0)
    scale = np.maximum(source.summary[rows[valid]].std(axis=0), SCALE_FLOOR)
    linear = fit_linear(statistics[..., :STATISTICS], valid)
    count = len(lists)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(cli.seed))
    held, fitted = order[:HELD].numpy(), order[HELD:].numpy()
    inputs = source.peaks.shape[-1] + source.candidates.shape[-1]
    network = ComparatorScorer(inputs, len(SUMMARY), cli.width).to(device)
    optimiser = torch.optim.AdamW(network.parameters(), lr=cli.rate, weight_decay=DECAY)
    steps = cli.epochs * (len(fitted) // cli.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, cli.rate, total_steps=steps, pct_start=0.05
    )

    def listwise(molecules: np.ndarray) -> torch.Tensor:
        chosen, keep = rows[molecules], valid[molecules]
        inputs = source.inputs(chosen.ravel(), mean, scale)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            scores = network(*inputs)
        scores = scores.float().view(chosen.shape)
        return scores.masked_fill(~torch.from_numpy(keep).to(device), -torch.inf)

    history = []
    generator = np.random.default_rng(cli.seed)
    for epoch in range(cli.epochs):
        network.train()
        shuffled = fitted[generator.permutation(len(fitted))]
        total = 0.0
        batches = range(0, len(shuffled) - cli.batch + 1, cli.batch)
        for start in tqdm(batches, desc=f"epoch {epoch}"):
            scores = listwise(shuffled[start : start + cli.batch])
            loss = -scores.log_softmax(dim=1)[:, 0].mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            total += float(loss.detach())
        network.eval()
        with torch.inference_mode():
            scores = torch.cat(
                [
                    listwise(held[start : start + cli.batch])
                    for start in range(0, HELD, cli.batch)
                ]
            )
        held_rr = reciprocal(scores.cpu().numpy(), valid[held])
        history.append(
            {
                "epoch": epoch,
                "loss": total / len(batches),
                "held_loss": float(-scores.log_softmax(dim=1)[:, 0].mean()),
                "held_rr": float(held_rr.mean()),
                "held_linear_rr": float(
                    reciprocal(
                        linear_scores(statistics[held][..., :STATISTICS], linear),
                        valid[held],
                    ).mean()
                ),
                "held_entropy_rr": float(
                    reciprocal(statistics[held][..., 0], valid[held]).mean()
                ),
            }
        )
        print(json.dumps(history[-1]), flush=True)
    return network, history, count, (mean, scale), linear


def isomer_readout(tokens: Tokens, learned: np.ndarray, linear) -> dict:
    lists = tokens.lists(truth_first=True)
    kept = np.array([len(item) >= 2 for item in lists])
    rows, valid = padded([item for item, flag in zip(lists, kept) if flag])
    statistics = tokens.summary[rows][..., :STATISTICS]
    folds = np.random.default_rng(0).permutation(len(rows)) % FOLDS
    crossed = np.zeros(rows.shape)
    for fold in range(FOLDS):
        fitted = fit_linear(statistics[folds != fold], valid[folds != fold])
        crossed[folds == fold] = linear_scores(statistics[folds == fold], fitted)
    frame = tokens.molecules.filter(pl.Series(kept)).with_columns(
        learned=reciprocal(learned[rows], valid),
        entropy=reciprocal(statistics[..., 0], valid),
        linear=reciprocal(linear_scores(statistics, linear), valid),
        crossed=reciprocal(crossed, valid),
    )
    groups = {
        "all": pl.lit(True),
        "novel": pl.col("nearest") < NOVEL,
        "not in MassSpecGym train": ~pl.col("msg_train"),
        "not in MassSpecGym train, novel": ~pl.col("msg_train")
        & (pl.col("nearest") < NOVEL),
    }
    found = {"molecules": len(lists), "read": int(kept.sum())}
    for name, mask in groups.items():
        part = frame.filter(mask)
        if not part.height:
            continue
        entry = {
            "molecules": part.height,
            **{
                column: float(part[column].mean())
                for column in ("entropy", "linear", "crossed", "learned")
            },
        }
        for reference in ("entropy", "linear", "crossed"):
            difference = (part["learned"] - part[reference]).to_numpy()
            entry[f"learned_minus_{reference}"] = [
                float(difference.mean()),
                float(difference.std() / np.sqrt(max(len(difference), 1))),
            ]
        found[name] = entry
    return found


def written(tokens: Tokens, values: np.ndarray, path: Path) -> None:
    names = tokens.molecules.with_row_index("molecule").select(
        pl.col("molecule").cast(pl.Int64), "structure", "library"
    )
    tokens.index.select(pl.col("molecule").cast(pl.Int64), "key").with_columns(
        evidence=pl.Series(np.where(tokens.covered, values, np.nan)).fill_nan(None)
    ).join(names, on="molecule", maintain_order="left").select(
        "structure", "library", "key", "evidence"
    ).write_parquet(path)


def run(cli: ComparatorCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cli.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = Tokens(cli.training, device)
    network, history, molecules, (mean, scale), linear = trained(cli, source, device)
    torch.save(
        {"state_dict": network.state_dict(), "mean": mean, "scale": scale},
        cli.output / "scorer.pt",
    )
    report = {
        "epochs": cli.epochs,
        "batch": cli.batch,
        "width": cli.width,
        "rate": cli.rate,
        "seed": cli.seed,
        "parameters": sum(item.numel() for item in network.parameters()),
        "training_molecules": molecules,
        "training_candidates_covered": float(source.covered.mean()),
        "linear_weights_per_raw_unit": (linear[2] / linear[1]).tolist(),
        "history": history,
    }
    del source
    for directory in cli.validation:
        tokens = Tokens(directory, device)
        learned = network_scores(network, tokens, mean, scale)
        folder = cli.output / tokens.name
        folder.mkdir()
        written(tokens, learned, folder / "scores.parquet")
        written(tokens, tokens.summary[:, 0], folder / "entropy.parquet")
        written(
            tokens,
            linear_scores(tokens.summary[:, :STATISTICS], linear),
            folder / "linear.parquet",
        )
        entry = {"uncovered_candidates": float(1 - tokens.covered.mean())}
        if "nearest" in tokens.molecules.columns:
            entry["isomers"] = isomer_readout(tokens, learned, linear)
        report[tokens.name] = entry
        print(tokens.name, json.dumps(entry, indent=1), flush=True)
    (cli.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    CliApp.run(ComparatorCLI)

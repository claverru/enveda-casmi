import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe

GUESSES = 25
HELD = 512
HEADS = 4
LAYERS = 2
DROPOUT = 0.1
DECAY = 0.01
SCORE_BATCH = 4096
CHANNELS = ("cosine", "explained", "evidence")


class ScorerCLI(CLISettings):
    model_config = describe(
        "Trains the graph-free fragment scorer and reads it on the board class-2 rows: "
        "two transformer layers over a candidate's peak tokens (peak features joined "
        "with the candidate's match features from probe_fragment_tokens.py), listwise "
        "softmax over a training molecule's truth and mined isomers "
        "(mine_isomer_negatives.py), the last 512 training molecules held out for a "
        "check. Scores every candidate of the validation tokens and prints the MRR@25 "
        "of the score alone inside the fingerprint lists of the novel, undocumented "
        "class-2 rows of --tables, beside the cosine and the explained share (ties "
        "against the truth). --blind trains and scores on the match features against "
        "another molecule's peaks, the spectrum-blind control. --scorer loads a "
        "trained scorer instead, and without --tables only the scores are written. Writes scores.parquet, "
        "report.json and scorer.pt under --output"
    )

    training: tuple[Path, ...] = Field(
        default=(),
        description="Token run folders of training molecules, mixed in every batch; "
        "candidate tokens are read from disk per batch",
    )
    scorer: Path | None = Field(
        default=None, description="scorer.pt of an earlier run, instead of training"
    )
    validation: Path = Field(description="Token run folder of validation molecules")
    tables: Path | None = Field(
        default=None, description="tables.parquet of the validation candidates"
    )
    output: Path = Field(description="Folder to write")
    blind: bool = Field(default=False, description="Spectrum-blind control")
    epochs: int = Field(default=10, description="Training epochs")
    batch: int = Field(default=64, description="Molecules per step")
    width: int = Field(default=128, description="Token width")
    rate: float = Field(default=3e-4, description="Peak learning rate")
    seed: int = Field(default=20261101, description="Random seed")

    def cli_cmd(self) -> None:
        run(self)


class FragmentScorer(torch.nn.Module):
    def __init__(self, inputs: int, width: int):
        super().__init__()
        self.embed = torch.nn.Linear(inputs, width)
        self.candidate = torch.nn.Parameter(torch.zeros(width))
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

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embedded = self.embed(tokens)
        first = self.candidate.expand(len(tokens), 1, -1).to(embedded.dtype)
        padded = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        read = self.reader(
            torch.cat([first, embedded], dim=1), src_key_padding_mask=padded
        )
        return self.readout(self.norm(read[:, 0])).squeeze(1)


class Tokens:
    def __init__(self, directory: Path, blind: bool, device: torch.device):
        self.molecules = pl.read_parquet(directory / "molecules.parquet")
        self.index = pl.read_parquet(directory / "index.parquet")
        peaks = np.load(directory / "peaks.npy")
        mask = np.load(directory / "mask.npy")
        if blind:
            decoy = self.molecules["decoy"].to_numpy()
            peaks, mask = peaks[decoy], mask[decoy]
        name = "blind.npy" if blind else "candidates.npy"
        self.peaks = torch.from_numpy(peaks).to(device)
        self.mask = torch.from_numpy(mask).to(device)
        self.matches = np.load(directory / name, mmap_mode="r")
        self.owners = torch.from_numpy(self.index["molecule"].to_numpy()).to(device)
        self.device = device

    def inputs(self, rows: torch.Tensor, matches: torch.Tensor):
        owners = self.owners[rows]
        tokens = torch.cat([self.peaks[owners], matches], dim=-1).float()
        return tokens, self.mask[owners]


def reciprocal(ranks: np.ndarray) -> np.ndarray:
    return np.where(ranks <= GUESSES, 1 / ranks, 0.0)


@torch.inference_mode()
def all_scores(network, tokens: Tokens) -> np.ndarray:
    network.eval()
    found = []
    for start in tqdm(range(0, len(tokens.owners), SCORE_BATCH), desc="scoring"):
        rows = torch.arange(
            start, min(start + SCORE_BATCH, len(tokens.owners)), device=tokens.device
        )
        matches = torch.from_numpy(
            np.asarray(tokens.matches[start : start + SCORE_BATCH])
        ).to(tokens.device)
        inputs = tokens.inputs(rows, matches)
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
            found.append(network(*inputs).float().cpu().numpy())
    return np.concatenate(found)


def board_rows(tables: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(tables)
        .filter(pl.col("class") == "class 2", pl.col("novel"), ~pl.col("documented"))
        .select(
            "row",
            "structure",
            "library",
            "key",
            "truth",
            "in_fingerprint",
            "cosine",
            "explained",
        )
        .collect()
    )


def channel_report(frame: pl.DataFrame) -> dict:
    rows = frame["row"].n_unique()
    listed = frame.filter(pl.col("in_fingerprint") > 0)
    ranked = listed.with_columns(
        pl.col(name).rank("max", descending=True).over("row").alias(f"{name}_rank")
        for name in CHANNELS
    ).filter("truth")
    report = {"rows": rows, "truth_listed": ranked.height}
    for name in CHANNELS:
        ranks = ranked[f"{name}_rank"].to_numpy()
        report[name] = {
            "mrr25": float(reciprocal(ranks).sum() / rows),
            "first": int((ranks == 1).sum()),
            "median_rank": float(np.median(ranks)),
        }
    return report


def trained(cli: ScorerCLI, device: torch.device):
    sources = [Tokens(directory, cli.blind, device) for directory in cli.training]
    starts = [source.molecules["start"].to_numpy() for source in sources]
    sizes = [
        source.molecules["end"].to_numpy() - first
        for source, first in zip(sources, starts, strict=True)
    ]
    width = int(max(part.max() for part in sizes))
    owners = np.concatenate(
        [np.full(len(part), index) for index, part in enumerate(starts)]
    )
    locals_ = np.concatenate([np.arange(len(part)) for part in starts])
    count = len(owners)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(cli.seed))
    held, fitted = order[:HELD].numpy(), order[HELD:].numpy()
    inputs = sources[0].peaks.shape[-1] + sources[0].matches.shape[-1]
    network = FragmentScorer(inputs, cli.width).to(device)
    optimiser = torch.optim.AdamW(network.parameters(), lr=cli.rate, weight_decay=DECAY)
    steps = cli.epochs * (len(fitted) // cli.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, cli.rate, total_steps=steps, pct_start=0.05
    )

    def listwise(molecules: np.ndarray) -> torch.Tensor:
        found = torch.full((len(molecules), width), -torch.inf, device=device)
        for index, source in enumerate(sources):
            places = np.flatnonzero(owners[molecules] == index)
            if not len(places):
                continue
            chosen = locals_[molecules[places]]
            first, size = starts[index][chosen], sizes[index][chosen]
            valid = np.arange(width)[None] < size[:, None]
            rows = np.where(
                valid, first[:, None] + np.arange(width)[None], first[:, None]
            )
            flat = rows.ravel()
            unique, inverse = np.unique(flat, return_inverse=True)
            matches = torch.from_numpy(np.asarray(source.matches[unique])[inverse]).to(
                device
            )
            tokens, mask = source.inputs(torch.from_numpy(flat).to(device), matches)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                scores = network(tokens, mask).float().view(rows.shape)
            found[torch.from_numpy(places).to(device)] = scores.masked_fill(
                ~torch.from_numpy(valid).to(device), -torch.inf
            )
        return found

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
        ranks = (scores >= scores[:, :1]).sum(dim=1).cpu().numpy()
        history.append(
            {
                "epoch": epoch,
                "loss": total / len(batches),
                "held_loss": float(-scores.log_softmax(dim=1)[:, 0].mean()),
                "held_first": float((ranks == 1).mean()),
                "held_mrr25": float(reciprocal(ranks).mean()),
            }
        )
        print(json.dumps(history[-1]), flush=True)
    return network, history, len(fitted)


def run(cli: ScorerCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cli.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation = Tokens(cli.validation, cli.blind, device)
    if cli.scorer is None:
        network, history, molecules = trained(cli, device)
    else:
        inputs = validation.peaks.shape[-1] + validation.matches.shape[-1]
        network = FragmentScorer(inputs, cli.width).to(device)
        network.load_state_dict(torch.load(cli.scorer, map_location=device))
        history, molecules = [], 0
    scores = all_scores(network, validation)
    names = validation.molecules.with_row_index("molecule").select(
        pl.col("molecule").cast(pl.Int64), "structure", "library"
    )
    scored = (
        validation.index.select(pl.col("molecule").cast(pl.Int64), "key")
        .with_columns(evidence=pl.Series(scores))
        .join(names, on="molecule")
        .select("structure", "library", "key", "evidence")
    )
    scored.write_parquet(cli.output / "scores.parquet")
    torch.save(network.state_dict(), cli.output / "scorer.pt")
    if cli.tables is None:
        return
    board = board_rows(cli.tables).join(
        scored.with_columns(pl.col("structure").cast(pl.Int32)),
        on=["structure", "library", "key"],
        how="left",
    )
    missing = int(board["evidence"].is_null().sum())
    board = board.with_columns(pl.col("evidence").fill_null(-1e9))
    report = {
        "blind": cli.blind,
        "epochs": cli.epochs,
        "batch": cli.batch,
        "width": cli.width,
        "rate": cli.rate,
        "seed": cli.seed,
        "parameters": sum(item.numel() for item in network.parameters()),
        "training_molecules": molecules,
        "history": history,
        "board_candidates_without_score": missing,
        "board_class_2": channel_report(board),
    }
    (cli.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["board_class_2"], indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(ScorerCLI)

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from torch import nn
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc import probe_board_split as split
from scripts.adhoc import refit_coconut_class2 as refit

WORK = refit.WORK
BASELINE = "new | old matched"
SEED = 0
NAMES = list(refit.UNION_NAMES)


class ListwiseCLI(CLISettings):
    model_config = describe(
        "Listwise neural ranker (per-candidate MLP, attention pooling over the list, "
        "within-list z-scores and weighted rank fractions of the version 5 union "
        "features) against the version 5 union logit on the open-regime union lists "
        "of the class-2 COCONUT refit: same folds, 80% COCONUT weighting, held-out "
        "molecules and sampled-softmax offsets. Stage profile times an epoch and "
        "picks the epoch count on an inner structure split of fold 0's training rows; "
        "stage run fits 5 folds plus all rows and writes listwise/rows.parquet, "
        "listwise/report.json and listwise/ranker.pt"
    )

    stage: str = Field(description="profile or run")
    epochs: int = Field(default=30, description="Training epochs")
    hidden: int = Field(default=64, description="Hidden width")
    heads: int = Field(default=4, description="Attention-pooling heads")
    rate: float = Field(default=2e-3, description="AdamW learning rate")
    decay: float = Field(default=1e-4, description="AdamW weight decay")
    batch: int = Field(default=200_000, description="Candidates per step")
    limit: int | None = Field(default=None, description="Fitting lists, for profiling")
    threads: int = Field(default=4, description="Torch threads")
    work: Path = Field(default=WORK, description="Class-2 COCONUT refit folder")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        torch.manual_seed(SEED)
        {"profile": profile, "run": run}[self.stage](self)


def union_frame(work: Path, rows: pl.DataFrame) -> pl.DataFrame:
    answers = refit.true_keys(work)
    return (
        pl.read_parquet(
            work / "union-new.parquet",
            columns=["row", "key", "head", "offset", *NAMES],
        )
        .with_columns(pl.col("row").cast(pl.Int64))
        .join(answers, on="row", how="left")
        .join(rows.select("row", "class"), on="row", how="left")
        .with_columns(truth=pl.col("key") == pl.col("answer").fill_null(""))
        .filter(~((pl.col("class") == "class 3") & pl.col("truth") & ~pl.col("head")))
        .drop("answer", "class", "head", "key")
        .sort("row", maintain_order=True)
    )


def segments(values: np.ndarray, owner: np.ndarray, count: int) -> np.ndarray:
    return np.stack(
        [
            np.bincount(owner, weights=values[:, j], minlength=count)
            for j in range(values.shape[1])
        ],
        axis=1,
    )


def list_inputs(frame: pl.DataFrame) -> dict:
    raw = frame.select(NAMES).to_numpy().astype(np.float64)
    offset = frame["offset"].to_numpy().astype(np.float64)
    weight = np.exp(offset)
    lists, owner = np.unique(frame["row"].to_numpy(), return_inverse=True)
    count = len(lists)
    total = np.bincount(owner, weights=weight, minlength=count)
    mean = segments(raw * weight[:, None], owner, count) / total[:, None]
    centred = raw - mean[owner]
    spread = np.sqrt(
        segments(centred**2 * weight[:, None], owner, count) / total[:, None]
    )
    z = np.clip(centred / (spread[owner] + 1e-6), -8, 8)
    fraction = np.empty_like(raw)
    before = np.concatenate([[0.0], np.cumsum(total)[:-1]])
    for j in range(raw.shape[1]):
        order = np.lexsort((-raw[:, j], owner))
        above = np.cumsum(weight[order]) - weight[order] - before[owner[order]]
        fraction[order, j] = above / total[owner[order]]
    size = np.log(total)[owner][:, None]
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    return {
        "raw": raw,
        "context": np.concatenate([z, fraction, size], axis=1),
        "offset": offset,
        "owner": owner,
        "lists": lists,
        "starts": starts,
        "lengths": np.diff(np.r_[starts, len(owner)]),
        "truth": frame["truth"].to_numpy(),
    }


class Ranker(nn.Module):
    def __init__(self, features: int, context: int, hidden: int, heads: int):
        super().__init__()
        self.heads = heads
        self.encode = nn.Sequential(
            nn.Linear(features + context, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.key = nn.Linear(hidden, heads)
        self.value = nn.Linear(hidden, hidden)
        self.score = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.skip = nn.Linear(features, 1, bias=False)
        nn.init.zeros_(self.score[2].weight)
        nn.init.zeros_(self.score[2].bias)
        nn.init.zeros_(self.skip.weight)

    def forward(self, features, context, offset, owner, count):
        hidden = self.encode(torch.cat([features, context], dim=1))
        logits = self.key(hidden) + offset[:, None]
        peak = torch.full((count, self.heads), -1e30).scatter_reduce(
            0, owner[:, None].expand_as(logits), logits.detach(), "amax"
        )
        mass = (logits - peak[owner]).exp()
        total = torch.zeros(count, self.heads).index_add(0, owner, mass)
        alpha = mass / total[owner]
        values = self.value(hidden).view(len(owner), self.heads, -1)
        pooled = torch.zeros(count, *values.shape[1:]).index_add(
            0, owner, alpha[:, :, None] * values
        )
        joined = torch.cat([hidden, pooled.view(count, -1)[owner]], dim=1)
        return self.score(joined).squeeze(1) + self.skip(features).squeeze(1)


class Data:
    def __init__(self, inputs: dict, mean: np.ndarray, scale: np.ndarray):
        self.features = torch.from_numpy(
            np.clip((inputs["raw"] - mean) / scale, -8, 8).astype(np.float32)
        )
        self.context = torch.from_numpy(inputs["context"].astype(np.float32))
        self.offset = torch.from_numpy(inputs["offset"].astype(np.float32))
        self.truth = torch.from_numpy(inputs["truth"])
        self.starts = inputs["starts"]
        self.lengths = inputs["lengths"]

    def batches(self, chosen: np.ndarray, size: int):
        sizes = self.lengths[chosen]
        cuts = np.flatnonzero(np.diff(np.cumsum(sizes) // size)) + 1
        for part in np.split(np.arange(len(chosen)), cuts):
            picked = chosen[part]
            lengths = self.lengths[picked]
            index = np.repeat(
                self.starts[picked] - np.r_[0, np.cumsum(lengths)[:-1]], lengths
            ) + np.arange(lengths.sum())
            owner = np.repeat(np.arange(len(picked)), lengths)
            yield part, torch.from_numpy(index), torch.from_numpy(owner)


def train(
    cli, data: Data, chosen: np.ndarray, weight: np.ndarray, label: str, check=None
):
    generator = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    model = Ranker(data.features.shape[1], data.context.shape[1], cli.hidden, cli.heads)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cli.rate, weight_decay=cli.decay
    )
    steps = cli.epochs * max(1, int(np.ceil(data.lengths[chosen].sum() / cli.batch)))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps + cli.epochs)
    weight = torch.from_numpy(weight.astype(np.float32))
    history = []
    for epoch in tqdm(range(cli.epochs), desc=label, mininterval=10):
        order = generator.permutation(len(chosen))
        model.train()
        for part, index, owner in data.batches(chosen[order], cli.batch):
            count = len(part)
            scores = model(
                data.features[index],
                data.context[index],
                data.offset[index],
                owner,
                count,
            )
            loss = listwise_loss(
                scores, data.offset[index], data.truth[index], owner, count
            )
            row_weight = weight[order[part]]
            loss = (loss * row_weight).sum() / row_weight.sum()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        if check is not None and (epoch + 1) % 5 == 0:
            history.append((epoch + 1, check(model)))
            print(f"{label} epoch {epoch + 1}: {history[-1][1]}", flush=True)
    return model, history


def listwise_loss(scores, offset, truth, owner, count):
    shifted = scores + offset
    peak = torch.full((count,), -1e30).scatter_reduce(
        0, owner, shifted.detach(), "amax"
    )
    total = torch.zeros(count).index_add(0, owner, (shifted - peak[owner]).exp())
    picked = torch.zeros(count).index_add(0, owner, torch.where(truth, scores, 0.0))
    return total.log() + peak - picked


@torch.no_grad()
def predict(model, data: Data, chosen: np.ndarray, size: int) -> np.ndarray:
    model.eval()
    found = np.zeros(len(data.truth), dtype=np.float32)
    for part, index, owner in data.batches(chosen, size):
        found[index.numpy()] = model(
            data.features[index],
            data.context[index],
            data.offset[index],
            owner,
            len(part),
        ).numpy()
    return found


def reciprocal_of(frame: pl.DataFrame, value: np.ndarray, label: str) -> pl.DataFrame:
    return (
        frame.select("row", "truth")
        .with_columns(value=pl.Series(value.astype(np.float64)))
        .with_columns(
            place=pl.col("value").rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.when(pl.col("truth") & (pl.col("place") <= refit.GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias(label)
        )
    )


def standardisation(inputs: dict, chosen: np.ndarray, starts, lengths):
    index = np.concatenate(
        [np.arange(s, s + n) for s, n in zip(starts[chosen], lengths[chosen])]
    )
    values = inputs["raw"][index]
    return values.mean(axis=0), values.std(axis=0) + 1e-9


def prepared(cli):
    rows = pl.read_parquet(cli.work / "rows-hybrid.parquet")
    frame = union_frame(cli.work, rows)
    started = time.time()
    inputs = list_inputs(frame)
    print(
        f"{frame.height} candidates, {len(inputs['lists'])} lists, inputs {time.time() - started:.0f} s",
        flush=True,
    )
    meta = (
        pl.DataFrame({"row": inputs["lists"]})
        .join(rows, on="row", how="left", maintain_order="left")
        .with_columns(
            usable=pl.Series(
                np.bincount(
                    inputs["owner"],
                    weights=inputs["truth"],
                    minlength=len(inputs["lists"]),
                )
                > 0
            )
        )
    )
    return rows, frame, inputs, meta


def fitting_mask(meta: pl.DataFrame) -> np.ndarray:
    return (
        meta["usable"]
        & (
            (meta["source"] == "validation")
            | ((meta["source"] == "mined") & ~meta["held_out"])
        )
    ).to_numpy()


def list_weights(meta: pl.DataFrame, chosen: np.ndarray) -> np.ndarray:
    return refit.union_weights_of(meta[chosen], refit.COCONUT_SHARE)


def mrr(frame, inputs, chosen, value) -> float:
    picked = np.isin(inputs["owner"], chosen)
    return float(
        reciprocal_of(frame.filter(pl.Series(picked)), value[picked], "r")["r"].mean()
    )


def profile(cli: ListwiseCLI) -> None:
    _rows, frame, inputs, meta = prepared(cli)
    fit = np.flatnonzero(fitting_mask(meta) & (meta["fold"] != 0).to_numpy())
    structures = meta["structure"].to_numpy()
    unique = np.unique(structures[fit])
    inner = set(
        np.random.default_rng(SEED)
        .choice(unique, len(unique) // 10, replace=False)
        .tolist()
    )
    held = np.array([structures[i] in inner for i in fit])
    train_lists, check_lists = fit[~held], fit[held]
    if cli.limit:
        train_lists = np.random.default_rng(SEED).choice(
            train_lists, min(cli.limit, len(train_lists)), replace=False
        )
    mean, scale = standardisation(
        inputs, train_lists, inputs["starts"], inputs["lengths"]
    )
    data = Data(inputs, mean, scale)
    train_frame = frame.join(
        pl.DataFrame({"row": inputs["lists"][train_lists]}), on="row"
    )
    logit = refit.union_fit(
        train_frame,
        meta.select("row", "source", "class", "novel", "documented", "coconut"),
        refit.COCONUT_SHARE,
    )
    linear = inputs["raw"] @ np.array([logit[name] for name in NAMES]) + 0.0
    print(
        f"inner check: {len(train_lists)} training lists, {len(check_lists)} check lists",
        flush=True,
    )
    print(f"logit inner MRR {mrr(frame, inputs, check_lists, linear):.4f}", flush=True)
    started = time.time()
    train(
        cli,
        data,
        train_lists,
        list_weights(meta, train_lists),
        "profile",
        check=lambda model: round(
            mrr(
                frame, inputs, check_lists, predict(model, data, check_lists, cli.batch)
            ),
            4,
        ),
    )
    elapsed = time.time() - started
    print(
        f"{elapsed / cli.epochs:.1f} s per epoch over {data.lengths[train_lists].sum()} candidates",
        flush=True,
    )


def run(cli: ListwiseCLI) -> None:
    out = cli.work / "listwise"
    out.mkdir(exist_ok=True)
    rows, frame, inputs, meta = prepared(cli)
    fitting = fitting_mask(meta)
    folds = meta["fold"].to_numpy()
    listwise = np.zeros(frame.height, dtype=np.float32)
    linear = np.zeros(frame.height)
    flags = meta.select("row", "source", "class", "novel", "documented", "coconut")
    for fold in [*range(refit.FOLDS), -1]:
        chosen = (
            np.flatnonzero(fitting & (folds != fold))
            if fold >= 0
            else np.flatnonzero(fitting)
        )
        scored = (
            np.flatnonzero(folds == fold) if fold >= 0 else np.flatnonzero(folds < 0)
        )
        mean, scale = standardisation(
            inputs, chosen, inputs["starts"], inputs["lengths"]
        )
        data = Data(inputs, mean, scale)
        model, _ = train(cli, data, chosen, list_weights(meta, chosen), f"fold {fold}")
        picked = np.isin(inputs["owner"], scored)
        listwise[picked] = predict(model, data, scored, cli.batch)[picked]
        logit = refit.union_fit(
            frame.join(pl.DataFrame({"row": inputs["lists"][chosen]}), on="row"),
            flags,
            refit.COCONUT_SHARE,
        )
        linear[picked] = (inputs["raw"] @ np.array([logit[name] for name in NAMES]))[
            picked
        ]
        if fold < 0:
            torch.save(
                {
                    "state": model.state_dict(),
                    "mean": mean,
                    "scale": scale,
                    "names": NAMES,
                    "config": cli.model_dump(mode="json"),
                },
                out / "ranker.pt",
            )
    ranked = reciprocal_of(frame, listwise, "listwise").join(
        reciprocal_of(frame, linear, "logit"), on="row"
    )
    found = rows.join(ranked, on="row", how="left").with_columns(
        pl.col("listwise").fill_null(pl.col(BASELINE)),
        pl.col("logit").fill_null(pl.col(BASELINE)),
    )
    union = found.filter("in_union")
    print(
        "logit reproduces new on union rows:",
        float((union["logit"] - union["new"]).abs().max()),
        flush=True,
    )
    found.write_parquet(out / "rows.parquet")
    (out / "report.json").write_text(json.dumps(summary(found), indent=1) + "\n")


def summary(rows: pl.DataFrame) -> dict:
    labels = [BASELINE, "listwise"]
    found = refit.report(rows, labels)
    validation = rows.filter(pl.col("source") == "validation", pl.col("eligible"))
    sd = split.spread(validation, *labels)
    groups = split.groups(validation)
    table = {
        name: {
            "rows": validation.filter(mask).height,
            "gap": float(
                validation.filter(mask)["listwise"].mean()
                - validation.filter(mask)[BASELINE].mean()
            ),
            "sd": refit.bootstrap(validation.filter(mask), *labels),
        }
        for name, mask in groups.items()
    }
    for source, mask in {
        "mined held out": (pl.col("source") == "mined") & pl.col("held_out"),
        "mined held out, novel": (pl.col("source") == "mined")
        & pl.col("held_out")
        & pl.col("novel"),
        "e180 class 2": (pl.col("source") == "e180") & (pl.col("class") == "class 2"),
        "visible": pl.col("source") == "visible",
        "validation union rows": (pl.col("source") == "validation")
        & pl.col("eligible")
        & pl.col("in_union"),
    }.items():
        part = rows.filter(mask)
        table[source] = {
            "rows": part.height,
            "gap": float(part["listwise"].mean() - part[BASELINE].mean()),
            "sd": refit.bootstrap(part, *labels),
        }
    found["paired"] = table
    found["paired"]["COCONUT metric sd"] = sd[
        "new weights, class 2 novel undocumented COCONUT"
    ]
    found["paired"]["board-like sd"] = sd["old weights, board-like class 2"]
    return found


if __name__ == "__main__":
    CliApp.run(ListwiseCLI)

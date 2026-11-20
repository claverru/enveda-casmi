import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import ATOM_COUNTS, STRUCTURES
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import ConditionedGlacier
from enveda_casmi.inference.forward_rerank import (
    EMPTY,
    SETTINGS,
    STATISTICS,
    WEIGHTS,
    candidate_statistics,
    predicted_spectra,
)
from scripts.adhoc import probe_bet4_mist_rerank as bet4
from scripts.adhoc import probe_formula_wide_rerank as wide
from scripts.adhoc import probe_forward_rerank as rerank

ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
KEYS = ["structure", "library", "smiles"]
STATS = [*KEYS, "adduct", "spectra", *STATISTICS]


class JointRerankCLI(CLISettings):
    model_config = describe(
        "Version 4 of the submission (gated scorer, GLACIER rerank, same-formula "
        "pool union and MIST, as probe_forward_rerank.py, probe_formula_wide_rerank.py "
        "and probe_bet4_mist_rerank.py) refitted 5-fold on other candidate tables "
        "(probe_joint_novo_tables.py), levers code copy plus enveda_casmi.mist on "
        "PYTHONPATH. GLACIER statistics, pool members, Morgan bits, MIST and encoder "
        "probabilities are reused from the reference runs' caches and computed only "
        "for new candidates (GLACIER on --device; above --limit missing "
        "structure-condition pairs it stops with the count). Writes rerank/, wide/ and "
        "bet4/ under the output folder; bet4/report.json holds the result"
    )

    config: Path = Field(description="Resolved config.yaml of the candidate tables")
    tables: Path = Field(description="Folder with tables.parquet and rows.parquet")
    output: Path = Field(description="Directory to write")
    glacier: Path = Field(description="Folder with glacier.pt and rerank.json")
    rerank: Path = Field(description="Reference probe_forward_rerank.py folder")
    wide: Path = Field(description="Reference probe_formula_wide_rerank.py folder")
    bet4: Path = Field(description="Reference probe_bet4_mist_rerank.py folder")
    massspecgym: Path = Field(description="Parquet of MassSpecGym inchikey and fold")
    preranker: Path = Field(description="preranker.json of probe_preranker.py")
    encoder: Path = Field(description="Lightning checkpoint of the fold-0 encoder")
    mist: Path = Field(description="Checkpoint of finetune_mist.py")
    device: str = Field(default="cpu", description="Torch device for GLACIER")
    limit: int | None = Field(
        default=None,
        description="Most structure-condition pairs to predict; more stops with the count",
    )
    workers: int = Field(default=4, description="Featurization processes")

    def cli_cmd(self) -> None:
        run(self)


def known_statistics(cli: JointRerankCLI) -> pl.DataFrame:
    parts = [
        pl.read_parquet(cli.rerank / "candidates.parquet").select(STATS),
        *(
            pl.read_parquet(path).select(STATS)
            for path in sorted((cli.wide / "statistics-2000").glob("shard-*.parquet"))
        ),
        *(
            pl.read_parquet(path).select(STATS)
            for path in sorted((cli.output / "glacier").glob("*.parquet"))
        ),
    ]
    return pl.concat(parts, how="vertical_relaxed").unique(
        ["structure", "library", "smiles", "adduct"]
    )


def conditions(queries, structure, library) -> int:
    return len({(query[3], query[4]) for query in queries[(structure, library)]})


def filled(cli: JointRerankCLI, needed: pl.DataFrame, queries, label: str):
    needed = needed.select(KEYS).unique()
    missing = needed.join(
        known_statistics(cli).select(KEYS).unique(), on=KEYS, how="anti"
    )
    pairs = sum(
        conditions(queries, structure, library)
        for structure, library, _ in missing.iter_rows()
    )
    print(
        f"{label}: {needed.height} molecule-structure pairs, {missing.height} "
        f"without GLACIER statistics, {pairs} structure-condition pairs",
        flush=True,
    )
    if cli.limit is not None and pairs > cli.limit:
        raise SystemExit(f"{label} needs {pairs} structure-condition pairs")
    if missing.height:
        target = cli.output / "glacier" / f"{label}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        glacier_statistics(cli, missing, queries).write_parquet(target)
    return needed.join(known_statistics(cli), on=KEYS)


def glacier_statistics(cli: JointRerankCLI, missing: pl.DataFrame, queries):
    settings = json.loads((cli.glacier / SETTINGS).read_text())
    device = torch.device(cli.device)
    model = ConditionedGlacier.load(cli.glacier / WEIGHTS, device)
    groups = missing.group_by("structure", "library", maintain_order=True).agg(
        pl.col("smiles")
    )
    texts = {text: canonical_smiles(text) for text in missing["smiles"].unique()}
    requests = [
        (texts[text], query[3], query[4])
        for structure, library, smiles in groups.iter_rows()
        for text in smiles
        if texts[text] is not None
        for query in queries[(structure, library)]
    ]
    predictions = predicted_spectra(
        model,
        requests,
        tuple(settings["energies"]),
        settings["batch"],
        device,
        cli.workers,
        progress=True,
    )
    grid = np.array(settings["energies"])
    records = []
    for structure, library, smiles in groups.iter_rows():
        spectra = queries[(structure, library)]
        for adduct in sorted({query[3] for query in spectra}):
            chosen = [query for query in spectra if query[3] == adduct]
            for text in smiles:
                values = (
                    candidate_statistics(chosen, predictions, texts[text], grid)
                    if texts[text] is not None
                    else np.array(EMPTY)
                )
                records.append(
                    (structure, library, text, adduct, len(chosen), *values.tolist())
                )
    return pl.DataFrame(records, schema=STATS, orient="row")


def key_texts(cli: JointRerankCLI, config) -> dict[str, str]:
    found = {}
    rows = pl.read_parquet(cli.tables / "rows.parquet")
    for keys, texts in zip(rows["novo_keys"], rows["novo_smiles"], strict=True):
        found.update(zip(keys, texts, strict=True))
    for frame in (
        pl.read_parquet(cli.rerank / "shortlist.parquet", columns=["key", "smiles"]),
        pl.read_parquet(cli.wide / "members-2000.parquet", columns=["key", "smiles"]),
        pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
        ).rename({"metric_key": "key"}),
    ):
        found.update(zip(*frame.drop_nulls().unique("key").get_columns(), strict=True))
    return found


def rerank_stage(cli: JointRerankCLI, config, queries) -> SimpleNamespace:
    folder = cli.output / "rerank"
    folder.mkdir(parents=True, exist_ok=True)
    names = SimpleNamespace(
        config=cli.config,
        tables=cli.tables,
        unified=cli.tables,
        massspecgym=cli.massspecgym,
        glacier=cli.glacier,
        output=folder,
        adducts=ADDUCTS,
        variants=[["[M+H]+"], ["[M+H]+", "[M-H]-"]],
        workers=cli.workers,
    )
    if not (folder / "molecules.parquet").exists():
        shutil.copy(cli.rerank / "molecules.parquet", folder / "molecules.parquet")
    frame = rerank.scored(names)
    if not (folder / "candidates.parquet").exists():
        table = pl.read_parquet(folder / "molecules.parquet")
        eligible = table.filter(
            ~pl.col("msg_train").fill_null(False),
            pl.struct("structure", "library").map_elements(
                lambda item: (item["structure"], item["library"]) in queries,
                return_dtype=pl.Boolean,
            ),
        ).select("structure", "library")
        shortlist = (
            frame.join(eligible, on=["structure", "library"])
            .with_columns(
                place=pl.col("score").rank("ordinal", descending=True).over("row")
            )
            .filter(pl.col("place") <= rerank.DEPTH)
            .sort("row", "place")
        )
        texts = key_texts(cli, config)
        unknown = shortlist.filter(~pl.col("key").is_in(list(texts)))
        if unknown.height:
            fallback = rerank.key_smiles(
                names, config, unknown["row"].unique().to_list()
            )
            texts |= {
                key: text for (_, key), text in fallback.items() if key not in texts
            }
        shortlist = shortlist.with_columns(
            smiles=pl.col("key").replace_strict(
                texts, default="", return_dtype=pl.String
            )
        )
        print(
            f"shortlist {shortlist.height}, without SMILES "
            f"{(shortlist['smiles'] == '').sum()}",
            flush=True,
        )
        shortlist.write_parquet(folder / "shortlist.parquet")
        statistics = filled(cli, shortlist, queries, "shortlist")
        shortlist.join(statistics, on=KEYS).write_parquet(folder / "candidates.parquet")
    if not (folder / "report.json").exists():
        rerank.run(names)
    return names


def wide_stage(cli: JointRerankCLI, config, queries) -> None:
    folder = cli.output / "wide"
    folder.mkdir(parents=True, exist_ok=True)
    names = SimpleNamespace(
        output=folder,
        rerank=cli.output / "rerank",
        tables=cli.tables,
        preranker=cli.preranker,
        cap=2000,
        workers=cli.workers,
        adducts=ADDUCTS,
    )
    keys = folder / "pool_keys.npy"
    if not keys.exists():
        keys.symlink_to((cli.wide / "pool_keys.npy").resolve())
    found = wide.reranked(names, config)
    if not (folder / "headroom.parquet").exists():
        wide.headroom(names, config, found)
    rows = pl.read_parquet(folder / "headroom.parquet").filter(
        pl.col("top").is_not_null() & (pl.col("top") >= 0)
    )
    chosen = (
        rows.select("structure", "library")
        .unique()
        .filter(
            pl.struct("structure", "library").map_elements(
                lambda item: (item["structure"], item["library"]) in queries,
                return_dtype=pl.Boolean,
            )
        )
        .sort("structure", "library")
    )
    members = folder / "members-2000.parquet"
    if not members.exists():
        base = pl.read_parquet(cli.wide / "members-2000.parquet")
        wanted = np.unique(
            rows.join(chosen, on=["structure", "library"])["top"].to_numpy()
        )
        computed = (
            pl.read_parquet(cli.wide / "headroom.parquet")
            .filter(
                pl.struct("structure", "library").map_elements(
                    lambda item: (item["structure"], item["library"]) in queries,
                    return_dtype=pl.Boolean,
                )
            )["top"]
            .drop_nulls()
        )
        new = np.setdiff1d(wanted, computed.to_numpy())
        print(f"formulas {len(wanted)}, new {len(new)}", flush=True)
        parts = [base.filter(pl.col("formula").is_in(wanted.tolist()))]
        if len(new):
            scratch = folder / "new-members"
            scratch.mkdir(exist_ok=True)
            if not (scratch / "pool_keys.npy").exists():
                (scratch / "pool_keys.npy").symlink_to(keys.resolve())
            size = len(np.load(config.pretraining_dir / ATOM_COUNTS, mmap_mode="r"))
            anchor = (
                base.group_by("formula")
                .agg(
                    labelled=(pl.col("source") == "labelled").any(),
                    graphs=((pl.col("source") == "pool") & (pl.col("id") < size)).any(),
                    rows=((pl.col("source") == "pool") & (pl.col("id") >= size)).any(),
                    count=pl.len(),
                )
                .filter("labelled", "graphs", "rows")
                .sort("count")["formula"][0]
            )
            computed = wide.members(
                SimpleNamespace(
                    output=scratch,
                    cap=2000,
                    preranker=cli.preranker,
                    workers=cli.workers,
                ),
                config,
                np.append(new, anchor),
            )
            parts.append(computed.filter(pl.col("formula") != anchor))
        pl.concat(parts).write_parquet(members)
    shards = folder / "statistics-2000"
    if not shards.exists():
        union = wide.union(names, config, found, rows, chosen)
        extra = union.filter(~pl.col("head"))
        statistics = filled(cli, extra, queries, "union")
        shards.mkdir()
        statistics.select(STATS).write_parquet(shards / "shard-0000.parquet")


def encoder_cache(cli: JointRerankCLI, molecules: set) -> dict:
    target = cli.output / "bet4" / "encoder.npz"
    saved = dict(np.load(cli.bet4 / "encoder.npz"))
    have = {
        (int(s), str(l))
        for s, l in zip(saved["structures"], saved["libraries"], strict=True)
    }
    missing = molecules - have
    if missing and not target.exists():
        scratch = cli.output / "bet4" / "new-encoder"
        scratch.mkdir(parents=True, exist_ok=True)
        bet4.encoder_probabilities(
            SimpleNamespace(output=scratch, encoder=cli.encoder), missing
        )
        extra = dict(np.load(scratch / "encoder.npz"))
        saved = {name: np.concatenate([saved[name], extra[name]]) for name in saved}
    if not target.exists():
        np.savez(target, **saved)
    saved = dict(np.load(target))
    return {
        (int(s), str(l)): saved["probabilities"][index]
        for index, (s, l) in enumerate(
            zip(saved["structures"], saved["libraries"], strict=True)
        )
    }


def bet4_stage(cli: JointRerankCLI, config) -> None:
    folder = cli.output / "bet4"
    folder.mkdir(parents=True, exist_ok=True)
    names = bet4.Bet4MistCLI.model_construct(
        config=cli.config,
        rerank=cli.output / "rerank",
        wide=cli.output / "wide",
        tables=cli.tables,
        preranker=cli.preranker,
        encoder=cli.encoder,
        mist=cli.mist,
        output=folder,
        cap=2000,
        workers=cli.workers,
        threads=4,
        batch=256,
    )
    union = bet4.union_frame(names, config).filter(pl.col("regime") == "open")
    if not (folder / "fingerprints.parquet").exists():
        base = pl.read_parquet(cli.bet4 / "fingerprints.parquet")
        texts = union["smiles"].drop_nulls().unique().sort().to_list()
        missing = sorted(set(texts) - set(base["smiles"].to_list()))
        print(f"Morgan bits: {len(texts)} SMILES, {len(missing)} new", flush=True)
        scratch = folder / "new-fingerprints"
        scratch.mkdir(exist_ok=True)
        parts = [base]
        if missing:
            parts.append(
                bet4.fingerprints(
                    SimpleNamespace(output=scratch, workers=cli.workers), missing
                )
            )
        pl.concat(parts).unique("smiles").write_parquet(folder / "fingerprints.parquet")
    if not (folder / "mist.npz").exists():
        prints = pl.read_parquet(folder / "fingerprints.parquet")
        pairs = (
            union.select("structure", "library", "smiles")
            .join(prints, on="smiles")
            .filter(pl.col("bits").is_not_null())
            .select("structure", "library", "formula")
            .unique()
            .sort("structure", "library", "formula")
        )
        saved = dict(np.load(cli.bet4 / "mist.npz"))
        have = pl.DataFrame(
            {
                "structure": saved["structures"].astype(np.int64),
                "library": saved["libraries"].astype(str),
                "formula": saved["formulas"].astype(str),
            }
        )
        missing = pairs.join(have, on=["structure", "library", "formula"], how="anti")
        print(f"MIST: {pairs.height} pairs, {missing.height} new", flush=True)
        if missing.height:
            scratch = folder / "new-mist"
            scratch.mkdir(exist_ok=True)
            bet4.mist_probabilities(
                SimpleNamespace(output=scratch, mist=cli.mist, batch=256),
                config,
                missing,
            )
            extra = dict(np.load(scratch / "mist.npz"))
            saved = {name: np.concatenate([saved[name], extra[name]]) for name in saved}
        np.savez(folder / "mist.npz", **saved)
    molecules = set(union.select("structure", "library").unique().iter_rows())
    cached = encoder_cache(cli, molecules)
    bet4.encoder_probabilities = lambda _cli, _molecules: cached
    bet4.run(names)


def run(cli: JointRerankCLI) -> None:
    torch.set_num_threads(4)
    cli.output.mkdir(parents=True, exist_ok=True)
    config = load_config(cli.config, overrides={"trainer": {"num_workers": 0}})
    _, queries = rerank.molecules(
        SimpleNamespace(
            output=cli.rerank, adducts=ADDUCTS, massspecgym=cli.massspecgym
        ),
        config,
    )
    rerank_stage(cli, config, queries)
    wide_stage(cli, config, queries)
    bet4_stage(cli, config)
    report = json.loads((cli.output / "bet4" / "report.json").read_text())
    print(
        json.dumps(
            {name: report[name] for name in report if "weights" not in str(name)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(JointRerankCLI)

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import batch_to
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_joint_pipeline import bit_radii

TOP_BITS = 64
NEIGHBOURS = 10
NOVEL = 0.7
BANDS = (("0", 0.0, 0.0), ("0-.3", 0.0, 0.3), (".3-.7", 0.3, 0.7), (">.7", 0.7, 1.0))
CHUNK = 16384
HALF = torch.float16


class ReadCLI(CLISettings):
    model_config = describe(
        "Deciding read of the peak-target screen "
        "(docs/research/encoder/peak-substructure-supervision.md): for each screen, "
        "the top 64 fingerprint bits of every validation molecule from last.ckpt "
        "(memory refreshed on the bank as in validation, GPU); then, on novel "
        "molecules (nearest training Tanimoto < .7), the recall of true radius-1 bits "
        "by the share of the 10 nearest training structures carrying the bit, paired "
        "by bit against each base. Writes <run>.npz, neighbours.npz and read.json "
        "under the output folder and prints the table and the verdict"
    )

    new: str = Field(description="Run name of the new screen under outputs/training")
    bases: list[str] = Field(description="Run names of the base screens")
    output: Path = Field(description="Folder to write")
    root: Path = Field(default=Path("outputs/training"), description="Run root")
    band_bar: float = Field(default=0.03, description="Go bar on the 0-.3 band")
    overall_bar: float = Field(default=0.01, description="Go bar on novel radius 1")
    stop_bar: float = Field(default=0.015, description="Stop below this band gain")

    def cli_cmd(self) -> None:
        run(self)


def top_bits(run_dir: Path, device: torch.device) -> tuple[dict, MoleculeDataModule]:
    config = load_config(run_dir / "config.yaml")
    resolved = config.model_dump(mode="json")
    resolved["paths"]["encoder_weights"] = None
    resolved["paths"]["decoder_weights"] = None
    module = MoleculeModule(resolved)
    state = torch.load(
        run_dir / "fold-0" / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    loaded = module.load_state_dict(state, strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(f"checkpoint mismatch: {loaded}")
    module.to(device).eval()
    encoder = module.model.encoder
    encoder.memory.load_structures(config.structures_dir)
    data = MoleculeDataModule(module.config, 0)
    data.setup("validate")
    groups, chosen = [], []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        refresh_memory(encoder, data.bank_set)
        for batch in tqdm(data.val_dataloader(), desc=run_dir.name):
            tokens = encoder(batch_to(batch, device))
            chosen.append(tokens.logits.float().topk(TOP_BITS, dim=1).indices.cpu())
            groups.append(batch["groups"])
    groups = torch.cat(groups).numpy()
    return {
        "structures": data.validation_set.group_structures[groups],
        "chosen": torch.cat(chosen).numpy(),
    }, data


def neighbours(data: MoleculeDataModule, structures: np.ndarray, device) -> dict:
    fingerprints = data.validation_set.graphs.fingerprints
    trained = np.unique(data.train_set.group_structures)
    unique = np.unique(structures)
    queries = torch.from_numpy(
        np.unpackbits(np.asarray(fingerprints[unique]), axis=1)
    ).to(device, HALF if device.type == "cuda" else torch.float32)
    query_counts = queries.float().sum(1)
    best = torch.full((len(unique), NEIGHBOURS), -1.0, device=device)
    index = torch.zeros((len(unique), NEIGHBOURS), dtype=torch.long, device=device)
    for start in range(0, len(trained), CHUNK):
        part = trained[start : start + CHUNK]
        keys = torch.from_numpy(
            np.unpackbits(np.asarray(fingerprints[part]), axis=1)
        ).to(device, queries.dtype)
        shared = (queries @ keys.T).float()
        union = query_counts[:, None] + keys.float().sum(1)[None] - shared
        similarity = shared / union.clamp(min=1)
        joined = torch.cat([best, similarity], dim=1)
        ids = torch.cat(
            [index, torch.from_numpy(part).to(device).expand(len(unique), -1)], dim=1
        )
        best, places = joined.topk(NEIGHBOURS, dim=1)
        index = ids.gather(1, places)
    return {
        "structures": unique,
        "similarity": best.cpu().numpy(),
        "neighbours": index.cpu().numpy(),
    }


def bit_rows(config, saved: dict, near: dict, fingerprints) -> pl.DataFrame:
    place = {int(s): i for i, s in enumerate(near["structures"])}
    radii = bit_radii(config, near["structures"])
    frames = []
    for row, structure in enumerate(saved["structures"]):
        i = place[int(structure)]
        if near["similarity"][i, 0] >= NOVEL:
            continue
        bits = np.flatnonzero(radii[i] == 1)
        if len(bits) == 0:
            continue
        held = np.unpackbits(np.asarray(fingerprints[near["neighbours"][i]]), axis=1)[
            :, bits
        ]
        frames.append(
            pl.DataFrame(
                {
                    "molecule": np.full(len(bits), row),
                    "bit": bits,
                    "share": held.mean(axis=0),
                }
            )
        )
    return pl.concat(frames)


def recall(rows: pl.DataFrame, chosen: np.ndarray, bits: int) -> np.ndarray:
    hit = np.zeros((len(chosen), bits), bool)
    np.put_along_axis(hit, chosen, True, axis=1)
    return hit[rows["molecule"].to_numpy(), rows["bit"].to_numpy()]


def run(cli: ReadCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [cli.new, *cli.bases]
    saved, data = {}, None
    for name in runs:
        path = cli.output / f"{name}.npz"
        if not path.exists():
            try:
                found, data = top_bits(cli.root / name, device)
            except (ValueError, RuntimeError) as error:
                if name == cli.new:
                    raise
                print(f"{name}: skipped ({str(error)[:200]})", flush=True)
                continue
            np.savez(path, **found)
            if not (cli.output / "neighbours.npz").exists():
                np.savez(
                    cli.output / "neighbours.npz",
                    **neighbours(data, found["structures"], device),
                )
            del data
            torch.cuda.empty_cache()
        saved[name] = dict(np.load(path))
    runs = [name for name in runs if name in saved]
    bases = [name for name in cli.bases if name in saved]
    near = dict(np.load(cli.output / "neighbours.npz"))
    config = load_config(cli.root / cli.new / "config.yaml")
    fingerprints = np.load(config.structures_dir / "fingerprints.npy", mmap_mode="r")
    reference = saved[cli.new]["structures"]
    for name in bases:
        if not np.array_equal(saved[name]["structures"], reference):
            raise ValueError(f"{name}: validation molecules differ")
    rows = bit_rows(config, saved[cli.new], near, fingerprints)
    for name in runs:
        rows = rows.with_columns(
            pl.Series(
                name, recall(rows, saved[name]["chosen"], config.fingerprint.bits)
            )
        )
    table, result = [], {}
    for label, low, high in (("all novel", -1.0, 1.0), *BANDS):
        if label == "0":
            part = rows.filter(pl.col("share") == 0)
        elif label == "0-.3":
            part = rows.filter(pl.col("share") <= high)
        elif label == "all novel":
            part = rows
        else:
            part = rows.filter((pl.col("share") > low) & (pl.col("share") <= high))
        entry = {"bits": part.height}
        for name in runs:
            entry[name] = float(part[name].mean())
        for name in bases:
            difference = part[cli.new].cast(pl.Float64) - part[name].cast(pl.Float64)
            entry[f"gain vs {name}"] = float(difference.mean())
            entry[f"se vs {name}"] = float(
                difference.std() / np.sqrt(max(part.height, 1))
            )
        table.append({"band": label, **entry})
        result[label] = entry
    frame = pl.DataFrame(table)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(300)
    pl.Config.set_float_precision(4)
    print(
        f"novel molecules {rows['molecule'].n_unique()}, radius-1 true bits {rows.height}"
    )
    print(frame)
    verdicts = {}
    for name in bases:
        band = result["0-.3"][f"gain vs {name}"]
        overall = result["all novel"][f"gain vs {name}"]
        if band >= cli.band_bar and overall >= cli.overall_bar:
            verdicts[name] = "go"
        elif band < cli.stop_bar:
            verdicts[name] = "stop"
        else:
            verdicts[name] = "tie"
        print(
            f"verdict vs {name}: {verdicts[name]} (0-.3 band {band:+.4f}, novel radius 1 {overall:+.4f})"
        )
    (cli.output / "read.json").write_text(
        json.dumps({"table": table, "verdicts": verdicts}, indent=1)
    )


if __name__ == "__main__":
    CliApp.run(ReadCLI)

from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import STRUCTURES, batch_to
from enveda_casmi.inference.retrieval import PoolIndex, Preranker, RetrievalPool


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Deeper fingerprint lists, no training: recomputes each "
            "fold-0 validation molecule's fingerprint list with the inference's "
            "PoolIndex (labelled structures and the 85.8M pool by predicted-bit cosine "
            "within the mass tolerance) at a given depth, and writes a copy of "
            "probe_unified_list.py's rows with those lists (truth dropped in simulated "
            "class 3), for probe_candidate_tables.py"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    checkpoint: Path = Field(description="Lightning checkpoint of a fine-tune")
    unified: Path = Field(description="Run folder of probe_unified_list.py")
    depth: int = Field(description="Fingerprint list depth")
    preranker: Path = Field(description="preranker.json of probe_preranker.py")


@torch.inference_mode()
def molecule_probabilities(module, data, device):
    dataset = data.validation_set
    probabilities, masses, names = [], [], []
    for batch in tqdm(data.val_dataloader(), desc="molecules"):
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tokens = module.model.encoder(batch)
        probabilities.append(tokens.logits.float().sigmoid())
        masses += batch["neutral_masses"].tolist()
        names += [
            (int(dataset.group_structures[group]), dataset.group_libraries[group])
            for group in batch["groups"].tolist()
        ]
    return torch.cat(probabilities), np.array(masses, dtype=np.float64), names


def main() -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    write_run(run_dir, args.config, overrides, resolved)
    device = torch.device("cuda")
    module = pool_prior.load_module(
        args.checkpoint, resolved, config.validation.molecules
    )
    module.to(device)
    memory = module.model.encoder.memory
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    memory.load_structures(config.structures_dir)
    same.cached_banks(
        module.model.encoder, data.bank_set, args.checkpoint, config.paths.output_root
    )
    probabilities, masses, names = molecule_probabilities(module, data, device)
    pool = PoolIndex(
        RetrievalPool(
            config.pretraining_dir,
            config.retrieval_dir,
            config.fingerprint.bits,
            device,
        ),
        config.generation.mass_tolerance_ppm,
        Preranker.load(args.preranker, device),
        config.retrieval_dir / "labelled",
    )
    found = pool.lists(memory, probabilities, masses, args.depth)
    keys = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["metric_key"])[
        "metric_key"
    ].to_list()
    lists = {
        name: (
            [keys[item] if item >= 0 else f"pool{-1 - item}" for item in ids],
            scores,
        )
        for name, (ids, scores) in zip(names, found, strict=True)
    }
    rows = pl.read_parquet(args.unified / "rows.parquet")
    fingerprint_keys, fingerprint_scores = [], []
    for row in rows.iter_rows(named=True):
        ids, scores = lists[(row["structure"], row["library"])]
        pairs = [
            (key, score)
            for key, score in zip(ids, scores, strict=True)
            if not (row["class"] == "class 3" and key == row["answer"])
        ]
        fingerprint_keys.append([key for key, _ in pairs])
        fingerprint_scores.append([float(score) for _, score in pairs])
    rows = rows.with_columns(
        fingerprint_keys=pl.Series(fingerprint_keys, dtype=pl.List(pl.String)),
        fingerprint_scores=pl.Series(fingerprint_scores, dtype=pl.List(pl.Float64)),
    )
    rows.write_parquet(run_dir / "rows.parquet")
    found_truth = rows.filter(pl.col("class") == "class 2").select(
        pl.col("fingerprint_keys").list.contains(pl.col("answer")).mean()
    )
    print(
        f"class-2 truth within depth {args.depth}: {found_truth.item():.3f}", flush=True
    )


if __name__ == "__main__":
    main()

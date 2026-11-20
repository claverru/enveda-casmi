from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

import scripts.adhoc.probe_pool_prior as pool_prior
import scripts.adhoc.probe_same_molecule as same
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import batch_to


class FusionInputsCLI(CLISettings):
    model_config = describe(
        "Inputs of the learned per-bit fusion (I1), GPU: for the fold-0 validation "
        "molecules, the fine-tune's final bit logits, its spectrum-only head logits "
        "(prior at zero), the kNN prior probabilities, the best neighbour cosine, the "
        "majority adduct and the spectrum-row key that matches joint_validation_mist"
    )

    config: Path = Field(description="Resolved config.yaml")
    checkpoint: Path = Field(description="Lightning checkpoint of the fine-tune")
    output: Path = Field(description="npz to write")
    workers: int = Field(default=4, description="Data loader processes")
    bit_candidates: int | None = Field(
        default=None, description="Bits the detector refines, if not the config's"
    )

    def cli_cmd(self) -> None:
        run(self)


def run(cli: FusionInputsCLI) -> None:
    from enveda_casmi.training.lightning import MoleculeDataModule

    torch.set_num_threads(4)
    overrides = {"trainer": {"num_workers": cli.workers}}
    if cli.bit_candidates is not None:
        overrides["model"] = {"bit_candidates": cli.bit_candidates}
    config = load_config(cli.config, overrides=overrides)
    device = torch.device("cuda")
    module = pool_prior.load_module(
        cli.checkpoint, config.model_dump(mode="json"), config.validation.molecules
    )
    module.to(device)
    data = MoleculeDataModule(config, 0)
    data.setup("fit")
    encoder = module.model.encoder
    encoder.memory.load_structures(config.structures_dir)
    with torch.no_grad():
        same.build_banks(encoder, data.bank_set)
    torch.cuda.empty_cache()
    stash = {}
    memory = encoder.memory
    search = memory.search
    prior_of = memory.prior

    def searched(queries, structures):
        found = search(queries, structures)
        stash["top"] = found[1][:, 0]
        return found

    def prior(found, scores, owners, molecules):
        value = prior_of(found, scores, owners, molecules)
        stash["prior"] = value
        stash["sim"] = torch.full(
            (molecules,), -1.0, device=scores.device
        ).scatter_reduce(0, owners, stash["top"].float(), "amax")
        return value

    memory.search = searched
    memory.prior = prior
    head_of = encoder.predictor.logits

    def logits(readout, padding, owners, prior_logits, *rest):
        stash["head"] = head_of(
            readout, padding, owners, torch.zeros_like(prior_logits), *rest
        )
        return head_of(readout, padding, owners, prior_logits, *rest)

    encoder.predictor.logits = logits
    dataset = data.validation_set
    rows = {
        name: []
        for name in (
            "final",
            "head",
            "prior",
            "sim",
            "adduct",
            "key",
            "structure",
            "library",
        )
    }
    for batch in tqdm(data.val_dataloader(), desc="molecules"):
        batch = batch_to(batch, device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            tokens = encoder(batch)
        owners = batch["spectrum_molecule"].cpu().numpy()
        positions = batch["spectrum_rows"].cpu().numpy()
        adducts = batch["adducts"].cpu().numpy()
        rows["final"].append(tokens.logits.float().cpu().numpy())
        rows["head"].append(stash["head"].float().cpu().numpy())
        rows["prior"].append(stash["prior"].float().cpu().numpy())
        rows["sim"].append(stash["sim"].float().cpu().numpy())
        for index, group in enumerate(batch["groups"].tolist()):
            mine = owners == index
            rows["adduct"].append(int(np.bincount(adducts[mine]).argmax()))
            rows["key"].append(",".join(map(str, np.sort(positions[mine]))))
            rows["structure"].append(int(dataset.group_structures[group]))
            rows["library"].append(dataset.group_libraries[group])
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cli.output,
        final=np.concatenate(rows["final"]).astype(np.float16),
        head=np.concatenate(rows["head"]).astype(np.float16),
        prior=np.concatenate(rows["prior"]).astype(np.float16),
        sim=np.concatenate(rows["sim"]).astype(np.float32),
        adduct=np.array(rows["adduct"]),
        key=np.array(rows["key"]),
        structure=np.array(rows["structure"], dtype=np.int64),
        library=np.array(rows["library"]),
    )
    print(f"{len(rows['key'])} molecules -> {cli.output}", flush=True)


if __name__ == "__main__":
    CliApp.run(FusionInputsCLI)

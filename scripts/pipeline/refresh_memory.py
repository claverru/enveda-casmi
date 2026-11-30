import torch
from pydantic import Field

from enveda_casmi.cli import describe
from enveda_casmi.config import ConfigOptions, load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import SIDE_STRUCTURES
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule


class RefreshOptions(ConfigOptions):
    model_config = describe(
        "Embed every training spectrum with a checkpoint's encoder "
        "and save a checkpoint whose live neighbour table is complete"
    )

    checkpoint: str = Field(description="Checkpoint to read")
    output: str = Field(description="Checkpoint to write")


@torch.inference_mode()
def main() -> None:
    args, overrides = parse_experiment_arguments(RefreshOptions)
    config = load_config(args.config, overrides=overrides)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    module = MoleculeModule(checkpoint["hyper_parameters"]["config"])
    module.load_state_dict(checkpoint["state_dict"])
    module.to(torch.device("cuda")).eval()
    data = MoleculeDataModule(config)
    data.setup("fit")
    module.model.encoder.memory.reset()
    module.model.encoder.memory.load_side(
        config.multiplex_dir / SIDE_STRUCTURES, data.spare_row
    )
    refresh_memory(module.model.encoder, data.bank_set)
    state = module.state_dict()
    checkpoint["state_dict"] = {key: value.cpu() for key, value in state.items()}
    torch.save(checkpoint, args.output)


if __name__ == "__main__":
    main()

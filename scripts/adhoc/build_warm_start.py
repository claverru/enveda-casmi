from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import parse_experiment_arguments

MODEL_PREFIX = "model."
ADDUCT_KEY = "encoder.adduct.weight"
DROPPED_PREFIXES = (
    "diffusion.",
    "encoder.predictor.detector.",
    "encoder.predictor.detection.",
)


class WarmStartOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Build a stage-3 warm start: a screen checkpoint's model state "
            "(encoder, kNN memory and formula head; no diffusion buffers and no gate "
            "network, so the gate starts as the fixed gate) with a pretrained decoder's "
            "keys on top. The memory's structure-set buffers are dropped (the fine-tune "
            "refills them from the structures cache), and an adduct embedding from before "
            "the dimer adducts gets one row per dimer copied from its monomer, with the "
            "other-adduct row moved last. Queue-compatible: takes the YAML and --run-id but "
            "only reads files"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name, used only for the queue log")
    checkpoint: Path = Field(
        description="Lightning checkpoint of an encoder-only screen"
    )
    decoder: Path = Field(description="Decoder weights from decoder pretraining")
    output: Path = Field(description="Warm-start file to write")


def current_adducts(weights):
    import torch

    from enveda_casmi.chemistry import ADDUCT_SHIFTS, ADDUCTS, OTHER_ADDUCT

    if len(weights) == OTHER_ADDUCT + 1:
        return weights
    if len(weights) != len(ADDUCT_SHIFTS) + 1:
        raise ValueError(f"unexpected adduct embedding with {len(weights)} rows")
    old = list(ADDUCT_SHIFTS)
    rows = [old.index(name if name in old else "[M" + name[3:]) for name in ADDUCTS] + [
        len(old)
    ]
    return torch.stack([weights[row] for row in rows])


def main() -> None:
    import torch

    from enveda_casmi.modeling.memory import without_structures

    args, _ = parse_experiment_arguments(WarmStartOptions)
    if args.output.exists():
        raise FileExistsError(args.output)
    screen = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    state = {
        key[len(MODEL_PREFIX) :]: value
        for key, value in screen["state_dict"].items()
        if key.startswith(MODEL_PREFIX)
        and not key[len(MODEL_PREFIX) :].startswith(DROPPED_PREFIXES)
    }
    decoder = torch.load(args.decoder, map_location="cpu", weights_only=True)
    print(
        f"screen keys {len(state)}, decoder keys {len(decoder)}, "
        f"replaced {len(set(state) & set(decoder))}",
        flush=True,
    )
    state.update(decoder)
    state = without_structures(state)
    state[ADDUCT_KEY] = current_adducts(state[ADDUCT_KEY])
    staged = args.output.with_suffix(".partial.pt")
    torch.save(state, staged)
    staged.rename(args.output)
    print(f"wrote {args.output} with {len(state)} keys", flush=True)


if __name__ == "__main__":
    main()

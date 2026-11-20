import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
)
from pydantic_settings import (
    BaseSettings,
    CliPositionalArg,
    CliSettingsSource,
    SettingsConfigDict,
)

from enveda_casmi.cli import describe

PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]


RULE_VERSIONS = {
    "structures": 2,
    "described": 1,
    "pretraining": 1,
    "spectra": 3,
    "retrieval": 1,
    "member-names": 1,
    "roles": 1,
    "multiplex": 1,
}


def settings_hash(settings: dict) -> str:
    identity = json.dumps(settings, sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()[:12]


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(ConfigModel):
    data_root: Path
    output_root: Path
    frigid_checkpoint: Path
    frigid_tokenizer: Path
    frigid_lengths: Path
    coconut: Path
    pubchem: Path
    decoder_weights: Path | None
    encoder_weights: Path | None
    gems: Path
    peak_targets: Path | None = None

    @field_validator("*")
    @classmethod
    def resolve(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        if value is None:
            return None
        base = (info.context or {}).get("config_dir", Path.cwd())
        return (base / value.expanduser()).resolve()


class SpectraConfig(ConfigModel):
    max_peaks: PositiveInt
    precursor_margin: Annotated[float, Field(ge=0)]
    min_peaks: PositiveInt
    max_precursor_error_ppm: PositiveFloat


class FingerprintConfig(ConfigModel):
    radius: PositiveInt
    bits: PositiveInt


class GraphConfig(ConfigModel):
    max_atoms: PositiveInt


class ValidationConfig(ConfigModel):
    fold_count: Annotated[int, Field(ge=2)]
    subset: Literal["encoder", "deciding"]
    molecules: PositiveInt


class ModelConfig(ConfigModel):
    memory_rows: PositiveInt
    memory_structures: PositiveInt
    dim: PositiveInt
    peak_layers: PositiveInt
    graph_dim: PositiveInt
    edge_dim: PositiveInt
    graph_depth: PositiveInt
    heads: PositiveInt
    dropout: Annotated[float, Field(ge=0, lt=1)]
    bit_candidates: PositiveInt = 256
    detector_layers: PositiveInt = 2
    bit_queries: Annotated[int, Field(ge=0)] = 0
    bit_readout: Literal["separate", "mixed"] = "separate"


class DiffusionConfig(ConfigModel):
    steps: PositiveInt
    focus_fraction: Annotated[float, Field(ge=0, le=1)]


class TrainerConfig(ConfigModel):
    epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: Annotated[float, Field(ge=0)]
    valence_weight: Annotated[float, Field(ge=0)]
    hydrogen_total_weight: Annotated[float, Field(ge=0)]
    hydrogen_weight: Annotated[float, Field(ge=0)]
    ring_weight: Annotated[float, Field(ge=1)]
    formula_weight: Annotated[float, Field(ge=0)]
    fingerprint_weight: Annotated[float, Field(ge=0)] = 1.0
    retrieval_weight: Annotated[float, Field(ge=0)]
    detection_weight: Annotated[float, Field(ge=0)]
    warmup_steps: PositiveInt
    num_workers: Annotated[int, Field(ge=0)]
    precision: Literal["32-true", "16-mixed", "bf16-mixed"]
    library_weights: dict[str, PositiveFloat]
    limit_train_batches: PositiveInt | None = None
    limit_val_batches: PositiveInt | None = None
    encoder_only: bool = False


class GenerationConfig(ConfigModel):
    samples: PositiveInt
    validation_samples: PositiveInt
    sample_batch: PositiveInt
    guesses: Annotated[int, Field(gt=0, le=25)]
    mass_tolerance_ppm: PositiveFloat
    formula_temperature: PositiveFloat
    refine_start: PositiveInt
    frigid_samples: Annotated[int, Field(ge=0)]


class PretrainingConfig(ConfigModel):
    epochs: PositiveInt
    learning_rate: PositiveFloat
    warmup_steps: PositiveInt
    pass_decay: Annotated[float, Field(gt=0, le=1)]
    pubchem_molecules: Annotated[int, Field(ge=0)]


class EncoderPretrainingConfig(ConfigModel):
    epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    warmup_steps: PositiveInt
    pass_decay: Annotated[float, Field(gt=0, le=1)]
    replace_fraction: Annotated[float, Field(gt=0, lt=1)]
    donor_window: PositiveInt


class ExperimentConfig(ConfigModel):
    name: str
    seed: StrictInt
    paths: PathsConfig
    spectra: SpectraConfig
    fingerprint: FingerprintConfig
    graph: GraphConfig
    validation: ValidationConfig
    model: ModelConfig
    diffusion: DiffusionConfig
    trainer: TrainerConfig
    generation: GenerationConfig
    pretraining: PretrainingConfig
    encoder_pretraining: EncoderPretrainingConfig

    @property
    def raw_dir(self) -> Path:
        return self.paths.data_root / "raw"

    @property
    def structure_settings(self) -> dict:
        return {
            "fingerprint": self.fingerprint.model_dump(),
            "graph": self.graph.model_dump(),
        }

    @property
    def pretraining_settings(self) -> dict:
        return self.structure_settings | {
            "pubchem_molecules": self.pretraining.pubchem_molecules,
            "seed": self.seed,
        }

    @property
    def structures_dir(self) -> Path:
        version = RULE_VERSIONS["structures"]
        name = f"structures-v{version}-{settings_hash(self.structure_settings)}"
        return self.prepared_root / name

    @property
    def described_dir(self) -> Path:
        version = RULE_VERSIONS["described"]
        name = f"described-v{version}-{settings_hash(self.structure_settings)}"
        return self.prepared_root / name

    @property
    def spectra_dir(self) -> Path:
        settings = self.spectra.model_dump(
            exclude={"min_peaks", "max_precursor_error_ppm"}
        )
        version = RULE_VERSIONS["spectra"]
        return self.prepared_root / f"spectra-v{version}-{settings_hash(settings)}"

    @property
    def pretraining_dir(self) -> Path:
        version = f"{RULE_VERSIONS['described']}.{RULE_VERSIONS['pretraining']}"
        name = f"pretraining-v{version}-{settings_hash(self.pretraining_settings)}"
        return self.prepared_root / name

    @property
    def retrieval_dir(self) -> Path:
        inputs = {
            "structures": self.structures_dir.name,
            "pretraining": self.pretraining_dir.name,
        }
        version = RULE_VERSIONS["retrieval"]
        return self.prepared_root / f"retrieval-v{version}-{settings_hash(inputs)}"

    @property
    def roles_dir(self) -> Path:
        inputs = {
            "structures": self.structures_dir.name,
            "spectra": self.spectra_dir.name,
            "fold_count": self.validation.fold_count,
        }
        version = RULE_VERSIONS["roles"]
        return self.prepared_root / f"roles-v{version}-{settings_hash(inputs)}"

    @property
    def multiplex_dir(self) -> Path:
        inputs = {
            "roles": self.roles_dir.name,
            "spectra": self.spectra.model_dump(
                exclude={"min_peaks", "max_precursor_error_ppm"}
            ),
        }
        version = RULE_VERSIONS["multiplex"]
        return self.prepared_root / f"multiplex-v{version}-{settings_hash(inputs)}"

    @property
    def prepared_root(self) -> Path:
        return self.paths.data_root / "prepared"


def merge(values: dict, changes: dict) -> dict:
    merged = dict(values)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path, *, overrides: dict | None = None) -> ExperimentConfig:
    path = path.expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if overrides:
        raw = merge(raw, overrides)
    return ExperimentConfig.model_validate(raw, context={"config_dir": path.parent})


def parse_value(value: object) -> object:
    if isinstance(value, dict):
        return {key: parse_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [parse_value(item) for item in value]
    return yaml.safe_load(value) if isinstance(value, str) else value


def parse_experiment_arguments[T: BaseModel](options: type[T]) -> tuple[T, dict]:
    parser = type(
        f"{options.__name__}Parser",
        (BaseSettings, ExperimentConfig, options),
        {
            "model_config": SettingsConfigDict(
                cli_kebab_case=True,
                cli_implicit_flags=True,
                cli_hide_none_type=True,
                cli_avoid_json=True,
                json_schema_extra=options.model_config.get("json_schema_extra"),
            )
        },
    )
    given = CliSettingsSource(parser, cli_parse_args=True)()
    arguments = options.model_validate(
        {name: given.pop(name) for name in options.model_fields if name in given}
    )
    overrides = parse_value(given)
    for key, value in overrides.get("paths", {}).items():
        overrides["paths"][key] = str(Path(value).expanduser().resolve())
    return arguments, overrides


class ConfigOptions(BaseModel):
    model_config = describe(
        "Print the effective experiment configuration. A dotted "
        "flag overrides that field of the YAML; the defaults and required marks "
        "shown are the schema's, not the YAML's"
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")


def main() -> None:
    args, overrides = parse_experiment_arguments(ConfigOptions)
    config = load_config(args.config, overrides=overrides)
    print(
        json.dumps(
            {
                "config_file": str(args.config.expanduser().resolve()),
                "overrides": overrides,
                **config.model_dump(mode="json"),
                "structures_dir": str(config.structures_dir),
                "spectra_dir": str(config.spectra_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

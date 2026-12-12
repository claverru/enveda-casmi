import json
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.mist.model import Mist
from enveda_casmi.provenance import sha256_file

RELEASED = Path("data/external/mist/mist_msg_aug.ckpt")


class WiseFtCLI(CLISettings):
    model_config = describe(
        "Builds locked FP-Max WiSE-FT checkpoints: for --kind mist, blends "
        "--base-weight of Mist.released(...).with_cross_residuals() (with mixer "
        "gates anchored to zero) and 1 - --base-weight of a fine-tuned MIST EMA "
        "checkpoint; for --kind enc, blends --base-weight of base joint.pt and "
        "1 - --base-weight of final_cooldown.ckpt on joint.model.* tensors"
    )

    kind: Literal["mist", "enc"] = Field(description="Checkpoint kind to interpolate")
    finetuned: Path = Field(description="Fine-tuned checkpoint path")
    output: Path = Field(description="Output WiSE-FT checkpoint path")
    released: Path = Field(default=RELEASED, description="Released MIST checkpoint")
    base: Path | None = Field(default=None, description="Base joint.pt for --kind enc")
    base_weight: float = Field(default=0.25, ge=0.0, le=1.0, description="Base weight")
    fragments: int = Field(default=64, gt=0, description="MIST merged fragments")
    dropout: float = Field(default=0.15, ge=0.0, lt=1.0, description="MIST dropout")
    rule_version: int = Field(default=2, gt=0, description="Annotation rule version")

    def cli_cmd(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        if self.kind == "mist":
            build_mist(self)
        else:
            build_enc(self)


def build_mist(cli: WiseFtCLI) -> None:
    base = Mist.released(
        cli.released,
        torch.device("cpu"),
        merged=True,
        merged_fragments=cli.fragments,
        annotation_rule_version=cli.rule_version,
    )
    base.settings["dropout"] = cli.dropout
    model = base.with_cross_residuals()
    init_sd = {
        name: (
            torch.zeros_like(param)
            if name.startswith("mixers.") and param.ndim == 1
            else param
        )
        for name, param in model.state_dict().items()
    }
    saved = torch.load(cli.finetuned, map_location="cpu", weights_only=False)
    if "mist_np_ema" in saved:
        ema_sd = saved["mist_np_ema"]
        fallback_sd = saved.get("mist", {}).get("state_dict", {})
        target_sd = {k: ema_sd.get(k, fallback_sd.get(k)) for k in init_sd}
    else:
        target_sd = saved["mist"]["state_dict"]
    missing = [k for k, v in target_sd.items() if v is None]
    if missing:
        raise ValueError(f"{cli.finetuned} missing MIST keys: {missing[:5]}")
    w = cli.base_weight
    blended = {
        k: (w * init_sd[k].float() + (1.0 - w) * target_sd[k].float()).to(
            init_sd[k].dtype
        )
        for k in init_sd
    }
    payload = {
        "mist": {"settings": model.settings, "state_dict": blended},
        "wiseft_name": "v4_w25_p12_imix",
        "base_weight": w,
    }
    if "mist_np_state" in saved:
        payload["score"] = saved["mist_np_state"].get("best")
    torch.save(payload, cli.output)
    Mist.load(cli.output, torch.device("cpu"))
    print(
        json.dumps(
            {
                "kind": "mist",
                "output": str(cli.output),
                "sha256": sha256_file(cli.output),
            }
        ),
        flush=True,
    )


def build_enc(cli: WiseFtCLI) -> None:
    if cli.base is None:
        raise ValueError("--base is required for --kind enc")
    base = torch.load(cli.base, map_location="cpu", weights_only=False)
    finetuned = torch.load(cli.finetuned, map_location="cpu", weights_only=False)
    base_fold = base["hyper_parameters"]["config"]["validation"]["fold"]
    ft_fold = finetuned["hyper_parameters"]["config"]["validation"]["fold"]
    if base_fold != ft_fold:
        raise ValueError(f"fold mismatch: base={base_fold} vs finetuned={ft_fold}")
    base_sd = base["state_dict"]
    ft_sd = finetuned["state_dict"]
    w = cli.base_weight
    blended = {}
    for k, v in ft_sd.items():
        if k.startswith("joint.model."):
            blended[k] = (w * base_sd[k].float() + (1.0 - w) * v.float()).to(v.dtype)
        else:
            blended[k] = v.clone()
    payload = dict(finetuned)
    payload["state_dict"] = blended
    payload["wiseft"] = {"base_weight": w, "v3_weight": 1.0 - w}
    torch.save(payload, cli.output)
    print(
        json.dumps(
            {
                "kind": "enc",
                "fold": base_fold,
                "output": str(cli.output),
                "sha256": sha256_file(cli.output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(WiseFtCLI)

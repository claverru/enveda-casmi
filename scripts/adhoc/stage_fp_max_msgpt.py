import json
import shutil
from pathlib import Path

import numpy as np
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

STOCK = Path("outputs/experiments/msgpt-np/phase1-stock")


class StageFpMaxMsgpt(CLISettings):
    model_config = describe(
        "eval_msgpt.py inputs for an FP-Max arm: phase1-stock's cohort.json and "
        "encoded.npz with the fold0 and mean fingerprints replaced by one arm of "
        "eval_fp_max.py's bench133.npz (row order checked against the cohort)"
    )

    bench: Path = Field(description="bench133.npz of eval_fp_max.py")
    arm: str = Field(default="stage_b1", description="Arm of bench133.npz")
    output: Path = Field(description="Folder to write")

    def cli_cmd(self) -> None:
        saved = np.load(self.bench)
        cohort = json.loads((STOCK / "cohort.json").read_text())
        if [c["mid"] for c in cohort] != list(saved["mids"]):
            raise ValueError("bench133.npz rows differ from the MSGPT cohort")
        values = dict(np.load(STOCK / "encoded.npz"))
        fingerprint = saved[f"arm_{self.arm}"].astype(np.float32)
        values["fold0"] = values["mean"] = fingerprint
        self.output.mkdir(parents=True, exist_ok=True)
        shutil.copy(STOCK / "cohort.json", self.output / "cohort.json")
        np.savez(self.output / "encoded.npz", **values)
        print(json.dumps({"arm": self.arm, "rows": len(cohort)}), flush=True)


if __name__ == "__main__":
    CliApp.run(StageFpMaxMsgpt)

import json
from pathlib import Path

import numpy as np
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

TOP_BITS = 64


class CreditFingerprintCLI(CLISettings):
    model_config = describe(
        "Round-2 fingerprints for sample_joint_novo_lists.py --fingerprints, CPU: per "
        "row P' = (1 - lambda) * input + lambda * presence_score + mu * (credit_score - "
        "blind_score), clipped to [0, 1], with lambda and mu from the rule JSON (keys "
        "lambda, mu); input is the fingerprints.npz of the plain-input sampling run, "
        "the other terms the credit.npz of probe_sample_credit.py (molecule ids = row "
        "index of the round-1 list). Rows without credit (no measured spectrum under a "
        "listed adduct, or no parsed sample) keep the input. Writes the npz in the "
        "fingerprints.npz layout and prints the rows changed and the top-64 overlap"
    )

    input: Path = Field(description="fingerprints.npz of the plain-input run")
    credit: Path = Field(description="credit.npz of probe_sample_credit.py")
    rule: Path = Field(description="JSON with lambda and mu")
    output: Path = Field(description="npz to write")

    def cli_cmd(self) -> None:
        run(self)


def top_overlap(left: np.ndarray, right: np.ndarray) -> float:
    first = np.argpartition(-left, TOP_BITS, axis=1)[:, :TOP_BITS]
    second = np.argpartition(-right, TOP_BITS, axis=1)[:, :TOP_BITS]
    shared = [len(np.intersect1d(a, b)) for a, b in zip(first, second, strict=True)]
    return float(np.mean(shared)) / TOP_BITS


def run(cli: CreditFingerprintCLI) -> None:
    rule = json.loads(cli.rule.read_text())
    weight, slope = float(rule["lambda"]), float(rule["mu"])
    source = np.load(cli.input)
    credit = np.load(cli.credit)
    structures = source["structures"]
    fingerprints = source["fingerprints"].astype(np.float32)
    rows = credit["molecules"].astype(np.int64)
    if not np.array_equal(source["molecules"], np.arange(len(structures))):
        raise ValueError(f"{cli.input}: molecules are not row indices")
    if rows.max() >= len(structures) or not np.array_equal(
        structures[rows], credit["structures"]
    ):
        raise ValueError("credit molecules do not match the input rows")
    covered = credit["presence_score"].sum(axis=1) > 0
    rows = rows[covered]
    before = fingerprints[rows]
    after = np.clip(
        (1 - weight) * before
        + weight * credit["presence_score"][covered]
        + slope * (credit["credit_score"][covered] - credit["blind_score"][covered]),
        0.0,
        1.0,
    ).astype(np.float32)
    fingerprints[rows] = after
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cli.output,
        molecules=source["molecules"],
        structures=structures,
        fingerprints=fingerprints,
    )
    print(
        json.dumps(
            {
                "lambda": weight,
                "mu": slope,
                "rows": len(structures),
                "changed": len(rows),
                "top64_overlap": round(top_overlap(before, after), 4),
                "mean_absolute_change": round(float(np.abs(after - before).mean()), 6),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(CreditFingerprintCLI)

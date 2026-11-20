import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

EVIDENCE = {
    "order": ("value", "score", "unscored"),
    "flags": ("spectral", "spectral_cosine"),
    "priors": ("prior", "chebi", "pubchemlite", "annotations", "coconut"),
    "glacier": (
        "entropy",
        "cosine",
        "predicted_matched",
        "measured_explained",
        "strong_absent",
    ),
    "mist": ("mist_cosine", "blend_cosine"),
    "merged": ("merged_mist_cosine", "merged_blend_cosine"),
    "fragment": ("evidence",),
    "flare": ("flare",),
}
LEADER = ("value", "spectral", "coconut")
SPARSE = ("fragment", "flare")
GATE_NAMES = (
    "margin",
    "spectral_top",
    "leader_coconut",
    "log_size",
    "formula_share",
    "place",
    "same_formula",
)
GUESSES = 25
PENALTY = 1e-2
NEWTON_STEPS = 50
BOOSTER = {
    "objective": "binary",
    "num_leaves": 7,
    "learning_rate": 0.05,
    "min_data_in_leaf": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 0,
    "deterministic": True,
    "num_threads": 4,
    "verbose": -1,
}
ROUNDS = 150


def design_names(groups: tuple[str, ...]) -> list[str]:
    names = [f"d_{name}" for group in groups for name in EVIDENCE[group]]
    names += [f"missing_{group}" for group in groups if group in SPARSE]
    return names + list(GATE_NAMES)


def pairs(frame: pl.DataFrame, groups: tuple[str, ...], depth: int) -> pl.DataFrame:
    names = [name for group in groups for name in EVIDENCE[group]]
    listed = frame.filter(pl.col("place") <= GUESSES)
    leader = listed.filter(pl.col("place") == 1, pl.col("spectral") == 0).select(
        "row",
        leader_formula="formula",
        **{f"l_{name}": name for name in dict.fromkeys((*LEADER, *names))},
    )
    lists = (
        listed.join(leader, on="row")
        .group_by("row")
        .agg(
            formula_share=(pl.col("formula") == pl.col("leader_formula")).mean(),
            second=pl.col("value").filter(pl.col("place") == 2).first(),
        )
    )
    found = (
        listed.filter(pl.col("place").is_between(2, depth))
        .join(leader, on="row")
        .join(lists, on="row")
        .with_columns(
            margin=(pl.col("l_value") - pl.col("second")).fill_null(0.0),
            leader_coconut=pl.col("l_coconut"),
            log_size=pl.col("size").cast(pl.Float64).log(),
            same_formula=(pl.col("formula") == pl.col("leader_formula")).cast(
                pl.Float64
            ),
            place=pl.col("place").cast(pl.Float64),
            **{
                f"d_{name}": (pl.col(name) - pl.col(f"l_{name}")).fill_null(0.0)
                for name in names
            },
            **{
                f"missing_{group}": pl.any_horizontal(
                    pl.col(name).is_null() | pl.col(f"l_{name}").is_null()
                    for name in EVIDENCE[group]
                ).cast(pl.Float64)
                for group in groups
                if group in SPARSE
            },
        )
    )
    columns = design_names(groups)
    return (
        found.select("row", "key", *columns)
        .with_columns(pl.col(columns).cast(pl.Float64).fill_nan(0.0).fill_null(0.0))
        .with_columns(pl.col("place").cast(pl.Int64))
    )


@dataclass
class RankOneJudge:
    names: list[str]
    kind: str
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    booster: lgb.Booster | None
    threshold: float
    depth: int
    mode: str
    groups: tuple[str, ...] = ()

    @classmethod
    def fit(
        cls,
        inputs: np.ndarray,
        labels: np.ndarray,
        weights: np.ndarray,
        names: list[str],
        kind: str,
        depth: int,
    ) -> "RankOneJudge":
        mean = inputs.mean(axis=0)
        scale = inputs.std(axis=0) + 1e-9
        weights = weights / weights.mean()
        if kind == "logistic":
            coefficients, booster = (
                logistic((inputs - mean) / scale, labels, weights),
                None,
            )
        else:
            coefficients = np.zeros(0)
            booster = lgb.train(
                BOOSTER, lgb.Dataset(inputs, labels, weight=weights), ROUNDS
            )
        return cls(names, kind, mean, scale, coefficients, booster, 0.5, depth, "swap")

    def probabilities(self, inputs: np.ndarray) -> np.ndarray:
        if self.booster is not None:
            return self.booster.predict(inputs)
        standard = (inputs - self.mean) / self.scale
        return 1 / (
            1 + np.exp(-(standard @ self.coefficients[:-1] + self.coefficients[-1]))
        )

    def choices(self, found: pl.DataFrame, probabilities: np.ndarray) -> pl.DataFrame:
        return choices(found, probabilities, self.threshold, self.depth)

    def save(self, path: Path) -> None:
        values = {
            "names": self.names,
            "kind": self.kind,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "booster": None if self.booster is None else self.booster.model_to_string(),
            "threshold": self.threshold,
            "depth": self.depth,
            "mode": self.mode,
            "groups": list(self.groups),
        }
        path.write_text(json.dumps(values) + "\n")

    @classmethod
    def load(cls, path: Path) -> "RankOneJudge":
        values = json.loads(path.read_text())
        booster = values["booster"]
        return cls(
            values["names"],
            values["kind"],
            np.array(values["mean"]),
            np.array(values["scale"]),
            np.array(values["coefficients"]),
            None if booster is None else lgb.Booster(model_str=booster),
            values["threshold"],
            values["depth"],
            values["mode"],
            tuple(values["groups"]),
        )


def logistic(inputs: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    design = np.hstack([inputs, np.ones((len(inputs), 1))])
    penalty = np.full(design.shape[1], PENALTY)
    penalty[-1] = 0.0
    beta = np.zeros(design.shape[1])
    total = weights.sum()
    for _ in range(NEWTON_STEPS):
        p = 1 / (1 + np.exp(-(design @ beta)))
        gradient = design.T @ (weights * (p - labels)) / total + penalty * beta
        hessian = (design * (weights * p * (1 - p))[:, None]).T @ design / total
        step = np.linalg.solve(hessian + np.diag(penalty + 1e-9), gradient)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def choices(
    found: pl.DataFrame, probabilities: np.ndarray, threshold: float, depth: int
) -> pl.DataFrame:
    return (
        found.select("row", "place")
        .with_columns(probability=pl.Series(probabilities))
        .filter(pl.col("place") <= depth, pl.col("probability") > threshold)
        .sort("row", "probability", descending=[False, True])
        .group_by("row", maintain_order=True)
        .agg(pl.col("place").first().alias("chosen"))
    )


def moved(truth: pl.Expr, chosen: pl.Expr, mode: str) -> pl.Expr:
    target = 1 if mode == "swap" else 2
    return (
        pl.when(chosen.is_null() | truth.is_null())
        .then(truth)
        .when(truth == chosen)
        .then(target)
        .when((truth >= target) & (truth < chosen))
        .then(truth + 1)
        .otherwise(truth)
    )


def challenged(order: list, chosen: int | None, mode: str) -> list:
    if chosen is None:
        return order
    target = 0 if mode == "swap" else 1
    found = list(order)
    found.insert(target, found.pop(chosen - 1))
    return found


def challenged_list(
    judge: RankOneJudge,
    order: np.ndarray,
    values: np.ndarray,
    columns: dict[str, np.ndarray],
    formulas: np.ndarray,
    spectral_top: float,
) -> np.ndarray:
    top = order[:GUESSES]
    frame = pl.DataFrame(
        {
            "row": np.zeros(len(top), dtype=np.int64),
            "key": [str(index) for index in top],
            "place": np.arange(1, len(top) + 1, dtype=np.int64),
            "value": values[top],
            "size": np.full(len(top), len(order), dtype=np.int64),
            "spectral_top": np.full(len(top), spectral_top),
            "formula": formulas[top].astype(np.int64),
            **{name: column[top] for name, column in columns.items()},
        }
    )
    found = pairs(frame, judge.groups, judge.depth)
    if not found.height:
        return order
    picked = judge.choices(
        found,
        judge.probabilities(found.select(judge.names).to_numpy().astype(np.float64)),
    )
    if not picked.height:
        return order
    return np.array(challenged(order.tolist(), int(picked["chosen"][0]), judge.mode))

import polars as pl

from enveda_casmi.chemistry import metric_key

MAX_GUESSES = 25
SEPARATOR = ";"
CLASSES = ("class 1", "class 2", "class 3")
CLASS_PRIOR = (0.22, 0.325, 0.455)


def board_like_mrr(rows: pl.DataFrame, column: str) -> float:
    kept = rows.filter(
        pl.col("novel") & ((pl.col("class") != "class 2") | ~pl.col("documented"))
    )
    means = [kept.filter(pl.col("class") == name)[column].mean() for name in CLASSES]
    if any(value is None for value in means):
        return float("nan")
    return float(
        sum(prior * value for prior, value in zip(CLASS_PRIOR, means, strict=True))
    )


def reciprocal_rank(guess_keys: list[int | str | None], answer: int | str) -> float:
    for position, key in enumerate(guess_keys, start=1):
        if key == answer:
            return 1 / position
    return 0.0


def parse_guesses(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(SEPARATOR) if item.strip()]


def validate_submission(submission: pl.DataFrame, template: pl.DataFrame) -> None:
    if submission.columns != ["molecule_id", "smiles"]:
        raise ValueError(f"Unexpected columns {submission.columns}")
    if submission.null_count().sum_horizontal().item():
        raise ValueError("Submission holds nulls")
    if submission["molecule_id"].n_unique() != submission.height:
        raise ValueError("Each molecule_id must appear exactly once")
    if set(submission["molecule_id"]) != set(template["molecule_id"]):
        raise ValueError("Submission molecules differ from the template")
    for molecule, raw in submission.iter_rows():
        guesses = parse_guesses(raw)
        if not 1 <= len(guesses) <= MAX_GUESSES:
            raise ValueError(f"{len(guesses)} guesses for {molecule}")


def mean_reciprocal_rank(solution: pl.DataFrame, submission: pl.DataFrame) -> float:
    keys = {}

    def key(smiles: str) -> str | None:
        if smiles not in keys:
            keys[smiles] = metric_key(smiles)
        return keys[smiles]

    guesses = dict(submission.select("molecule_id", "smiles").iter_rows())
    total = 0.0
    for molecule, answer in solution.select("molecule_id", "smiles").iter_rows():
        answer_key = key(answer)
        if answer_key is None:
            raise ValueError(f"Answer for {molecule} cannot be parsed: {answer!r}")
        total += reciprocal_rank(
            [
                key(item)
                for item in parse_guesses(guesses.get(molecule, ""))[:MAX_GUESSES]
            ],
            answer_key,
        )
    return total / solution.height

from pathlib import Path

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COMPETITION_FILES = ("train.parquet", "test.parquet", "sample_submission.csv")
KAGGLE_PYTHON = "3.13"
KAGGLE_PLATFORM = "manylinux_2_28_x86_64"
KAGGLE_INPUT = Path("/kaggle/input")
OFFLINE_WHEELS = (
    "rdkit==2026.3.3",
    "pydantic-settings==2.15.0",
)


def discover_data_root() -> Path:
    matches = sorted(
        {
            path.parent
            for pattern in (
                "*/sample_submission.csv",
                "*/*/sample_submission.csv",
                "*/*/*/sample_submission.csv",
            )
            for path in KAGGLE_INPUT.glob(pattern)
        }
    )
    if len(matches) != 1:
        raise RuntimeError(f"Expected one competition data mount, found {matches}")
    return matches[0]

import collections
import contextlib
import functools
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import io
import json
import multiprocessing
import os
import resource
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import types
import urllib.request
from pathlib import Path

SHARD = int(os.environ.get("MAGMA_SHARD", "0"))
SHARDS = int(os.environ.get("MAGMA_SHARDS", "5"))
MODE = os.environ.get("MAGMA_MODE", "profile")
HOSTS = json.loads(os.environ.get("MAGMA_HOSTS", "[]"))
WORKERS = int(os.environ.get("MAGMA_WORKERS", "4"))
TIMEOUT = float(os.environ.get("MAGMA_TIMEOUT", "600"))
BUDGET = float(os.environ.get("MAGMA_BUDGET_HOURS", "11.0")) * 3600
PART_SPECTRA = int(os.environ.get("MAGMA_PART_SPECTRA", "10000"))
PROFILE_SPECTRA = int(os.environ.get("MAGMA_PROFILE_SPECTRA", "1000"))
PROFILE_STRUCTURES = int(os.environ.get("MAGMA_PROFILE_STRUCTURES", "400"))
STOCK_SEEDS = os.environ.get("MAGMA_STOCK_SEEDS", "0,1").split(",")
STOCK_TIMEOUT = float(os.environ.get("MAGMA_STOCK_TIMEOUT", "1200"))
STAGES = os.environ.get(
    "MAGMA_STAGES", "sample_one_worker,sample_workers,structures_workers,stock"
).split(",")

COMMIT = "e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6"
RDKIT = "rdkit==2026.3.3"
TRAIN_ROWS = 2539608
MAX_PEAKS = 100
PRECURSOR_MARGIN = 2.0
MAGMA_PEAKS = 50
PPM_DIFF = 20
ADDUCTS = {
    "[M+H]+": ("[M+H]+", 1.007276),
    "[M+Na]+": ("[M+Na]+", 22.989218),
    "[M+K]+": ("[M+K]+", 38.963158),
    "[M]+": ("[M]+", -0.000549),
    "[M+NH4]+": ("[M+NH4]+", 18.033823),
    "[M-H2O+H]+": ("[M-H2O+H]+", -17.003289),
    "[M-2H2O+H]+": ("[M+H-2H2O]+", -35.013854),
    "[M-H]-": ("[M-H]-", -1.007276),
    "[M+Cl]-": ("[M+Cl]-", 34.969402),
    "[M+CH2O2-H]-": ("[M+CHO2]-", 44.998203),
    "[M-H2O-H]-": ("[M-H2O-H]-", -19.017841),
}
POSITIVE_ADDUCTS = [name for name in ADDUCTS if name.endswith("+")]
NEGATIVE_ADDUCTS = [name for name in ADDUCTS if name.endswith("-")]
ELECTRON_MASS = 0.000548579909
POSITIVE_UNCORRECTED = ("enveda-180", "enveda-np-examples")
NEGATIVE_UNCORRECTED = ("mona", "msdial", "pluskal_ms2", "riken", "spectraverse")
INSTRUMENTS = {
    "QTOF": "QTOF",
    "Orbitrap": "Orbitrap",
    "IT-FT": "Orbitrap",
    "Unknown": "Orbitrap",
}
COLUMNS = [
    "ingest_lib",
    "normalized_smiles",
    "molecular_formula",
    "inchikey",
    "adduct",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "precursor_mz",
    "collision_energy_ev",
    "instrument_type",
]
WORKING = Path("/kaggle/working")
CODE = Path("/tmp/ms-pred")
STARTED = time.time()
STUB_DIR = Path("/tmp/stubs")
STUBS = 'import importlib\nimport importlib.abc\nimport importlib.machinery\nimport sys\nimport types\n\n\nclass Anything:\n    def __init__(self, *args, **kwargs):\n        pass\n\n    def __call__(self, *args, **kwargs):\n        return Anything()\n\n    def __getattr__(self, name):\n        if name.startswith("__"):\n            raise AttributeError(name)\n        return Anything()\n\n    def __mro_entries__(self, bases):\n        return (object,)\n\n\nclass StubModule(types.ModuleType):\n    __version__ = "0.0"\n\n    def __getattr__(self, name):\n        if name.startswith("__"):\n            raise AttributeError(name)\n        return Anything()\n\n\nclass StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):\n    def __init__(self, root):\n        self.root = root\n\n    def find_spec(self, fullname, path, target=None):\n        if fullname == self.root or fullname.startswith(self.root + "."):\n            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)\n        return None\n\n    def create_module(self, spec):\n        module = StubModule(spec.name)\n        module.__path__ = []\n        return module\n\n    def exec_module(self, module):\n        pass\n\n\nfor name in ("dgl", "torch_scatter", "einops", "pygmtools", "pytorch_lightning"):\n    try:\n        importlib.import_module(name)\n    except ImportError:\n        sys.meta_path.insert(0, StubFinder(name))\n'


def cpu_model() -> str:
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    return next(
        line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")
    )


def setup():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", RDKIT, "pathos"], check=True
    )
    if not CODE.exists():
        url = f"https://github.com/coleygroup/ms-pred/archive/{COMMIT}.tar.gz"
        with (
            urllib.request.urlopen(url) as response,
            tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz") as archive,
        ):
            archive.extractall("/tmp", filter="data")
        Path(f"/tmp/ms-pred-{COMMIT}").rename(CODE)
    STUB_DIR.mkdir(exist_ok=True)
    (STUB_DIR / "magma_stubs.py").write_text(STUBS)
    sys.path.insert(0, str(STUB_DIR))
    importlib.import_module("magma_stubs")
    sys.path.insert(0, str(CODE / "src"))


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Timeout(BaseException):
    pass


def alarm(signum, frame):
    raise Timeout()


class TextFile:
    def __init__(self, text):
        self.text = text

    def read_str(self, name):
        return self.text

    def close(self):
        pass


class TextDir(str):
    def __truediv__(self, other):
        return self


class Proxy(types.ModuleType):
    def __init__(self, base, **overrides):
        super().__init__(base.__name__)
        self._base = base
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._base, name)


def single_pass_hash(engine):
    symbols = list(engine.atom_symbols)
    bonded = engine.bonded_atoms
    bond_to_type = engine.bond_to_type
    label = FRAGMENTATION._hash_label

    def graph_hash(hashes):
        counter = collections.Counter(hashes)
        return label(str(tuple(sorted(counter.items(), key=lambda item: item[0]))))

    def wl_hash(template_fragment):
        hashes = []
        for atom in range(engine.natoms):
            atombit = 1 << atom
            if not atombit & template_fragment:
                hashes.append(symbols[atom])
                continue
            neighbours = []
            for target in bonded[atom]:
                targbit = 1 << target
                if not targbit & template_fragment:
                    continue
                neighbours.append(
                    f"{bond_to_type[targbit | atombit]}_{symbols[target]}"
                )
            hashes.append(label(symbols[atom] + "".join(sorted(neighbours))))
        return graph_hash(hashes)

    return wl_hash


def fast_engine(mol_str, **params):
    engine = FRAGMENTATION.FragmentEngine(mol_str=mol_str, **params)
    engine.wl_hash = functools.cache(single_pass_hash(engine))
    engine.generate_fragments()
    del engine.wl_hash
    return engine


def engine_pair(smiles):
    params = FRAGMENTATION.FRAGMENT_ENGINE_PARAMS
    timings = {"smiles": smiles}
    try:
        begun = time.perf_counter()
        stock = FRAGMENTATION.FragmentEngine(mol_str=smiles, **params)
        stock.generate_fragments()
        timings["stock_seconds"] = time.perf_counter() - begun
        begun = time.perf_counter()
        fast = fast_engine(smiles, **params)
        timings["fast_seconds"] = time.perf_counter() - begun
    except Exception as error:
        timings["error"] = type(error).__name__
        return timings
    timings["atoms"] = int(stock.natoms)
    timings["fragments"] = len(stock.frag_to_entry)
    timings["equal"] = list(stock.frag_to_entry.items()) == list(
        fast.frag_to_entry.items()
    )
    return timings


def engine_probe(source: Path):
    import polars as pl
    from tqdm import tqdm

    smiles = (
        pl.scan_parquet(source)
        .filter(pl.col("adduct").is_in(list(ADDUCTS)))
        .select("normalized_smiles")
        .unique()
        .collect()["normalized_smiles"]
        .sample(PROFILE_STRUCTURES, seed=20261119)
        .to_list()
    )
    context = multiprocessing.get_context("fork")
    with context.Pool(WORKERS, initializer=worker_init) as pool:
        rows = list(
            tqdm(
                pool.imap_unordered(engine_pair, smiles),
                total=len(smiles),
                mininterval=60,
            )
        )
    good = [row for row in rows if "equal" in row]
    stock = sum(row["stock_seconds"] for row in good)
    fast = sum(row["fast_seconds"] for row in good)
    report = {
        "environment": environment(),
        "structures": len(rows),
        "errors": len(rows) - len(good),
        "unequal": sum(not row["equal"] for row in good),
        "stock_seconds": stock,
        "fast_seconds": fast,
        "speedup": stock / fast,
    }
    (WORKING / "engine-probe.json").write_text(json.dumps(rows))
    (WORKING / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


ENGINE = {"key": None, "engine": None, "error": None}


def cached_engine(mol_str, **params):
    key = (mol_str, tuple(sorted(params.items())))
    if ENGINE["key"] != key:
        ENGINE.update(key=key, engine=None, error=None)
        try:
            engine = fast_engine(mol_str, **params)
        except Exception as error:
            ENGINE["error"] = error
        else:
            engine.get_frag_masses = functools.cache(engine.get_frag_masses)
            engine.generate_fragments = lambda: None
            ENGINE["engine"] = engine
    if ENGINE["error"] is not None:
        raise ENGINE["error"]
    return ENGINE["engine"]


def import_ms_pred():
    global COMMON, FRAGMENTATION, RUN_MAGMA, ASSIGN
    from ms_pred import common
    from ms_pred.magma import fragmentation, run_magma

    COMMON, FRAGMENTATION, RUN_MAGMA = common, fragmentation, run_magma
    ASSIGN = load_script(
        CODE / "data_scripts/forms/01_assign_subformulae.py", "assign_subformulae"
    )
    text_common = Proxy(common, HDF5Dataset=TextFile)
    RUN_MAGMA.common = text_common
    RUN_MAGMA.fragmentation = Proxy(fragmentation, FragmentEngine=cached_engine)
    ASSIGN.common = text_common


def check_adducts():
    checks = {}
    for ours, (theirs, shift) in ADDUCTS.items():
        difference = abs(COMMON.ion2mass[theirs] - shift)
        if difference > 1e-3 or theirs not in COMMON.ion2onehot_pos:
            raise ValueError(
                f"{ours} -> {theirs}: shift {shift} vs {COMMON.ion2mass[theirs]}"
            )
        checks[ours] = {"ms_pred": theirs, "shift_difference": round(difference, 7)}
    return checks


def shard_of(key: str) -> int:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % SHARDS


def read_rows(source: Path, keep):
    import polars as pl

    frame = pl.scan_parquet(source).with_row_index("row")
    total = frame.select(pl.len()).collect().item()
    if total != TRAIN_ROWS:
        raise ValueError(f"train.parquet has {total} rows")
    rows = keep(frame.select("row", *COLUMNS)).collect()
    return rows


def prepared(rows):
    import polars as pl

    positive = pl.col("ingest_lib").is_in(POSITIVE_UNCORRECTED) & pl.col(
        "adduct"
    ).is_in(POSITIVE_ADDUCTS)
    negative = pl.col("ingest_lib").is_in(NEGATIVE_UNCORRECTED) & pl.col(
        "adduct"
    ).is_in(NEGATIVE_ADDUCTS)
    rows = rows.with_columns(
        peak_shift=pl.when(positive)
        .then(-ELECTRON_MASS)
        .when(negative)
        .then(ELECTRON_MASS)
        .otherwise(0.0),
        precursor_shift=pl.when(positive).then(-ELECTRON_MASS).otherwise(0.0),
    )
    peaks = (
        rows.select(
            "row",
            "precursor_mz",
            "peak_shift",
            mz=pl.col("ms2_mzs"),
            intensity=pl.col("ms2_normalized_intensities"),
        )
        .explode("mz", "intensity")
        .filter(
            (pl.col("mz") > 0)
            & (pl.col("mz") <= pl.col("precursor_mz") + PRECURSOR_MARGIN)
        )
        .sort("row", "intensity", descending=[False, True])
        .with_columns(position=pl.col("row").cum_count().over("row") - 1)
        .filter(pl.col("position") < MAX_PEAKS)
        .group_by("row", maintain_order=True)
        .agg(
            mzs=(pl.col("mz") + pl.col("peak_shift")).cast(pl.Float32).cast(pl.Float64),
            intensities=pl.col("intensity").cast(pl.Float32).cast(pl.Float64),
        )
    )
    tof = pl.col("instrument_type").fill_null("").str.strip_chars().str.to_lowercase()
    timstof = pl.col("instrument_type").fill_null("").str.contains("(?i)tims") | (
        pl.col("instrument_type").fill_null("") == "ToF"
    )
    instrument = (
        pl.when(timstof)
        .then(pl.lit("QTOF"))
        .when(tof.str.contains("itft") | tof.str.contains("it-ft"))
        .then(pl.lit("IT-FT"))
        .when(tof.str.contains("tof"))
        .then(pl.lit("QTOF"))
        .when(tof.str.contains(r"orbitrap|qft|exactive|qehf|hybrid ft|-ft$|\bft\b"))
        .then(pl.lit("Orbitrap"))
        .otherwise(pl.lit("Unknown"))
    )
    energy = (
        pl.col("collision_energy_ev")
        .list.mean()
        .cast(pl.Float32)
        .round(0)
        .clip(1)
        .cast(pl.Int32)
    )
    return (
        rows.drop("ms2_mzs", "ms2_normalized_intensities", "peak_shift")
        .with_columns(
            spec=pl.format("casmi{}", pl.col("row")),
            ionization=pl.col("adduct").replace_strict(
                {k: v[0] for k, v in ADDUCTS.items()}, default=None
            ),
            instrument=instrument.replace_strict(INSTRUMENTS),
            ce=pl.when(energy.is_null())
            .then(pl.lit("nan"))
            .otherwise(energy.cast(pl.String)),
            precursor=(pl.col("precursor_mz") + pl.col("precursor_shift"))
            .cast(pl.Float32)
            .cast(pl.Float64),
        )
        .drop("precursor_shift")
        .join(peaks, on="row", how="left")
        .with_columns(count=pl.col("mzs").list.len().fill_null(0))
    )


def labels_frame(table):
    import polars as pl

    return table.select(
        "spec",
        dataset=pl.lit("casmi"),
        ionization="ionization",
        formula="molecular_formula",
        smiles="normalized_smiles",
        inchikey="inchikey",
        instrument="instrument",
        collision_energies=pl.format("['{}']", pl.col("ce")),
        precursor="precursor",
    )


def ms_text(name, formula, precursor, adduct, ce, mzs, intensities):
    return COMMON.spec_to_ms_str(
        [(f"collision {ce}", list(zip(mzs, intensities)))],
        {
            "compound": name,
            "formula": formula,
            "parentmass": precursor,
            "ionization": adduct,
        },
    )


DATA = {}


def label_group(span):
    start, end = span
    data = DATA
    smiles = data["smiles"][start]
    begun = time.perf_counter()
    status = None
    signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
    try:
        cached_engine(smiles, **FRAGMENTATION.FRAGMENT_ENGINE_PARAMS)
    except Timeout:
        status = "timeout"
        ENGINE.update(key=None, engine=None, error=None)
    except Exception:
        status = "parse"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    engine_seconds = time.perf_counter() - begun
    fragments = (
        0 if ENGINE["engine"] is None or status else len(ENGINE["engine"].frag_to_entry)
    )
    results = []
    seen = {}
    matched = time.perf_counter()
    for index in range(start, end):
        name = data["spec"][index]
        low, high = int(data["offsets"][index]), int(data["offsets"][index + 1])
        mzs = data["mz_flat"][low:high].tolist()
        intensities = data["intensity_flat"][low:high].tolist()
        adduct = data["ionization"][index]
        ce = data["ce"][index]
        text = ms_text(
            name,
            data["formula"][index],
            data["precursor"][index],
            adduct,
            ce,
            mzs,
            intensities,
        )
        subform = subformula(name, text, data["formula"][index], adduct, smiles)
        if status:
            results.append((name, None, status, subform))
            continue
        key = (adduct, ce, data["precursor"][index], tuple(mzs), tuple(intensities))
        if key in seen:
            trees, cause = seen[key]
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                output = RUN_MAGMA.magma_augmentation(
                    f"{name}.ms",
                    TextDir(text),
                    {name: smiles},
                    {name: adduct},
                    max_peaks=MAGMA_PEAKS,
                    ppm_diff=PPM_DIFF,
                    merge_specs=False,
                )
            if output is None:
                trees, cause = [], "no_peaks"
            else:
                trees = [tree for _, tree in output[1]]
                cause = None if trees else "no_tree"
            seen[key] = trees, cause
        results.append((name, trees, cause, subform))
    stats = {
        "atoms": None
        if ENGINE["engine"] is None or status
        else int(ENGINE["engine"].natoms),
        "fragments": fragments,
        "spectra": end - start,
        "engine_seconds": engine_seconds,
        "match_seconds": time.perf_counter() - matched,
        "status": status,
        "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    return results, stats


def subformula(name, text, formula, adduct, smiles):
    _, specs = ASSIGN.process_spec_file(name, TextDir(text))
    out = []
    for colli_eng, spec in specs.items():
        output = ASSIGN.get_output_dict(
            spec_name=f"{name}_collision {colli_eng}",
            spec=spec.spec,
            form=formula,
            mass_diff_type="ppm",
            mass_diff_thresh=10,
            inten_thresh=0.001,
            max_formulae=50,
            adduct_type=adduct,
            use_all=True,
            smiles=smiles,
            use_magma=False,
        )
        out.append((f"{output['spec_name']}.json", json.dumps(output, indent=4)))
    return out


def worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    signal.signal(signal.SIGALRM, alarm)
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def tree_db(path: Path):
    return COMMON.PredSpecDB(
        path,
        mode="w",
        has_probs=False,
        has_brokens=True,
        has_masses=True,
        has_masses_no_adduct=True,
        has_frag_form_vecs=True,
        has_frags=True,
        has_intens=True,
    )


def load_data(table):
    import numpy as np

    DATA.clear()
    for column in (
        "spec",
        "ionization",
        "ce",
        "molecular_formula",
        "normalized_smiles",
    ):
        DATA[
            {"molecular_formula": "formula", "normalized_smiles": "smiles"}.get(
                column, column
            )
        ] = table[column].to_list()
    DATA["precursor"] = table["precursor"].to_list()
    lengths = table["mzs"].list.len().to_numpy()
    DATA["offsets"] = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype(
        np.int64
    )
    DATA["mz_flat"] = table["mzs"].explode().to_numpy()
    DATA["intensity_flat"] = table["intensities"].explode().to_numpy()


def spans(table):
    import numpy as np

    smiles = table["normalized_smiles"].to_numpy()
    edges = np.flatnonzero(smiles[1:] != smiles[:-1]) + 1
    bounds = np.concatenate([[0], edges, [len(smiles)]])
    return list(zip(bounds[:-1].tolist(), bounds[1:].tolist()))


def run_parts(table, output: Path, workers: int, log):
    from tqdm import tqdm

    parts_dir = output / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    load_data(table)
    groups = spans(table)
    parts, current, size = [], [], 0
    for span in groups:
        current.append(span)
        size += span[1] - span[0]
        if size >= PART_SPECTRA:
            parts.append(current)
            current, size = [], 0
    if current:
        parts.append(current)
    restore_parts(parts_dir)
    todo = [
        index
        for index in range(len(parts))
        if not (parts_dir / f"done-{index:05d}.json").exists()
    ]
    tasks = [(index, span) for index in todo for span in parts[index]]
    remaining = {index: len(parts[index]) for index in todo}
    writers = {}
    counts = {}
    stopped = False
    write_seconds = 0.0
    signal.signal(signal.SIGALRM, alarm)
    context = multiprocessing.get_context("fork")
    pool = context.Pool(workers, initializer=worker_init) if workers > 1 else None
    mapper = (
        pool.imap(label_group, [span for _, span in tasks], chunksize=1)
        if pool
        else map(label_group, [span for _, span in tasks])
    )
    bar = tqdm(
        total=sum(span[1] - span[0] for _, span in tasks),
        mininterval=60,
        desc=f"shard {SHARD}",
    )
    try:
        for (index, span), (results, stats) in zip(tasks, mapper):
            begun = time.perf_counter()
            if index not in writers:
                writers[index] = (
                    tree_db(parts_dir / f"magma_tree_part{index:05d}.hdf5"),
                    COMMON.HDF5Dataset(
                        parts_dir / f"no_subform_part{index:05d}.hdf5", mode="w"
                    ),
                )
                counts[index] = {}
            trees, subforms = writers[index]
            for name, specs, cause, subform in results:
                for spec in specs or []:
                    trees.write(name, spec)
                for key, value in subform:
                    subforms.write_str(key, value)
                label = cause or "labelled"
                counts[index][label] = counts[index].get(label, 0) + 1
                counts[index]["subform"] = counts[index].get("subform", 0) + len(
                    subform
                )
            write_seconds += time.perf_counter() - begun
            log(stats)
            bar.update(span[1] - span[0])
            remaining[index] -= 1
            if remaining[index] == 0:
                trees.close()
                subforms.close()
                del writers[index]
                (parts_dir / f"done-{index:05d}.json").write_text(
                    json.dumps(counts.pop(index))
                )
                if time.time() - STARTED > BUDGET:
                    stopped = True
                    break
    finally:
        bar.close()
        if pool:
            pool.terminate()
        for trees, subforms in writers.values():
            trees.close()
            subforms.close()
    done = sorted(parts_dir.glob("done-*.json"))
    return len(parts), done, stopped, write_seconds


def restore_parts(parts_dir: Path):
    for done in sorted(Path("/kaggle/input").rglob(f"shard-{SHARD}/parts/done-*.json")):
        index = done.stem.split("-")[1]
        if (parts_dir / done.name).exists():
            continue
        for stem in (f"magma_tree_part{index}.hdf5", f"no_subform_part{index}.hdf5"):
            shutil.copy2(done.parent / stem, parts_dir / stem)
        shutil.copy2(done, parts_dir / done.name)


def merge(output: Path):
    import h5py

    parts_dir = output / "parts"
    (output / "magma_outputs").mkdir(exist_ok=True)
    (output / "subformulae").mkdir(exist_ok=True)
    tree_path = output / "magma_outputs" / "magma_tree.hdf5"
    subform_path = output / "subformulae" / "no_subform.hdf5"
    manifest = COMMON.misc_utils._MANIFEST_GROUP
    with h5py.File(tree_path, "w") as target:
        for index, part in enumerate(sorted(parts_dir.glob("magma_tree_part*.hdf5"))):
            with h5py.File(part, "r") as source:
                if index == 0:
                    for key, value in source.attrs.items():
                        target.attrs[key] = value
                for key in source:
                    if key != manifest:
                        source.copy(source[key], target, name=key)
        built = COMMON.misc_utils._build_manifest_from_old_structure(target)
        COMMON.misc_utils._embed_manifest_into_h5(target, built, tree_path)
    with h5py.File(subform_path, "w") as target:
        for part in sorted(parts_dir.glob("no_subform_part*.hdf5")):
            with h5py.File(part, "r") as source:
                for key in source:
                    source.copy(source[key], target, name=key)
    legacy = COMMON.HDF5Dataset(tree_path)
    first = next(name for name in legacy.get_all_names() if name != manifest)
    if not isinstance(legacy.h5_obj[first], h5py.Group):
        raise TypeError("merged tree is not in the PredSpecDB layout")
    legacy.close()
    database = COMMON.PredSpecDB(tree_path)
    names = database.get_all_names()
    entries = sum(len(database.get_entries(name)[0]) for name in names)
    return {"trees": len(names), "tree_entries": entries}


def compare_files(left: Path, right: Path, manifest=None):
    import h5py
    import numpy as np

    differences = []

    def collect(handle):
        items = {}

        def visit(name, obj):
            if manifest and name.split("/")[0] == manifest:
                return
            attrs = {
                key: repr(np.asarray(value).tolist())
                for key, value in obj.attrs.items()
            }
            data = obj[()] if isinstance(obj, h5py.Dataset) else None
            items[name] = (attrs, data)

        handle.visititems(visit)
        return items

    with h5py.File(left, "r") as a, h5py.File(right, "r") as b:
        first, second = collect(a), collect(b)
    if set(first) != set(second):
        differences.append(
            {
                "only_left": sorted(set(first) - set(second))[:10],
                "only_right": sorted(set(second) - set(first))[:10],
            }
        )
    for name in sorted(set(first) & set(second)):
        attrs_a, data_a = first[name]
        attrs_b, data_b = second[name]
        same_data = (data_a is None and data_b is None) or (
            data_a is not None
            and data_b is not None
            and np.array_equal(np.asarray(data_a), np.asarray(data_b))
        )
        if attrs_a != attrs_b or not same_data:
            differences.append(name)
    return {
        "items": len(first),
        "different": len(differences),
        "examples": differences[:10],
    }


def compare_trees(left: Path, right: Path):
    import h5py
    import numpy as np

    def rows(group):
        count = group["f"].shape[0]
        return np.unique(
            np.concatenate(
                [
                    np.asarray(group[name][()]).reshape(count, -1).astype(np.float64)
                    for name in sorted(group)
                ],
                axis=1,
            ),
            axis=0,
        )

    groups = different = 0
    examples = []
    with h5py.File(left, "r") as a, h5py.File(right, "r") as b:
        specs = sorted(name for name in a if not name.startswith("__"))
        if specs != sorted(name for name in b if not name.startswith("__")):
            return {"groups": None, "different": "spec sets differ"}
        for spec in specs:
            for energy in sorted(set(a[spec]) | set(b[spec])):
                groups += 1
                if energy not in a[spec] or energy not in b[spec]:
                    same = False
                else:
                    first, second = a[spec][energy], b[spec][energy]
                    same = (
                        sorted(first) == sorted(second)
                        and {
                            k: repr(np.asarray(v).tolist())
                            for k, v in first.attrs.items()
                        }
                        == {
                            k: repr(np.asarray(v).tolist())
                            for k, v in second.attrs.items()
                        }
                        and np.array_equal(rows(first), rows(second))
                    )
                if not same:
                    different += 1
                    examples.append(f"{spec}/{energy}")
    return {"groups": groups, "different": different, "examples": examples[:10]}


def stock_python(script: str) -> list[str]:
    launcher = (
        f"import sys, runpy; sys.path.insert(0, {str(STUB_DIR)!r}); import magma_stubs; "
        f"sys.argv = [{script!r}, *sys.argv[1:]]; runpy.run_path({script!r}, run_name='__main__')"
    )
    return [sys.executable, "-c", launcher]


def stock_run(table, directory: Path, seed: str):
    import h5py

    directory.mkdir(parents=True, exist_ok=True)
    labels_frame(table).write_csv(directory / "labels.tsv", separator="\t")
    with h5py.File(directory / "spec_files.hdf5", "w"):
        pass
    spec_files = COMMON.HDF5Dataset(directory / "spec_files.hdf5", mode="w")
    for row in table.iter_rows(named=True):
        spec_files.write_str(
            f"{row['spec']}.ms",
            ms_text(
                row["spec"],
                row["molecular_formula"],
                row["precursor"],
                row["ionization"],
                row["ce"],
                row["mzs"],
                row["intensities"],
            ),
        )
    spec_files.close()
    (STUB_DIR / "sitecustomize.py").write_text("import magma_stubs\n")
    env = os.environ | {
        "PYTHONPATH": f"{STUB_DIR}:{CODE / 'src'}",
        "PYTHONHASHSEED": seed,
    }
    timings = {}
    log = (directory / "stock.log").open("w")
    begun = time.perf_counter()
    subprocess.run(
        [
            *stock_python("src/ms_pred/magma/run_magma.py"),
            "--spectra-dir",
            str(directory / "spec_files.hdf5"),
            "--output-dir",
            str(directory / "magma_outputs"),
            "--spec-labels",
            str(directory / "labels.tsv"),
            "--max-peaks",
            str(MAGMA_PEAKS),
            "--ppm-diff",
            str(PPM_DIFF),
            "--workers",
            str(WORKERS),
        ],
        cwd=CODE,
        env=env,
        check=True,
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=STOCK_TIMEOUT,
    )
    timings["run_magma_seconds"] = time.perf_counter() - begun
    (directory / "subformulae").mkdir(exist_ok=True)
    begun = time.perf_counter()
    subprocess.run(
        [
            *stock_python("data_scripts/forms/01_assign_subformulae.py"),
            "--data-dir",
            str(directory),
            "--labels-file",
            str(directory / "labels.tsv"),
            "--use-all",
            "--output-dir-name",
            "no_subform.hdf5",
            "--num-workers",
            str(WORKERS),
        ],
        cwd=CODE,
        env=env,
        check=True,
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=STOCK_TIMEOUT,
    )
    timings["assign_subformulae_seconds"] = time.perf_counter() - begun
    log.close()
    return timings


def environment():
    import h5py
    import numpy
    import pandas
    import polars
    import rdkit

    return {
        "cpu_model": cpu_model(),
        "cpus": os.cpu_count(),
        "ms_pred_commit": COMMIT,
        "rdkit": rdkit.__version__,
        "h5py": h5py.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "polars": polars.__version__,
        "python": sys.version.split()[0],
        "workers": WORKERS,
        "timeout_seconds": TIMEOUT,
    }


def summarise(stats):
    import numpy as np

    engine = np.array([item["engine_seconds"] for item in stats])
    match = np.array([item["match_seconds"] for item in stats])
    spectra = np.array([item["spectra"] for item in stats])
    if not len(stats):
        return {}
    order = np.argsort(engine)[::-1]
    return {
        "structures": len(stats),
        "spectra": int(spectra.sum()),
        "engine_seconds_total": float(engine.sum()),
        "match_seconds_total": float(match.sum()),
        "engine_seconds_quantiles": np.quantile(engine, [0.5, 0.9, 0.99, 1.0])
        .round(3)
        .tolist(),
        "match_seconds_per_spectrum": float(match.sum() / max(spectra.sum(), 1)),
        "slowest_share_1pct": float(
            engine[order[: max(1, len(order) // 100)]].sum() / max(engine.sum(), 1e-9)
        ),
        "slowest": [stats[index] for index in order[:5]],
        "max_rss_mb": max(item["rss_mb"] for item in stats),
        "statuses": {
            str(key): sum(1 for item in stats if item["status"] == key)
            for key in {item["status"] for item in stats}
        },
    }


def profile(source: Path):
    import polars as pl

    rng_seed = 20261119
    keys = (
        pl.scan_parquet(source)
        .select("adduct", "normalized_smiles")
        .with_row_index("row")
        .collect()
    )
    eligible = keys.filter(pl.col("adduct").is_in(list(ADDUCTS)))
    sample_rows = eligible.sample(PROFILE_SPECTRA, seed=rng_seed)["row"]
    structures = (
        eligible["normalized_smiles"].unique().sample(PROFILE_STRUCTURES, seed=rng_seed)
    )
    structure_rows = eligible.filter(
        pl.col("normalized_smiles").is_in(structures.implode())
    )["row"]
    report = {"environment": environment(), "adducts": check_adducts()}
    wanted = pl.concat([sample_rows, structure_rows]).unique()
    rows = read_rows(
        source, lambda frame: frame.filter(pl.col("row").is_in(wanted.implode()))
    )
    table = prepared(rows).filter(pl.col("count") > 0).sort("normalized_smiles", "row")
    sample = table.filter(pl.col("row").is_in(sample_rows.implode()))
    grouped = table.filter(pl.col("row").is_in(structure_rows.implode()))
    report["sample_rows"] = sample.height
    report["structure_sample"] = {
        "structures": grouped["normalized_smiles"].n_unique(),
        "spectra": grouped.height,
    }

    for label, frame, workers in (
        ("sample_one_worker", sample, 1),
        ("sample_workers", sample, WORKERS),
        ("structures_workers", grouped, WORKERS),
    ):
        if label not in STAGES:
            continue
        output = WORKING / "profile" / label
        stats = []
        begun = time.perf_counter()
        _, done, _, write_seconds = run_parts(frame, output, workers, stats.append)
        seconds = time.perf_counter() - begun
        counts = {}
        for path in done:
            for key, value in json.loads(path.read_text()).items():
                counts[key] = counts.get(key, 0) + value
        merge_begun = time.perf_counter()
        merged = merge(output)
        report[label] = {
            "seconds": seconds,
            "spectra_per_second": frame.height / seconds,
            "write_seconds": write_seconds,
            "merge_seconds": time.perf_counter() - merge_begun,
            "counts": counts,
            "merged": merged,
            "tree_bytes_per_spectrum": (output / "magma_outputs/magma_tree.hdf5")
            .stat()
            .st_size
            / frame.height,
            "subform_bytes_per_spectrum": (output / "subformulae/no_subform.hdf5")
            .stat()
            .st_size
            / frame.height,
            "summary": summarise(stats),
        }
        (WORKING / "profile" / f"{label}-structures.json").write_text(json.dumps(stats))
        print(json.dumps({label: report[label]}, indent=1, default=str), flush=True)
        (WORKING / "report.json").write_text(json.dumps(report, indent=1, default=str))

    if "stock" not in STAGES:
        return
    tree_file = "magma_outputs/magma_tree.hdf5"
    subform_file = "subformulae/no_subform.hdf5"
    ours = WORKING / "profile" / "sample_workers"
    runs = {}
    for seed in STOCK_SEEDS:
        stock = WORKING / "profile" / f"stock-{seed}"
        begun = time.perf_counter()
        try:
            report[f"stock-{seed}"] = stock_run(sample, stock, seed)
        except subprocess.SubprocessError as error:
            report[f"stock-{seed}_failure"] = {
                "error": repr(error),
                "log_tail": (stock / "stock.log").read_text()[-20000:],
            }
            print(json.dumps(report[f"stock-{seed}_failure"], indent=1), flush=True)
            (WORKING / "report.json").write_text(
                json.dumps(report, indent=1, default=str)
            )
            return
        report[f"stock-{seed}"]["spectra_per_second"] = sample.height / (
            time.perf_counter() - begun
        )
        runs[f"stock-{seed}"] = stock
    runs["ours"] = ours
    names = list(runs)
    report["equality"] = {}
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            report["equality"][f"{left} vs {right}"] = {
                "magma_tree": compare_files(
                    runs[left] / tree_file,
                    runs[right] / tree_file,
                    COMMON.misc_utils._MANIFEST_GROUP,
                ),
                "magma_tree_ignoring_row_order": compare_trees(
                    runs[left] / tree_file, runs[right] / tree_file
                ),
                "no_subform": compare_files(
                    runs[left] / subform_file, runs[right] / subform_file
                ),
            }
    print(json.dumps(report["equality"], indent=1, default=str), flush=True)
    (WORKING / "report.json").write_text(json.dumps(report, indent=1, default=str))
    for path in (WORKING / "profile").glob("*/spec_files.hdf5"):
        path.unlink()


def full(source: Path):
    import polars as pl

    output = WORKING / f"shard-{SHARD}"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "shard": SHARD,
        "shards": SHARDS,
        "environment": environment(),
        "adducts": check_adducts(),
    }
    keys = (
        pl.scan_parquet(source)
        .select("inchikey")
        .unique()
        .collect()["inchikey"]
        .to_list()
    )
    mine = [key for key in keys if shard_of(key) == SHARD]
    rows = read_rows(source, lambda frame: frame.filter(pl.col("inchikey").is_in(mine)))
    report["rows_in"] = rows.height
    table = prepared(rows)
    del rows
    known = table.filter(pl.col("ionization").is_not_null())
    report["skipped_adduct"] = table.height - known.height
    report["skipped_adduct_by_name"] = dict(
        table.filter(pl.col("ionization").is_null())
        .group_by("adduct")
        .len()
        .sort("len", descending=True)
        .iter_rows()
    )
    report["skipped_no_peaks_prepared"] = known.filter(pl.col("count") == 0).height
    table = known.filter(pl.col("count") > 0).sort("normalized_smiles", "row")
    del known
    report["missing_energy_rows"] = table.filter(pl.col("ce") == "nan").height
    labels_frame(table).write_csv(output / "labels.tsv", separator="\t")
    report["labels_rows"] = table.height
    stats = []
    begun = time.perf_counter()
    total, done, stopped, write_seconds = run_parts(
        table, output, WORKERS, stats.append
    )
    seconds = time.perf_counter() - begun
    counts = {}
    for path in done:
        for key, value in json.loads(path.read_text()).items():
            counts[key] = counts.get(key, 0) + value
    report |= {
        "parts": total,
        "parts_done": len(done),
        "complete": len(done) == total,
        "stopped_on_budget": stopped,
        "seconds_this_session": seconds,
        "spectra_per_second": sum(item["spectra"] for item in stats) / seconds,
        "write_seconds": write_seconds,
        "counts": counts,
        "rows_labelled": counts.get("labelled", 0),
        "skipped": {
            "adduct": report["skipped_adduct"],
            "no_peaks": report["skipped_no_peaks_prepared"] + counts.get("no_peaks", 0),
            "parse": counts.get("parse", 0),
            "timeout": counts.get("timeout", 0),
            "no_tree": counts.get("no_tree", 0),
        },
        "summary": summarise(stats),
    }
    (output / f"structures-{int(STARTED)}.json").write_text(json.dumps(stats))
    if report["complete"]:
        report["merged"] = merge(output)
        shutil.rmtree(output / "parts")
    (output / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "summary"}, indent=1, default=str
        ),
        flush=True,
    )


def main():
    model = cpu_model()
    if HOSTS and not any(host in model for host in HOSTS):
        print("rejected host:", model)
        return
    print("host:", model, flush=True)
    setup()
    import_ms_pred()
    source = next(Path("/kaggle/input").rglob("train.parquet"))
    if MODE == "profile":
        profile(source)
    elif MODE == "engine":
        engine_probe(source)
    else:
        full(source)


if __name__ == "__main__":
    main()

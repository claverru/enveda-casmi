import argparse
import json
import sys
from pathlib import Path

import polars as pl

from scripts.pipeline.glacier5_rerank import _batch_metric_keys, score_candidates_5fold


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-dependency Kaggle CLI for 5-fold fine-tuned 10-adduct ConditionedGlacier M3b scoring"
    )
    parser.add_argument("--test-parquet", required=True)
    parser.add_argument("--submissions", required=True)
    parser.add_argument("--glaciers", required=True)
    parser.add_argument("--output-parquet", required=True)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--molecules-filter", default="")
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--instrument-override", default="")
    parser.add_argument("--amp-dtype", default="auto")
    parser.add_argument("--slot-amp-dtype", default="auto")
    parser.add_argument("--batch-pairs", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    sub_paths = [Path(p) for p in json.loads(args.submissions)]
    gl_paths = [Path(p) for p in json.loads(args.glaciers)]
    allow_mids = set(json.loads(args.molecules_filter)) if args.molecules_filter else None

    raw_lists: list[tuple[str, list[str]]] = []
    all_smis: set[str] = set()
    for sp in sub_paths:
        df = pl.read_csv(sp, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
        for mid, raw in df.select("molecule_id", "smiles").iter_rows():
            m = str(mid)
            if allow_mids is not None and m not in allow_mids:
                continue
            toks = [x.strip() for x in raw.split(";") if x.strip()][: args.top_k]
            raw_lists.append((m, toks))
            all_smis.update(toks)

    mk_map = _batch_metric_keys(all_smis, args.workers)
    cands_by_mid: dict[str, list[str]] = {}
    seen_keys: dict[str, set[str]] = {}
    for mid, toks in raw_lists:
        bucket = cands_by_mid.setdefault(mid, [])
        sk = seen_keys.setdefault(mid, set())
        for smi in toks:
            k = mk_map.get(smi) or f"raw:{smi}"
            if k not in sk:
                sk.add(k)
                bucket.append(smi)

    results, stats = score_candidates_5fold(
        Path(args.test_parquet),
        cands_by_mid,
        gl_paths,
        instrument_override=args.instrument_override,
        amp_dtype=args.amp_dtype,
        slot_amp_dtype=args.slot_amp_dtype,
        batch_pairs=args.batch_pairs,
        workers=args.workers,
        threads=args.threads,
    )

    rows = []
    json_out: dict[str, dict[str, float]] = {}
    for mid, smap in results.items():
        jmap = json_out.setdefault(mid, {})
        for smi, rec in smap.items():
            mk = mk_map.get(smi) or ""
            rows.append({"molecule_id": mid, "smiles": smi, "metric_key": mk, **rec})
            jmap[smi] = float(rec["entropy"])
            if mk:
                jmap[mk] = float(rec["entropy"])

    out_pq = Path(args.output_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    out_df = pl.DataFrame(rows) if rows else pl.DataFrame(schema={"molecule_id": pl.String, "smiles": pl.String})
    out_df.write_parquet(out_pq)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(json_out))
    stats["rows_written"] = out_df.height
    out_pq.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    sys.exit(main())

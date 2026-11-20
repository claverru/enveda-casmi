# Pretraining caches

How the decoder pretraining caches are built on Kaggle CPUs (`scripts/tools/stage_pretraining_shards.py`,
`describe_shard.py`, `merge_pretraining_shards.py`), their timings and sizes, the cache-build speed probes, the
additive described store and the compact cache format. Which caches exist now is in the [registry](registry.md); the
pretrainings that use them are in [Decoder pretraining at 5M](../validation/runs/decoder-pretraining-5m.md) and
[Full-cache pretraining](../validation/runs/full-cache-pretraining.md).

## Builds

5M pretraining cache, built 2026-11-03 on Kaggle CPUs for `pretrain-coconut` with
`--pretraining.pubchem-molecules 5000000`: `stage_pretraining_shards.py` wrote the 738,793 COCONUT and 5M seeded
PubChem SMILES, code and wheels to the private dataset `claverru/casmi-pretraining-smiles` and one kernel per
interleaved shard, `claverru/casmi-pretraining-shard-000` to `-019`; each ran `describe_shard.py` on 286,940
SMILES in about 50 minutes on 4 CPUs (28 minutes on two faster hosts). Kaggle allows 5 batch CPU sessions at once,
so 20 shards took 3 h 45 min. `merge_pretraining_shards.py` removed the labelled keys locally in 64 s, peak RSS
11.3 GB including memory-mapped output, and wrote 4,381,818 structures to `data/prepared/pretraining-v1.1-4a732d200b2c`,
byte-identical in format to `write_structures`, which now shares its writer.

15M pretraining cache, built 2026-11-04 the same way for `--pretraining.pubchem-molecules 15000000` (same seed
and selection): dataset `claverru/casmi-pretraining-15m`, 40 kernels `claverru/casmi-pretraining-15m-shard-000`
to `-039` of about 393,000 SMILES each, after an exact pre-filter that skips tautomer canonicalisation for SMILES
`describe_structure` would reject anyway (11% faster). Shards took 31-67 minutes, median 53; the 40 took 7 h 09 min
at 5 sessions, with no failures or relaunches. The TPU session never left the queue. The merge, now chunked by part,
took 269 s at 4 threads with peak 6.3 GB anonymous plus 7.8 GB memory-mapped, and wrote 12,096,137 structures
(12,774,407 labels) to `data/prepared/pretraining-3fd3004a11a0`.

ETKDG coordinates for the old 1M pretraining cache, built 2026-11-04 on Kaggle CPUs: 20 interleaved kernels ran ETKDGv3
on the molecule built from the graph (seed 7, 200 iterations, retry with random coordinates, heavy atoms, float16) in
3 h 58 min at 5 sessions; the first embed took 65% of the time and the retry, needed by 4% of structures, 34%. 649 of
1,215,643 structures failed. Retired 2026-11-06 with the old 1M sample: the coordinates are deleted and the
embedding scripts removed.

## Build speed on Kaggle

Kaggle cache-build speed, probed 2026-11-05 on CPU notebooks with the 15M dataset (canonical tautomers kept, output
unchanged):
- Host is the main lever. Batch CPU sessions run on an Intel Xeon 2.20 GHz (141-150 SMILES/s at 4 workers) or, about
  one session in ten, an AMD EPYC 7B12 (246/s, 1.7× faster). Re-rolling (the kernel exits on a non-matching CPU and
  the launcher pushes it again, about 22 s a roll) put 5 of 5 slots on AMD in 3-17 rolls, 1-7 minutes.
  `stage_pretraining_shards.py` writes kernels that accept only `--hosts` (AMD EPYC by default); after 15 rolls a
  shard accepts any host.
- 4 workers is best on the 2-core, 4-thread sessions; 2 loses 15%, 6-8 lose 1-3%. Startup (wheels, imports, reading
  15.7M SMILES) takes about 15 s.
- Tautomer enumeration is 96% of the per-molecule time and its heavy tail dominates: the slowest 1% of molecules
  (hundreds of tautomers, up to the 1,000 limit) take 67% of the time and the slowest 10% take 95%. RDKit's source at
  `Release_2026_03_3` leaves no exact shortcut inside canonicalisation; its parameters change results when the limits
  are hit.
- `prepare.describe` (now `enveda_casmi.data.structures.describe`) parses once and rejects charged, radical, isotope, H-atom and non-kekulizable inputs before
  canonicalising (canonicalisation never changed charge or radical state on 8,668 such molecules; the `[C-]#[NH+]`
  zwitterion, which becomes HCN, is kept), and `describe_smiles` describes each stereo-free SMILES once.
  `describe_shard.py` groups rows by the hash of that stereo-free SMILES so duplicates share a shard. Stereo variants
  are 2.5% of the 15.7M inputs, 25% of COCONUT. Output matched the previous code byte for byte on 150,000 random and
  30,000 duplicate-group SMILES; time fell 4% on the random sample, about 8% with the duplicates.
- Expected effect: about 1.8× per session (AMD plus the code), so the 15M build would take about 4 h instead of 7 h, and
  full PubChem plus COCONUT (about 120M SMILES) about 25-30 h at 5 sessions.

## Described store and cache format

Pretraining caches are additive since 2026-11-05: `data/prepared/described-<fingerprint and graph hash>/` stores one
row per input SMILES ever described (its `describe` result, or null fields when rejected) as parquet parts listed in
`parts.json`. `stage_pretraining_shards.py` uploads only SMILES missing from the store's public parts and keeps the
full input list in `inputs.parquet`; `merge_pretraining_shards.py` and the local `pretrain.build_cache` add new results
as a part and write the cache from the store with `write_from_store`. Labelled structures never enter the store, and
parts rebuilt from a cache that excluded them are marked non-public so they never filter an upload.
- Seeded from the 15M and 5M shards and the 1M cache (structures with one input only, rebuilt from its arrays): 16,435,266
  SMILES (2.1 GB), 2,823,511 rejected, 701,958 non-public from the 1M cache. Overlaps matched exactly: 4,761,978 rows
  from the 5M shards and 392,655 from the 1M cache.
- PubChem samples are nested at every size: the last N of `choice(total, total, replace=False, shuffle=False)`. NumPy's
  `choice` tail-shuffles above total // 50 and uses another method below, so the old per-size draw nested from 5M up
  but not at 1M. The new rule gives the same 5M, 15M, 50M and 55M samples (masks compared) and a new 1M one inside
  them; `pretraining-v1.1-4d3304373b54` was rebuilt from the store (1,216,223 structures, all in the 55M cache). The old
  1M cache, with its `coordinates.npy` and `ring_sizes.npy`, is deleted.
- The 15M and 50M caches were deleted; the largest cache supersedes them and the store rebuilds any of them.
- Pretraining caches hold only what `StructureDataset` reads: graph arrays, offsets, formulas, fingerprints and the
  manifest, one row per structure. Fingerprints are stored as on-bit lists (`fingerprint_on_bits.npy`, uint16, with
  `fingerprint_on_bit_offsets.npy`) and repacked per batch by `OnBits`; Morgan radius-2 sets 46.1 of 4096 bits on
  average (max 155) on the 55M cache, so 3.8 GB replaced 20.9 GB (cache 25 GB to 9.4 GB). Conversion of the 1M and 55M
  caches matched the dense arrays on 82,920 sampled structures each. The labelled cache stays dense: the encoder memory
  loads it whole. `labels.parquet` (one row per input SMILES) and `structures.parquet` are written only
  for the labelled-structure cache; the described store keeps the per-SMILES rows that make builds additive.
- Rebuilding the 5M cache from the store reproduced `pretraining-v1.1-4a732d200b2c` byte for byte (104 s, 5.8 GB peak).
- Membership uses 64-bit hashes of the SMILES; a collision would make `write_from_store` raise, not write a wrong row.
- `write_described` keeps only compact per-row keys: the metric key packed into two integers (order-preserving for
  14 uppercase letters). Since 2026-11-07 deduplication and the mass order run on disk: rows go into 16 key-range
  buckets, each keeps its first input per key, leaders go into 64 mass-quantile buckets, and each is sorted by mass and
  key in turn, so the structure order is unchanged. Labels and structures are written in 5M-row chunks gathered from
  the parts. Inputs are located by two 64-bit hashes,
  pre-filtered per part. With `_RJEM_MALLOC_CONF=background_thread:true,dirty_decay_ms:0,muzzy_decay_ms:0` (exported by
  the `justfile`; polars' jemalloc otherwise keeps freed memory) rebuilding the 15M cache matched byte for byte in
  550 s at 1.9 GB peak, against 6.5 GB before.
- 50M batch (`claverru/casmi-pretraining-50m`, 24 shards of about 1.46M new SMILES): about 1.6 h per shard on AMD,
  so 5 sessions describe about 4.5M SMILES per hour; 9 h 26 min wall. Cache `pretraining-c9de7a71ad2e`: 37,334,485
  structures, merged in 10.6 min at 5.7 GB peak.
- Two merge failures at 50M, both fixed. Membership against the store built a hash set of all stored keys (45M) on top
  of the shard SMILES and was OOM-killed at 8 GB; `is_known` now uses a sorted NumPy copy and `searchsorted`. Filling
  the arrays by random scatter into memmaps wrote 446 GB in 2 h for a 25 GB cache once the 19 GB fingerprint file no
  longer fit the capped page cache; arrays are now filled in two passes, rows grouped by store part into 1M-structure
  buckets, then each bucket written in sequence. The 5M rebuild stayed byte for byte (66 s, 2.5 GB).
- Staging at 55M peaked at 6.6 GB with the sampled SMILES kept in chunks (`rechunk=False`).
- 55M batch (`claverru/casmi-pretraining-55m`, 5 shards, 5,219,538 new SMILES): 2 h 05 min wall (one shard on a slow
  host took 2 h). Cache `pretraining-f757e052195c`: 40,764,238 structures, merged in 10 min at 5.7 GB peak.
- 75M batch (`claverru/casmi-pretraining-75m`, 15 shards, 20,239,083 new SMILES): staging peaked at 7.1 GB, still
  dominated by the sampled SMILES (all of PubChem would need streaming sampling); 5 h 58 min of shards and an 18 min
  merge at 7.7 GB peak. Cache `pretraining-1526ac81eccd`: 54,140,946 structures, 13 GB (fingerprint on-bits 5.0 GB);
  the 55M cache was deleted once it was built, and this one once the full cache was.
- Full PubChem batch (`claverru/casmi-pretraining-125m`, `pubchem_molecules` 124,859,499, 36 shards, 50,189,265 new
  SMILES): all 36 shards done 2026-11-07 05:10 UTC (13 h 51 min, 5.5 GB). Sampling yields 5M-SMILES batches that
  staging filters and writes one at a time, so staging peaked at 4.2 GB. Merge, with rejected SMILES added in 5M-row
  chunks and the bucketed deduplication: 40 min at 6.4 GB peak, beside a training run. Cache
  `pretraining-v1.1-da70167cce11`: 85,762,833 structures, 20 GB (fingerprint on-bits 7.8 GB). The store holds 125,499,346
  rows in 136 parts.
- The store no longer keeps `smiles` (the canonical tautomer's SMILES): store-built caches never read it and it can be
  rebuilt from the graph arrays. `normalized_smiles`, the input string, stays as the lookup key. Dropping it from the
  136 parts took the store from 15.3 to 13.9 GB.
- Compact format (2026-11-07), written for every store-built pretraining cache; the labelled-structure cache keeps the
  dense format, and `StructureDataset` reads both (manifest `"format": "compact"`). Each atom is one uint8 code,
  element × 28 + tree link, the link holding the bond class and a distance of 1-9 back to the atom's nearest earlier
  neighbour; every other bond is a uint16 in `graph_extras.npy` (7 + 7 + 2 bits). Fingerprints are gaps between
  sorted on-bits as uint8, 0 meaning 255 more. Hydrogen totals are stored as uint8; heavy-atom counts come from the
  atoms (the writer raises if they differ from the formula). Per-molecule counts are uint8 and offsets are rebuilt
  at load. Per-atom hydrogens are not stored: `graph_hydrogens` derives them at collate from the graph and the
  stored total (see exact hydrogen inputs in [Closed backlog ideas](../backlog/closed-ideas.md)), so the totals are needed.
- Full cache in the compact format, `pretraining-v1.1-da70167cce11`: 6.9 GB against 20 GB (codes 2.2, extras 0.62, gaps
  4.16, counts and hydrogens 0.34), built from the store in 37 min at 5.2 GB peak; the first attempt was OOM-killed
  at 8 GB encoding whole 1M-structure buckets, now encoded in 100k-row slices. Verified against the on-bit copy
  (`pretraining-v1.1-da70167cce11-onbits`, deleted afterwards): atoms, bond sets, formulas and on-bits equal for all
  85,762,833 structures, and 10,240 random collates equal tensor by tensor, dtypes included.
- `SizeBatchSampler` draws by inverse CDF (`searchsorted` over cumulative weights) instead of `torch.multinomial`,
  which caps at 2^24 categories and would fail on the full cache. Batches are cut with NumPy (sort by pool and size,
  then `searchsorted` on index minus capacity) instead of Python lists; on the 5M cache, the same draws gave the same
  40,702 batches as the old loop. The random stream differs from earlier runs.

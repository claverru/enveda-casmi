# ICEBERG store build speed (review, 2026-11-22)

How to cut the 16 h of `build_crossencoder_caches.py iceberg-predicted` on the fold-0 hold-out
([ranker fold-0 sets](../../validation/runs/one-model-ranker/fold0-sets.md#cost)). Read-only review of the port
(`src/enveda_casmi/iceberg/`), the store code (`crossencoder/peaks.py`), the tier-A build log and the docs linked
below; nothing was run. The kernel's forward rerank is out of scope and named only where a change carries over.
Tags: **[doc]**, **[log]**, **[code]**, **[disk]** (files listed, none loaded), **[inference]**, **[est.]**.

## Verdict

- **Nothing on disk can be reused, and exact changes save 0 to 3.5 h of the 16.** The build is bound by the
  generator's matrix products on the GPU. None of the three exact changes is measured, and each may pay nothing.
- **The command as written is slower than the 16 h:** it runs at the default batch of 32, the estimate was
  measured at 128. Pass `--batch 128`.
- **Single-digit hours need one decision on what the store holds:** one fragment tree per structure and condition
  class shared by 20 and 40 eV (16 h → about 9.5 h alone), then a 50-node tree (→ about 6 h). Both change the
  spectra and need a fidelity read first (15 min of GPU).
- **The 16 h is itself a guess** (pairs scaled by molecule count). Count the pairs before launching.

| # | Change | Fold-0 hours after ↓ | Equivalent | Effort | Memory risk |
|---|---|---|---|---|---|
| 0 | Count the missing pairs once `candidates` is built | replaces the 16 h guess | — | none | none |
| 1 | Reuse of built stores or trees | 16 (0 h saved) | — | — | — |
| 2 | `--batch 128` on the fold-0 command (default 32) | 16; about 19 without it [est.] | yes | a flag | none: the atom budget caps VRAM |
| 3 | Predict each structure once per ICEBERG input: four instrument classes are two inputs | 14.5-16 [est., share unmeasured] | yes, exact | small | none |
| 4 | Gated graph convolution projects only the bond types a node receives | 13.3-16 [est.] | rounding | small, port check | lower VRAM |
| 5 | `torch.compile` of the convolution step | 12.5-16 [est.] | rounding | small, time it first | none |
| 6 | **User's call:** one tree per structure × class for both energies | 7.5-9.5 [est.] | no | small, plus a read | none |
| 7 | **User's call:** 50-node trees (`MAX_NODES`) | 4.5-6 with row 6 (10 alone) [est.] | no | one constant, plus a read | lower |

Rows 3-7 are cumulative; each range runs from every earlier row paying to none paying. Rejected candidates are in
[not worth doing](#not-worth-doing).

## Where the time goes

- **Baseline.** 16 h [doc] is 8-9M pairs [est.] × 2 energies at about 11 min per 100,000 pairs. The seven TF32
  chunks of the paused tier-A build took 11.7 min on average, 8.1 to 19.0 [log:
  `one-model-ranker/logs/iceberg-predicted-tier-a.log`]; the ten fp32 chunks before took 16-34 min.
- **Batch (row 2).** Those chunks ran in batches of 128 [doc; `queue/70-iceberg-peaks.sh` passes `--batch 128`].
  `IcebergPredicted` defaults to 32 and the fold-0 command in
  [ranker fold-0 sets](../../validation/runs/one-model-ranker/fold0-sets.md#commands) passes none [code]. In fp32 the port ran 182
  spectra/s at 32 against 222 at 128 [doc], so the command as written would take about 19 h; the gap under TF32 is
  not measured.
- **Split** (2,000-pair profile, 3090, fp32) [doc: [ranker ICEBERG peaks](../../validation/runs/one-model-ranker/iceberg-peaks.md#store-build-2026-11-20)]:

| Part | Share of wall time | Device |
|---|---:|---|
| Fragment generator (tree expansion) | 81% | GPU |
| Intensity network and the rest | 16% | GPU |
| Root graphs (RDKit) | 2% | CPU, one core |
| Packing peaks (NumPy) | 1% | CPU |

- **The generator is not RDKit work.** The port expands the tree on the GPU: three rounds of a gated graph network
  over the root, then the level-1, then up to 100 level-2 fragments [code: `FragGnn.fragments`]. That network is
  512 wide with 6 steps; the intensity network is 256 wide with 4 [code: `hparams.yaml` of the released weights].
  One node costs about 6 times more in the generator, which explains 81% against 16%.
- **GPU-bound.** 67% of GPU time was fp32 matrix products; TF32 (applied) gave 295 against 210 spectra/s. After it
  the card runs 88-97% busy at 336-339 W with 9.7 GB [doc]. From those two rates, products are about half of the
  time now [inference], the rest is memory traffic of node × 1,536 tensors and graph bookkeeping.

## Reuse first

- **Shared stores:** `one-model-ranker/stores/` is empty; the fold-0 hold-out has no `structures.parquet` or
  candidate tables yet [disk]. The store already dedupes by structure key × condition class across lists, sets,
  folds and arms, and each chunk builds a root graph once per SMILES [code].
- **Paused tier-A build:** 17 chunks, 1.7M pairs (about 3 h of GPU), in the old `pairs.npy` layout keyed by
  registry id. That set's `structures.parquet` is deleted and its candidate tables carry only `molecule` and `sid`
  [disk, parquet footers], so the keys cannot be recovered without rebuilding its candidates, as
  [ranker fold-0 sets](../../validation/runs/one-model-ranker/fold0-sets.md#design) says. Its lists came from the old pack and its overlap
  with the fold-0 lists is not measured; the ceiling was 3 h, and what is usable is 0 h.
- **Fine-tune trees** (`iceberg-gen/inten/dags`, 938,069 conditions): labelled truths at their own energies, in
  ms-pred's layout. Store pairs are candidates at 20 and 40 eV, about 1 truth in 100. No reuse.
- **The duplicate still in the code (row 3).** `iceberg_predictor` maps Orbitrap, IT-FT and Unknown to Orbitrap,
  but pairs are predicted per class of 4 instruments [code: `peaks.py`]. A structure listed under two of those
  classes with one adduct is predicted twice with identical inputs. Chunks are sorted by key then class, so
  deduping (SMILES, energy, adduct, mapped instrument) inside `iceberg_predictor` catches nearly all of it. The
  share is a count on `store_keys` output (row 0); the 10% behind 14.5 h is a guess and it may be near 0.

## Exact changes

- **Row 4, bond types.** Each step projects every node through all three bond-type matrices, then gathers per edge
  [code: `GatedGraphConv`]. Summing sources per (node, type) first and projecting only rows that have such an edge
  cuts the step from 9 to about 7.5 width² products a node [code count; kekulized molecules: singles everywhere,
  doubles on about half the atoms, triples rare], about 9% of the time. Caution: in generator training the per-edge
  form (about 2.1 products) only tied the per-node form [doc:
  [generator fine-tune](../../validation/runs/iceberg-generator-finetune.md#speed)], so time it on 2,000 pairs before
  keeping it. Carries over to the kernel unchanged.
- **Row 5, compile.** It gained nothing on the GLACIER store or MIST, both bound by matrix products
  [doc: [training speed](../../engineering/training-speed-2026-11-20.md#measured-and-applied-main-2026-11-20)].
  Here only the convolution step is a candidate (fusing the GRU gate arithmetic); the expansion has data-dependent
  shapes and host syncs. Expect 0-6%.

## Changes that need the user's call

Both change the predicted spectra; the generator and intensity network were fine-tuned on own-energy, 100-node,
depth-3 trees. Read before adopting: entropy similarity of the stored 16-peak tokens against today's on 1,200
spectra (TF32 passed at mean .997, 1st percentile .96) and the isomer read of `read_iceberg_finetune.py`. If the
ranker ships with ICEBERG peaks, the kernel must use the same setting. The factors below use the fp32 split (81%
generator); the split under TF32 is not measured. `check_store` records only the weights [code], so a tree setting
changed on a half-built store would mix chunks silently: put the setting in `model.json`.

- **Row 6, shared tree.** Each pair runs the generator twice, once per energy, because energy is a generator input;
  upstream does the same [code: ms-pred `joint_model.predict_mol`]. Generating once (at one of the two energies)
  and running the intensity network at both halves the 81%: 1.68× [est.].
- **Row 7, node cap.** Upstream exposes `max_nodes` at inference [code]. At 50 the level-2 round and the intensity
  network roughly halve: 1.6× alone, 2.7× with row 6 [est. from node counts]. The store keeps only the 16
  strongest peaks an energy, which favours the high-probability fragments; no local read exists below 100 nodes
  (the coverage read is at 100).
- **One energy instead of two** halves everything but changes the ranker's ICEBERG input from 32 to 16 tokens.
  Row 6 gets most of it without touching the ranker.

## Not worth doing

| Candidate | Why |
|---|---|
| Batches above 128, padding | Batch cap 128-512 and atom budget 2,048-8,192 move speed under 5% [doc]; batches are already size-sorted |
| Half precision | bf16 on the generator: 344 spectra/s (+17% over TF32) at similarity .986 mean, .90 at the 1st percentile; rejected [doc] |
| CPU multiprocessing | CPU work is 3%. The whole port on CPU is .18-.20 s a spectrum on 4 threads against about 3.4 ms on the GPU [doc] |
| Two processes on the 3090 | 54 spectra/s combined [doc], apparently measured before the allocator fix [inference]; with it both fit (about 20 of 24 GB, WSL spill risk) but the card is already 88-97% busy. Add `--shard`/`--shards` as GLACIER has only if a second GPU appears |
| Exact early stop of expansion | A fragment under the 100th kept probability cannot enter, so its removal can be skipped exactly, but the graph network has already run on its parent; a few percent of bookkeeping |
| Depth 2 | Drops the largest generator round (about 2×), the largest change to the spectra |
| Skipping low-ranked candidates | Rejected: ICEBERG tokens only on high-score candidates are a constructed cue [doc] |

## Five folds

- The fold-0 hold-out set already holds inner folds 0-4, so the ranker's cross-fit on it needs no further store.
- A build over all five outer folds is about 5× the molecules: 80 h at today's rate [est.], less by the cross-fold
  dedupe of key × class, which is unmeasured (GLACIER's store uses the same pairs, so its fold-0 build gives the
  count).

| State | Fold 0 ↓ | Five folds ↓ |
|---|---:|---:|
| Today | 16 h | 80 h |
| Rows 2-5 (exact) | 12.5-16 h | 62-80 h |
| Plus row 6 | 7.5-9.5 h | 37-48 h |
| Plus row 7 | 4.5-6 h | 23-30 h |

## Notes

- **Repo-wide speed-ups.** ICEBERG's store build already has TF32, the atom budget, size-sorted batches,
  expandable segments and structure dedupe. Of what other pipelines use it lacks `--shard`/`--shards` (GLACIER
  store), `torch.compile` (row 5) and half precision (rejected above).
- **TF32 and the kernel.** The store doc asks the kernel to call `iceberg_predictor` so inference matches the store.
  T4 and P100 have no TF32, so the flag does nothing there [inference]: store and kernel already differ at the
  TF32 level (.997).
- **Launch.** `IcebergPredicted` calls `configure_process`, which sets expandable segments [code]; without them the
  allocator reserved 15-29 GB [doc].

# Deletion candidates (audit 2026-11-14)

**Done 2026-11-14:** every [Safe](#safe) row was deleted on the user's go-ahead (186 paths, / from 655G to 304G used); `GeMS_A.hdf5` kept by the user; the [needs-a-decision](#probably-safe-needs-a-decision) rows remain.

Read-only audit of `data/`, `outputs/` and the project caches on 2026-11-14, while
`probe_formula_wide_rerank` ran (`queue-bet4-fast.sh`). Nothing was deleted. `/` was 654G used of 1007G
(`data` 121G, `outputs` 416G, of which `outputs/training` 343G).

Sizes are GiB that a deletion frees, from `find -printf '%i %n %b'`: a hard-linked file counts only when every
link is inside the deleted set, so a set marked "together" frees its size only as a whole. Checkpoint rows mean
`fold-0/checkpoints/` (or `checkpoints/`) only; `config.yaml`, `manifest.json`, `code/`, `metrics/`, `validation/`
and the logs stay, per the [retention rule](../validation/run-artifacts.md#retention-rule). "Refs" counts files
naming the path in `docs/ongoing`, other docs, `scripts`/`src`/`configs`/`justfile`, and queue scripts or manifests
under `outputs/` (substring matches, so children inflate a parent's count).

| Class | Frees |
|---|---|
| [Safe](#safe) | about 350 GiB |
| [Probably safe, needs a decision](#probably-safe-needs-a-decision) | about 52 GiB in the repository, plus 19 GiB of `~/.cache/torchinductor` |
| Total | about 403 GiB in the repository |

Protected and not listed: the running job's and the queued job's inputs and outputs (the user's list, plus
`outputs/experiments/levers/code`, on the running job's `PYTHONPATH`, and `outputs/experiments/forward-models/
simulated-memory-screen`, the queue's next output), the caches in `configs/baseline.yaml`, `data/raw`, current
Kaggle staging, `gate-512-b3-gated-full` and every bundle a current Kaggle dataset was built from.

## Safe

Closed or superseded per the registry or the docs, nothing in `scripts`, `src`, `configs` or a live queue reads
it, and it is either reproducible or no longer needed. Largest first.

| Path | GiB | Reason | Evidence |
|---|---|---|---|
| `outputs/training/` checkpoints of 35 width-256 fine-tunes, Nov 8-11: `ft-{clean,clean-gate,clean-warm,declr-h,decup-h,deep6-h,free-h,frozen-h,gate-x0,live-h,nomix,nopair,nopair-warm,nopeak-h,nosum-h,prov-h,replay-h,rescore-h,veto-h,wsd-5m-h,wsd-5m-lr2-h,wsd2p-5m-lr2-h,xscore-h}`, `ft-wide512-qk-{h,enc-h,lr2-h}`, `full-d512-e5`, `spike-real-{new256,orig512,plain}`, `clean-fade2k3-{peaks-common,peaks-hide,peaks-rare,peaks-trust,rare-cal}-e5` | 68.4 | Results recorded; the line is superseded by the 512 fine-tunes (`ft-512-a2`, `ft-512-b3`, `ft-512-gems-3p-simulated`); no bundle comes from them | Rows in [autoresearch](../validation/runs/INDEX.md), [encoder pretraining](../validation/runs/encoder-pretraining.md), [width-512 night](../validation/runs/width-512-night.md); scripts 0 refs; `spike-real-*` no references found anywhere |
| `outputs/training/` checkpoints of 22 closed 512 screens: `encoder-screen-pre-wide512-qk-{cool,2p-cool}`, `encoder-screen-512-b3`, `encoder-screen-512-gems-{2p,4p,5p,5p-batch-trace,5p-skip-non-finite,5p-two-per-batch}`, `encoder-screen-512-gems-3p-simulated-{4m,body,coconut,gentle,isomer,learned,mixed,peaks,prior-gate,prior-gate-fixed,sibling-term}`, `encoder-screen-512-gems-3p-merged-simulated`, `encoder-screen-512-simulated-scratch` | 66.5 | Each variant stopped or lost against `encoder-screen-512-gems-3p-simulated`; 5 passes damaged, 3 chosen; B3 pretraining removed from the code | [Simulated fragments](../validation/runs/simulated-fragments.md#results), [non-finite batches](../research/encoder/depth-audit.md#follow-up-the-non-finite-formula-loss-2026-11-13), [depth audit](../research/encoder/depth-audit.md), [data rules](data-rules.md) |
| `outputs/training/` checkpoints of 37 width-256 stage-2 screens, Nov 8-11: `encoder-screen-{base,electra-gemsa,electra500k,formbias,fpkey,fusion,msa,nomix,nopair,pool,ppm,rope,signed,sizenorm,tied}`, `encoder-screen-pre-{256-qk-cool,clean,clean-2p-cool,clean-2p-pass1,clean-2p-pass2,deep6-cool,dino2,gauge,generator,generator-wide,graded,heldout,intensity,latent,masked,mixed,samerun,sinkhorn,wide512-cool,wide512-cool-lr2,wsd-cool1,wsd-cool2}` | 59.1 | Screens of closed objectives and representations; their warm starts and fine-tunes are done | [Encoder-only screen](../validation/runs/encoder-screen.md), [encoder pretraining](../validation/runs/encoder-pretraining.md); scripts 0 refs; 18 of them have no reference by run id |
| `outputs/experiments/data-fixes/wide512-{a2,b3,gems-3p,gems-4p,gems-5p}-warm-start.pt`, `outputs/experiments/merged-stage/wide512-gems-3p-merged-simulated-warm-start.pt`, `outputs/experiments/simulated-fragments/wide512-gems-3p-simulated-warm-start.pt` | 18.6 | Inputs of finished fine-tunes; `build_warm_start.py` rebuilds one in about 3 min from a screen checkpoint plus `pretrain-full-t512-cool/decoder.pt` (the 3p and 3p-simulated screens are kept) | [Data rules](data-rules.md), [width-512 night](../validation/runs/width-512-night.md); merged stage closed, its fine-tune skipped ([simulated fragments](../validation/runs/simulated-fragments.md)) |
| `outputs/training/simulated-fragments-{4m-random,1m-peaks,1m-coconut,1m-learned,4m}` | 17.6 | Simulated data of closed variants (4M scale test stopped, per-peak targets and energy-aware simulator lost, COCONUT draw dropped); `simulated-fragments-4m` is the stopped run 2, sparse, no manifest (6.0 GiB apparent, 1.3 on disk). Rebuildable in about 15 min | [Simulated fragments](../validation/runs/simulated-fragments.md#results) |
| `outputs/experiments/encoder-screen/*-warm-start.pt` (8 files) | 13.6 | Width-256 warm starts of finished fine-tunes | [Encoder pretraining](../validation/runs/encoder-pretraining.md), [width-512 night](../validation/runs/width-512-night.md) |
| `outputs/training/probe-fragment-tokens-simulated-60k/{blind,candidates}.npy` | 12.9 | Token arrays of the closed simulated-families check; rebuildable with `probe_fragment_tokens.py` | [Fragment scorer](../validation/runs/fragment-scorer.md) ("Simulated isomer families, closed"); read only by `probe_fragment_scorer.py`, `build_comparator_tokens.py`, `probe_spectrum_comparator.py` |
| `outputs/training/pretrain-5m-t512/checkpoints` (4 × 3.2) | 12.6 | Resume state of a finished 5M pretraining; the `decoder*.pt` files stay; the 512 line uses `pretrain-full-t512-cool/decoder.pt` | [Full pretraining](../validation/runs/full-cache-pretraining.md#pretrain-full-t512-and-cooldown-token-width-512) |
| `data/external/pretraining-shards-125m` | 7.7 | Merged into the described store 2026-11-07; kernel outputs remain on Kaggle | Registry: superseded |
| `outputs/training/pretrain-5m-t256/checkpoints` (4 × 1.9) | 7.4 | Resume state; width-256 line superseded; `decoder*.pt` stay | [Full pretraining](../validation/runs/full-cache-pretraining.md) |
| `outputs/training/probe-fragment-tokens-{training-20k,validation-512-b3,visible-test-512-b3,timstof-eval-512-b3}/{blind,candidates}.npy` | 6.7 | Fragment scorer stopped by the user 2026-11-13; small `molecules`/`index` parquets stay | [Fragment scorer](../validation/runs/fragment-scorer.md#results) |
| `outputs/training/ft-512-gems-{4p,5p}` checkpoints | 6.7 | 4p unreferenced in docs; 5p tainted by the damaged screen encoder | [Depth audit](../research/encoder/depth-audit.md) |
| `outputs/training/pretrain-full-t512-cool/checkpoints` (`last.ckpt`, `pass-1.ckpt`) | 6.3 | The cooldown finished; its product is `decoder.pt` beside them | [Full pretraining](../validation/runs/full-cache-pretraining.md#pretrain-full-t512-and-cooldown-token-width-512) |
| Checkpoint tarballs: `data/external/duallgd/ckpt/checkpoints_duallgd.tar.gz`, `frigid/ckpt/frigid_pretrained_checkpoints.tar.gz`, `diffms/ckpt/diffms_checkpoints.tar.gz` | 6.2 | Extracted copies sit beside them | Registry: "tarball superseded" |
| `outputs/profiling/lightning/checkpoints` | 3.7 | Profiling smoke-run checkpoints | No references found |
| `outputs/experiments/forward-models/comparator/tokens-*-finetuned/candidates.npy` | 3.5 | Bet 2 (learned comparator) closed, no go | [Forward-model bets](../research/encoder/forward-model-bets.md#outcome-2026-11-14) |
| Superseded bundles and staging, together: `outputs/bundles/{gate-retrieval,gate-scorer,gate-scorer2,gate-scorer3,gate-scorer4,gate-scorer6,gate-scorer7,opt-gate,opt-gate-orig,predict-*.csv}`, `outputs/kaggle/{retrieval-t4,t4-profile}`, `~/.cache/enveda-tmp/retrieval-assembled-2026-11-12` | 3.2 | One `model.pt` with 11 links across these; `retrieval-t4/pool` priors are links of the assembled retrieval copy | Registry: superseded; data organisation: the assembled copy is a deletion candidate. `retrieval-t4/pool` graph files and `retrieval-t4/spectra` are links of live caches, so they free nothing on their own |
| `data/external/gems/GeMS_A1_DreaMS_rand{500k,50k}.hdf5`, `data/prepared/gems-rand{500k,50k}` | 2.7 | Test subsets; `gems-a` is the corpus | Registry: superseded |
| `outputs/training/banks` | 2.2 | kNN bank cache, recreated on first use | Registry, "Other inputs": safe to delete |
| `data/prepared/spectra-v1-9f0d26c510ae` | 1.9 | Spectra before the GNPS timsTOF fix | Registry: superseded, read by nothing |
| `outputs/training/pretrain-full-d512/checkpoints` | 1.8 | Width-256 full pretraining; `decoder*.pt` stay | [Full pretraining](../validation/runs/full-cache-pretraining.md) |
| `outputs/training/simulated-stage-512-{gems-3p-4m,gems-3p-coconut,gems-3p-peaks,gems-3p-learned,scratch}` | 0.5 | Stages of the closed variants; `simulated-stage-512-gems-3p` stays | [Simulated fragments](../validation/runs/simulated-fragments.md) |
| `data/prepared/pretraining-v1.1-4d3304373b54` | 0.3 | 1M cache; rebuilds from the store in a minute | Registry: superseded |
| `data/prepared/structures-v1-8b38dd6ea23b` | 0.2 | Rule-1 structures; A1-A4 measured and accepted | Registry: superseded |
| `data/external/speed-verify`, `outputs/backup-2026-11-05-before-refactor`, `outputs/doc-snapshots`, `outputs/kaggle-knee-datasets-to-delete.csv`, `outputs/kaggle/novel-pool-probe`, 49 `__pycache__` folders, `.ruff_cache` | < 0.01 | Clutter; the backup is commit `4d0b485` | Registry: superseded; data organisation |
| `outputs/training/` checkpoints of the 2026-11-07 keep list: `clean-fade2k3-{dedup-peaks,dedup-lift,gate-dedup,distill-gate,knngrad-distill,knngrad,hardrivals,gate-mass,gate-sharp,gate-focal2,contrast2}-e5`, `clean-fade2k3-e5`, `fade2k3-e5` | 20.5 | Not read by any script, config or queue (2026-11-14 check); docs cite only their stored metrics. The width-256 champion chain kept "for rescores, unions or ensembles"; two lines later. They predate the 2026-11-07 hydrogen-class change, so they likely no longer load in `src`. `fade2k3-e5` is named as `benchmark_decoder.py --predicted`'s reference, but no script names it now | User 2026-11-14: not used anymore; [Run artifacts](../validation/run-artifacts.md#run-checkpoints) |

Orphans with no references (`spike-real-{new256,orig512,plain}`, the 18 unreferenced width-256 screens, `ft-512-gems-4p`, the stopped `simulated-fragments-4m`) are inside the rows above; the user confirmed their removal 2026-11-14.

## Probably safe, needs a decision

| Path | GiB | What would be lost | Evidence |
|---|---|---|---|
| `data/external/gems/GeMS_A.hdf5` | 22.8 | The source of `gems-a`; a spectra-rule change would need a 23 GB re-download | Registry: "reference once converted" |
| `outputs/training/{ft-512-gems-3p,ft-512-x0,encoder-screen-512-gems-3p-simulated-prior-dropout}` checkpoints | 9.7 | `ft-512-gems-3p`: the B3 and sampler-fix baseline, replaced by `-two-per-batch`. `ft-512-x0`: the stage-4 control (stage 4 rejected; `gate-x0-base` holds its weights). Prior dropout: best own reading (.536), control of the closed prior-weight line | [Data rules](data-rules.md), [stage 4](../research/encoder/stage4-ranker.md), [simulated fragments](../validation/runs/simulated-fragments.md) |
| `outputs/training/ft-{gate-h,fixed-h}` checkpoints | 3.8 | The width-256 incumbents' training state; `gate-a2*` and `gate-scorer7*` hold the exported `ft-gate-h` weights | Registry bundles section |
| `outputs/training/pretrain-full-t512/checkpoints/pass-1.ckpt` | 3.2 | Same size and time as `last.ckpt` there, so likely a duplicate; keep `last.ckpt` for the planned second pass | [Second pass, planned](../backlog/untried-ideas.md) |
| `outputs/analysis/database-membership/*.parquet` | 3.0 | The study's tables; nothing in the pipeline reads them. `pubchem_inchikey_blocks` and `pool_provenance` took a 28 GB RAM step | Registry, "Other inputs"; [database membership](../research/encoder/database-membership.md) |
| `outputs/bundles/{gate-x0,gate-x0-base,gate-x0-head,gate-x0-head-base}`, together | 2.9 | The stage-4 control and rejected head bundles (timsTOF .900 and .768) | Registry: experiment; rejected |
| `data/external/tims-bench/all_sorted_library_spectra.parquet` | 2.2 | Rebuilding the timsTOF set from the full library; only `tims_subset.parquet` is read | Registry: "full file reference" |
| `data/prepared/spectra-v2-9f0d26c510ae` (with `outputs/kaggle/retrieval-t4/spectra` from the safe list) | 2.0 | Exact reruns of `gate-a2`-era tables; `claverru/casmi-train-spectra` holds a copy | Registry: superseded |
| `outputs/bundles/{gate-a2,gate-a2-base}`, together | 1.6 | Local evaluation of the submission-2 model (`ft-gate-h`); `gate-a2-full` and its staging stay | Registry: current evaluation; superseded by the 512 submissions |
| `outputs/bundles/{gate-scorer4-full,gate-scorer7-full}`, `outputs/kaggle/submission-gate-scorer7/dataset`, together | 1.6 | The local copy of submission 1's bundle (`claverru/casmi-gate-scorer7` on Kaggle); keep the notebook and results | Registry: superseded; staging reference |
| `data/prepared/structures-v1-81bf221094c1` | 0.1 | Keep its 45 KB `novel_structures.parquet` (cited) | Registry: superseded |
| `~/.cache/torchinductor` (outside the repository) | 19 | Compile warm-up on the next runs; the 2026-11-07 cleanup kept it | [Run artifacts](../validation/run-artifacts.md#data) |

The 1,111 `pymp-*` folders in `~/.cache/enveda-tmp` are multiprocessing scratch; clear them only with no job running.

## Keep

Large items only.

| Path | GiB | Why |
|---|---|---|
| `data/prepared/gems-a` | 32 | `paths.gems`, the encoder pretraining corpus |
| `data/prepared/described-v1-8b38dd6ea23b` | 13 | Frozen store, about 30 h of Kaggle CPU to rebuild |
| `data/external/pubchem` | 11 | Pool sampling, `build_retrieval.py`, `novelty.py` |
| `outputs/bundles` current families (`gate-512-fixed-full`, `gate-512`, `gate-512-b3*`, `gate-512-b3-gated-full`, `gate-a2-full`) | about 13 | Current submissions, evaluation bases and their Kaggle staging (hard links) |
| `data/prepared/pretraining-v1.1-da70167cce11` | 7.6 | Structure pool; the running job; `claverru/casmi-structure-pool` |
| `outputs/training/{ft-512-b3,ft-512-a2,ft-512-gems-3p-simulated,ft-512-gems-3p-two-per-batch}` checkpoints | 13.3 | Models of the submitted bundles and the current encoder line's fine-tune pair |
| `outputs/training/encoder-screen-512-gems-3p` checkpoint | 3.0 | The reference screen every paired read uses |
| `outputs/training/pretrain-full-t512/checkpoints/last.ckpt` and `decoder*.pt` files of every pretraining | 3.2 + small | Planned second pass; decoders are fine-tune inputs |
| `.venv`, `outputs/experiments/forward-models/env` | 5.3, 2.1 | Project environment; the isolated ms-pred environment of `predict_forward_spectra.py` |
| `data/raw`, `data/prepared/{spectra-v3,structures-v2,retrieval-v1}-*` | 2.9, 3.8 | Raw data and current caches |
| `data/external/frigid` (without the tarball), `data/external/{duallgd,diffms}` (without the tarballs) | 2.5, 1.2 | `paths.frigid_*` in the config; DualLGD/DiffMS backlog idea is open |
| `outputs/training/simulated-fragments-1m` | 2.0 | Data of the kept simulated stage and the merged screen |

## Registry and disk mismatches

- `outputs/bundles/gate-512-fixed` exists but has no registry row of its own (only mentioned in the
  `gate-512-fixed-levers` row).
- `outputs/kaggle/retrieval-t4/pool` priors are hard links of `~/.cache/enveda-tmp/retrieval-assembled-2026-11-12`,
  not of `retrieval-v1-62af54aa18f0`: a stale staging copy.
- `data/prepared/spectra-v2-9f0d26c510ae` shares its `mzs.npy` and `intensities.npy` with
  `outputs/kaggle/retrieval-t4/spectra`; deleting either alone frees about 0.1 GiB.
- [Run artifacts](../validation/run-artifacts.md) covers runs up to 2026-11-07; about 250 GiB of later checkpoints
  have no retention record.

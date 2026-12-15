# Deletion candidates

Latest audit first. The 2026-11-29 deletion (about 13:00, all SAFE rows, 155 GiB freed) is recorded in [deletion-audit-2026-11-29.md](deletion-audit-2026-11-29.md); the rows it removed are gone from the tables below. Nothing here is deleted without the user's go-ahead, per item.

## Audit 2026-12-11

**Done 2026-12-11 ~19:20 CET (user: "audit all the local data we won't need anymore and we can delete safely, and delete it"):** deleted `393.30 GiB` of verified unneeded local artifacts (`/` went from `613 GiB` to `220 GiB` used, `737 GiB` free of `1007 GiB`; zero active-session files or symlinks broken):

| Category | Freed (GiB) | Deleted | Deliberately kept |
|---|---:|---|---|
| `outputs/experiments/one-model-ranker/` | 193.35 | `fold{1..4}-definitive`, ranker caches in `fold0-definitive-v2/holdout`, `graph-embeddings/`, `external/e180-replay-definitive/`, `bank-peaks-v3/` (+ `kaggle/bank-peaks-v3/`), superseded `runs/*/checkpoints/` | `fold0-definitive-v2/holdout/{test.parquet,pool_masses.npy,molecules.parquet,holdout.json,banned.json}` (SpecSearch + symlink targets), `external/{e180-replay-roles,timstof-eval-roles}`, `runs/wt-full-blind-inner{0..4}`, `priors*`, `reads/`, `validation/` |
| `outputs/teammate-kaggle/` | 102.28 | `input/{casmi26-pubchem-popularity-prior,casmi26-attributed-v4g-reproduction-assets,casmi26-vt0}`, `bench-{main,ead-confirm}-root/working/{work,external_reference_*}`, and matching dangling `bench-*-root/input/*` symlink dirs | Small `input/*` datasets (`extlib-gnps-full`, `massbankharmonized`, `rdkit-2026-3-3-wheel`, `lotus-candidates`, etc.) and all `bench-*-root/working/*.{csv,json,parquet}`, `ice_work/`, `gl_work/`, `variants/`, `snapshots/` |
| `outputs/experiments/fp-max/` | 52.76 | `caches/` (`joint-annot-*`, `mist-annot-*`), `fold0-retrieval-gate/export-f0`, fold1–4 intermediate `mist-np-v4`/`enc-v3` ckpts & `oof-refiner/{cache,oof_logits}.npz`, fold-0 dev ckpts (`run-v3`, `mist-np-v{2,3,4}`, `enc-v6`, `enc-wiseft`) | `fold{0..4}/export/` (+ `kaggle/fp-max-v4-fold{0..4}`), `fold{0..4}/oof-full/`, `oof-refiner-v2/` (SpecSearch/DiGress), `oof-5fold-index.parquet`, `fold{1..4}/oof-refiner/{oof-refiner.pt,report.json,eval/}`, all logs/metrics |
| `data/` | 17.45 | `data/external/pubchem` (already converted), stock `data/external/msgpt/ms_gpt_mlm*.pt`, `data/prepared/{bench-definitive,benches-glacier-fold0-all}` | `data/raw/`, all 7 `configs/baseline.yaml` caches (`structures-v2`, `described-v1`, `spectra-v3`, `pretraining-v1.1`, `retrieval-v1`, `roles-v2`, `multiplex-v2`), `class3-index-v1`, `pretraining-np-v1.1-*`, `described-np-v2-*`, `bench-{ext,multims2,ead,ood-keys}`, `e180-replay`, `depositors-v2`, `bank-extra-v2`, `database-members-v1`, `data/external/msgpt/{msgpt_tokenizer.json,LICENSE_MS-GPT.txt,*.py}` |
| `outputs/experiments/cleavage-ranker/` | 9.21 | `data-v4`, `data-v4-f{1..4}` (5-fold CRv2 already trained and shipped) | `s98-oof/`, `eval-*`, `logs/`, `outputs/training/cleavage-ranker-v2*`, `outputs/kaggle/cleavage-ranker-v2-5fold` |
| `outputs/training/`, `modular-pipeline/`, `digress-128-fpmax/`, `forward-models/` | 6.58 | `specflux-{v2,w1,w2,w3}` ckpts/`.pt`, `specflux-w4-f{0..4}/checkpoints/`, `modular-pipeline/joint-definitive-fold{1,3}/cooldown-epoch`, `digress-128-fpmax/{fold1-nppass,fold4-nppass,fold0-mix0,fold0-mix20}/decoder.pt`, `forward-models/weights/*.zip` | `specflux-w4-f{0..4}/{stage1,final,best_ood}.pt` + evals/metrics, all 5 `digress-128-fpmax/fold{0..4}-nppass-inpaint/decoder.pt` + `eval-*`, `graph-isomer-infonce-w384-lr27/graph-encoder.pt`, `decoder-inpaint-*/decoder.pt` |
| `outputs/kaggle/` scratch & old stagings | 5.98 | `pipeline_work/` in `e305/out_{v1,v3}`, `e298/out`, `e296/check_output`; deleted-on-Kaggle `ranker-roles/dataset-*`, `ranker-wt-b4-npx-inner0*`, `ranker-wt-angle-b-inner0`, `ranker-r0` | `e305/out_{v1,v3}` CSVs/JSONs/logs (`e180_only.json`), `e297-specflux-5fold`, `specflux-w4-5fold`, `msgpt-fpmax-5fold`, `cleavage-ranker-v2*`, `fp-max-v4-fold{0..4}`, `fpmax-c25-runner`, `s98-runner*`, `joint-definitive-fold{0..4}`, `glacier-fold{0..4}-fixed`, `ranker-wt-full-blind-inner*`, `member-names-{store,data}`, `ranker-roles/notebook-*` |
| `outputs/experiments/msgpt-*` & `kaggle/msgpt-np-v1` | 5.59 | Full fp32 `msgpt.pt` in `msgpt-fpmax-5fold/{run-*,fold0..4}` and `msgpt-np/run-{np,oof}`, superseded `outputs/kaggle/msgpt-np-v1` | Packed 313 MiB 5-fold fp16+LoRA bundle `outputs/kaggle/msgpt-fpmax-5fold/`, `msgpt-fpmax-5fold/eval-*` (`eval-fold0/results.json`), manifests/metrics/logs |
| Worktree `.venv` & pip/uv caches | 0.11 | `enveda-CASMI-mist-np/.venv` (mostly hard-linked to `~/.cache/uv`), `~/.cache/pip`, `uv cache prune` | Active worktrees (`.venv` in `specflux`), `~/.cache/torchinductor` & `/tmp/torchinductor_claudio` (kept to avoid torch.compile penalty) |

## Audit 2026-12-10

**Done 2026-12-10 ~09:10 CET (user: "remove what's safe to delete for now"):** deleted all Tier 1 safe rows (`108 GiB` reclaimed; `/` went from `628G` to `520G` used, `437G` free):
- `outputs/experiments/fp-max/` (`79G -> 12G`): smoke & archived dirs (`v2-smoke*`, `v2-speed`, `v3-smoke`, `cooldown-smoke`, `run-v{1,2}-archived`, `mist-np-v1-archived`, `v2-breaks`), `oof-refiner-v1`, abandoned `enc-v4`/`enc-v5` `*.ckpt`, intermediate `*.ckpt` in `mist-np-{v2,v3,v4}` and `run-v3`/`enc-v6` (keeping `enc-wiseft/`, `mist-np-v4/checkpoints/best*.ckpt`, `mist-np-v3/checkpoints/best_wiseft*.ckpt`, `mist-np-v2/checkpoints/best_wiseft.ckpt`, `final_cooldown.ckpt`, `oof-refiner-v2/`, `caches/`, and all logs/metrics).
- Closed/dev experiment caches & training states: `one-model-ranker/fold0-definitive-v2/holdout-angle-b-s94`, `one-model-ranker/fold{0..4}-definitive*/holdout/{match_band_*,priors-npx}`, `fast-inference/`, `forward-rerank-v2/`, `msgpt-np/smoke`, `cleavage-ranker/{data-v3,profile-v{2,3,4}}`, `training/cleavage-ranker-data-v3`, `training/decoder-inpaint-{np-pass,oof-cooldown}/checkpoints`, `training/cleavage-ranker-v2/checkpoints`, `training/graph-isomer-infonce*/*.ckpt` (keeping `decoder.pt`, `cleavage-ranker.pt`, `graph-encoder.pt`, `data-v4`, `msgpt-np/run-{np,oof}`).
- Stray worktree & user caches: `enveda-CASMI-enc-v4/.venv`, `~/.cache/torchinductor`, `~/.cache/enveda-tmp`, plus `uv cache prune` (note `uv cache clean` not run; `~/.cache/uv` holds `16G`, mostly hard-linked to main `.venv`).
- **Remaining Tier 2 decision candidates (untouched):** `outputs/teammate-kaggle/` (`104.4 GiB`, incl. `75.1 GiB` `casmi26-pubchem-popularity-prior` and `18.7 GiB` `casmi26-attributed-v4g-reproduction-assets`), `one-model-ranker/fold{0..4}-definitive*` (`192.9 GiB`, incl. `94.5 GiB` `predicted-wide`), `one-model-ranker/graph-embeddings/w384-lr27` (`12.1 GiB`), `fp-max/caches/joint-annot-f0-64` (`5.9 GiB`), `data/external/pubchem` (`13.8 GiB`), `data/prepared/described-v1-8b38dd6ea23b` (`13.0 GiB`).

## Audit 2026-12-01

**Done 2026-12-01 ~23:20 (user: delete everything not usable for a new training):** deleted 166 files, 196 GiB; `/` went from 734G to 540G used (416G free).
- Deleted: the Safe rows below, with fold 4's equivalents (encoder epochs 0–4 and the Lightning copy, MIST fold-4 Vast-diverged run, joint and GLACIER non-picks), plus `pretrain-5m-t{256,512}` checkpoints.
- Kept from the Safe rows: `one-model-ranker/fold0-definitive` (a ranker training set), `joint-annotations-64-clean-fold0` and the clean bench packs (training inputs), every `last.ckpt` link, and fold 0's dangling encoder `last.ckpt` link.
- Kept from the decision class: everything; by the user's rule, it is all usable for a new training.

This audit was read-only and deleted nothing. It ran at 16:13 CET, while fold 4's `store4` and `references4` were still running. At the time, `/` had 728G used and 229G free, `outputs/` held 482G and `data/` held 141G.

**Method:**
- GiB is what a deletion frees, from `find -printf '%i %n %b'`. A hard-linked file counts only when every one of its links is inside the row.
- Inbound symlinks were scanned everywhere except fold 4. From outside a candidate, they point only into `fold0-definitive` (one link, noted in its row) and into `fold0` (three `external/*/pool_masses.npy` links, noted in its row).
- Fold 4 paths were not walked and are left out of every total.
- The [retention rule](../validation/run-artifacts.md#retention-rule) holds: checkpoint rows cover `*.ckpt` only, and configs, metrics, picks and reads stay.

**Keep set:**
- The live 5-fold pipeline: picked encoder cooldowns, MIST cooldown finals and annotations, joint cooldown finals and exports, the GLACIER `pick.txt` checkpoints, `fold{1..3}-definitive`, `fold0-definitive-v2`, the `*-fixed` stores, `priors-v4*`, role tables and `bank-extra-definitive-fold*`.
- Everything that subs 69, 81, 82, 84 and 85 and the fast base mount.
- `data/raw` and the current `data/prepared` inputs.
- `outputs/training/logs`.

| Class | GiB freed |
|---|---:|
| [Safe](#safe-2026-12-01-about-187-gib) | 186.6 |
| [Needs a decision](#needs-a-decision-2026-12-01-about-125-gib) | 124.6 |
| [Kaggle, proposed](#kaggle-2026-12-01) | 15.5 GB in tiers 1–3 |

### Safe, 2026-12-01 (about 187 GiB)

| Path | GiB | Why |
|---|---:|---|
| `outputs/training/clean-encoder-fold{1,2,3}`: `checkpoints/epoch-epoch={0..4}.ckpt` and `cooldown/epoch-epoch=5/metrics/checkpoints/*.ckpt` | 53.4 | Non-picked epochs and the Lightning copy of each picked `cooldown/epoch-epoch=5/final.ckpt`. The picked final is kept; it is the encoder the fold joints read. Epoch 5 is in the decision class |
| `outputs/training/clean-encoder-fold0-v2`: `checkpoints/epoch-epoch={0..4,6,7}.ckpt`, `cooldown/epoch-epoch=4/` (`*.ckpt`), `cooldown/epoch-epoch=5/metrics/checkpoints/*.ckpt` | 29.6 | Same pattern on fold 0. `pick.json` chose epoch 5, and `cooldown/epoch-epoch=5/final.ckpt` stays (joint-definitive-fold0's encoder) |
| Clean-line caches: `outputs/experiments/modular-pipeline/joint-annotations-64-clean-fold0` (4.4) and `data/prepared/bench-*/packs/clean-*` (1.0) | 5.4 | Annotations of the deleted e2e clean joint and the Stage A blend packs. The definitive joint reads neither (`joint-definitive-fold0/data.json`). Deleting the bench packs needs a registry edit. The clean-line weights are in the decision class |
| `outputs/experiments/mist/finetune-merged-64-roles-v2{,-fold1,-fold2,-fold3}`: `checkpoints/*.ckpt` except the last step, and `cooldown/checkpoints/last.ckpt` | 19.6 | Intermediate passes, the pre-cooldown `final.ckpt` and the cooldown's full training state. `cooldown/checkpoints/final.ckpt` (each fold joint's `fingerprint`) stays |
| `outputs/experiments/mist/finetune-merged-64-roles-v2-fold{1,2,3}-vast-diverged` (`*.ckpt`) | 18.5 | Vast 4090 MIST runs that collapsed under whole-model compile ([diagnosis](../engineering/mist-compile-vast-4090.md)) and were retrained. Nothing references them |
| `outputs/experiments/one-model-ranker/fold0-definitive` | 18.4 | Old fold-0 pack (v1), superseded by `fold0-definitive-v2`, which has real copies plus the fixed GLACIER peaks. It is the training set of `runs/definitive-s53-recipe`, the ranker of subs 81, 84 and 85; that ranker ships from `casmi-ranker-definitive`, and its `last.ckpt` stays locally. After deletion, v2's unused `predicted-glacier-fold0-all` symlink dangles |
| `outputs/experiments/modular-pipeline/joint-definitive-fold{0..3}`: `checkpoints/*.ckpt` except the last epoch, and `cooldown-epoch/*/checkpoints/step-*.ckpt` | 16.3 | Earlier epochs, the pre-cooldown `final.ckpt` and the cooldown's full training state. `cooldown-epoch/*/checkpoints/final.ckpt` and `export/` stay |
| `data/external/magma-labels-download/labels` | 10.5 | Extracted again on 2026-11-29 to build `forward-models/magma-cache-all`, which now exists. GLACIER folds 0–4 are trained. Re-extracting from the kept `zip/` takes minutes |
| `outputs/experiments/modular-pipeline/joint-definitive-fold{1,3}-bad-mist` (`*.ckpt`) | 10.2 | Joints trained on the collapsed Vast MIST, replaced by `joint-definitive-fold{1,3}`. Nothing references them |
| GLACIER non-picks, `outputs/experiments/forward-models/`: the `glacier-fold{0..3}-fixed` checkpoints other than `pick.txt`'s; `glacier-fold0-all-frag1e-4` except `cooldown/step-84560-0.5` (the `casmi-glacier-fold0-all` source); and `glacier-fold0-all-frag3e-4`, `glacier-clean` (flat MAGMa cache superseded by `magma-cache-all`) and `glacier-np-fold0` | 3.3 | Arms and passes that were not picked |
| `outputs/experiments/one-model-ranker/runs/*/checkpoints/epoch-*.ckpt` (16 files in `definitive-s53-recipe`, `s53-recipe-glacier-fold0-{all,all-maskseen,fixed}`) | 1.3 | Intermediate ranker epochs. Every shipped ranker is a `last.ckpt`, and those stay |

### Needs a decision, 2026-12-01 (about 125 GiB)

| Path | GiB | Why it might still matter |
|---|---:|---|
| `data/external/gems` | 22.8 | Only the source of `data/prepared/gems-a`. The user kept it on 2026-11-14. GeMS pretraining is finished |
| `outputs/experiments/one-model-ranker/fold0` (with `holdout-glacier-fold0-{all,fixed}` mirrors) | 22.1 | The training set of the rankers of sub 69 (board best), 79, 80 and 82. It is needed only to retrain or replay them. Three `external/*/pool_masses.npy` links point into it |
| `outputs/experiments/modular-pipeline/joint-annotations-64-v2{,-fold1,-fold2,-fold3}` | 18.2 | Training inputs of the definitive joints. All four joints are done, and no new joints are planned. Rebuilding one takes `build_joint_annotations.py --fragments 64 --candidates 4` on GPU, from the fold's encoder cooldown and `mist/annotations-64-roles-v2[-foldk]`. There is no registry row |
| Cooldown starts: `clean-encoder-fold{0-v2,1,2,3}/checkpoints/epoch-epoch=5.ckpt` (11.9), `joint-definitive-fold{0,2}/checkpoints/step-78{12,08}.ckpt` (3.1), `mist/finetune-merged-64-roles-v2*/checkpoints/step-161xx.ckpt` (3.2) | 18.1 | Full training states that each cooldown started from. They are needed only to rerun a cooldown or try another one. Folds 1 and 3 have no joint epoch checkpoints locally |
| `data/prepared/gems-a-mist-labels` | 16.5 | Registry status is current, but nothing in the fold pipeline reads it. It is the input of MIST-distillation pretraining. A rebuild takes 1.95 h of GPU |
| `outputs/experiments/one-model-ranker/stores/glacier-roles` (3.3), `stores/glacier-fold0-all` (2.4) | 5.7 | Peak stores behind sub 69's `fold0` set and the benches' `predicted-roles`, and behind `fold0-definitive` v1 and `bench-definitive` (the GLACIER of subs 81, 84 and 85). They are needed only to extend those sets |
| `data/external/magma-labels-download/zip` | 3.0 | Keep at least one copy, either this zip or Kaggle's `casmi-magma-labels`, which is proposed below |
| Clean-line weights: `outputs/experiments/joint-clean-fold0` with `outputs/kaggle/{joint-clean-fold0,bank-extra-v2-clean}` (5.7), `training/decoder-clean-fold0` `*.ckpt`/`*.pt` (4.6), `training/clean-encoder-fold0-base` `*.ckpt` (5.9) | 16.2 | Superseded by the definitive joint in the plan, but not on the board: the clean-joint subs 73 (.447) and 70 (.443) beat every definitive sub (.393–.412). The encoder's cooldown final was KEEP on 2026-11-29. No Kaggle copy holds `decoder-clean-fold0`. If the local joint and `casmi-joint-clean-fold0` (tier 4 below) both go, that joint is gone entirely |
| `outputs/training/pretrain-5m-t{256,512}` | 1.4 | 5M-sample decoder probes, superseded by `pretrain-full-t512*` |
| `outputs/experiments/one-model-ranker/runs/*/checkpoints/last.ckpt` except `fold0-priors-e4`, `definitive-s53-recipe` and `s53-recipe-glacier-fold0-fixed` | 0.6 | Shipped or tried rankers. Once their `casmi-ranker-*` datasets are deleted on Kaggle (below), these are the only copies |

**Fold 4 was not walked.** The same pattern applies there: encoder epochs 0–4 plus the Lightning copy (about 18 GiB), joint and MIST non-finals, and `mist/finetune-merged-64-roles-v2-fold4-vast-diverged` (6.2 GiB, measured alone). Measure them after `references4` finishes.

**Outside `outputs/` and `data/`:** `~/.cache` holds `torchinductor` (4.0G), `torch` (2.4G) and `huggingface` (0.5G). These are not counted above; clear them only between jobs.

### Kaggle, 2026-12-01

`kaggle datasets list --mine` lists 76 datasets totalling 81.3 GB (latest-version sizes), not the 120 datasets and 108 GB reported at the quota block. 53 registry rows are marked "deleted 2026-12-01". Check the quota page before approving more: it may already have room. Older versions may also count toward the quota, and the CLI does not list them.

**Used (21 datasets, 27.9 GB, never candidates):**
- Mounted by the kept kernels (`ranker-roles/notebook-{s65-v2-net,definitive,s69-glacier-fixed,definitive5,definitive5m}`, `submission-base-fast/notebook`): `casmi-gate-512-gated`, `-structure-pool`, `-retrieval`, `-glacier-v14`, `-glacier-fold0-all`, `-glacier-fold0-fixed`, `-joint-novo-roles`, `-joint-novo-v4`, `-joint-definitive-fold{0..4}`, `-bank-extra-v2-roles`, `-bank-extra-v2-definitive`, `-ranker-priors-v2`, `-ranker-s65-v2-net`, `-ranker-s69-glacier-fixed`, `-ranker-definitive`, `-ranker-definitive5`, `-ranker-definitive5m-code`.
- Also mounted: the `casmi-member-names` kernel output.

The proposed order runs oldest and superseded first. Tiers 1–3 free 15.5 GB. No kept kernel mounts any of them; this was checked against each kernel's local `kernel-metadata.json`. "Last copy" means nothing local holds the dataset's content.

| Tier | Datasets | GB | Why |
|---|---|---:|---|
| 1 | `casmi-gate-scorer7` (1.01), `casmi-train-spectra` (0.84) | 1.85 | Registry status superseded (sub 1 bundle, the removed analogue search). Last copies: the bundle and `spectra-v2` were deleted locally on 2026-11-20 |
| 1 | `casmi-ranker-priors` (0.84) | 0.84 | Priors v1, replaced by `casmi-ranker-priors-v2`. Local copy: `one-model-ranker/priors` |
| 1 | `casmi-ranker-{all-peak-matches,fold0-full-e4,fold0-multiplex-e4,fold0-full-e4-depth,fold0-full-e4-glacier-live}` (0.16 each), `casmi-ranker-{fold0-full-e4-bank-extra,fold0-priors-e4-bank-extra,priors-masked-e4-extra,v14-priors-notimstof-e4,fold0-priors-e4-testnet,fold0-priors-e4-zderiv,s69-glacier-all,s69-glacier-all-maskseen}` (0.09 each), `casmi-bank-extra-roles` (0.15), `casmi-iceberg-finetuned` (0.03) | 1.70 | Rankers and inputs of arms and lost submissions from 2026-11-19 to 30.<br>Local copies: `fold0-priors-e4-bank-extra` (staging), `s69-glacier-all` and `-maskseen` (runs and staging), and `iceberg-finetuned` (`iceberg-gen/inten/export`).<br>Last copies: the other ten rankers and `bank-extra-roles` |
| 2 | `casmi-magma-labels` | 3.27 | Only if the local `magma-labels-download/zip` stays. GLACIER folds are trained, and the ICEBERG retrain is not planned |
| 3 | `cassava-leaf-desease` (4.24), `pawpularity` (1.61), `ranzcr` (0.76), `bristol` (0.65), `commonlitdata` (0.41), `riid-utilities` (0.21), `jane-street-models`, `species-utilities`, `predscassava` (about 0) | 7.89 | Not CASMI: private datasets of 2020–21 competitions. The user decides; this audit does not see their other uses |
| 4 | `casmi-joint-clean-fold0` (2.56), `casmi-bank-extra-v2-clean` (0.16), `casmi-ranker-{clean-ret-s53,clean-ret-maskseen-e3,r1-on-s68,s65-anaboost}` (0.09 each), `casmi-glacier-roles` (0.06) | 3.14 | Mounted by near-best unkept subs: 73 (.447), 78 (.444), 70 (.443) and 71 (.440). The four rankers have local stagings in `ranker-roles/dataset-*`. Deleting `casmi-joint-clean-fold0` together with the local clean line removes that joint entirely |
| 4 | `casmi-bank-peaks-v3` (0.36), `casmi-ranker-s69-shield85` (0.09) | 0.45 | Mounted by sub 74 (.455), which ties sub 69 on the board. Keep unless sub 74 is dropped |
| 5 | Thirteen `knee-*` datasets, mostly `knee-v2v3-*` (6.26–7.20 each) | 32.9 | Not CASMI: an October 2026 project, private. These are the largest lever; the user decides |

Left alone: `casmi-pseudo-hidden{,-400,-rerank}` (about 0 GB, the check kernels' inputs) and `lumbar-spine-dataset` and `rsna-lumbar-libraries` (1.40, 2024, not CASMI).

**Registry gaps found (not edited):**
- There is no registry row for `one-model-ranker/fold{0..3}-definitive*`, `stores/glacier-fold{1..3}-fixed` (fold 0 has one), `stores/glacier-fold0-all`, `priors-v4*`, `external/e180-replay-definitive`, `modular-pipeline/joint-annotations-64-v2*`, `mist/annotations-64-roles-v2*`, `training/clean-encoder-fold{1,2,3}`, the `*-vast-diverged` MIST runs or the `*-bad-mist` joints.
- There is no `claverru/casmi-glacier-roles` dataset row; only the local `outputs/kaggle/glacier-roles/dataset` has one.


## Audit 2026-11-25

**Done 2026-11-25 (user: "Delete safe class"):** deleted every [Safe](#safe-2026-11-25-about-340-gib) row (117 files and the
screens' dangling `last.ckpt` links); `/` went from 851G to 511G used (445G free). The decision rows are untouched.

Read-only audit at 09:10 CET. Nothing was deleted. `/` was 851G used of 1007G, 105G free (`outputs` 615G: `training`
458G, `experiments` 133G, `kaggle` 19G; `data` 129G). The space is in full `train.py` checkpoints, about 3.2 GB each with
optimizer state. Only `*.ckpt` files go; configs, metrics, validation parquets and picks stay, per the
[retention rule](../validation/run-artifacts.md#retention-rule). GiB come from `st_blocks`, with no hard links outside
each group.

### Safe, 2026-11-25 (about 340 GiB)

| Path (`outputs/training/`, `*.ckpt` only) | GiB | Why |
|---|---|---|
| `encoder-screen-roles-{bit-setloss,formula-conditioned-bits,chain-isomer-score}` | 150.3 | Runs 3, 4 and 6, closed, their code removed ([queue](../validation/runs/encoder-roles-queue.md)) |
| `encoder-screen-roles-{nodetector,formula-chain}`, `encoder-screen-roles-2e-4` except `cooldown/epoch-epoch=7/final.ckpt` | 105.6 | Runs 1 and 2, superseded by run 5 (list-free chain). `2e-4`'s kept file is the encoder of the baseline joint `joint-roles-1e-4` and of `joint-annotations-64-roles` |
| `encoder-screen-roles-formula-chain-listfree` except `averages/e5-11.ckpt` and `averages/e5-11-bank.ckpt` | 58.8 | Run 5: its epochs and cooldowns. The epochs 5-11 average (the current encoder, the input of the DCA joint) stays |
| `smoke-*`, `experiments/modular-pipeline/smoke-joint-listfree-dca` | 25.6 | Smoke runs |

These include 44.3 GiB of `cooldown/*/metrics/checkpoints/epoch=0-step=266.ckpt`, Lightning copies of each cooldown's
`final.ckpt`.

### Needs a decision, 2026-11-25 (about 115 GiB)

| Path | GiB | Why kept so far |
|---|---|---|
| `training/pretrain-full-t512/checkpoints`, `training/pretrain-full-t512-cool2-s1500000/checkpoints` | 41.0 | Decoder pretraining states. Every `decoder.pt` stays, and the joints read `pretrain-full-t512-cool2-s1500000/decoder.pt`. Only needed to pretrain the decoder further |
| `training/encoder-screen-roles-mist-distill-dca{,-bayes}` | 29.6 | Earlier code of the current MIST-distill line ([line](../validation/runs/encoder-e2e-joint.md)) |
| `experiments/modular-pipeline/joint-roles` | 13.1 | The 2e-4 joint (`casmi-joint-novo-roles-2e-4` on Kaggle) |
| `training/encoder-screen-roles-mist-distill-dca-e2e` epochs 0-3 | 11.9 | Active run; epochs 4-6 stay for the resume and an average |
| `experiments/modular-pipeline/joint-roles-1e-4` except `cooldown-epoch/` | 11.5 | Its pick, `cooldown-epoch/step-7604` (the baseline, shipped as `casmi-joint-novo-roles`), stays |
| `experiments/modular-pipeline/joint-roles-listfree-dca` epochs 1-5 | 7.5 | Stopped DCA joint; epoch 6 (`step-11406`, its best p̂) stays for a cooldown or resume |

Left alone: `data/` (current inputs; `data/external/gems`, 23 GB, kept by the user on 2026-11-14), `one-model-ranker/`
(fold-0 sets, the GLACIER store and runs in use), `kaggle/` staging of shipped notebooks, `~/.cache/torchinductor` (4.8 GB).

## Audit 2026-11-20

**Done 2026-11-20 (user: "very deep, keep just what we need"):** / went from 735G to 310G used (646G free). Deleted every
[Safe](#safe-2026-11-20) row; from the decision class `outputs/kaggle/magma-labels` (on Kaggle, user: leave it there),
`iceberg-gen/inten/dags`, the `result/retrieval-bundle/model.pt` downloads, the `joint-retrieval-*` bundles (and
`joint-retrieval-merged-64`), the `gate-512*`, `gate-a2*`, `gate-scorer*` and `gate-x0*` bundles with their
submission staging, the `ft-512-{a2,b3}` checkpoints, `encoder-ft-512-b3`, `outputs/analysis/database-membership`,
and `data/prepared/{spectra-v3-1088fcc5c072,spectra-v2-9f0d26c510ae,pretraining-v1.1-4a732d200b2c}`; also the
`encoder-screen-roles` checkpoints (user: rerun at a lower rate), `~/.cache/torchinductor`, stale `~/.cache/enveda-tmp`
files and `uv cache clean` (11.1 GiB; the environments keep their hard links). Held until today's two submissions are
picked: the old joint Kaggle staging, `one-model-ranker/{tier-a-own-timstof,validation}`, `kernel-replay-tims` and the
ranker runs, the `encoder-screen-512-gems-3p` checkpoint, and `tims-bench/all_sorted_library_spectra.parquet`.
Then, on Submission's answer: deleted the old joint staging (`joint-novo-{v1,v2,v3,v5,v6,fusion}`, the non-champion
builds' `joint/` folders, `submission-gate-512-joint-novo{,-iceberg}`), the large files of
`one-model-ranker/{tier-a-own-timstof,validation}`, `kernel-replay-tims`, every checkpoint under `one-model-ranker/runs`,
and the TIMS-Bench full library (30 GiB; / at 280G used, 676G free). Kept for today's submissions:
`submission-base-fast`, `submission-glacier-iceberg-ft`, `joint-novo-v4`, `glacier-rerank-v14` and the versions it
hard-links, `hidden-repro/dataset-rerank`, `forward-models/iceberg-gen`, `forward-models/{ms-pred,env-cuda}`,
`data/raw`, `data/prepared/visible-test`; and `encoder-screen-512-gems-3p` (the decoder benchmark's encoder).

Read-only audit on 2026-11-20 at 18:00 CET, while `encoder-screen-roles` trained (started 17:36). Nothing was
deleted. `/` was 732G used of 1007G, 224G free (`data` 113G, `outputs` 480G: `experiments` 249G, `training` 132G,
`kaggle` 70G, `bundles` 37G). The next two days need about 190 GB. The [role table](data-splits.md)
supersedes everything built on the old validation draw and on tier A for new work.

Same method as [2026-11-14](#audit-2026-11-14). GiB is what a deletion frees, from `find -printf '%i %n %b'`: a
hard-linked file counts only when all its links are in the deleted set. Checkpoint rows cover `checkpoints/` only.
Rows marked "≥ 50 MB" count files of 50 MB or more, so configs, logs, reports, code and small tables stay, per the
[retention rule](../validation/run-artifacts.md#retention-rule). Refs are files naming the path, written as
ongoing / other docs / code (`scripts`, `src`, `configs`, `justfile`) / queue scripts under `outputs` from the last
3 days (every such hit is a finished chain unless the row says otherwise).

| Class | Frees |
|---|---|
| [Safe](#safe-2026-11-20) | about 272 GiB in the repository, plus up to 10.9 GiB from `uv cache prune` (the 9.1 GiB of stale `~/.cache/enveda-tmp` files were cleared during the audit) |
| [Probably safe, needs a decision](#probably-safe-needs-a-decision-2026-11-20) | about 132 GiB in the repository, plus 18 GiB of `~/.cache/torchinductor` |

The Safe rows alone cover the 190 GB need.

### Safe, 2026-11-20

Built on the old split or on a closed line. Nothing in a maintained script, an ongoing plan or a pending queue reads it.
Largest first.

| Path | GiB | Why | Refs |
|---|---|---|---|
| `outputs/experiments/modular-pipeline/` (≥ 50 MB): 22 joint runs `joint-finetune`, `joint-finetune-e2e-{66k-mist,attention-head,cross-fit-mist,merged-32-step17k-mist,merged-mist,sim-coconut-mist}`, `joint-finetune-e2e-merged-64-{carrier,fusion,fusion-trained,identity-cross,sim-encoder}`, `joint-finetune-{encoder-only,fragment-cap,prior-only,teacher-fade}`, `joint-finetune-frozen-encoder{,-detach-mist,-detach-mist-all-spectra,-frozen-mist,-frozen-mist-fragment-tokens,-frozen-mist-mist-only,-frozen-mist-rank-loss-mist}`; `joint-profile{,-blend}`, `profiles`; the caches `joint-annotations{,-20,-32,-64,-64-carrier}` (13.8). Not `joint-finetune-e2e-merged-64-mist` | 58.2 | Old-split joint runs and annotation caches (user list) | 0 / 14 / 1 (`build_joint_annotations.py` output) / 7 |
| `outputs/training/` checkpoints of 19 old-split 512 screens: `encoder-screen-512-gems-3p-{attention-layers4,attention-grouped,attention-head,attention-k128,attention-k512,peak-targets,identity-cross,identity-cross-profile,augment-cap150,augment-cap150-profile,mixed-readout,simulated,simulated-prior-dropout,formula-only,formula-only-weight1,full-formula-list,control-current-code}`, `regression-hunt-{current,old-sampler}` | 57.6 | Old-split screens, all read; `encoder-screen-roles` replaces the line | 0 / 19 / 0 / 7 |
| `outputs/training/crossencoder-stage1*` checkpoints | 32.8 | Stage-1 cross-encoder line, closed ([postmortem](../research/review/2026-11-17-cross-encoder-postmortem.md)); the one-model ranker replaced it | 0 / 5 / 0 / 0 |
| `outputs/experiments/joint-retrieval/` (≥ 50 MB) except `joint-retrieval/v4blend` | 28.4 | Decision reads of joint v6 and the simulated-fragment encoder, done and not shipped. `step5` symlinks point into `v4blend`, which stays | 0 / 4 / 0 / 9 |
| Checkpoints of `outputs/training/ft-512-{x0,gems-3p,gems-3p-two-per-batch,gems-3p-simulated}` (13.3) and `ft-{gate,fixed}-h` (3.8) | 17.1 | Old-split fine-tunes; the 512 line moved to the joint model, and the bundles hold the exported `ft-gate-h` weights | 0 / 40 / 0 / 0 |
| `outputs/training/banks` | 16.4 | kNN bank cache, recreated on first use | Registry: safe to delete; code 7 (the builder) |
| MIST (≥ 50 MB) in `outputs/experiments/mist/`: `annotations{,-20,-32,-64,-64-carrier,-simulated-coconut}`, `isomer-decoys`, `refiner-inputs`, `bit-radii` (6.1); `finetune-{all-adducts,all-adducts-66k,isomer-contrastive-66k,merged-20-fold0-20k,merged-20-fold1-20k,merged-32-66k,merged-64-carrier-20k,merged-64-carrier-topology-20k,merged-spectra-66k,radius-weighted-66k,rank-loss,sim-coconut-66k}` (10.2). Not `finetune-merged-64-20k` or `annotations-64-roles` | 16.3 | Old MIST caches (user list) and fine-tunes of closed variants. `finetune-all-adducts` is the default of `evaluate_joint_pipeline.py`, an old-split read | 0 / 13 / 3 / 10 |
| Class-2 table experiments (≥ 50 MB): `mist-memory-offset` 2.4, `gbdt-plain-novo` 1.4, `gbdt-plain-final` 1.4 (keep `final-rows-plain.parquet`, the default of `build_crossencoder_sets.py`), `flare` 1.3, `mist-formula-judge` 0.5, `peak-substructure` 0.4 | 8.5 | Old-split tables of the GBDT and class-2 line, which the ranker replaced. Shipped weights inside are hard links of `glacier-rerank-v*` and free nothing. `step5` (the ranker's sub-21 bar) and `forward-models/comparator` (reused by the ranker) are left out | 0 / 36 / 23 (adhoc probe defaults) / 8 |
| `outputs/experiments/one-model-ranker/{tier-a,tier-a-own-c23,tier-a-own-rows}` (≥ 50 MB) | 15.2 | Tier-A ranker caches (user list); their `predicted/` stores (1.7 GiB each) are per set, and reusing them is not wired ([open items](../validation/runs/one-model-ranker/implementation.md#open-items)); no symlink from another folder points into them | 2 (results) / 0 / 0 / 0 |
| `outputs/experiments/forward-models/iceberg-finetune/` except `run/export`: `run/dags` 7.0, `data`, `run/checkpoints`, `profile`, `profile-full` | 9.1 | The intensity-only ICEBERG (`casmi-iceberg-finetuned` v2), superseded by the generator-plus-intensity v3. `run/export` is protected | 0 / 2 / 0 / 0; registry: profiles safe to delete |
| `outputs/training/simulated-fragments-1m` | 2.1 | Data of the closed simulated-fragment screens | 0 / 5 / 0 / 0 |
| `outputs/experiments/forward-models/{glacier-pool-coconut-finetuned,glacier-finetune-isomer-contrast,glacier-finetune-all-adducts}` | 1.9 | MIST-bottleneck simulated pool and two GLACIER fine-tunes the shipped `-tail` run replaced | 1 (comparator only) / 5 / 0 / 0 |
| `outputs/training/{probe-fragment-tokens-class2-union,rank-candidates-20k,probe-candidate-tables-x0-512}` (≥ 50 MB) | 1.2 | Probes of closed lines | 0 / 4 / 0 / 1 |
| `outputs/analysis/fpnet` | 1.0 | Third-party FPNet downloads for an offline comparison | Registry: safe to delete |
| `~/.cache/enveda-tmp` files older than 3 h (`torchinductor_claudio` 5.8, `bundle-v6-converted` 2.8, `inductor-model-default` 0.4, 1,124 `pymp-*` folders) | 0 | Measured at 9.1 GiB at 18:00, then cleared outside this audit by 18:20 (the folder is now 832 KB); left here as a record | — |
| `~/.cache/uv` via `uv cache prune` | ≤ 10.9 | 19 of its 31 GiB are hard links into `.venv` and `forward-models/env{,-cuda}`, so they free nothing (and those environments free about 0 on their own). 10.9 GiB of archives have no other link. uv 0.12.12 has no `--dry-run`, so prune's share is not measured and was not run | — |

### Probably safe, needs a decision, 2026-11-20

| Path | GiB | What would be lost | Refs |
|---|---|---|---|
| `outputs/kaggle/magma-labels` | 31.5 | Local MAGMa trees (`claverru/casmi-magma-labels` holds them). `iceberg-gen/data` rows are keyed to them; needed again only for the pending ICEBERG retrain on the new roles | 1 / 3 / 2 / 0 |
| `~/.cache/torchinductor` entries older than 7 days | 18.0 | Compile warm-up. It is the running job's `TORCHINDUCTOR_CACHE_DIR`; only 0.25 of 19 GiB was accessed in the last 3 days. Clear only between jobs | 0 / 3 / 2 / 5 |
| Joint Kaggle staging, together with the Safe joint rows: `outputs/kaggle/joint-novo-{v1,v2,v3,v5,v6,fusion}`, the `joint/` folders of `submission-gate-512-joint-{v3-coconut,v5-retrieval}` and `v6-tonight`, `submission-gate-512-joint-novo{,-iceberg}` | +14.8 | Local copies of non-champion joint datasets, all on Kaggle. They free nothing without the joint runs. `np-replay/joint-v5-patched` symlinks into `joint-novo-v5` | 1 / 11 / 0 / 4 |
| `outputs/bundles/joint-retrieval-{sim,carrier,fusion,fusion-trained,identity-cross}` | 14.2 | Local retrieval bundles of the finished decision reads (registry: reference) | 0 / 3 / 0 / 5 |
| `outputs/experiments/forward-models/iceberg-gen/inten/dags` | 10.1 | The shipped ICEBERG's intensity-training DAGs; `finetune_iceberg_inten.py generate` rebuilds them for an intensity retrain | 1 / 0 / 0 / 0 |
| `outputs/experiments/one-model-ranker/{tier-a-own-timstof,validation}` (≥ 50 MB), `kernel-replay-tims` | 9.0 | Tier-A caches, but the ICEBERG-peaks store build paused by the user (17 of 33 chunks) and the pending `queue/70-iceberg-peaks.sh` read them ([ranker ICEBERG peaks](../validation/runs/one-model-ranker/iceberg-peaks.md)). Safe once that arm is dropped for the fold-0 re-baseline | 5 / 1 / 0 / 6 |
| `result/retrieval-bundle/model.pt` in `outputs/kaggle/submission-gate-512-joint-{v5-retrieval,v4-retrieval-mist,v4-blend-refit}` | 8.5 | Downloaded kernel outputs (submissions 18 and 19 and an unsubmitted variant); the kernels rebuild them | 0 / 1 / 0 / 0 |
| Checkpoints of `outputs/training/ft-512-{a2,b3}` | 6.7 | Training state of the `gate-512` and `gate-512-b3-gated` bundle models (the latter in the champion); the bundles hold the exports | 0 / 24 / 1 / 4 |
| `outputs/bundles/gate-512{,-base,-full,-fixed,-fixed-full,-fixed-levers,-diag-*}` with `outputs/kaggle/submission-gate-512{,-fixed,-diag}`, together | 6.0 | Local copies of submissions 3-6; the Kaggle datasets stay | registry: current |
| `outputs/bundles/{gate-a2,gate-a2-base,gate-a2-full,gate-scorer4-full,gate-scorer7-full}` with `outputs/kaggle/submission-gate-{a2,scorer7}`, together | 4.7 | Local copies of submissions 1-2 | registry: superseded or current evaluation |
| Checkpoints in `outputs/experiments/one-model-ranker/runs/`: the 42 tier-A runs there on 2026-11-20 at 18:00 (written 2026-11-18 to 20), not `referenced-class1-e4`, `full-e4`, `all-peak-matches-e4` or any later run | 3.7 | Tier-A ranker arms; the fold-0 re-baseline replaces them | 3 / 1 / 1 / 1 |
| `outputs/training/encoder-screen-512-gems-3p` checkpoint | 3.0 | The encoder fine-tune of submission 33's chain ([training length](../validation/length-recipe.md)); default of `evaluate_joint_pipeline.py` and `sample_joint_novo_lists.py` | 1 / 29 / 2 / 15 |
| `outputs/analysis/database-membership` | 3.0 | The study's tables (carried over) | 0 / 14 / 0 / 0 |
| `outputs/bundles/gate-x0{,-base,-head,-head-base}`, together | 2.9 | Stage-4 control and rejected head (carried over) | 0 / 6 / 0 / 0 |
| `data/prepared/spectra-v3-1088fcc5c072` | 2.9 | 150-peak cache of the closed old-split E3 screen (registry: current for E3) | 0 / 2 / 0 / 0 |
| `outputs/bundles/joint-retrieval-merged-64` | 2.8 | Local check bundle of the joint v4 retrieval (submissions 16 and 19); the kernel builds the same model | 0 / 2 / 0 / 1 (`encoder-audit/e1-kernel/run.sh`) |
| `outputs/kaggle/encoder-ft-512-b3` | 2.7 | Staging of `casmi-ft-512-b3-encoder`, used by refit kernels the local refits replaced | 0 / 2 / 0 / 0 |
| `data/external/tims-bench/all_sorted_library_spectra.parquet` | 2.2 | Rebuilding the timsTOF set from the full library (carried over) | 0 / 2 / 0 / 0 |
| `data/prepared/spectra-v2-9f0d26c510ae` | 2.0 | Exact reruns of `gate-a2`-era tables (carried over) | 0 / 12 / 0 / 0 |
| `data/prepared/pretraining-v1.1-4a732d200b2c` | 1.0 | 5M cache of short decoder pretrainings; default of `probe_pool_recalibration.py` | 0 / 13 / 1 / 0 |

Not proposed again: `data/external/gems/GeMS_A.hdf5` (22.8 GiB), which the user kept on 2026-11-14.

### Protected, 2026-11-20

- **Running job:** `outputs/training/encoder-screen-roles`, `pre-512-gems-3p-cool`, the caches in `configs/baseline.yaml`
  (structures-v2, spectra-v3-9f0d26c510ae, roles-v1, multiplex-v1, retrieval-v1, pretraining-v1.1-da70167cce11,
  described-v1, `gems-a`), `forward-models/massspecgym` (read by `build_roles.py`), `data/raw`.
- **Next runs:** `pretrain-full-t512` (its `pass-1.ckpt` is a same-size copy of `last.ckpt`, 3.2 GiB, kept until pass 2
  resumes) and `pretrain-full-t512-cool`, `mist/annotations-64-roles`, `mist/finetune-merged-64-20k`, `mist-read-fold`,
  `one-model-ranker/external/*`.
- **Today's submission builds** (coordinator): the build folders of submissions 29-34
  (`outputs/kaggle/submission-glacier-iceberg-ft`, `ranker-inference` with the run checkpoints `referenced-class1-e4`,
  `full-e4` and `all-peak-matches-e4`), `submission-base-fast` and every dataset folder it mounts
  (`gate-512-b3-gated-full` with `submission-gate-512-gated`, `joint-novo-v4` with
  `modular-pipeline/joint-finetune-e2e-merged-64-mist` (1.7 GiB of its own), `member-names`) and the notebooks
  `make_base.py` copies (`submission-gate-512-joint-v4-blend-refit/notebook`, `submission-gate-512-joint-v4-gbdt/notebook`,
  `member-names/overlay-v14`), every
  `outputs/kaggle/glacier-rerank*` dataset with `joint-retrieval/v4blend` (v14's weights), both ICEBERG exports
  (`iceberg-gen/inten/export`, `iceberg-finetune/run/export` of submissions 29-30), the GLACIER weights
  (`glacier-finetune-all-adducts-tail`, `weights/glacier-msg`).

## Audit 2026-11-14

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

### Safe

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

### Probably safe, needs a decision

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

### Keep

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

### Registry and disk mismatches

- `outputs/bundles/gate-512-fixed` exists but has no registry row of its own (only mentioned in the
  `gate-512-fixed-levers` row).
- `outputs/kaggle/retrieval-t4/pool` priors are hard links of `~/.cache/enveda-tmp/retrieval-assembled-2026-11-12`,
  not of `retrieval-v1-62af54aa18f0`: a stale staging copy.
- `data/prepared/spectra-v2-9f0d26c510ae` shares its `mzs.npy` and `intensities.npy` with
  `outputs/kaggle/retrieval-t4/spectra`; deleting either alone frees about 0.1 GiB.
- [Run artifacts](../validation/run-artifacts.md) covers runs up to 2026-11-07; about 250 GiB of later checkpoints
  have no retention record.

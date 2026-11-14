# Data fixes plan

**A1-A4 done and measured, A5 tried and dropped, B1 and B4 implemented with the 512 baseline for `ft-512-a2` (2026-11-12, see [progress](#progress)); B3 (labelled-spectra pretraining) tried and removed, no gain; C not started.** This is the plan to stop discarding usable data, written after the
first leaderboard score (.293). Evidence: [data audit](../research/review/2026-11-12-data-audit.md),
[structures the graph filters drop](../research/encoder/database-membership.md#structures-the-graph-filters-drop-2026-11-12).
Expected values are the audit's estimates; one hidden-test molecule is worth about .0025.

## Principle

The graph filter (`describe`) belongs to the decoder only. Every other stage gets its own rule:

| Stage | Rule today | Rule after |
|---|---|---|
| Labelled structures, pool | passes `describe` | parseable, one fragment, net-neutral; graph codes only where `describe` passes |
| Fine-tuning rows | structure passes `describe`; ten adducts; ≤ 20 ppm; ≥ 5 peaks | every labelled structure; decoder losses masked where there is no graph |
| kNN bank | the fine-tuning rows | every spectrum of a labelled structure, precursor from the label |
| Final bundle | fold 0 held out | nothing held out |

Each change replaces the current rule. Old caches, bundles and options are not kept.

## How we decide

- Each step is judged on the [board-like metric](../research/evaluation/board-like-metric.md).
- Checks: the timsTOF set (class 1 at test conditions) and the visible test (rank-1 safety, ≥ .99).
- One submission at the end of phase A, if you approve it, to check the board-like metric against the leaderboard.
- Validation needs one addition: simulated class-2 rows whose truth is a graphless structure, so the new rows are
  tested and not only added.

## Phase A: data root and retrieval (no retraining)

A1 to A4 share one rebuild. A5 waits until A1 to A4 are measured.

| # | Change | Value | Cost |
|---|---|---|---|
| A1 | Rewrite `[S+][O-]` as `S=O` in structure normalisation. The 943 training sulfoxides then pass `describe` (S valence 4) and get graphs. | Part of A2's +.005 to +.012 | Structures cache rebuild (CPU) |
| A2 | Retrieval rows for net-neutral structures that fail `describe`: key, SMILES, fingerprint, formula, mass, priors. In the labelled set that is 4,139 training SMILES; in the pool, 3.9% of in-range PubChem and 2.2% of COCONUT, taken from the existing described store. The pool decodes candidate SMILES from graph codes today, so graphless rows carry their SMILES. | +.005 to +.012 | Pool rebuild (CPU); re-upload the pool dataset (about 8 GB); refit pre-ranker and scorer |
| A3 | The bank rule: every spectrum of a labelled structure, any adduct, the precursor from the label, no peak minimum. This covers 6,284 structures with no reference today. | +.002 to +.005 | Bank refresh (GPU, minutes) |
| A4 | No hold-out in the submission bundle: the bank includes the 59 fold-0 `enveda-np-examples` structures (11,865 spectra). | Small; these are the closest molecules to the test | Code change in `refresh_bundle_memory.py` |
| A5 | Natural-product priors: COCONUT collections, organism flag and annotation level per key, and RDKit `NP_Score` for every candidate (pool rows precomputed, de novo at inference). They feed the pre-ranker and the scorer. This targets the undocumented class-2 gap. | +.005 to +.02, uncertain | CPU: about 86M `NP_Score` calls, a Kaggle CPU notebook or chunked local runs; refit |

## Phase B: training data (fine-tunes you launch)

| # | Change | Value | Cost |
|---|---|---|---|
| B1 | Fine-tune on the A2 structures' spectra (40,732, 8,483 timsTOF), with decoder losses masked where there is no graph. | Encoder side of A2 | One fine-tune |
| B2 | A final model with no hold-out, for the submission (pairs with A4). | Small, cheap | One fine-tune |
| B3 | Encoder pretraining corpus plus every `train.parquet` spectrum: 2.54M, 640k negative, 1.18M timsTOF, against GeMS-A today, which is positive and Orbitrap only. | +.003 to +.01 | One 1 h pretraining plus the fine-tune chain |
| B4 | Dimers (329k `enveda-180` timsTOF) as training-only adduct ids. Relabel the about 6k spectra whose mass difference shows a wrong adduct, and take riken's precursor from the label. | 0 to +.005 | Folds into B1's fine-tune |

## Phase C: external sources (downloads)

| # | Change | Value | Cost |
|---|---|---|---|
| C1 | Forward model: ICEBERG with the MassSpecGym weights (not NIST'20) as a scorer feature for same-formula candidates. Check that the weights come with their training code. | +.01 to +.02 | New inference stage; most of the 9 h budget is unused |
| C2 | Newer public spectra as bank references and labelled structures, not as training data: Multiplex (212k spectra, 77k new structures), MassBank 2026.03, the GNPS delta. Ask the forum first whether Multiplex counts as a public library. | +.003 to +.009 | 0.5-2.2 GB downloads; embed; bank refresh |
| C3 | Membership and depositor priors: PubChem `SID-Map` depositor classes (never the NIST depositor), PubChemLite, ChEBI, LIPID MAPS. | 0 to +.005 | Downloads; CPU join; refit |
| C4 | GeMS-C (41% QTOF) for encoder pretraining, after B3. | Unknown | 201M spectra; long |

## Not planned

- Five-valent nitrogen in the decoder vocabulary (nitro, N-oxide): it needs a new decoder pretraining, for about
  +.002 on class 3.
- Net-charged ions: the test has no `[M]+` adduct.
- LOTUS and NPAtlas as candidates (already in COCONUT); Enveda-180 from Zenodo (+4.5k spectra, CCS only); the 67M
  generated natural-product SMILES (speculative, [backlog](../backlog/untried-ideas.md)).
- Raw-peak entropy matching as a feature is a separate idea, untested.

## Proposed order

A1-A4 (one rebuild) → measure → A5 → measure → submission → B1 + B4 (one fine-tune) → B3 → C1 → C2 → C3.

## Progress

A1-A4, code (2026-11-12):

- **Structure rule** (`describe` in `data/structures.py`): one fragment, the nine graph elements, no isotopes or
  radicals, net charge zero. S⁺–O⁻ and P⁺–O⁻ are rewritten as double bonds (`neutral_oxides`). A structure gets a
  graph only where `graph_of` passes (≤ 80 atoms, no formal charges); otherwise its atoms and bonds are empty.
- **Labelled cache** `structures-v2-8b38dd6ea23b`, rebuilt: 273,615 structures (269,576 with graphs, 4,039 graphless)
  against 268,643. The old cache is kept as `structures-v1-8b38dd6ea23b`. `model.memory_structures` is
  273,615. Bond marginals are unchanged to four decimals.
- **Decoder caches** keep graph rows only (`key_buckets` for compact output); the decoder pretraining pool is
  untouched.
- **Pool retrieval rows**: the store's rejected SMILES up to 1,250 Da are re-described with the new rule, and keys
  absent from the pool and the labelled set become retrieval rows, with database priors for them and the labelled
  structures. First built by a predecessor tool; since the [data organisation](data-organisation.md) step they live
  in the retrieval cache `retrieval-v1-62af54aa18f0` (`rows/`, `pool/`, `labelled/`), built by
  `scripts/tools/build_retrieval.py`. `RetrievalPool` (`inference/retrieval.py`) gives `PoolIndex` and
  `StructureSources` one index over the pool and the rows.
- **Fine-tuning**: every labelled structure trains; decoder losses skip molecules with no graph (`graph_losses`
  masks and clamps), and batches are sized by formula heavy atoms. Validation can now draw graphless molecules, so
  validation sets differ from earlier runs.
- **Bank rule** (`bank_rows` in `training/lightning.py`): every spectrum of a non-held-out labelled structure, any
  adduct, precursor error or peak count; used by fine-tuning refreshes, the table probes and
  `refresh_bundle_memory.py` (nothing held out, or the fold's `enveda-np-examples` with `--evaluation`). The probes'
  spectral window uses structure masses, as inference does.
- **Checkpoints and bundles**: the memory's structure buffers (fingerprints, formulas, owners) are data, dropped
  when loading (`without_structures`) and refilled from the structures cache; `refresh_bundle_memory.py` re-attaches
  a bundle and rewrites its config, structures and priors.

Runs: `probe-unified-list-a2` → `probe-preranker-a2` → `probe-fingerprint-depth-a2` → `probe-spectral-dedup-a2` →
`probe-candidate-tables-a2` → `fit-scorer-a2` (`outputs/experiments/data-fixes/chain-a2.sh`), then
`probe_retrieval_rows_gain.py` for the gain on the same tables.

### A1-A4 results (2026-11-12)

The chain ran 11:35-11:53. The retrieval rows took 54 min on CPU after capping re-description at 1,250 Da; without the
cap, molecules above 1,300 Da took 78% of the time. Output: 4,281,370 pool retrieval rows; priors cover 4.54M of
4.55M labelled and retrieval keys with a CID, 155k with PubMed articles, 38k in COCONUT.

Same validation tables (`probe-candidate-tables-a2`, 5-fold linear scorer; `probe-retrieval-rows-gain-a2`):

| Candidates | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |
|---|---|---|---|---|---|
| with the A1-A4 rows | **.720** | **.656** | .182 | **.454** | **.335** |
| without them (old candidate sets) | .678 | .637 | .182 | .439 | .323 |

10,060 of 543,133 candidates and 72 truths (10 class 1, 62 class 2) are new keys. The validation sample changed with
the cache (graphless molecules can be drawn), so compare within this table, not with the earlier .301.

Real inference (`eval-gate-a2`, bundle `gate-a2`: `gate-scorer7`'s model, bank by the new rule with the fold's
`enveda-np-examples` held out, pre-ranker `probe-preranker-a2`, scorer fitted on the a2 tables):

| Set | `gate-scorer7` ↑ | `gate-a2` ↑ |
|---|---|---|
| timsTOF set (158) | .860 | **.908** |
| plasma spike-ins, non-timsTOF references (55) | .800 | **.933** |
| plant spike-ins, non-timsTOF references (21) | .905 | **.952** |
| plant spike-ins, timsTOF references (10) | .950 | .900 |
| plasma spike-ins, timsTOF references (13) | .885 | .885 |
| `enveda-np-examples`, fold 0 (59, in sample for the scorer) | .879 | .876 |
| visible test (rank-1 safety) | .995 | **.998** |

11 molecules improved and 4 got worse. The gain is in class 1 against other instruments: the bank now holds
2,477,167 spectra (1,857,856 before), and graphless structures such as phosphocholines can be returned.

Submission bundle `gate-a2-full`: the same, with nothing held out of the bank (2,490,309 spectra). Not uploaded; it
needs the pool dataset with `retrieval/` and a new bundle dataset on Kaggle.

### A5 result: no gain, dropped (2026-11-12)

`probe-natural-priors-a2` (`scripts/adhoc/probe_natural_priors.py`, CPU, 234,313 candidate keys of the a2 tables, 55
without a score): RDKit NP-likeness and COCONUT collection count, organism flag and annotation level as extra
scorer features, 5-fold linear scorer.

| Features | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |
|---|---|---|---|---|---|
| current | .720 | .656 | .182 | .454 | **.335** |
| + NP-likeness | .719 | .654 | .182 | .454 | .334 |
| + COCONUT fields | .719 | .656 | .181 | .454 | .334 |
| + both | .718 | .654 | .183 | .454 | .334 |

Truths are more natural-product-like than the other candidates (mean NP-likeness .91 in class 1, .42 in class 2,
against .00), but the COCONUT flag and the documentation priors already carry that signal. Not built into the
pipeline.

### B1 and B4, implemented (2026-11-12)

Both go into one fine-tune, `ft-512-a2`, together with the [512 encoder](../research/encoder/width-512.md) (now the
baseline) and the full-cache 512 decoder (`pretrain-full-t512-cool`), so its comparison with `ft-gate-h` measures all of
them at once.

- **B1, graphless structures:** training already includes them (A1-A4). `graph_losses` runs the decoder only on
  molecules with a graph and returns zero decoder losses for batches without one (molecules above 80 atoms are all
  graphless and batch together). Without that, the hydrogen head gave NaN on zero-atom molecules and the NaN
  gradients reached every weight within 20 steps (smoke run `smoke-512-a2`, first attempt).
- **B4, dimers:** `[2M+H]+`, `[2M+Na]+` and `[2M-H]-` have their own adduct ids (`DIMER_SHIFTS`,
  `MULTIPLES` in `chemistry.py`; neutral mass (m/z − shift) / 2), so the encoder's adduct embedding has 14 rows
  (spectra rule 3, cache `spectra-v3-9f0d26c510ae`). Validation keeps the ten test adducts only.
- **B4, relabelling and loose precursors** (`corrected_adducts` in `training/lightning.py`, for training and bank
  rows): a spectrum whose labelled adduct misses the structure mass by more than 20 ppm takes the same-polarity adduct
  that matches (3,007 spectra; mostly `[M+H]+` → `[M+Na]+`, `[M-H2O+H]+`, `[2M+Na]+`); one still off by more than
  20 ppm but within 0.02 Da of the label precursor takes the label precursor (18,753). Spectra within 20 ppm:
  2,443,922 → 2,465,573.
- **Training rows** (fold 0, default validation): 2,195,344 against 1,817,414, timsTOF 1,166,832 against 834,286, of
  which 333,675 dimers.
- **Warm start** `outputs/experiments/data-fixes/wide512-a2-warm-start.pt` (`build_warm_start.py`): the screen
  `encoder-screen-pre-wide512-qk-2p-cool` plus `pretrain-full-t512-cool/decoder.pt`; structure-set buffers dropped,
  adduct embedding extended (each dimer row copied from its monomer, the other-adduct row moved last).

### Validation hold-out reshuffled by the cache rebuild; now key-based (2026-11-12)

- **Cause:** `fold_rows` drew the 2,048 held-out molecules with `sample(seed)` from molecules sorted by structure
  id. Rebuilding the labelled cache (A1-A4) renumbered every structure, so the same seed held out a different
  sample: `ft-512-a2` and `ft-gate-h` share 74 of 503 validation molecules.
- **Leak:** the a2 tables (`probe-candidate-tables-a2`) ran `ft-gate-h`, trained on the old hold-out, on the new
  one, so many of their molecules were in its training set (in-sample bits and de novo lists). Their absolute
  board-like level (.335) is optimistic. Unaffected: the with/without comparison inside those tables (+.012), the
  timsTOF set (`enveda-np-examples` are always held out; spike-ins are new data), and the board (.295).
- **Fix:** `held_ranks` ranks the fold's validation molecules by `split_hash(seed|metric key|library)`; the
  `enveda-np-examples` come first, then the lowest ranks. The hold-out no longer depends on structure ids. On the
  current caches: 2,048 held (60 `enveda-np-examples`), 502 validation molecules, 76 shared with `ft-512-a2`'s.
- **Consequences:** `ft-512-a2` is the last run on an id-ordered hold-out; its evaluation chain runs from the code
  snapshot `outputs/experiments/data-fixes/code-ft-512-a2` so its tables use its own hold-out. Runs from now on pair
  with each other; none pairs with `ft-gate-h` or `ft-512-a2`.

### B3 and a clean control, queued (2026-11-12)

- **B3 code:** `pretrain_encoder.py` trains replaced-peak detection on GeMS plus every labelled spectrum except the
  validation hold-out's (`UnlabelledSpectra` in `data/gems.py`): 41,944,706 GeMS and 2,257,812 labelled spectra
  (+5.4%), labels unused. Same peak format (100 peaks, 2 Da margin).
- **No control (user's call, 2026-11-12):** B3 is compared with `ft-512-a2` unpaired (different hold-outs) on
  the timsTOF set, board-like levels and epoch levels; the first run on the stable hold-out becomes the paired
  baseline for later runs.
- **B3 runs:** `pre-512-b3` (two passes at a constant 4e-4) → `pre-512-b3-cool` (8,192 steps) →
  `encoder-screen-512-b3` → `ws-512-b3` → `ft-512-b3`, then the same evaluation chain.
- Queue `outputs/experiments/data-fixes/queue-b3.sh` (log `outputs/training/logs/queue-b3.log`), after the
  `ft-512-a2` chain; evaluation per run by `eval-chain.sh` (tables, refit, bundle, timsTOF and visible test).

### `ft-512-a2` results (2026-11-12)

Stage 3 from `wide512-a2-warm-start.pt` (512 encoder with QK norm, `pretrain-full-t512-cool`, A1-A4 + B4 data, 2e-4), 5
epochs 15:14-16:00, 6.2 steps a second. Final epoch on its own validation set: novel p̂ .0242, p̂ .0584, true mass
.5190 (`ft-gate-h` on its set: .0333, .0667, .5125); paired on the 74 shared molecules: p̂ +.0220 ± .0114, novel p̂
−.0027 ± .0062, true mass +.0044 ± .0111. Unpaired, so not decisive.

Evaluation chain (run from the pre-fix snapshot `code-ft-512-a2`, so its tables use its own hold-out), bundle `gate-512`:

| Measure | `gate-a2` | `gate-512` |
|---|---|---|
| timsTOF set ↑ | .908 | **.926** |
| visible test ↑ | .998 | .996 |
| board-like, own tables ↑ | .335 (leaky) | .316 (clean) |
| class 1 / 2 / 3 ↑ | .720 / .656 / .182 | .709 / .656 / .171 |

Submitted as `gate-512-full` (nothing held out) through the Kaggle Inference session for a third board point.

### Labelled-spectra pretraining (B3): no gain, removed (2026-11-12)

`ft-512-b3` (encoder pretrained on GeMS plus the labelled spectra outside the hold-out) against the GeMS-pretrained
`ft-512-a2` with the same scorer recipe (board-weighted, gap features):

| Measure | GeMS (`gate-512-fixed`) | GeMS + labelled (`gate-512-b3`) |
|---|---|---|
| timsTOF set ↑ | .913 | .913 |
| visible test ↑ | 1.000 | 1.000 |
| board-like, own tables ↑ | .319 (old hold-out) | .318 (stable hold-out) |
| fine-tune novel p̂ / p̂ / true mass ↑ (own sets) | .024 / .058 / .519 | .031 / .052 / .507 |

Paired on the 76 shared molecules every fine-tune difference is within one standard error. The labelled spectra
already train the encoder in fine-tuning, with labels, so the pretraining saw nothing new; and excluding the hold-out
ties every pretraining to a fold (five pretrainings for five folds). Removed: encoder pretraining is GeMS only again
(`GemsSpectra` in `data/gems.py`).

### Encoder passes 3-5, queued for the night of 2026-11-12

**Rebased on GeMS only (2026-11-12, 21:05):** `queue-encoder-passes-gems.sh` replaces `queue-encoder-passes.sh`:
`encoder-screen-512-gems-2p` (the paired two-pass reference, from `pre-wide512-qk-2p-cool` with the adduct table
remapped), `pre-512-gems-5p` continuing `pre-wide512-qk-2p/pass-2.ckpt` (adduct table and AdamW moments remapped by
`scripts/adhoc/remap_pretraining_adducts.py`), cooldowns and screens per pass, then warm start and fine-tune per pass;
no per-depth evaluation chain (stage 4 evaluates the chosen depth). `queue-stage4-gems.sh` picks among
`ft-512-gems-{3,4,5}p` by final-epoch novel p̂. Reordered at 22:00 (`queue-encoder-passes-gems-interleaved.sh`): `pre-512-gems-5p` stops after pass 3; each pass is then followed by its cooldown, screen, warm start and fine-tune before pretraining continues (`pre-512-gems-4p` from `pass-3.ckpt`, `pre-512-gems-to5p` from `pass-4.ckpt`). The text below describes the superseded B3-based plan.

After the B3 queue: `pre-512-b3-5p` continues `pre-512-b3` from `pass-2.ckpt` to five passes at the same constant
4e-4 (`pass-3/4/5.ckpt`); from each, an 8,192-step cooldown (`pre-512-b3-{3,4,5}p-cool`) and an encoder-only screen
(`encoder-screen-512-b3-{3,4,5}p`, 4e-4, 2,048 held out). Queue `outputs/experiments/data-fixes/queue-encoder-passes.sh`,
log `outputs/training/logs/queue-encoder-passes.log`. The screens pair with `encoder-screen-512-b3` (two passes) on the
stable hold-out.

**3 passes (2026-11-13, 00:04):** `encoder-screen-512-gems-3p` against `encoder-screen-512-gems-2p`, final epoch:
true mass .503 against .467 (novel .371 against .342), formula top-1 .902 against .819, rare recall .539 against .504.
`ft-512-gems-3p` against `ft-512-b3` (two passes, labelled-spectra pretraining, which tied GeMS-only), final epoch,
502 molecules paired by library and structure:

| Metric | 2 passes | 3 passes | paired difference |
|---|---|---|---|
| novel p̂ ↑ (240) | .031 | .025 | −.006 ± .005 |
| p̂ ↑ | .052 | .053 | +.001 ± .004 |
| true mass ↑ | .507 | .511 | +.004 ± .003 |

The screen gain does not carry through the fine-tune: every difference is within about one standard error.

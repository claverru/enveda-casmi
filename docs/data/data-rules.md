# Data rules by stage

Which data each stage uses, since the data fixes of 2026-11-12, and what those fixes measured. They were written
after the first leaderboard score (.293) to stop discarding usable data. Evidence:
[data audit](../research/review/2026-11-12-data-audit.md),
[structures the graph filters drop](../research/encoder/database-membership.md#structures-the-graph-filters-drop-2026-11-12).
One hidden-test molecule is worth about .0025.

Hold-outs are no longer set here: since 2026-11-20 every training takes its roles from the role table of
[data splits](data-splits.md). The fold-0 and hold-out wording below is historical.

## Rules

The graph filter (`describe`) belongs to the decoder only. Every other stage has its own rule:

| Stage | Rule before 2026-11-12 | Rule now |
|---|---|---|
| Labelled structures, pool | passes `describe` | parseable, one fragment, net-neutral; graph codes only where `describe` passes |
| Fine-tuning rows | structure passes `describe`; ten adducts; ≤ 20 ppm; ≥ 5 peaks | every labelled structure; decoder losses masked where there is no graph |
| kNN bank | the fine-tuning rows | every spectrum of a labelled structure, precursor from the label |
| Final bundle | fold 0 held out | nothing held out |

- **Structure rule** (`describe` in `data/structures.py`, structures rule 2): one fragment, the nine graph elements,
  no isotopes or radicals, net charge zero. S⁺–O⁻ and P⁺–O⁻ are rewritten as double bonds (`neutral_oxides`; the 943
  training sulfoxides then get graphs). A structure gets a graph only where `graph_of` passes (≤ 80 atoms, no formal
  charges); otherwise its atoms and bonds are empty. `structures-v2-8b38dd6ea23b` has 273,615 structures (269,576
  with graphs, 4,039 graphless) against 268,643 under rule 1; bond marginals are unchanged to four decimals.
- **Decoder caches** keep graph rows only (`key_buckets`); the decoder pretraining pool is unchanged.
- **Pool retrieval rows:** the described store's rejected SMILES up to 1,250 Da are re-described with the new rule,
  and keys absent from the pool and the labelled set become graphless retrieval rows (key, SMILES, fingerprint,
  formula, mass, priors) in the retrieval cache, built by `scripts/tools/build_retrieval.py`
  ([registry](registry.md)). `RetrievalPool` (`inference/retrieval.py`) gives `PoolIndex` and `StructureSources` one
  index over the pool and the rows. Without the 1,250 Da cap, molecules above 1,300 Da took 78% of the
  re-description time.
- **Fine-tuning:** every labelled structure trains; `graph_losses` runs the decoder only on molecules with a graph
  and returns zero decoder losses for batches without one (molecules above 80 atoms are all graphless and batch
  together). Without that, the hydrogen head gave NaN on zero-atom molecules and the NaN gradients reached every
  weight within 20 steps. Batches are sized by formula heavy atoms.
- **Bank rule** (`bank_rows` in `training/lightning.py`): every spectrum of a non-held-out labelled structure, any
  adduct, precursor error or peak count; used by fine-tuning refreshes, the table probes and
  `refresh_bundle_memory.py` (nothing held out, or the fold's `enveda-np-examples` with `--evaluation`). The probes'
  spectral window uses structure masses, as inference does.
- **Dimers** (spectra rule 3): `[2M+H]+`, `[2M+Na]+` and `[2M-H]-` have their own adduct ids (`DIMER_SHIFTS`,
  `MULTIPLES` in `chemistry.py`; neutral mass (m/z − shift) / 2), so the adduct embedding has 14 rows. Validation
  keeps the ten test adducts only. `scripts/adhoc/remap_pretraining_adducts.py` makes an older encoder-pretraining
  checkpoint resumable with the new rows.
- **Adduct relabelling and loose precursors** (`corrected_adducts` in `training/lightning.py`, training and bank
  rows): a spectrum whose labelled adduct misses the structure mass by more than 20 ppm takes the same-polarity
  adduct that matches (3,007 spectra; mostly `[M+H]+` → `[M+Na]+`, `[M-H2O+H]+`, `[2M+Na]+`); one still off by more
  than 20 ppm but within 0.02 Da of the label precursor takes the label precursor (18,753). Spectra within 20 ppm:
  2,443,922 → 2,465,573. Fold-0 training rows: 2,195,344 against 1,817,414; timsTOF 1,166,832 against 834,286, of
  which 333,675 dimers. Validation, timsTOF and ranker query rows keep the measured adduct and precursor, like the test.
- **Checkpoints and bundles:** the memory's structure buffers (fingerprints, formulas, owners) are data, dropped when
  loading (`without_structures`) and refilled from the structures cache; `refresh_bundle_memory.py` re-attaches a
  bundle and rewrites its config, structures and priors.
- **Encoder pretraining** reads GeMS only (`GemsSpectra` in `data/gems.py`); adding the labelled spectra gave nothing
  ([below](#labelled-spectra-in-encoder-pretraining-no-gain)).

### Validation hold-out is key-based

Historical: the role table of [data splits](data-splits.md) replaced this draw on 2026-11-20.

`fold_rows` used to draw the 2,048 held-out molecules with `sample(seed)` from molecules sorted by structure id, so
the structures rebuild renumbered every structure and the same seed held out a different sample (`ft-512-a2` and
`ft-gate-h` share 74 of 503 validation molecules). `held_ranks` now ranks the fold's validation molecules by
`split_hash(seed|metric key|library)`, `enveda-np-examples` first, then the lowest ranks: 2,048 held (60
`enveda-np-examples`), 502 validation molecules. `ft-512-a2` is the last run on an id-ordered hold-out (its
evaluation chain ran from the snapshot `outputs/experiments/data-fixes/code-ft-512-a2`); later runs pair with each
other, none with `ft-gate-h` or `ft-512-a2`.

The `probe-candidate-tables-a2` tables ran `ft-gate-h` on the new hold-out, so many of their molecules were in its
training set: their absolute board-like level (.335) is optimistic. The with/without comparison inside those tables,
the timsTOF set and the board are unaffected.

## Results

### Retrieval rows, bank rule and no hold-out (A1-A4)

Runs `probe-unified-list-a2` → `probe-preranker-a2` → `probe-fingerprint-depth-a2` → `probe-spectral-dedup-a2` →
`probe-candidate-tables-a2` → `fit-scorer-a2` (`outputs/experiments/data-fixes/chain-a2.sh`), then
`probe_retrieval_rows_gain.py`. 4,281,370 pool retrieval rows (54 min of CPU); priors cover 4.54M of 4.55M labelled
and retrieval keys with a CID, 155k with PubMed articles, 38k in COCONUT.

Same validation tables (5-fold linear scorer; `probe-retrieval-rows-gain-a2`):

| Candidates | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |
|---|---|---|---|---|---|
| with the A1-A4 rows | **.720** | **.656** | .182 | **.454** | **.335** |
| without them | .678 | .637 | .182 | .439 | .323 |

10,060 of 543,133 candidates and 72 truths (10 class 1, 62 class 2) are new keys. Absolute levels are leaky
([hold-out](#validation-hold-out-is-key-based)); compare within the table.

Real inference (`eval-gate-a2`, bundle `gate-a2`: `gate-scorer7`'s model, the new bank rule with the fold's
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

11 molecules improved and 4 got worse. The gain is class 1 against other instruments: the bank holds 2,477,167
spectra (1,857,856 before), and graphless structures such as phosphocholines can be returned. Submitted as
`gate-a2-full` (2,490,309 bank spectra): public .295
([submissions](../research/evaluation/timstof-eval-set/kaggle-readiness.md#submissions)).

### Natural-product priors (A5): no gain, dropped

`probe-natural-priors-a2` (`scripts/adhoc/probe_natural_priors.py`, CPU, 234,313 candidate keys): RDKit NP-likeness
and COCONUT collection count, organism flag and annotation level as extra scorer features, 5-fold linear scorer.

| Features | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |
|---|---|---|---|---|---|
| current | .720 | .656 | .182 | .454 | **.335** |
| + NP-likeness | .719 | .654 | .182 | .454 | .334 |
| + COCONUT fields | .719 | .656 | .181 | .454 | .334 |
| + both | .718 | .654 | .183 | .454 | .334 |

Truths are more natural-product-like than the other candidates (mean NP-likeness .91 in class 1, .42 in class 2,
against .00), but the COCONUT flag and the documentation priors already carry that signal.

### Graphless fine-tuning and dimers (B1, B4): `ft-512-a2`

Stage 3 from `outputs/experiments/data-fixes/wide512-a2-warm-start.pt` (`build_warm_start.py`: screen
`encoder-screen-pre-wide512-qk-2p-cool` plus `pretrain-full-t512-cool/decoder.pt`, structure buffers dropped, each
dimer adduct row copied from its monomer): 512 encoder with QK norm, A1-A4 and B4 data, 2e-4, 5 epochs, 6.2 steps a
second. It changes the encoder width, the decoder and the data at once against `ft-gate-h`. Final epoch on its own
validation set: novel p̂ .0242, p̂ .0584, true mass .5190 (`ft-gate-h` on its set: .0333, .0667, .5125); paired on
the 74 shared molecules: p̂ +.0220 ± .0114, novel p̂ −.0027 ± .0062, true mass +.0044 ± .0111, not decisive.

| Measure | `gate-a2` | `gate-512` |
|---|---|---|
| timsTOF set ↑ | .908 | **.926** |
| visible test ↑ | .998 | .996 |
| board-like, own tables ↑ | .335 (leaky) | .316 (clean) |
| class 1 / 2 / 3 ↑ | .720 / .656 / .182 | .709 / .656 / .171 |

Submitted as `gate-512-full`: public .300.

### Labelled spectra in encoder pretraining: no gain

B3: replaced-peak pretraining on GeMS plus every labelled spectrum outside the validation hold-out (41,944,706 GeMS
and 2,257,812 labelled spectra, labels unused, same peak format), runs `pre-512-b3` (two passes at 4e-4) →
`pre-512-b3-cool` (8,192 steps) → `encoder-screen-512-b3` → `ws-512-b3` → `ft-512-b3`, against the GeMS-only
`ft-512-a2` with the same scorer recipe (board-weighted, gap features), unpaired (different hold-outs):

| Measure | GeMS (`gate-512-fixed`) | GeMS + labelled (`gate-512-b3`) |
|---|---|---|
| timsTOF set ↑ | .913 | .913 |
| visible test ↑ | 1.000 | 1.000 |
| board-like, own tables ↑ | .319 (old hold-out) | .318 (stable hold-out) |
| fine-tune novel p̂ / p̂ / true mass ↑ (own sets) | .024 / .058 / .519 | .031 / .052 / .507 |

Paired on the 76 shared molecules every fine-tune difference is within one standard error. The labelled spectra
already train the encoder in fine-tuning, with labels, and excluding the hold-out ties every pretraining to a fold.
Removed from the code. Encoder depth on GeMS only (3 to 5 passes) is in the [depth audit](../research/encoder/depth-audit.md).

## Not done, with the reason

- Five-valent nitrogen in the decoder vocabulary (nitro, N-oxide): needs a new decoder pretraining for about +.002 on
  class 3.
- Net-charged ions: the test has no `[M]+` adduct.
- LOTUS and NPAtlas as candidates: already in COCONUT. Enveda-180 from Zenodo: +4.5k spectra, CCS only.
- Bringing the described store to structures rule 2: re-describing 125M SMILES is 25-30 h of Kaggle CPU sessions,
  and the decoder pool does not need it; the shard tools refuse to mix rules in the store.

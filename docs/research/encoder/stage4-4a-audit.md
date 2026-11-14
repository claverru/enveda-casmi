# Stage-4a audit: why training-row rankers collapsed

Written 2026-11-12, CPU only. Probe `scripts/adhoc/probe_stage4a_audit.py`; tables
`probe-candidate-tables-training` (training molecules of `ft-gate-h`), `probe-candidate-tables-x0` (cross-fitted,
`ft-gate-x0`), `probe-candidate-tables-s3-prerank` (validation, `ft-gate-h`); evaluation tables with the same 28
features `probe-eval-tables-scorer6` (timsTOF set) and `probe-eval-tables-visible6` (visible test). Background:
[stage-4 ranker](stage4-ranker.md).

## Verdict

**(a) for the linear ranker: a fixable artefact. In-sample over-trust is real in the features but costs the linear
ranker nothing measurable.** The collapse recorded for step 4a (.136 weighted, .363 on the timsTOF set) came from the
fit, not the data. The training tables carry no de novo candidates, so their four de novo columns are constant zero;
`probe_ranker_training_only.py` standardised them by `std + 1e-9` and left their randomly initialised weights
untouched, so every de novo candidate in the validation and evaluation tables received a score of about ±1e9.

- **Fix: drop the constant columns.** Linear on training rows: .136 → **.386** weighted, .363 → **.821** on the
  timsTOF set.
- **Library mix is the next step:** fitted on the training molecules of the validation libraries only (57% of the
  rows are otherwise `enveda-180`), **.424** and **.848**.
- **What is left is .02:** validation 5-fold with the same 24 features gives .444 and .861. Rows from the honest
  cross-fitted model do no better than in-sample rows (.415 and .845), so over-trust is not what separates them.
- **Bit-match features are inflated** on training molecules (truth first by cosine .46 against .37), and dropping
  or rank-normalising them moves the timsTOF set by +.02 (.839-.845) at level validation score.
- **The MLP 64 fails on every mined table set, honest or not** (.18-.33 weighted, visible test .06-.16), including
  the cross-fitted rows alone (.184), while it works fitted on validation tables (.513). So its failure is a
  mismatch between the mined tables (`probe_training_lists.py`, `probe_heldout_lists.py`) and the validation tables
  (`probe_unified_list.py` chain), not over-trust. No feature drop repairs it; the cause is not isolated.

## Refits

`outputs/training/probe-stage4a-audit/summary.md`: 8,648 sampled training molecules (the cross-fitted tables'
count) except the validation-libraries row, which uses every such training molecule. The first rows match a run on
all 19,688 molecules (`probe-stage4a-audit-full/log.txt`: .387 and .821 for the fixed linear), and the as-run row
reproduces the recorded .136 and .363. Evaluation columns are fitted without any evaluation structure.

| Fitted on | ranker | validation class 1 ↑ | class 2 ↑ | class 2 novel ↑ | class 3 ↑ | weighted ↑ | board-like ↑ | timsTOF set ↑ | visible test ↑ |
|---|---|---|---|---|---|---|---|---|---|
| training, as run (28 features) | linear | .109 | .144 | .077 | .142 | .136 | .074 | .363 | .855 |
| training, de novo columns dropped | linear | .656 | .581 | .497 | .115 | .386 | .266 | .821 | .975 |
| training, no formula density | linear | .699 | .597 | .514 | .110 | .398 | .287 | .829 | .975 |
| training, bit features ranked within molecule | linear | .722 | .592 | .504 | .090 | .392 | .286 | .839 | 1.000 |
| training, no bit match | linear | .762 | .604 | .515 | .046 | .385 | .288 | .845 | 1.000 |
| training, no bit match, no fingerprint list | linear | .818 | .349 | .349 | .082 | .331 | .252 | .759 | .996 |
| training, no priors | linear | .676 | .567 | .476 | .083 | .371 | .265 | .795 | .975 |
| training, validation libraries only | linear | .683 | .624 | .547 | .155 | **.424** | .293 | **.848** | .977 |
| cross-fitted, de novo columns dropped | linear | .694 | .620 | .535 | .135 | .415 | .294 | .845 | 1.000 |
| validation 5-fold, de novo columns dropped | linear | .696 | .645 | .574 | .178 | **.444** | .306 | **.861** | .998 |
| validation 5-fold, 28 features | linear | .713 | .649 | .559 | .158 | .440 | .301 | .856 | .998 |
| training, as run (28 features) | MLP 64 | .656 | .153 | .142 | .001 | .194 | .177 | .238 | .029 |
| training, de novo columns dropped | MLP 64 | .368 | .316 | .239 | .131 | .243 | .171 | .439 | .074 |
| training, no formula density | MLP 64 | .369 | .261 | .178 | .132 | .226 | .161 | .423 | .069 |
| training, bit features ranked within molecule | MLP 64 | .360 | .277 | .261 | .143 | .234 | .179 | .411 | .064 |
| training, no bit match | MLP 64 | .357 | .354 | .235 | .066 | .224 | .157 | .483 | .079 |
| training, no bit match, no fingerprint list | MLP 64 | .476 | .323 | .284 | .096 | .253 | .189 | .618 | .158 |
| training, no priors | MLP 64 | .573 | .353 | .276 | .191 | .328 | .263 | .482 | .143 |
| training, validation libraries only | MLP 64 | .334 | .299 | .252 | .143 | .235 | .167 | .447 | .071 |
| cross-fitted, de novo columns dropped | MLP 64 | .230 | .223 | .187 | .133 | .184 | .127 | .281 | .076 |
| validation 5-fold, de novo columns dropped | MLP 64 | .790 | .736 | .626 | .220 | .513 | .389 | .821 | .499 |
| validation 5-fold, 28 features | MLP 64 | .784 | .723 | .613 | .219 | .507 | .378 | .819 | .321 |

- De novo features add nothing to the validation-fitted scorers on these tables (.440 with, .444 without).
- The two-stage rows in `summary.md` (training-row score, then de novo weights on validation) are invalid: they
  return the as-run collapse (.125, .354), a failed five-input fit, and are not evidence.

## Feature distributions

Truth against other candidates, rows with the truth listed, de novo-only candidates left out; full table in
`outputs/training/probe-stage4a-audit/distributions.md`. Cross-fitted and validation rows agree closely in
class 2, so they are a sound honest reference.

| Class 2 | training | cross-fitted | validation |
|---|---|---|---|
| Truth first by `cosine` ↑ | .460 | .370 | .363 |
| Truth first by `on_bit_log_p` ↑ | .458 | .371 | .366 |
| Truth `on_bit_log_p`, mean ↑ | −1.40 | −1.58 | −1.58 |
| Truth `fingerprint_reciprocal`, mean | .652 | .647 | .653 |
| Truth first by `explained` ↑ | .298 | .235 | .236 |
| `formula_density`, others' mean (sd) | −835 (444) | −1,685 (1,230) | −1,111 (730) |
| `spectral_top`, others' mean (sd) | .696 (.33) | .615 (.52) | .616 (.54) |
| Candidates in the spectral list, per row | 18.8 | 12.6 | 11.9 |
| Truth `coconut`, mean | .203 | .549 | .562 |
| Truth `articles`, mean | 1.09 | 1.98 | 2.23 |

- **Inflated by in-sample prediction:** the bit-match features (`cosine`, `bernoulli`, `on_bit_log_p`,
  `tanimoto_top_bits`), moderately, and the level of `formula_density` (the formula head is sharper on molecules it
  trained on). The fingerprint list's rank is not inflated.
- **Shifted by sampling, not by leakage:** priors (57% of the training rows are `enveda-180`, synthetic), and the
  spectral list (training molecules nearly always have a same-mass neighbour in the bank).
- **Class 1:** spectral features match the cross-fitted rows (truth first by spectral cosine .901 against .913).

## How the training rows were simulated

Read from `probe_training_lists.py`, `probe_candidate_tables.py`, `modeling/memory.py` and `modeling/encoder.py`;
the distribution table above is the data check.

| Item | Finding |
|---|---|
| kNN prior | `EmbeddingMemory.search` excludes the query's own structure through `spectrum_structures` at evaluation too; the bits are not a self-lookup (truth cosine .745, not near 1) |
| Bank | The training bank, which holds the query's own spectra. Class-2 and class-3 spectral lists drop the truth's key; class 1 drops own rows and loose-key re-deposits |
| Class-1 pairs | Queries are a structure's timsTOF spectra per library; references are every other bank row of the structure, so same-library non-timsTOF rows and another library's timsTOF rows also count. Minor: class-1 features match the cross-fitted rows |
| De novo | None mined. This is the cause of the collapse (constant columns), not a leak |
| Class mix, weights | 4,618 class-1, 19,685 each of classes 2 and 3, weighted to the prior .22/.325/.455. The library mix is the shift: `enveda-180` 57% against 0% in validation |
| Queries | Every adduct and precursor error up to 20 ppm, where validation keeps test adducts within the generation tolerance |

No path leaks the training molecule's own structure into its features beyond the model having trained on it.

## Recommendation

**Option 3 (the queued stage 4) stays as queued.** Its held-out rows are the only ones with honest de novo lists
and bit tokens for the head, and nothing here argues against it.

- **Do not expect the gain from more rows for a features-only ranker.** Linear fits on 8.6k-19.7k mined molecules,
  in-sample or cross-fitted, land at .415-.424 weighted and .845-.848 on the timsTOF set against .444 and .861 from
  2,008 validation molecules. Option 2 as a features-only fit therefore gains nothing; its only use is freeing
  validation from the ranker fit, at about −.02. Option 1 has no evidence here.
- **Guard constant columns** in any ranker fit that mixes table sets (drop zero-variance features). The queued chain
  mines through `probe_unified_list.py` with de novo lists, so it is exposed neither to this bug nor to the
  mined-table mismatch that breaks the MLP.
- **Open:** what differs between the mined tables and the validation tables that an MLP picks up (candidates:
  every adduct and 20 ppm queries, 26-deep bank-cosine spectral lists, class-1 references). Worth isolating before
  any non-linear ranker is trained on `probe_training_lists.py` or `probe_heldout_lists.py` rows.

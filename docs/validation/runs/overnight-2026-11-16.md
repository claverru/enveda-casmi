# Overnight 2026-11-16 → 17: summary

What happened while the user was away, in the order it matters for the morning's pivot. Details and every table are in
[the running log](overnight-2026-11-15.md#submission-of-the-night-of-2026-11-16--17-joint-retrieval-with-the-simulated-encoder-model)
from that heading on.

## 1. Submission 18 scored .373 (sub 16 .409, sub 17 .398)

The kernel is `claverru/casmi-inference-gate-512-joint-v5-retrieval` v1, submitted 00:45. Main submitted it itself: the
Submission session's permission mode now differs, so it held and then expired every message from Main.

Against sub 16 it changed five things at once:
1. de novo joint model merged-64 → `joint-novo-v5`, the simulated-fragment encoder (local found@64 +.0065);
2. retrieval from the joint encoder and bank;
3. the .5 bits+MIST blend as the retrieval fingerprint;
4. pre-ranker and union refitted;
5. scorer reverted to v8 in both regimes; sub 16 had the sub-15 hybrid.

**The local read never isolated 2–5.** Its +.034 board-like came against tables built on sub 12's de novo lists, so
most of it is the de novo upgrade. Prime suspects for the −.036:
- the retrieval swap (2–3): MIST memorises labelled structures; the visible replay rose .716 → .859, mined held-out
  only .758 → .761;
- the scorer revert (5).

**Prepared, not pushed:** sub 16 with only the joint mount switched to v5. Run it with:

```bash
bash outputs/kaggle/submission-gate-512-joint-v5-only/push.sh
```

Submit it with:

```bash
uv run --locked kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k claverru/casmi-inference-gate-512-joint-v5-only -v 1 -f submission.csv -m "Diagnostic: submission 16 with only the joint model switched to casmi-joint-novo-v5"
```

## 2. Cross-encoder, first iterations

There was no 07:00 submission: the cross-encoder has no kernel path (stage 5 is unwritten) and no fusion.

| Question | Result |
|---|---|
| Q1: does it learn from the spectrum? | **Yes.** Held-out class-2 novel MRR@25 .436, against .061 for the `--roll` control and .019 with rolled queries |
| Head alone against the gated scorer (190 shared mined held-out) | .493 against .721 (v8) / .757 (refit); novel .247 against .645 / .675. No priors by design |
| Family ablation | Flags (fingerprint match) carry it (.489 alone); neighbours add (.132 alone); graph atoms ≈ 0 (.022 alone, dropping them .540 against .534) |
| No-flags run | Graph carries signal without the shortcut (.286 → .189 when atoms drop), but weak and slow (novel .147) |
| Bit noise .5, curriculum (no-flags → flags) | Both level |
| Stage-2 fusion on validation (head + priors) | Board-like .386 out of fold (network .319, priors .343); below the current pipeline |
| Head as a GBDT input (validation, 5-fold, out of fold) | Partial coverage read +.020 board-like, but inflated: a missing score marked v5 de novo list membership. **Full coverage: board-like .421 → .433 (+.012, sd .007), COCONUT metric .354 → .357**; mostly class 1 novel and non-COCONUT class 2 |

**Hard subset** (closest competitor Tanimoto ≥ .8, 561 held-out molecules): full head .681 against .685 without atoms. The frozen GLACIER atoms add nothing even there; neighbours carry it (flags only .564). The next design is an unfrozen graph side: the top Graphormer layers at a low rate, clean on tier A because GLACIER held it out.

The GBDT-input read is only a diagnostic of the head's information. The ranker direction is to simplify the system with one learned model, so GBDT stacking is not a path (user, 2026-11-17).

On novel molecules with a close competitor, neighbours add nothing either: .623 flags only against .622 full. Their gain on the close subset comes from non-novel molecules, whose analogue spectra are near-duplicates. On novel isomers, the board's hard case, the head still adds nothing beyond the fingerprint.

**Plan agreed with Research:**
1. No-atoms becomes the incumbent. A run trained without atoms (`crossencoder-stage1-noatoms`, 8 epochs) was not better than the plain head with atoms dropped at scoring:

   | Held-out class 2 | trained without atoms | plain, atoms dropped |
   |---|---|---|
   | truth listed | .546 | .569 |
   | closest ≥ .8 | .649 | .685 |
   | novel, closest ≥ .8 | .628 | .624 |

   Its best checkpoint, chosen on held-out novel MRR, came from epoch 1; that selection rule is noisy. So the incumbent is the plain head scored without atoms.
2. Cutting the atom tokens out of the stream (not just masking them) should shrink step time and memory. That is a code change, to re-profile after 09:30.
3. The graph gets one clean test: an unfrozen graph side, GLACIER's top Graphormer layers at a low rate, trained on tier A, which is clean because GLACIER held it out. Judge it against the no-atoms incumbent on the novel closest-≥ .8 subset (213 molecules). It needs GLACIER featurisation in the loader, about 6 ms a structure, so profile first.

**Verdict for now: the head learns spectrum–structure matching, but adds little over the current features.** As a ranker it
trails; as a GBDT input it adds about +.01 board-like and nothing on the COCONUT metric the board's class 2 cares about.

It is essentially a learned fingerprint-plus-neighbours matcher; the graph path is barely used. A version that reads the
graph (a trainable graph encoder rather than fixed-condition GLACIER atoms, or a design that removes the flags shortcut)
is the design question for Research and the user, before stage 5 is worth writing.

## 3. Formula judge on v5 (2,016 × 64)

| Molecules | found without judge | with judge |
|---|---|---|
| all | .3924 | .3978 |
| novel | .3239 | .3365 |
| relative | .4539 | .4529 |

It holds at 64 samples. Shipping it needs judged tables and a refit, the judge dataset and a kernel overlay
([backlog](../../backlog/untried-ideas.md)).

## Shared code edited overnight

| File | Change |
|---|---|
| `scripts/adhoc/train_joint_pipeline.py` | `--resume` with exact data position; periodic checkpoints keep full state |
| `scripts/adhoc/refit_coconut_class2.py` | `REFIT_JOINT` and `REFIT_ARMS` environment settings |
| `scripts/adhoc/mine_coconut_class2.py` | current `src` analogue API, local `NO_GROUP`, `--explained` reuse |
| `scripts/adhoc/sample_joint_novo_lists.py` | `--formula-judge` |
| `src/enveda_casmi/crossencoder/training.py` | `RankerModule` subclasses `ClippedModule`; `exclude` families |
| `scripts/adhoc/train_crossencoder.py` | `fit --exclude`, `fit --init` |
| `scripts/adhoc/build_crossencoder_caches.py` | `store --folder`; `--sets` takes a JSON list |

New scripts:
- `probe_mist_retrieval`, `probe_visible_class2`, `probe_joint_retrieval`;
- `build_joint_retrieval_bundle`, `joint_as_finetune`, `joint_validation_mist`;
- `compare_crossencoder_reference`, `probe_crossencoder_stacking`, `probe_gbdt_crossencoder`, `probe_crossencoder_hard`.

Known trap: Polars 1.35 panics in `fit_crossencoder_fusion assemble` when `POLARS_MAX_THREADS` is set.

## 4. Full-coverage GBDT read

| Validation | GBDT | + plain head | + curriculum head |
|---|---|---|---|
| board-like | .421 | .433 | .430 |
| COCONUT metric | .354 | .357 | .356 |

Head coverage was 47%; see the running log for the method.

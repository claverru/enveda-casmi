# Retrieval encoder swap (started 2026-11-16)

**Status (2026-11-24 audit):** the swap shipped in [submission 18](#submission-18-2026-11-17-the-kernel-matched-its-design-the-local-tables-did-not);
the step-1 queue statuses below are as written on 2026-11-16. Retrieval then moved to the joint model's encoder
(submission 19).

The retrieval and scoring path for classes 1 and 2 still runs on the gated bundle's encoder, `ft-512-b3`
(`outputs/bundles/gate-512-b3-gated-full`, exported 2026-11-12). That encoder supplies:

- the kNN prior;
- the spectral and fingerprint lists;
- the pre-ranker's top-100 cut;
- the bit features of the scorer: `cosine`, `bernoulli`, `on_bit_log_p`, `tanimoto_top_bits`, `spectral_top`.

Newer encoders and MIST reach the pipeline only through the de novo joint model and, in v13, as scorer cosines. Only
model changes have moved the board ([direction memo](../../research/review/2026-11-16-direction-memo.md#1-the-last-two-days-against-the-ranked-gaps)),
and this one sits in the class-2 recall path.

## Step 1: pick the encoder (GPU, queued)

`probe_same_molecule.py` runs on the same 2,016 validation molecules for each candidate. It reads two measures:

- **Class-1 embedding match:** the memory query against the bank.
- **Class-2 fingerprint match:** the truth's rank among 273,615 structure fingerprints, reported as hit@1, hit@10 and median rank on novel molecules.

| Candidate | Checkpoint | Queue | Status |
|---|---|---|---|
| Shipped | `ft-512-b3` | `queue-research.hold/94c-same-molecule-ft-512-b3.sh` | queued, after the formula judge |
| GeMS + simulated stage | `ft-512-gems-3p-simulated` | `94d-same-molecule-gems-finetunes.sh` | queued, after 94c |
| GeMS, two spectra per batch | `ft-512-gems-3p-two-per-batch` | same | queued |

Reads from earlier runs, on the encoder screens rather than fine-tunes:

| Screen | Novel hit@1 | Novel hit@10 | Novel median rank |
|---|---|---|---|
| `encoder-screen-512-gems-3p` | .020 | .243 | 126 |
| `encoder-screen-512-gems-3p-simulated` | .035 | .273 | 95 |

The merged-64 joint model's end-to-end encoder and merged-64 MIST are not Lightning checkpoints, so they get their
own probe:

- **Script:** `scripts/adhoc/probe_mist_retrieval.py`, queued as `94e-mist-retrieval.sh` after 94d.
- **Sources:** encoder bits, MIST under the top-1 encoder formula, and blends at MIST weights 0, .25, .5, .75 and 1.
- **Read:** the same structure-fingerprint ranks (cosine, likelihood, Tanimoto), written to `outputs/experiments/mist-retrieval`.

## Step 2: rebuild tables reusing encoder-independent work

| Stage | Depends on the encoder | Earlier cost | Plan |
|---|---|---|---|
| `encode` (bits, formula, memory queries) | yes | 6 min CPU for 4,157 molecules | GPU, about 1 min |
| `lists` (spectral list, pool fingerprint search) | yes | 5–9 min | GPU |
| `analogues` (spectral search of the analogue store) | no | 47 min CPU, mined | reuse the existing `analogues.parquet` |
| `tables`, fragment `explained_share` (RDKit) | no, per (molecule, SMILES) | most of the 42 min | cache by (molecule, key); compute only new candidates |
| `tables`, bit and list features | yes | seconds | recompute |
| GLACIER and MIST union statistics | no, per (spectrum, SMILES) | GPU | compute new candidates only |
| Pre-ranker, scorer and union refits | fitted on the features | CPU minutes each | refit |

**Sets:** validation (2,016), mined (4,154) and the visible replay (238, own structure excluded).

**Decision metric:** board-like plus mined held-out rows in the plain world. Report the visible replay alongside.

## Submission 18 (2026-11-17): the kernel matched its design, the local tables did not

Submission 18 (.373 against submission 16's .409) shipped this swap with four other changes. The full audit is
[submission 18 audit](../submissions/submission-18-audit.md); runs are tracked in [submission 18 diagnosis](../submissions/sub18-diagnosis.md):

- The kernel is submission 16's code plus the blend line, with the intended weights, bank and JSONs.
- The local decision tables measured a different pipeline:
  - the `old` arm was scored by a refitted scorer, not v8;
  - validation `blend_cosine` came from `ft-512-b3`'s probabilities;
  - the union weights were fitted on those rows.
- On like-for-like mined held-out rows the swap was flat (.741 against .742), and the shipped arm was the lowest.
- About .03 of the −.036 belongs to the retrieval and refit changes, not to the scorer revert.

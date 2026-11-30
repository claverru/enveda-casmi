# Second decoding round on credited fingerprints (built 2026-11-15)

**Status, 2026-11-15: CPU test failed (real-spectrum credit = blind credit; [result](../../research/review/2026-11-15-next-fingerprint-lever.md#cpu-test-2026-11-15-no-go)). The job stays in hold and `rule.json` was not written; retire this entry with the job unless a new verifier replaces the credit step.**

Lever 1 of the [next fingerprint lever](../../research/review/2026-11-15-next-fingerprint-lever.md#1-environment-level-credit-over-decoder-samples)
through the round-2 machinery of [propose, verify, recondition](../../research/review/2026-11-15-fingerprint-gaps.md#3-propose-verify-recondition):
the round-1 decoder samples, scored by GLACIER and credited per radius 0-1 environment against the measured peaks,
recondition the fingerprint that round 2 reads as bit tokens. No training.

## Rule

P' = (1 − λ) · input + λ · presence_score + μ · (credit_score − blind_score), clipped to [0, 1]. `input` is the blend the
decoder read in round 1 (mean of the encoder's and the mixed MIST probabilities, `fingerprints.npz` of
`sample_joint_novo_lists.py`); the other terms are `probe_sample_credit.py`'s `credit.npz` (truth kept, as at
inference). λ and μ come from `outputs/experiments/next-fingerprint-lever/credit/rule.json` (`lambda`, `mu`), written
after the CPU test; the job stops if it is missing. Rows without credit (no spectrum under a listed adduct) keep the
input. P' replaces the blend; the decoder takes its top 64 with strength as usual.

## Job

`outputs/training/queue-research.hold/93c2-round2-credit.sh` (move to `queue-overnight.d/` to queue). Checkpoint
`joint-finetune/checkpoints/final.ckpt`: the best 2,016 × 16 read (.297, novel .213) and the one every list behind the
credit rule came from. Output `outputs/experiments/next-fingerprint-lever/round-two/`, log
`outputs/training/queue-overnight-joint.log`.

| Step | Command | ETA |
|---|---|---|
| Round 1 | reused: `joint-finetune/novo-2016/novo-16.parquet` (seed 20261101) | 0 |
| Control and input | `sample_joint_novo_lists.py --samples '[32]'` → `control-32/` (plain input, `fingerprints.npz`) | about 11 min |
| GLACIER score of round 1 | `probe_joint_scaled_rerank.py --samples joint-finetune/novo-2016 --counts '[16]'` → `round-1-rerank/ranked-16.parquet` (cross-fitted `score`; about 24,700 candidates, 36k pairs) | about 4 min |
| Credit | `probe_sample_credit.py --config configs/baseline.yaml --lists round-1-rerank/ranked-16.parquet --workers 4`, nice 19 → `credit/credit.npz` | about 1 min |
| P' | `build_credit_fingerprints.py` → `fingerprints-round-2.npz` | seconds |
| Round 2 | `sample_joint_novo_lists.py --samples '[16]' --fingerprints fingerprints-round-2.npz --seed 20261102` → `round-2/` | about 7 min |
| Read | `evaluate_credit_rounds.py` (round-1 and round-2 counts summed per key against control-32) → `summary.json` | seconds |

About 25 min, under .5 GPU-hour. ETAs from `joint-novo/samples/timings.json` (load 100 s, encode 19 s, 16 samples 258 s on
the 3090) and the GLACIER rate of [inference-time scaling](modular-pipeline/overnight-frozen-encoder.md#inference-time-scaling) (478 pairs/s).
Round 2 draws with a different seed so its noise is independent of round 1's.

- **Checks at start.** Every input path, the rule's keys, every CLI parsed with the job's arguments (CPU), then a free
  GPU and 17 GB available within 1 h.
- **Guards.** Available RAM under 6 GB, no log output with the GPU under 10% for 10 min, per-step limits (30, 30, 15, 5,
  25, 5 min). The control, GLACIER and credit steps are skipped when their outputs exist.
- **Bar.** Merged novel found (32 samples) ≥ +.02 over the control's found@32, so the gain is not sample count.

# Modular joint pipeline: overnight queue, part 2 (2026-11-15)

The MIST arms of the overnight queue, after [part 1](overnight-frozen-encoder.md).

**Predates the 2026-11-24 fixes.** Every joint run here was trained before the
[teacher-fade and joint-sampler fixes](../role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24)
(each joint epoch redrew the same weighted sample), so its local reads may be off; board scores are unaffected.

### (2) Decoder loss stopped before MIST, on the frozen encoder (03:33-04:15), level: MIST trains apart

`joint-finetune-frozen-encoder-detach-mist` (`--frozen-encoder --detach-mist`). Profile 7.03 steps/s; its GPU check
read 75% and stopped the first launch, but the full run reads 86.4% at the same speed (142.6 ms a step): the
profile's 30 s window had overlapped the end-of-profile validation. The GPU check now waits for the second speed
window (an earlier fragment-token profile read 78% across a recompile window at 2.7 steps/s). Superseded or
guard-stopped logs keep the suffixes `-gpu-guard` and `-superseded`.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .227 | .153 | .768 | .910 |
| 1 | .254 | .187 | .770 | .910 |
| 2 | .238 | .184 | .769 | .910 |
| 3 | .270 | .203 | .773 | .910 |
| 4 | .266 | .200 | .772 | .910 |

| | detach MIST | frozen encoder (base) |
|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .291 / .219 / .356 | .294 / .213 / .367 |
| found@16 ↑, 2,016 outside MassSpecGym train | .252 | .260 |
| p̂ ↑ / MRR ↑, 2,016 all | .115 / .213 | .113 / .209 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .277 / .221 / .228 | .277 / .208 / .201 |

Verdict: level (−.003 all, +.006 novel on 2,016, inside ±.015). The decoder loss gains nothing from reaching MIST:
from here MIST is frozen (`--frozen-mist`, no MIST loss or optimizer group) and the fine-tune is a decoder
fine-tune on fixed fingerprints. (3) was restarted on that base while it was still profiling (`-superseded`).

### (3) Decoder reads MIST's fragment tokens, frozen encoder and MIST (04:20-05:02), no go

`joint-finetune-frozen-encoder-frozen-mist-fragment-tokens` (`--frozen-encoder --frozen-mist --fragment-tokens`).
Profile 810 steps (from here: the GPU check of a 410-step profile at 8 steps/s overlapped the end-of-profile
validation and read 64%; `-gpu-guard` log): 8.26 steps/s median window, GPU 94%, peak 8.85 GiB. Full run 120.4 ms a
step (two single slow windows tolerated).

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .219 | .154 | .775 | .910 |
| 1 | .238 | .180 | .775 | .910 |
| 2 | .254 | .190 | .775 | .910 |
| 3 | .254 | .178 | .776 | .910 |
| 4 | .250 | .195 | .776 | .910 |

| | fragment tokens | detach MIST (reference) | frozen encoder |
|---|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .282 / .217 / .340 | .291 / .219 / .356 | .294 / .213 / .367 |
| found@16 ↑, 2,016 outside MassSpecGym train | .234 | .252 | .260 |
| p̂ ↑ / MRR ↑, 2,016 all | .103 / .203 | .115 / .213 | .113 / .209 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .265 / .212 / .223 | .277 / .221 / .228 | .277 / .208 / .201 |

Verdict: no go (−.009 all, −.002 novel against the reference; the bar was +.03). Per the tree the interface is not
the limit and the line closes. Caveat: the run also freezes MIST (the reference trains MIST on its own loss), and no
frozen-MIST run without fragment tokens was made; the gap to the reference is inside the ±.015 noise either way.

### Control: frozen encoder and frozen MIST, no fragment tokens (05:04-05:45)

`joint-finetune-frozen-encoder-frozen-mist` (`--frozen-encoder --frozen-mist`): the decoder alone fine-tunes on
fixed fingerprints. Profile 8.64 steps/s, GPU 84%; full run 113.2 ms a step, GPU 88%, peak 8.73 GiB.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .234 | .169 | .775 | .910 |
| 1 | .246 | .189 | .776 | .910 |
| 2 | .246 | .180 | .776 | .910 |
| 3 | .273 | .188 | .776 | .910 |
| 4 | .258 | .189 | .776 | .910 |

2,016 × 16: found .284, novel .218, relative .344, outside MassSpecGym train .246; p̂ .106, MRR .203. 480: .287,
novel .217, outside MassSpecGym .237. Against the fragment-token run on the same base (.282 / .217): fragment tokens
are level (−.002), so (3)'s no-go stands on a clean comparison. Against detach MIST (.291 / .219), freezing MIST
costs −.007 all, −.001 novel: inside the noise, so MIST's own training during the joint fine-tune adds nothing
measurable either. Every variant from the frozen encoder on sits at .28-.29: the decoder fine-tune is not where the
remaining gap is; the fingerprint is (the oracle ladder).

### (5) MIST on all spectra, on the detach-MIST base (06:52-07:47), level: not adopted

`joint-finetune-frozen-encoder-detach-mist-all-spectra` (`--frozen-encoder --detach-mist --spectra-per-molecule 4`;
the planner picked the detach run as the best base: (3) failed and (4) had not produced a result yet). Profile 5.51
steps/s, GPU 85%; full run 183.9 ms a step (+41 ms against the base's 142.6 ms, the builder's estimate), GPU 91%, peak
11.10 GiB.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .215 | .160 | .769 | .910 |
| 1 | .219 | .162 | .768 | .910 |
| 2 | .246 | .204 | .770 | .910 |
| 3 | .266 | .194 | .768 | .910 |
| 4 | .266 | .189 | .769 | .910 |

| | all spectra | detach MIST (base) |
|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .295 / .219 / .364 | .291 / .219 / .356 |
| found@16 ↑, 2,016 outside MassSpecGym train | .261 | .252 |
| p̂ ↑ / MRR ↑, 2,016 all | .121 / .216 | .115 / .213 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .277 / .204 / .223 | .277 / .221 / .228 |

Verdict: level (+.004 all, novel level, p̂ +.006), under the +.015 bar at 29% more step time: S stays 1. The
train/evaluation mismatch in MIST's spectrum count is not what limits the joint model.

### Queue after 07:47: the fingerprint itself

The oracle ladder puts the gap in missing true bits; every decoder-side change since (frozen pieces, detach, fragment
tokens, all spectra) sits at .28-.29. Queued in `outputs/training/queue-overnight.d` (dispatcher
`queue-overnight-dispatch-2.sh` until 10:00 Nov 16), each MIST fine-tune profiled 2,000 steps first
(`queue-research.hold/mist-variant.sh`: speed floor 70%, GPU ≥ 80%, 10-min stall check), each followed by a decoder
fine-tune on the new frozen MIST (`--frozen-encoder --frozen-mist`, `MIST_CHECKPOINT`), read against the
frozen-MIST control (.284 / novel .218 on 2,016):

| Job | Change | Why |
|---|---|---|
| `85-mist-only.sh` | (4) `--mist-weight 1` on the frozen base, GPU floor 50% at its measured 10.68 steps/s | host-bound (no kNN, no bit head on the GPU: 54% busy at the fastest step of the night); the first launch was stopped by the GPU check |
| `90-mist-rank-loss.sh`, `91-joint-rank-loss-mist.sh` | MIST fine-tune from the released weights with `--rank-weight 0.1`: cross-entropy of a softmax over the 4,096 log probabilities, averaged over the true bits | the decoder reads the top 64 bits; the loss targets their recall directly instead of cosine |
| `92-mist-66k.sh`, `93-joint-66k-mist.sh` | the same fine-tune 3× longer (66,000 steps) | the 22,000-step fine-tune gave +.067 isomer RR and still saw fewer spectra than MIST's own recipe |
| `93b-mist-sim-coconut.sh`, `93c-joint-e2e-sim-coconut-mist.sh` | half of each batch from 1.66M fine-tuned-GLACIER spectra of 416k COCONUT structures MIST has never seen (`--simulated-share 0.5`), 66,000 steps, read against 92/93 ([design](../mist-finetune/simulated-and-merged.md#simulated-coconut-spectra-in-the-fine-tune-queued-2026-11-15)) | the missed bits are rare radius-2 environments; structure coverage is the lever of the right size ([review](../../../research/review/2026-11-15-mist-bottleneck.md#1-simulated-coconut-spectra-in-the-mist-fine-tune)); bar novel found@16 +.03 on 2,016 |
| `94-mist-pooled.sh`, `95-joint-pooled-mist.sh` | `--pooled 4`: batches of structures with up to 4 spectra, loss on their mean prediction | the pipeline averages MIST over a molecule's spectra; pooled MIST is +.04 cosine on novel molecules, so train what is read |

### (4) MIST-only fingerprint, frozen encoder and MIST (08:03-08:37), no go: the mean stays

`joint-finetune-frozen-encoder-frozen-mist-mist-only` (`--frozen-encoder --frozen-mist --mist-weight 1`, evaluated
with `--mist-weight 1`; training skips the kNN search and bit head, `formula_only`). Note: `--mist-weight` and `formula_only` were removed on 2026-11-29; this arm can no longer be run. Two launches stopped at the GPU
check (54% in the profile, 46% in the full run at a 50% floor; `-gpu-guard`, `-gpu-guard-2`): with no kNN and no
bit head the step carries about 45 ms of GPU work under a fixed host cost of about 90 ms (the decoder's kernel
launches), hidden behind 100 ms of GPU work in the other configurations. Run at a 35% floor at the night's fastest
step: 94.9 ms, 74% GPU over the checked window, peak 8.73 GiB.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .223 | .172 | .747 | .910 |
| 1 | .215 | .173 | .747 | .910 |
| 2 | .250 | .179 | .747 | .910 |
| 3 | .242 | .191 | .747 | .910 |
| 4 | .258 | .199 | .747 | .910 |

| | MIST only | frozen-MIST control (mean) | detach MIST |
|---|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .264 / .208 / .315 | .284 / .218 / .344 | .291 / .219 / .356 |
| found@16 ↑, 2,016 outside MassSpecGym train | .228 | .246 | .252 |
| p̂ ↑ / MRR ↑, 2,016 all | .104 / .193 | .106 / .203 | .115 / .213 |
| found@16 ↑, 480 all / novel / relative / outside MassSpecGym | .269 / .217 / .315 / .219 | .287 / .217 / — / .237 | .277 / .221 / — / .228 |

Verdict: no go (all −.020, novel −.010 against the control, −.027 / −.011 against detach; the bar was novel ≥
base − .01 and all ≥ base − .02). Dropping the encoder's bits loses most on relatives (−.029), as finding 1 of the
research note expected, and novel molecules do not gain: the encoder stays in the fingerprint path and the mean
stays. (3) and (4) both fail, so by the tree the remaining loss is MIST's own accuracy: the MIST fine-tunes queued
after 07:47.

### MIST fine-tuned with a bit-ranking loss, decoder on it frozen (07:50-09:18), level

MIST: `outputs/experiments/mist/finetune-rank-loss` (`finetune_mist.py --rank-weight 0.1`, released weights, the
`finetune-all-adducts` recipe; 22,000 steps in 638 s, 99% GPU; ranking term 5.98 → 4.98, MIST loss part about .60 at
the end against .67 for `finetune-all-adducts`). Decoder: `joint-finetune-frozen-encoder-frozen-mist-rank-loss-mist`
(`--frozen-encoder --frozen-mist`, `MIST_CHECKPOINT`), 8.55 steps/s profile, 115.7 ms a step, GPU 80-85%.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .223 | .170 | .779 | .910 |
| 1 | .266 | .183 | .779 | .910 |
| 2 | .246 | .174 | .779 | .910 |
| 3 | .266 | .188 | .779 | .910 |
| 4 | .230 | .179 | .779 | .910 |

| | rank-loss MIST | frozen-MIST control | `joint-finetune` |
|---|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .287 / .222 / .345 | .284 / .218 / .344 | .297 / .213 / .372 |
| found@16 ↑, 2,016 outside MassSpecGym train | .250 | .246 | .266 |
| p̂ ↑ / MRR ↑, 2,016 all | .107 / .207 | .106 / .203 | .120 / .217 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .269 / .212 / .201 | .287 / .217 / .237 | .287 / .248 / .250 |

Verdict: level with its control (+.003 all, +.004 novel; blend bit recall .779 against .776). The ranking term
barely moves the top-64 recall of the blend, so it does not reach the missing bits. The end-to-end run on this MIST
(`91b-e2e-rank-loss-mist.sh`, the coordinator's) started 09:18.

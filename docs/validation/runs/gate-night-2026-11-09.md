# Bit-token gate night on the clean split (2026-11-09/10)

Fine-tuning front after the [staged fine-tunes](staged-fine-tunes.md): the learned detection gate and decoder-side and
encoder-bit variants on the clean held-out split. Candidates came from the
[overnight candidates review](../../research/review/2026-11-10-overnight-candidates/INDEX.md).

**Outcome.** The incumbent stayed `ft-fixed-h` (GeMS-A clean pretraining → encoder-only stage → full fine-tune, old
fixed gate): p̂ .0580, novel .0254, found .253 on 2,008 unseen molecules × 32 samples (.0634 / .0295 / .211 at 503).
No variant beat it.

- Decoder-side and gating changes do not move p̂: the decoder wants every token at full strength (the trainable
  slope and centre open the fixed gate to true .98 / false .90, and an unsupervised gate network opens the same way).
- p̂ follows the encoder's bits when bits move by recall or precision (Δp̂ ≈ .3 × Δ true mass: freezing the encoder,
  cutting the decoder's spectrum-token path), not when true mass rises by sharpening with false strength
  (`ft-rescore-h`); read true mass beside false strength and precision
  ([metric transfer](../../research/evaluation/metric-transfer.md)).
- From the shared warm start every variant converges to the same bits and p̂ by epoch 4; early leads fade.
- Under the fixed 5-epoch budget the decoder is under-trained (.25× rate −.0116 ± .0031; 2× rate +.0024 ± .0030, novel
  +.0069 ± .0040). Raising the decoder rate to compensate for the budget was closed by the user as a hack: 5 epochs is
  chosen for iteration speed. Recorded as an observation only.
- The strongest lead for novel molecules was external neighbours: 84% of novel validation molecules have a ≥ .7
  Tanimoto structure in the 85.8M decoder-pretraining pool ([pool probes](#pool-probes)).

## Setup

All fine-tunes from `outputs/experiments/encoder-screen/clean-warm-start.pt` with `validation.held_out` 2,048, so
re-validations at 2,008 × 32 score unseen molecules only. Code copies under
`outputs/experiments/encoder-screen/<variant>/`, each equal to its base at initialisation where it adds parameters:
`fixed` (the gate is `slope · (p − centre)` only, detector unused), `frozen`/`frozenf`, `nogate`, and one per variant
below. Rules, set before the runs, against `ft-fixed-h` at 503 paired: additions accepted at z ≥ 3 on p̂ with bits not
worse, rejected at z ≤ −2, otherwise re-validated (adopt at p̂ ≥ +2 SE and novel ≥ −1 SE); removals rejected at
z ≤ −2, otherwise re-validated and adopted if p̂ and novel p̂ are within −1 SE; for encoder-bit variants novel true
mass ≥ +.006 as the leading indicator.

## Results

Final epoch, paired by molecule against `ft-fixed-h` at 503 (2,008 where stated).

| Run | Change | Δp̂ ↑ | Δ novel p̂ ↑ | Δ true mass ↑ | Verdict |
|---|---|---|---|---|---|
| ft-gate-h | learned detection gate (as `ft-clean-gate`) with detection BCE .1 | +.0034 ± .0036 (2,008: +.0004 ± .0013) | +.0037 ± .0034 (2,008: +.0005 ± .0014) | −.000 | level, not adopted |
| ft-free-h | gate network, no detection loss | +.0024 ± .0027 | +.0029 ± .0035 | .000 | level; the decoder opens every gate (true .98, false .89) |
| ft-frozen-h | peak encoder, context, adduct and bit head frozen (`frozenf`) | −.0061 ± .0032 | .0000 ± .0031 | −.019 ± .002 | rejected: bits fall, p̂ as the transfer slope predicts; about 10% faster |
| ft-veto-h | each denoiser layer: bit tokens query the graph's nodes, a zero-initialised log-sigmoid bias per token down-weights it in that layer's cross-attention | −.0014 ± .0031 | +.0011 ± .0040 | +.002 | level |
| ft-prov-h | zero-initialised provenance code per bit token: which of the top 8 training neighbours have the bit | −.0012 ± .0032 | −.0034 ± .0034 | .000 | level |
| ft-live-h | the kNN prior's weights take their gradient from the live query, so BCE trains retrieval through the prior | −.0011 ± .0029 | −.0014 ± .0037 | +.001 | level; stable (val retrieval .0964-.0970) |
| ft-xscore-h | learned cross-modal neighbour score exp(40·cos + ⟨A·q, e_j⟩), A zero-initialised | −.0060 ± .0033 | −.0040 ± .0037 | +.002 | level to worse |
| ft-nopeak-h | decoder cross-attends to the bit tokens only (removal) | −.0020 ± .0032 | .0000 ± .0034 | −.010 ± .002 | rejected: the decoder's attention to spectrum tokens trains the shared encoder usefully |
| ft-rescore-h | neighbour score 40·cos + θ · z-scored neighbour features (centrality, recurrence, formula likelihood, heteroatom and heavy-atom differences) | −.0015 ± .0029 (2,008: −.0014 ± .0013) | +.0003 ± .0034 (2,008: −.0017 ± .0014) | +.0106 (2,008: +.0098 ± .0008, novel false strength +.0058 ± .0011) | not adopted: sharpening |
| ft-replay-h | each step also trains the decoder on a quarter-size batch from its 85.8M pretraining cache (true top-64 bits), weight ¼ | epoch 2 p̂ .0526 against .0543 | .0175 against .0201 | | stopped at epoch 3: epoch 0-2 lead faded; the training graph loss rose above the reference |
| ft-declr-h | decoder at .25× the learning rate (peak 1e-4) | −.0116 ± .0031 | −.0066 ± .0039 | .000 | rejected: the decoder is under-trained, so the epoch-1 dip is adaptation |
| ft-decup-h | decoder at 2× the learning rate (peak 8e-4) | +.0024 ± .0030 | +.0069 ± .0040 | +.001 | not pursued (a budget compensation); its re-validation was dropped |
| ft-nosum-h | the mean-token summary removed from the denoiser's globals | −.0020 ± .0032 | −.0032 ± .0049 | +.001 | level; adoption as a removal would need a 2,008 re-validation (not run) |

Dropped before running: `ft-bias-h` (the detector's signal as an additive attention bias; its AUC barely beats the
strength), `ft-teach-h` (needed a winning gate), `ft-nogate-h` (the fixed gate already opens to about .9),
`ft-mixread-h` (a second readout over the mixed tokens; its proposer expected level).

`ft-gate-h` final epoch at 503: p̂ .0667, novel .0333, found .199 (novel .138), bit precision .502, true mass .513;
gate AUC .859 against strength AUC .856, false tokens closed .431, true closed .082. Re-validation `rv-ft-rescore-h`
crashed with a CUDA driver error in the large-molecule batches at sample batch 512; `rv-ft-rescore-h2` at sample
batch 256 (same samples) is the one reported.

### Gate decision

Clean re-validation, 2,008 unseen molecules × 32 samples, paired:

| `rv-ft-gate-h` − `rv-ft-fixed-h` | p̂ ↑ | found ↑ | bit precision ↑ | true mass ↑ | formula top-1 ↑ |
|---|---|---|---|---|---|
| all (2,008) | +.0004 ± .0013 | −.013 ± .006 | .000 ± .001 | −.001 ± .001 | −.005 ± .004 |
| relatives (1,084) | +.0002 ± .0021 | −.025 ± .009 | −.002 ± .001 | −.002 ± .001 | −.005 ± .004 |
| novel (924) | +.0005 ± .0014 | .000 ± .009 | +.002 ± .001 | +.001 ± .001 | −.005 ± .006 |

Levels: `ft-fixed-h` p̂ .0580 (relatives .0859, novel .0254), found .253; `ft-gate-h` .0584 / .0861 / .0259, found
.240. **The learned detection gate is not adopted:** p̂ is level and found falls on relatives; the +.011 at 503 came
from a low reference.

### Neighbour editor (`encoder-screen-msa`)

An MSA-style edit of the kNN prior, aimed at the 62% of false-token mass that comes from bits neighbours have and the
target lacks ([false strength](../../research/encoder/false-strength.md)). Code copy
`outputs/experiments/encoder-screen/msa/`: `EmbeddingMemory.neighbours` keeps each molecule's top 8 retrieved
structures as rows and the 256 bits with the most weighted neighbour support as columns; cells (bit embedding,
has-bit, rank, neighbour weight, prior logit) pass 2 axial blocks (width 64, 4 heads, checkpointed), cross-attend to
the spectrum tokens, and add a zero-initialised delta to those bits' logits; edit loss .1 × per-cell BCE.

Screen against `encoder-screen-pre-clean`, final epoch, 2,008 paired: novel true mass +.0157 ± .0020, but novel
precision −.0023 ± .0015 and recall −.0025 ± .0023, novel true strength +.026 and false strength +.017. Fails the
pass rule (novel precision fell 1.5 standard errors): the editor sharpens true and false bits alike. About twice as
slow as `clean`'s screen. Not fine-tuned; parked.

## Pool probes

**Pool coverage (`pool-coverage`, `outputs/training/pool-coverage/summary.md`):** exact Tanimoto of the 2,008
held-out rows against the 85,762,833-structure decoder-pretraining pool (PubChem plus 416,338 COCONUT structures),
searched with the true fingerprints, so the ceiling a structure-keyed memory could reach. GPU search 0.7 min.

| Nearest neighbour reach | training, novel | pool, novel | COCONUT, novel | training, all | pool, all |
|---|---|---|---|---|---|
| ≥ .7 ↑ | .000 | .840 (776 of 924) | .235 | .540 | .886 |
| ≥ .85 ↑ | .000 | .350 | .062 | .230 | .476 |
| ≥ .95 ↑ | .000 | .071 | .015 | .127 | .175 |
| median ↑ | .573 | .812 | .524 | .722 | .844 |

Go by the pre-set gate (≥ .40 of novel molecules at ≥ .7). 96.4% of novel rows have a closer pool neighbour than their
nearest training molecule. No leak: of 234 rows with an identical pool fingerprint, none shares the metric key (18
isomers or tautomers, 200 different formulas; radius-2 Morgan cannot separate chain lengths).

**Pool prior (`pool-prior`, `outputs/training/pool-prior/summary.md`, `ft-fixed-h`, 503 × 16, no training):** the kNN
prior rebuilt from the top 32 pool structures by exact Tanimoto to a query of the top round(Σp) predicted bits (query
Tanimoto to truth .512), weights matched to the training prior's effective count. Against base: pool alone precision
−.019 ± .003, recall −.032 ± .004, p̂ +.0039 ± .0045 (novel +.0072 ± .0059); both priors averaged p̂ +.0087 ± .0031
(novel +.0049 ± .0040), precision and recall level, true mass +.045; oracle pool (neighbours by the true fingerprint)
p̂ .0603 → .2606, novel .0232 → .2985, found .213 → .589. Pool neighbours are closer on average (weighted Tanimoto .474
against .405, novel .315 against .249) but the best one is not (.582 against .654): a pool memory needs a learned query,
not a fingerprint lookup. Follow-up: [pool memory retrieval](../../research/encoder/pool-memory-retrieval.md).

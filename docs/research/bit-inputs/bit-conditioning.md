# Bit conditioning with noisy predicted fingerprints

**Status, 2026-11-08.** Every proposal was run on the [fine-tuning
night](../../ongoing/autoresearch/finetuning-night.md) and none was adopted: 40 tokens (`bits40-e5`, encoder blow-up,
not rerun), the log-weight (`logbias2-e5`, level), binary bits (`binarybits-e5`, behind) and sampled sets
(`sampledbits-e5`, level on the epochs 3-4 average). Proposal 5 became the simulated-encoder pretraining ([Bit
pretraining](../../ongoing/autoresearch/bit-pretraining.md)); the champion pretrains on clean bits and fades a teacher
over two epochs.

Research for the fine-tuning night, 2026-11-05.

## What the code does

- `modeling/bits.py` `BitPredictor.tokens`: top 64 by sigmoid of `logits` (head plus kNN prior, detached), token =
  `embedding(index) + strength(p)` with `nn.Linear(1, dim)`. `encoder.py` concatenates them after the peak tokens.
  `graph.py` cross-attends with a boolean `key_padding_mask` in every layer and adds `condition(tokens.summary())`,
  the unweighted mean over peaks and bits, to the globals.
- `training/pretraining.py` `bit_tokens`: top 64 of the 0/1 vector after 25% drop, then 25% of the 64 slots get
  uniform random indices, and swapped padding slots become active. With about 33 on-bits, pretraining shows the
  decoder about 35 active tokens: 19 true, 16 random. Precision is about .54 and recall .56, all at strength 1.
- Inference shows 64 tokens: about 29 true and 35 plausible false (precision .45, recall about .85), with
  strengths between about .2 and 1. So the decoder sees almost twice as many tokens as in pretraining, and the false
  ones look structurally coherent, which the random pretraining noise never covered.
- `strength` only ever saw the input 1 in pretraining, so `W` and `b` got identical gradients and only `W + b` was
  learned. With p below 1, `strength(p) = (W + b) - W(1 - p)`, which adds the default-initialised
  `W ~ U(-1, 1)` (plus the learned shift) along one fixed direction. The decoder has to learn what it means during
  fine-tuning; it is not information the pretrained decoder can already use.
- The bundled FRIGID path (`inference/generation.py`) already uses the published recipe: threshold .187, binary
  on-bit set, set self-attention, cross-attention.

## 1. How published generators take the fingerprint

| Model | Input to the generator | Training-time noise | Evidence |
|---|---|---|---|
| FRIGID (ICML 2026) | MIST 4096-bit probabilities **thresholded** (.204 NPLIB1, .188 MSG). The threshold is calibrated so the mean predicted on-bit count matches the true count. Up to 256 on-bit index embeddings, set self-attention without positions, cross-attention in every block | Clean true fingerprints, whole-condition dropout .25 | Acc@1 0/0/10.7/52.4% across predicted-vs-true Tanimoto bins [0,.25)/[.25,.5)/[.5,.75)/[.75,1]. Conditioning on spectra end-to-end gets 7.69% top-1 against 14.16% for fingerprint conditioning |
| MARLIN (arXiv 2607.04774) | DreaMS-encoder probabilities **binarised at .30** (tuned on validation), one token per on-bit | "Symmetric noise": with p = .5, drop a fraction U(.1, .3) of the on-bits and switch on as many random off-bits | NPLIB1: noise raises top-1 13.20 → 15.19% and top-10 16.19 → 20.42%. Predicted fingerprints average Tanimoto .55 |
| MSNovelist (Nat Methods 2022) | CSI:FingerID fingerprint plus formula, as a latent fed at every LSTM step. **Discrete 0/1 input chosen because it "led to superior results"** over probabilities | Trained on simulated fingerprints sampled from cross-validated CSI:FingerID predictions of other folds (Dührkop's method). Correlated sampling gave identical results | Correct structure retrieved for 45% of GNPS, first for 25% |
| MS-BART (NeurIPS 2025) | MIST probabilities thresholded (.2 NPLIB1, .11 MSG), each on-bit a `<fpNNNN>` token | Clean pretraining (4M pairs), then fine-tuned on MIST-predicted tokens | Gold against predicted fingerprints: 73.5% against 7.45% top-1 (NPLIB1). Threshold .11/.15/.20 gives top-1 1.07/1.20/1.19% on MSG (insensitive). No pretraining: 1.71% against 7.45% |
| MIST + MolForge, "One small step" (2508.04180) | MIST probabilities thresholded at .5, on-bit indices | Not stated | Predicted fingerprints 28.27/36.11% top-1/top-10 against 46.00/59.28% with oracle fingerprints |
| DiffMS (ICML 2025) | Pretraining: clean 2048-bit Morgan as the global `y` through an MLP. Fine-tuning (`merge: downproject_4096`): a learned linear projection of the encoder output, continuous and trained end-to-end | None | Decoder pretraining 0 → 2.8M structures: top-1 2.22 → 8.34%; encoder pretraining: 4.36 → 8.34% |
| MADGEN, Spec2Mol, TTT (2510.23746) | Not fingerprint-conditioned generators: MADGEN conditions on a retrieved scaffold (large oracle-to-predicted gap); Spec2Mol regresses a SMILES-autoencoder latent; TTT uses predicted fingerprints only to choose neighbours for test-time tuning | | |

What they agree on: every fingerprint-to-structure generator that does well feeds a **binary on-bit set**, not
probabilities and not a fixed top-k. The threshold is set by validation or so the predicted count matches the true
count; the value matters little (MS-BART). Token sets with cross-attention beat a global vector (this repository's
`profile-e5` agrees). Only MARLIN ablates realistic noise in pretraining, and it helps (+2 points top-1, +4 top-10);
MSNovelist and MS-BART go further and train on predicted or simulated predicted fingerprints. No paper feeds
per-bit confidence into a token.

## 2. Scheduled sampling and training on predicted conditions

- Bengio et al. 2015 use linear `max(ε, k - ci)`, exponential `k^i` and inverse-sigmoid `k / (k + exp(i/k))`
  schedules. On MSCOCO, BLEU-4 is 28.8 for the baseline, 30.6 with scheduled sampling, 29.2 with uniform scheduled
  sampling, and 11.2 with always sampling. In speech, final truth 0 beat 0.5 (test FER 34.5 and 35.0 against 42.0),
  and always sampling reached 35.8. Always sampling fails only when training starts from scratch and early
  predictions are garbage. With a sensible start, the schedule's gain over always sampling is small, and the end
  point (0 truth) matters most. Huszár (2015) shows scheduled sampling's objective is improper.
- Training on predicted conditions: Tacotron 2's WaveNet trained on predicted mels scores MOS 4.526 when it
  synthesises from predicted mels, against 4.362 when trained on ground truth. Trained on ground truth, it does
  best only on ground-truth input (4.522). Train on what inference sees.
- Conditioning augmentation: cascaded diffusion models (Ho et al. 2021) corrupt the conditioning input. At
  16→64, FID falls from 5.84 without augmentation to 2.79 with Gaussian noise (s = 1001), and IS rises from 35.6 to
  54.5. At 64→256, blur takes FID from 6.42 to 5.57. Truncated and non-truncated augmentation work about equally.
  The gain is largest when the noise matches the upstream error.
- Implication here: the decoder starts pretrained and the encoder is at .39 precision after epoch 0, which is the
  "sensible start" case. `pretrained5mrewire-noteacher-e5` already ends at 0 truth. Expect `fade2k3-e5` to be
  level within ±.01 MRR; do not spend more runs tuning the fade rate or length. The remaining lever is making
  pretraining noise look like the encoder's errors (MARLIN, MSNovelist).

## 3. Proposals, ranked by expected value over cost

Each is one change, fine-tuned for 5 epochs from `pretrain-5m-rewire` against `pretrained5mrewire-noteacher-e5`
(MRR .0875, found 12.3%, valid 94.5%).

### 1. Match the token count: 40 bit tokens instead of 64 (replaces a constant)

- Evidence: every published generator above uses a count-calibrated binary set (FRIGID matches counts explicitly).
  Pretraining shows about 35 tokens with about 19 true; 64 tokens give the decoder about 35 plausible false bits.
  The decoder tolerates missing bits, since pretraining drops 25% and the benchmark still finds 42-50% with
  true bits. It has never been trained on many coherent false ones. At about .55 precision, k = 40 would give
  about 22 true and 18 false, close to pretraining on both counts. This also predicts that tonight's 128-token run
  will be level or worse.
- Change: `bits.py` `TOP_BITS = 40`. `pretraining.py` imports it, but nothing is re-pretrained. Leave
  `PRECISION_BITS = 64` in `lightning.py` so bit precision stays comparable. If it helps, try 32 and 48. A
  count-calibrated threshold (FRIGID) is the variable-count version: `p >= θ` capped at 64, with θ set on
  validation so the mean count is about 33-40.
- Cost: one constant.

### 2. Probability as a cross-attention log-weight, not a token feature (replaces `strength(p)`)

- Evidence: fine-tuning at strength p puts the pretrained decoder off its distribution (see the `W(1 - p)` analysis
  above). Tonight's `p × (embedding + strength(1))` also scales the keys, so it multiplies the attention logits by
  p: low-probability tokens get flatter attention, not less. Adding `log p` to the attention logits weights a
  token's softmax mass by p, which is the standard way to attend over a set whose members are uncertain. At p = 1
  it reproduces pretraining exactly, so it is clean without re-pretraining. No published model does this; they all
  binarise, so this is the principled version of the probability signal.
- Change:
  - `tokens.py`: add `bias: torch.Tensor` to `SpectrumTokens`, a float per token. `select` carries it; `summary`
    weights by `bias.exp()` over the unpadded tokens.
  - `bits.py` `tokens`: `values = self.embedding(indices) + self.strength(ones)`, the exact pretraining token;
    return `strength.log()` as the bias.
  - `encoder.py`: zero bias for the spectrum tokens, concatenated with the bit bias. `pretraining.py`
    `bit_tokens`: zero bias.
  - `graph.py`: `key_padding_mask=tokens.bias.masked_fill(tokens.padding, float("-inf")).to(queried.dtype)`.
    `nn.MultiheadAttention` adds a float `key_padding_mask` to the logits.
  - On a later re-pretraining, fold the constant `strength(1)` into the embedding and delete `strength`.
- Cost: about 20 lines in four files. Run it after proposal 1, with the winning count, or at 64 if proposal 1 is
  level.

### 3. Binary bits: drop the probability entirely (pure removal)

- Evidence: MSNovelist found discrete input better than probabilistic; FRIGID, MARLIN, MS-BART and MolForge all
  binarise. This is the control that tells whether proposal 2's probability signal helps at all.
- Change: `bits.py` `tokens` keeps the top-k indices and uses `self.strength(ones)`, the pretraining token.
  Nothing else changes.
- Cost: one line. If it ties with proposal 2, keep it, since it is simpler.

### 4. Sample the bit set in fine-tuning instead of taking a deterministic top-k (replaces `topk` on probability)

- Evidence: MSNovelist trains on fingerprints sampled from the predictor's error distribution; condition
  augmentation (CDM) and MARLIN gain from noise. The encoder's fit on training molecules probably makes training
  predictions more accurate than validation ones (train top-64 precision is not logged), so deterministic training
  tokens may be cleaner than validation tokens. Adding logistic noise to the logits samples each bit from its
  predicted Bernoulli: `logit + log U - log(1 - U) > 0` is distributed exactly as Bernoulli(p). So a top-k of the
  perturbed logits is a posterior-consistent bit set.
- Change: `bits.py` `tokens`:
  `scores = logits.detach().float()`;
  `if self.training: u = torch.rand_like(scores); scores = scores + u.log() - (-u).log1p()`;
  `indices = scores.topk(TOP_BITS, dim=1).indices`;
  `strength = logits.detach().sigmoid().gather(1, indices)`.
  Inference stays deterministic.
- Cost: four lines. First add a train/bit_precision log once an epoch, which shows whether the train/validation gap
  exists before betting on this. A separate inference-only idea: sample a different bit set per candidate to
  diversify the 25 guesses. It conflicts with `rank_by_count`, so test it separately.

### 5. Realistic noise in pretraining (needs re-pretraining)

- Evidence: MARLIN gains 2 points top-1 and 4 points top-10 from symmetric drop-and-add noise; MSNovelist samples
  from cross-validated predictions. This matches backlog step 2 of "Condition the decoder as at inference".
- Change: `pretraining.py` `bit_tokens`. Replace the `randint` false bits with on-bits taken from a same-formula
  isomer or a fingerprint neighbour. Match the counts to the chosen k (about 22 true and 18 false at k = 40). If
  proposal 2 or 4 wins, also draw per-token p, or a bias, from the encoder's validation distributions for true and
  false top-k bits (Beta fits from one logged histogram).
- Cost: a new pretraining. Score it on the decoder benchmark with predicted fingerprints, then fine-tune.

### Not recommended

- 128 bit tokens alone: this doubles the false tokens against a decoder pretrained on about 35. It is only worth
  trying with proposal 2's log-weight, which discounts the extra low-p tokens.
- More teacher-fading tuning: the literature and this setup both predict level.
- Gradients from the graph loss into the probabilities (removing `detach`): FRIGID's end-to-end spectra
  conditioning lost 7.69 against 14.16% top-1. DiffMS's end-to-end projection is below FRIGID. The encoder's
  BCE-trained calibration is what thresholds and log-weights rely on.

## Sources

- FRIGID: https://arxiv.org/abs/2604.16648 (HTML appendix A.4, A.5; threshold footnote 1)
- MARLIN: https://arxiv.org/abs/2607.04774 (Sec. III-E, Table III)
- MSNovelist: https://www.biorxiv.org/content/10.1101/2021.07.06.450875v1.full ; https://doi.org/10.1038/s41592-022-01486-3
- MS-BART: https://arxiv.org/abs/2510.20615 (Tables 1-3)
- One small step with fingerprints (MIST + MolForge): https://arxiv.org/abs/2508.04180
- DiffMS: https://arxiv.org/abs/2502.09571 ; code https://github.com/coleygroup/DiffMS (`src/diffusion_model_spec2mol.py`, `configs/dataset/msg.yaml`)
- MADGEN: https://arxiv.org/abs/2501.01950
- Test-time tuned LMs for MS/MS: https://arxiv.org/abs/2510.23746
- Scheduled sampling: https://arxiv.org/abs/1506.03099 ; Huszár, https://arxiv.org/abs/1511.05101
- Tacotron 2 (Table 2): https://arxiv.org/abs/1712.05884
- Cascaded diffusion, conditioning augmentation (Tables 2-4): https://arxiv.org/abs/2106.15282

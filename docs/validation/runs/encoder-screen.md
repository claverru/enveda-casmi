# Encoder-only representation screen (2026-11-08)

The first encoder-only screens at width 256: the three proposals of
[Spectrum representation](../../research/encoder/spectrum-representation.md) (mass-RoPE, ppm-aware features, early
fusion), then the pair-bias removal and the proposals of [next encoder ideas](../../research/encoder/next-encoder-ideas.md),
[screen round 2](../../research/encoder/screen-round-2.md) and [screen round 3](../../research/encoder/screen-round-3.md),
and the full fine-tunes of the survivors. Per-run logs `outputs/training/logs/encoder-screen-<variant>.log`.

**Outcome:** the pair bias was removed (`nopair`, adopted 2026-11-08, 16% faster, best final p̂, novel p̂ and found
then); rope, fusion, signed, tied, sizenorm, fpkey and nomix were rejected; ppm, pool and formbias were level and
not adopted. Warm-starting stage 3 from a screen (`ft-nopair-warm`) raised p̂, which became stage 2 of the staged
recipe ([encoder pretraining](encoder-pretraining.md)).

## Why a screen

An encoder-only run skips the 512-wide decoder's forward and backward and the validation sampling, so an epoch
takes about 4 minutes against about 8 for `full-d512-e5` (the kNN search and memory refresh are shared). It cannot decide on its own: the graph loss also
trains the encoder in the champion recipe, and bit metrics have not converted one to one into p̂ (the rankless
night's precision and found trade-off). Use it to reject clear losers, then give survivors a full fine-tune judged
on p̂.

## Setup

- Command, per variant: `python -m scripts.pipeline.train configs/baseline.yaml --run-id encoder-screen-<variant>
  --trainer.encoder-only --validation.molecules 2048`, with `PYTHONPATH=outputs/experiments/encoder-screen/<variant>`
  for the variants; `base` runs from `src`. Five epochs, fold 0, the champion encoder recipe; no decoder weights.
  Speed: [Training speed](../../engineering/training-speed.md#encoder-only-and-the-memory-bank-2026-11-08).
- `src` has `trainer.encoder_only`: no graph losses, no denoiser compile, and validation without generation. That
  validation logs bit precision, recall, rare recall, `true_mass` (Σp over the true on-bits / on-bits), true and false
  strengths and formula top-1 and top-5 (the formula ranking that generation uses, without sampling), overall and for
  relatives and novel molecules (nearest training Tanimoto < .7). Validation uses 2,048 molecules instead of 512,
  since it costs seconds. Each variant is a copy of `src/enveda_casmi` with only its change, so later edits to `src`
  do not reach it.
- Variants, each replacing a component of `base`:

| Variant | Change |
|---|---|
| `base` | Current encoder (`src`); the reference |
| `rope` | Mass-RoPE: the pair-bias MLP and its dense L × L mask replaced by rotary attention, rotating queries, keys and values by each token's m/z at the 16 pair wavelengths (head size 32), float32 rotation from float64 phases, boolean padding mask in `scaled_dot_product_attention` |
| `ppm` | Fourier features of m/z, loss and precursor damped by exp(−½(ωσ)²), σ = 3 ppm × the mass (the precursor for losses) |
| `fusion` | One peak set per molecule: the molecule's spectra are assembled before the peak transformer (each token keeps its spectrum's context), capped at the 256 strongest tokens (precursor tokens always kept), pair bias over the fused set; the mixing layer is removed, the bit readout pools over the molecule's tokens, and kNN queries are each spectrum's precursor token from the fused pass; the memory refresh encodes training spectra in sets of 4 per molecule, 1,024 spectra per batch to keep the fused pair tensors inside GPU memory |

## Results

From `pool` on, screens are built on `nopair` (pair bias deleted) and read against `encoder-screen-nopair`, since nopair is level in the screen and 16% faster; their changes (readout and loss) are independent of the pair bias.

Final epoch (4), paired by molecule against `base` (difference ± standard error); novel = 924 of 2,008 molecules.

| Run | Novel precision ↑ | Novel recall ↑ | Novel true mass ↑ | Novel rare recall ↑ | Novel formula top-1 ↑ | All precision ↑ | All formula top-1 ↑ | Steps/s ↑ | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| base | .351 | .558 | .339 | .292 | .852 | .478 | .890 | 15.3 | reference |
| rope | .342 (−.009 ± .003) | .549 (−.009 ± .004) | .332 (−.007 ± .003) | .277 (−.015 ± .006) | .856 (+.004 ± .011) | .461 (−.018 ± .002) | .890 | 11.7 | rejected: worse bits everywhere, 24% slower |
| ppm | .351 (+.000 ± .001) | .559 (+.001 ± .002) | .338 (−.002 ± .001) | .294 (+.002 ± .003) | .853 (+.001 ± .008) | .477 (−.001 ± .001) | .892 | 15.3 | level: not adopted; the timsTOF slice (`enveda-np-examples`, 59 molecules) has precision .506 against .504 and formula top-1 .949 against .915, two molecules |
| fusion | .345 (−.006 ± .002) | .550 (−.008 ± .003) | .332 (−.008 ± .002) | .282 (−.011 ± .004) | .853 (+.001 ± .008) | .470 (−.008 ± .001) | .887 | 13.5 | rejected: slower start (epoch 0 novel precision .278 against .301), gap closed to −.006 but not past base |
| nopair | .351 (+.000 ± .002) | .559 (+.001 ± .002) | .339 (+.000 ± .001) | .295 (+.002 ± .003) | .856 (+.004 ± .009) | .477 (−.001 ± .001) | .893 | 17.7 | **adopted 2026-11-08** after `ft-nopair` (below); ported to `src` |
| signed | stopped in epoch 1 | | | | | | | | rejected: diverged; training losses rose after step 2,000 (fingerprint .033 to .040, formula .004 to .013 at step 4,000) while base kept falling, and validation fell from epoch 0 (.396) to epoch 1 (.392); a signed difference makes the pair bias antisymmetric |
| pool (on nopair) | .351 (−.000 ± .001) | .559 (−.000 ± .002) | .340 (+.000 ± .001) | .293 (−.001 ± .003) | .864 (+.008 ± .008) | .477 (−.000 ± .001) | .900 (+.007 ± .005) | 17.7 | level against nopair on bits; formula top-1 +.007 (1.4 standard errors); not adopted: it adds a log-mean-exp without a bit gain |
| tied (on nopair) | .351 | .558 | .331 | .289 | .845 | .477 | .884 | 17.7 | rejected: precision level, true mass −.009 and formula top-1 −.009 against nopair; probabilities more conservative (false strength .241 against .249, true mass lower) |
| sizenorm (on nopair) | .349 (−.002 ± .001) | .556 (−.003 ± .002) | .332 (−.007 ± .001) | .293 (−.002 ± .003) | .855 (−.001 ± .008) | .475 (−.002 ± .001) | .891 | 17.7 | rejected: the intended lift on novel small molecules did not appear (precision −.001 ± .001, true mass −.005 ± .002), and probabilities are more timid everywhere |
| fpkey (on nopair) | stopped after epoch 1 | | | | | | | 13.5 | rejected: learned fingerprint keys for the neighbour weights learned slowly (validation retrieval .1103 against .1009 at epoch 1); bits −.033 novel and −.056 overall at epoch 1; 24% slower |
| formbias (on nopair) | .350 | .558 | .339 | .293 | .857 | .478 | .892 | 17.7 | level against nopair: the bit bias from the predicted formula raised probabilities early (true mass and false strength) but ranks no better; not adopted, since it adds a module |
| nomix (on nopair) | .353 (+.001 ± .002) | .561 (+.002 ± .002) | .339 (+.000 ± .001) | .299 (+.005 ± .003) | .853 (−.003 ± .009) | .479 (+.002 ± .001) | .892 (−.002 ± .005) | 19.6 | level in the screen, but rejected by `ft-nomix` (below): the decoder needs the mixing layer |

## Full fine-tunes

Champion recipe from `decoder-pass-1.pt`, fold 0, 503 molecules, 16 samples; final epoch paired by molecule against
`full-d512-e5` (difference ± standard error). Decision rule fixed before the final epoch: adopt if p̂ overall and novel
are within −1 standard error, reject below −2, otherwise re-validate both checkpoints on 2,048 molecules.

| Run | p̂ ↑ | p̂ relatives ↑ | p̂ novel ↑ | p̂ novel small / medium ↑ | Found ↑ | Found novel ↑ | Bit precision ↑ | Formula top-1 ↑ | Valid ↑ | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| full-d512-e5 | .0449 | .0658 | .0173 | .0455 / .0006 | .155 | .097 | .482 | .899 | .964 | reference |
| ft-nopair | .0455 (+.0006 ± .0030) | .0621 (−.0037 ± .0042) | **.0236** (+.0063 ± .0043) | .0525 / .0085 | **.183** (+.028 ± .012) | **.129** (+.032 ± .015) | .480 (−.002 ± .002) | .911 (+.012 ± .010) | .963 | adopted: removal, 16% faster, best final p̂, novel p̂ and found so far |
| ft-nopair-warm (vs ft-nopair) | **.0547** (+.0092 ± .0043) | **.0819** (+.0199 ± .0066) | .0187 (−.0049 ± .0047) | .0478 / .0012 | **.191** (+.008 ± .014) | .120 (−.009 ± .023) | **.492** (+.012 ± .003) | .919 (+.008 ± .011) | | encoder initialised from `encoder-screen-nopair` (5 encoder-only epochs) plus its kNN memory, decoder from `decoder-pass-1.pt` (`outputs/experiments/encoder-screen/nopair-warm-start.pt`). Best p̂ so far, all from relatives; novel bits +.012 (3 standard errors) but novel p̂ −1 standard error. Confounded with encoder epochs (10 against 5) |
| ft-nomix | .0016 at epoch 1 (ft-nopair .0257) | | | | .018 at epoch 1 | | .368 at epoch 1 | | | stopped after epoch 1: graph loss .144 against .118 at step 4,000, validation graph .144 against .134; without the mixing layer the graph loss and the bit readout pull on the same peak tokens |

The pair bias had been stacked into the light encoder on 2026-11-02/03 without a training removal test; the loss
to the precursor on every peak token seems to carry what it gave.

Round 3 (`molquery`, `centroid`) dropped before screening: the offline pre-check `outputs/analysis/screen-round-3/r3c_memory.py` (`r3c.out`) on the nopair memory gives a worse prior for a mean query (novel small precision −.015 ± .003, complete −.060), structure-centroid keys (−.017, −.069) and both (−.019, −.097); per-spectrum diversity is signal, not noise.

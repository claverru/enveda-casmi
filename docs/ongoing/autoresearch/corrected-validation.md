# Runs on the corrected validation, 2026-11-02 to 2026-11-03

From `clean-e5` to `capacity-e5`: the first runs after the [validation change of 2026-11-02](../../validation/validation-protocol.md#history).
Earlier tables do not compare with these. `scripts/adhoc/diagnose_cliff.py` replaces the lost
scratchpad cliff test, on all validation molecules. Later fronts: [encoder night](encoder-night.md) and
[5M decoder pretraining](decoder-pretraining.md).

| Run | Change | MRR@25 ↑ | Found ↑ | Valid ↑ | Formula top-1 ↑ | Fingerprint ↓ | Decision |
|---|---|---|---|---|---|---|---|
| clean-e5 | Corrected filter, spectrum counts, duplicates dropped | .0156 | 2.2% | 71% | .83 | .0551 | Reference |
| selfpeak-e5 | Self-conditioning, separate intensity channel, 3-layer mass network | .0033 | .6% | 49% | .70 | .0646 | Stopped at epoch 2: formula flat, all metrics behind; encoder changes reverted |
| selfcond-e5 | Self-conditioning alone | .0139 | 2.2% | 67% | .82 | .0558 | Reverted: t=20 found 9.1% against 9.3%, validity lower |
| intensity-e5 | Separate intensity signal added to peak input | .0273 | 3.4% | 71% | .81 | .0549 | Keep: costs nothing, but cliff is inconclusive at 56.7%, 8.0% and 1.8% found from t=10, t=20 and noise |
| lr-e5 | Learning rate .0004 to .0008 | .0040 | .4% | 53% | .65 | .0750 | Stopped at epoch 2: fingerprint and rank losses rose, formula fell |
| deep-e5 | Peak encoder 3 to 5 layers | .0080 | .8% | 57% | .75 | .0622 | Stopped at epoch 2: every encoder metric behind, 13% slower |
| size-e5 | Noise marginal scaled to each molecule's size; molecules over 32 atoms at quarter weight | .0202 | 3.2% | 68% | .80 | .0556 | Reverted: medium found 0%, cliff 51.7%, 7.8% and 2.4% from t=10, t=20 and noise |
| dropout-e5 | Dropout .1 to 0, because train and held-out losses match | .0324 | 4.2% | 69% | .81 | .0542 | Keep: cliff 55.3%, 9.5% and 2.6% from t=10, t=20 and noise; medium 64.7% from t=10, .5% from t=20 |
| warmup-e5 | Warmup 20% to 5% of steps | .0066 | 1.0% | 55% | .75 | .0618 | Stopped at epoch 2: graph loss rose, validity flat, as in lr-e5 |
| lowlr-e5 | Learning rate .0004 to .00025 | .0186 | 2.2% | 68% | .82 | .0544 | Reverted: found 2.2% against 4.2%; .0004 sits between two worse rates |
| depth-e5 | Graph decoder 5 to 6 layers | .0283 | 3.4% | 71% | .82 | .0547 | Reverted: graph loss and validity better, found 3.4% against 4.2%, 20% slower |
| dropout-e10 | dropout-e5 setup, 10 epochs, faster code | .0472 | 6.0% | 76% | .85 | .0512 | Best so far; still improving at epoch 10 |
| project-e5 | Valence projection after the bond softmax: per-atom and total bond-order penalties, 10 unrolled steps | .0204 | 2.6% | 70% | .82 | .0545 | Reverted: formula match 29.2% against 30.9%, cliff level, 17% slower. It fixes expected bond totals, not sampled ones |
| hydrogen-e5 | Per-atom hydrogen head; sampling ends in the hydrogen-aware bond solver | .0321 | 4.0% | 88% | .80 | .0554 | Keep: formula match 82.2%, cliff 61.0%, 10.7% and 3.4% from t=10, t=20 and noise |
| frigid-e5 | 4096-bit fingerprints; validation adds 16 frozen FRIGID drafts per molecule, used as is and repaired from t=5 by the graph decoder; found logged per source | .0436 | 6.4% | 83% | .81 | .0295 | Keep: best 5-epoch run. Found by graph 3.8%, FRIGID 4.0%, repaired drafts 4.4%. Cliff level with hydrogen-e5 (61.8%, 10.7%, 3.4%). Validation 66% slower |
| direct-e5 | Fingerprint head 256 to 4096 directly, no hidden layer or dropout; FRIGID off in validation | | | | | | Dropped: the user judged the baseline not worth the run |
| pretrain-coconut | Decoder pretraining, 3 passes over 1,215,643 structures from COCONUT plus 1M random PubChem compounds, minus all labelled structures, so one decoder serves every fold; true fingerprint bits as tokens, 25% dropped, 25% random; compiled. Decoder gains DualLGD-style endpoint terms in every bond update and shortest-path distance bins to 8 | | | | | | Done in about 40 minutes compiled at 18.8 steps a second; final train graph loss about .13 |
| pretrained-e5 | Graph decoder initialised from pretrain-coconut; direct fingerprint head; endpoint bond updates and distance features; FRIGID off | .0423 | 6.2% | 95% | .81 | .0305 | Keep: graph-only found 6.2% (7.6% at epoch 4) against frigid-e5 graph 3.8%; cliff 75.9%, 16.5% and 7.4% from t=10, t=20 and noise; right-against-wrong gap at t=20 9.7 points against 4.3. Bundles pretraining with the layer changes. FRIGID check (`diagnose_frigid.py`, 16 drafts): found 8.2% and MRR .0575 with FRIGID against 7.2% from the same graph samples; raw drafts 2.8%, repaired 4.2%, so FRIGID now adds 1 point |
| capacity-e5 | pretrained-e5 plus a per-atom remaining-capacity input (valence minus hydrogens minus bonds, with a known flag), zero-initialised; true hydrogens in training with 30% of atoms shifted by one and 25% of molecules unknown, the head's previous-step estimate at inference | .0456 | 6.2% | 93% | .81 | .0304 | Reverted: it feeds back the hydrogen head's own belief, adding no information, and training on true hydrogens taught the decoder to over-trust it. Neutral against pretrained-e5: found level every epoch, validity 2-3 points lower. The decoder uses the input: at epoch 3, true hydrogens cut bond loss .0198 to .0113 at t=10, shuffled ones raise it to .0594. Inference ablation on the final checkpoint, two seeds (scratchpad `ablate_capacity.py`): with the estimate found 7.2% and 6.8%, MRR .0523 and .0479, valid 93.1%; without it 6.8% and 5.6%, .0503 and .0489, valid 94.3% and 94.0%. Feeding whole-number hydrogens summing to the formula (`choose_hydrogens`, scratchpad `ablate_integer.py`) instead: found 6.4% on both seeds, MRR .0496 and .0465, valid 93.5% and 93.2%, so the fractional estimate is not the cause of the lost validity. Cliff test skipped until it is optimised |

## Notes

Cliff test on `clean-e5`: found 51.5% from t=10, 9.3% from t=20, 5.6% from t=20 with the wrong
spectrum, 2.2% from noise, valid 70-78%, top-bit precision .422.

`val/found` on 503 molecules has a standard deviation near .7 points at 2.5%, so small gaps are noise;
prefer the t=10 and t=20 cliff numbers. Almost all finds are small molecules: on `intensity-e5`, 11.0%
small, .5% medium, 0% large, and none of the natural products.

Size investigation on `intensity-e5`, 503 molecules: from t=10 the true formula recovers 79% of small
and 52% of medium molecules; from t=20, 23% of small and 0 of 48 medium. Medium molecules get 61% of
updates against about 88% of the test by mass, molecules of 30 or more atoms 24% against about 1.4%.
One global noise marginal adds .16 fake bonds per true bond at 15 atoms and .28 at 24; rescaling it to
the molecule's size cut medium per-bond error .53 to .46 at t=20 on the same weights. Train and held-out
losses match in every band, and the right-against-wrong spectrum gap at t=15 falls from 18% to 6% with size.

FRIGID oracle, `frigid_check.py` in the scratchpad, 2026-11-03: the frozen FRIGID decoder given each validation
molecule's true 4096-bit fingerprint and formula, 16 drafts each, found 57.7% of 503 molecules in 516 seconds,
against 7.8% for `dropout-e10` from noise with the true formula. Many validation molecules are likely in FRIGID's
pretraining corpus, so this overstates Class 3. The first `frigid-e5` attempt crashed when a draft carried an
explicit hydrogen; drafts now drop explicit hydrogens and reject elements or charges outside our set.

Hydrogen head, added 2026-11-03 and not yet trained: `GraphDenoiser` also predicts each atom's hydrogen count,
0 to 3, from its final node features, with cross-entropy at `trainer.hydrogen_weight` .1. Targets come from
`implicit_hydrogens`, the smallest allowed valence that fits the atom's bonds; on 20,000 training structures they
always sum to the formula's hydrogens. Sampling now ends in `inference/constraints.py:solve_bonds`, which
replaces `enforce_valence`: it picks per-atom hydrogen counts from the head that add up to the formula, builds a
spanning tree of the most likely single bonds, then raises bond orders by model probability until every atom's
bonds equal its valence minus its hydrogens, with room for P and S. Given the true bonds and hydrogens it rebuilds
all 384 validation graphs checked; with noisy bond probabilities, 94-98% come out valid with the right formula.
It costs 10-20 ms per 128 samples on the GPU. Not yet measured on a trained model.

Constrained final decode on `dropout-e5`, same trajectories and seeds, `scripts/adhoc/diagnose_constraint.py`:
a spanning tree of single bonds, then bond-order upgrades by model probability until each atom's limit and the
formula's bond-order total are met. Valid 69.5% to 93.9%, formula match 30.2% to 86.9%, found 2.6% to 2.8%,
MRR .0235 to .0240. Exact counts do not find more molecules; the failure is the scaffold.

Per-molecule breakdown of `dropout-e5`, `scripts/adhoc/diagnose_molecules.py`: 19% wrong formula, 29% weak
fingerprint (top-bit precision under .35), 50% decoder misses with both right. Fused rings found .4% against
3.6% without, nothing with two or more aromatic rings, and 77% of molecules have no candidate above Tanimoto .3.
The rerun found 9 molecules against 21 at training validation with the same weights, so validation found varies
far more between sampling seeds than between molecules alone.

A DreaMS comparison on light-v2-e5 weights, 96 spectra: flat intensities shift our tokens .157 against
.647 for DreaMS, and intensity is 84-99% of DreaMS input norm. Its mass network has 5 layers. Its pair
bias reduces to a key prior on m/z, so we keep ours, and nothing suggests position encoding matters.

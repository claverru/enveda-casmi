# Simulated spectra: refinements (research, 2026-11-13)

How to get more out of the [simulated-fragment stage](../../validation/runs/simulated-fragments.md) (design 1 of the
[encoder identity objective](encoder-identity-objective.md)) for the three encoder questions: embedding match
(class 1), fingerprint match (class 2), decoder representation (class 3). Read-only on code and run outputs; two CPU
probes on 500 fold-0 training molecules; nothing trained on GPU. Code revision `2227ec1` plus working changes.

Tags: **[probe]** measured in this session, **[local]** from repo docs, code or logs, **[web]** read on the source
page by a web subagent on 2026-11-13, **[est.]** my estimate.

**Status, 2026-11-14.** Refinement 1 (learned, energy-aware fragment model) and refinement 3 (per-peak fragment
targets) ran and lost to the original simulator; simulated pairs mixed into the screen lost to the separate stage,
which stays. GLACIER moved to its own line ([forward models](forward-models/INDEX.md)). Results: [simulated-fragment
stage](../../validation/runs/simulated-fragments.md#variants-of-the-stage).

## Verdict

- **The simulator's largest measured defect is collision energy, and the hand rates leave ranking power unused.** In
  real spectra the intact precursor is seen in .95 of spectra at 15-25 eV and .03 at 50-70 eV; the simulator draws
  the energy token independently of the peaks. A small learned fragment model ranks which fragments appear at
  within-spectrum AUC .84 against .78 for the class rates. Both are fixed by one replacement, about an hour end to
  end.
- **GLACIER is allowed and is the highest ceiling.** MIT code, open weights trained on MassSpecGym (no NIST). The
  note in [external spectra](../external-spectra.md) that calls it NIST-trained and banned is out of date. It costs
  about a day of integration and about 1.5 h of GPU per 2M spectra.
- **Batching by formula does nothing under BCE.** The BCE gradient of a molecule does not depend on its batch mates.
  Isomer families only matter with a batch-coupled term; 85% of run 1's structures already have a same-formula
  partner, so no new simulation is needed.
- **Blanket neutral losses are not worth adding.** They explain as many peaks of a wrong molecule as of the truth.
- **Keep the separate stage.** It is pretraining, so stage-3 weights carry it; mix simulated rows into later stages
  only if the queued fine-tune (`ft-512-gems-3p-simulated`) shows the gain washing out.

## 1. Probes

500 fold-0 training molecules with test adducts (seed 7), up to 4 spectra each (1,573 spectra with an energy; missing
energies are coded −1), `fragment_table` with the simulator's matching (±2 H, two carriers, 10 ppm or .005 Da).
Scratch scripts, not kept.

### Collision energy sets what appears [probe]

| Energy (eV) | spectra | precursor seen ↑ | matched intensity, intact | one cut | two cuts | heavy-atom share of matched fragments |
|---|---|---|---|---|---|---|
| ≤ 15 | 72 | .88 | .50 | .82 | .34 | .72 |
| 15-25 | 315 | .95 | .38 | 1.17 | .68 | .62 |
| 25-35 | 107 | .84 | .33 | 1.03 | 1.09 | .54 |
| 35-50 | 737 | .66 | .25 | 1.16 | .92 | .52 |
| 50-70 | 335 | .03 | .003 | .93 | 1.39 | .38 |

Matched intensity is the sum of base-peak-relative intensities per spectrum. The unexplained share is flat (.53-.65)
across energies. The simulator draws metadata, peak count and unexplained share as three independent draws and the
fragments from energy-free rates, so the energy token the encoder reads is noise on simulated rows and the precursor
appears at .58 everywhere.

### A learned fragment model against the hand rates [probe]

One row per eligible fragment per spectrum (165k rows, observed rate .165), held out by molecule (a fifth):

| Model of "this fragment is observed" | log loss ↓ | AUC ↑ | within-spectrum AUC ↑ |
|---|---|---|---|
| Constant | .438 | .500 | .500 |
| Class rate (the simulator: cuts × ring × hetero × share bin) | .367 | .775 | .778 |
| Class rate × 6 energy bins | .349 | .805 | .791 |
| MLP (2 × 128) on the 8 traits, fragment mass / precursor, precursor, adduct | .323 | .847 | .833 |
| The same with energy | .319 | .851 | .842 |

Intensity of observed fragments (log, held out): R² .07 from the cut count (what the simulator uses), .14 from the
MLP. Intensities stay mostly unexplained by fragment-level traits; bond-level features (the atoms and bond type at
the cut) are the untested next step.

### Neutral losses mostly add chance matches [probe]

| Match | truth: peaks / √intensity | wrong molecule of the nearest mass: peaks / √intensity |
|---|---|---|
| Cut table | .37 / .57 | .11 / .12 |
| Cut table, each fragment also − H2O, 2 H2O, NH3, CO, CO2, H2O + CO | .58 / .73 | .34 / .35 |
| Added by the losses | +.21 / +.16 | +.23 / +.23 |

- The simple losses are already in the table: H2O is a C-OH cut with −1 H, CO2 a carboxyl cut, CO a two-bond ring
  cut, and a sugar loss is a glycosidic cut. The ladder adds three- and four-bond events, and at this tolerance those
  match a wrong molecule as often as the truth.
- Unexplained real peaks are sub-formulas of their molecule for .76; peaks borrowed from another molecule are too
  (.76). At 10 ppm the borrowed noise is not distinguishable from real unexplained peaks by formula, so replacing it
  with sub-formula masses would change nothing the encoder can read.

### Isomer families are already in the draw [probe]

`simulated-fragments-1m/formulas.npy`: 253,513 formulas in 999,998 structures; .85 of structures share a formula with
another, .60 sit in families of 8 or more.

## 2. Refinements, ranked by gain per cost

| # | Change | Class | Evidence | Cost |
|---|---|---|---|---|
| 1 | Learned, energy-aware fragment model replaces the rate table | 2, 3 | probes above | 1 h |
| 2 | GLACIER as the simulator | 2, 3 | MIST .262 → .433 [web] | 1 day + 1.5 h GPU per 2M spectra |
| 3 | Per-peak fragment targets on simulated rows | 2, 3 | design 2; labels are exact and free here | half a day + one chain |
| 4 | Simulated pairs in the stage-3 fine-tune (decoder sees them) | 3 | the decoder's reach is the library too | one fine-tune |
| 5 | Isomer-normalised term over in-batch families | 2 | recall > .9 still ranks the truth first for only .67 | one chain |
| 6 | Fresh spectra each pass | 2, 3 | none; removes repeated rows | +30 min CPU |
| — | Blanket neutral losses, sub-formula noise | | probes: chance-level | not proposed |

One chain is the run-1 loop: stage 26 min, screen 28 min, rank read 2 min of GPU, plus the simulation on CPU.

### 1. Learned, energy-aware fragment model

- **Change.** Fit the MLP above on the 3,000 fit molecules (all spectra) and use its probability as the draw weight,
  with the energy and adduct of the drawn real metadata row. Draw peak count and unexplained share from that same
  row. Replace the cut-count intensity draw by the MLP's predicted log intensity plus the empirical residual. The
  rate table, `fragment_class` and the three independent draws go.
- **Why.** The encoder's energy token becomes informative on simulated rows as on real ones, low-energy spectra keep
  their precursor and large fragments, and the fragments shown are the ones real spectra show (AUC .78 → .84).
- **Test.** Run 1's chain with only the simulator changed, read on run 1's table. Go if novel isomer rank and novel
  bit recall beat run 1 paired.
- **Cost.** Fit: minutes on 4 CPU threads. Simulation unchanged (a 2 × 128 MLP on about 100-500 fragments per
  structure). 56 min GPU.
- **Faster signal for simulator iterations.** The stage encoder's direct-path bit recall on real validation spectra
  before any screen, and the screen checkpoint's recall on simulated against real spectra of the validation
  molecules (the realism read of the design, not run yet). Each is about 2 min of GPU. Run 1 against the baseline
  gives the first point on whether it tracks the screen.

### 2. GLACIER

See [section 5](#5-iceberg-and-glacier). Same pool ids as run 1, same stage and screen, so the comparison isolates the
simulator. If item 1 closes most of the gap this can wait; if item 1 gains little, the limit is realism beyond
fragment choice (intensities, rearrangements) and GLACIER is the answer.

### 3. Per-peak fragment targets

- **Change.** The simulator stores, for each explained peak, which of the molecule's on-bits lie wholly inside its
  fragment (RDKit `bitInfo`; a 128-bit mask over the sorted on-bits). The stage adds BCE between that peak's logits
  (`BitPredictor.head` before pooling) and the fragment's bits, weight .5; unexplained peaks carry no target.
- **Why.** The pooled loss never tells a peak what it is. On real spectra the match is ambiguous (several fragments
  per mass, 63% unmatched); on simulated spectra it is exact. Peak tokens are what the decoder attends to.
- **Test.** One chain. Go on novel bit recall and true mass against the same simulator without the term.
- **Risk.** The screen has no such loss, so the localisation may fade; if it helps, design 2 on real spectra follows.

### 4. Simulated pairs in the fine-tune

- **Change.** A fixed share (a quarter) of fine-tune molecules are simulated pool structures with the marginal as
  the prior; the decoder trains on them too.
- **Why.** It gives the decoder spectrum → structure pairs for unmeasured molecules, which no stage has, and keeps
  the simulated signal alive through stage 3. This is the only item that acts on class 3 directly.
- **Cost.** One fine-tune, a quarter slower or a quarter fewer real rows. Run only after the simulator is settled
  and `ft-512-gems-3p-simulated` is read.

### 5. Isomer-normalised term

See [section 4](#4-the-objective-on-simulated-data).

### 6. Fresh spectra each pass

Six spectra per structure, two per pass, instead of the same two three times. Fragment tables are reused, so the
simulation grows by less than the spectra [est.].

## 3. Where the objective lives

| Placement | Ports to stage 3 | Handoff | Cost to test |
|---|---|---|---|
| Separate stage (today) | Through weights; +.02 isomer rank survives 5 screen epochs; the fine-tune read is queued | Costs screen epoch 0, level at 1, ahead from 2 | 26 min |
| Merged into GeMS pretraining | Through weights, one stage fewer | The same head mismatch (marginal against kNN prior), plus two losses to balance | A full pretraining, hours per variant |
| Mixed into screen and fine-tune batches | Directly: the signal is present to the last step | None: the head sees both priors | +25-30% screen and fine-tune time; real rows no longer have the last word |

- **Recommendation: separate stage.** It is the cheapest loop for simulator and objective changes, and it is
  pretraining in the sense the goal asks for. The handoff cost is one screen epoch and is invisible after a
  fine-tune.
- **Merge only once the simulator is frozen**, and first run the planned stage without GeMS: if the screen is level,
  the replaced-peak stage can be dropped instead of merged.
- **Mix only on evidence of washout** (fine-tune novel p̂ level with the baseline while the screen led). Then item 4
  is the form to try, because it also feeds the decoder.

## 4. The objective on simulated data

- **Formula batches alone are a no-op.** BCE is a sum over molecules; isomers side by side change nothing unless a
  term couples them.
- **Isomer-normalised likelihood, in-batch.** Group each batch by formula (families exist for .85 of structures).
  Per molecule, CE over its family of s(c) / τ with s(c) = Σ_b [c_b log p_b + (1 − c_b) log(1 − p_b)], weight .1,
  on the pooled logits. Shared bits cancel, so the gradient goes to the bits that tell the family apart. Expected
  gain is modest: the diagnosis puts the limit at reach, and this targets only the margin (truth first for .67 at
  recall above .9). The token-head contrast lowered bit precision by .02 [local], so bit precision and
  false-token strength are the stop rows. Rank it after item 3.
- **Per-peak targets** (item 3) are the stronger change: they add information the pooled loss lacks, not a
  re-weighting of the same bits.
- **Class 1.** Nothing here moves it, in either direction (hit@1 .867 → .864 in run 1). Two simulated spectra of one
  structure are independent draws from the same table, so a same-molecule term on them would teach the simulator's
  noise. Leave class 1 to the retrieval loss on real spectra.

## 5. ICEBERG and GLACIER

All [web], repository [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred), LICENSE read: MIT.

| | ICEBERG 2.1 | GLACIER |
|---|---|---|
| What | Two stages: a fragment-graph generator, then an intensity scorer (Goldman et al. 2024; Wang et al. 2025, [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1)) | One pass that detects fragments and intensities ([arXiv 2606.29161](https://arxiv.org/html/2606.29161)) |
| Inputs | structure, adduct, collision energy, polarity | structure, adduct, collision energy |
| Open weights | MassSpecGym-trained (`msg_all`, `msg_simulation`), open download; NIST'23 weights only with a NIST licence | MassSpecGym-trained, open download |
| MassSpecGym cosine / top-1 retrieval | .47 / 64% | .58 / 70% |
| Speed, GPU | 10.8 ms per spectrum | 1.3 ms per spectrum (A5000) |
| Retraining | MAGMa annotation, then two modules; "two GPUs with at least 24 GB" | needs MAGMa labels as a warm-up |

- **Licence and data.** MIT code; MassSpecGym is MIT on its dataset card and excludes NIST by statement. No separate
  terms are stated for the weights. The MassSpecGym-trained weights pass our rules; the NIST ones do not. Not
  verified: the ICEBERG 2 full text and training times. Adducts, speed and the isomer test of the open weights are
  measured in [forward models](forward-models/INDEX.md): GLACIER covers [M+H]+ only, ICEBERG `msg_all` adds [M+Na]+.
- **Evidence.** "MassSpecGym in the Wild" ([arXiv 2606.19624](https://arxiv.org/html/2606.19624v2)): GLACIER
  spectra at five energies for 4M molecules raised MIST's fingerprint Tanimoto from .262 to .433 (hit@1 9.6% →
  40.3%) in the leak-free setting. That is the same recipe as our stage with a better simulator.
- **Leakage.** MassSpecGym is about 99% inside our labelled set [local], so GLACIER has seen real spectra of our
  validation molecules. Simulating pool structures only (no labelled key) keeps validation clean; never simulate
  validation structures with it.
- **When it beats ours.** Now, on realism: our table explains .37 of peaks, draws intensities at R² .07 and has no
  rearrangements. Ours wins on cost (15 min of CPU against about 1.5 h of GPU for 2M spectra [est.]) and on having
  no outside dependency. Use GLACIER when item 1 leaves the novel rows short of their go bars, or directly if a
  free GPU slot of 2 h exists.
- **First step.** GLACIER spectra for 500 training molecules against their real spectra (cosine, and our matcher's
  explained share), minutes of GPU. Then run 1's draw.
- **Retraining on our 2.5M spectra** is out of budget on one 24 GB GPU.
- **Also open** [web]: FIORA (MIT, a model trained on MSnLib, .03 s per spectrum on GPU); FraGNNet (BSD-2, no
  weights found); MassFormer (BSD-2, MoNA demo weights).

## 6. Speed

| Where | Finding | Change | Same results |
|---|---|---|---|
| Simulator | `fragment_table` is 1.1 ms per labelled molecule [probe]; the run spends 7.2 ms per structure per worker (1M, 15 min, 8 workers) [local]. The enumerator is not the main cost | Profile one 500-structure chunk (2 min CPU) before optimising | — |
| Simulator | `pool.names` rebuilds each molecule from its graph, writes SMILES and the metric key; `fragment_table` then parses the SMILES again | Use the SMILES without the key, or build the table from the graph | identical |
| Simulator | `simulated` converts the rate lists (400k ppm, 820k unexplained m/z, sorted) on every chunk: 44 ms per chunk [probe], 1-2% | Convert once before the fork | identical |
| Simulator | Four generator calls per explained peak, 6 µs per peak [probe], about .3 ms per structure | Vectorise per spectrum | same distribution, different random stream |
| Stage | 15 steps/s at 7.3 GB of 24 GB [local]; GPU utilisation not measured | Read `nvidia-smi` during the next stage; under 90% means the loader (per-formula `candidate_formulas`, cached per worker) is the limit, and precomputing the formula choices in the simulator fixes it | identical |

## Probes

Scratch scripts, 4 threads, nice 19, under 2 GB, seconds each: coverage with and without the loss ladder against the
truth and the sampled molecule next in precursor mass; sub-formula enumeration over the heavy-atom counts with free
hydrogens; per-spectrum energy bins; per-fragment rows for the class-rate tables and the MLP (30 epochs, AdamW 2e-3,
test split `molecule index % 5 == 0`); formula groups of `simulated-fragments-1m`.

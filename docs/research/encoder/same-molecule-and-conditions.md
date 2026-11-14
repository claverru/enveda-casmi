# Same-molecule recognition and condition predictability (2026-11-11)

Measured capacity of the current encoder for retrieval, no training. The question was the user's: can the encoder
spot the exact same molecule (class 1, reference spectra exist; class 2, structure in PubChem or COCONUT), and can
the acquisition conditions be read from the spectrum alone. No thresholds are set here; that belongs to inference.

## Answer

- **Controls (added later the same day):** the spectrum hit rate is recognition, not precursor-mass matching (.93 among the rows of the same ±10 ppm window, against .03 by mass alone), but it holds within one instrument kind; timsTOF against other instruments gives .32. At database scale with a ±10 ppm mass filter the true structure is first for .32 of molecules and in the top 25 for .74 (novel .15 and .57). See [controls](#controls-mass-instrument-and-candidate-filters).

- **Spectra (class 1):** within an adduct the encoder already finds the same molecule's other spectra first in
  about 90% of queries against 2.54M training spectra (hit@10 about 97%), across collision energies as well as at the
  same energy. Across adducts it almost never does (5% at best), even within one polarity.
- **Stage:** fine-tuning does not lose this; it improves slightly from stage 1 to stage 3.
- **Fingerprint (class 2):** the true structure is in the shortlist but rarely first: hit@1 about 4%, median rank
  21 of 268,643 structures (about 7,000 at the 85.8M pool's scale), 170 for novel molecules.
- **Conditions:** the spectrum alone gives polarity (.96), instrument (.98), the common adducts (.90) and collision
  energy to about ±7 eV (R² .72), with a GeMS-pretrained encoder that never saw conditions. The cross-adduct failure is
  therefore not ignorance of the adduct: each adduct of a molecule is embedded in a different place.

## Same-molecule probe

Script `scripts/adhoc/probe_same_molecule.py`; runs `probe-same-molecule-s1`, `-s2`, `-s3` under
`outputs/training/` (`summary.md`, `retrieval.parquet`). Fold-0 validation (2,008 held-out molecules, 1,846
structures, 15,706 spectra after dropping repeated peak lists within a structure). Each spectrum of a structure with
at least two spectra is a leave-one-out query (15,107 queries, 1,247 structures). Its references are the structure's
other spectra, scored by cosine against the 2.54M-row training bank plus the references. hit@1 means a reference
outranks every training spectrum. One lineage: stage 1 `pre-clean/encoder.pt` (bank rebuilt from its own
embeddings), stage 2 `encoder-screen-pre-clean`, stage 3 `ft-gate-h`.

| kNN query embedding (precursor token) | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| hit@1, any reference ↑ | .803 | .856 | .862 |
| hit@10, any reference ↑ | .908 | .933 | .937 |
| hit@1, same adduct ↑ | .838 | .891 | .896 |
| hit@1, same adduct, different energy ↑ | .821 | | |
| hit@1, different energy ↑ | .814 | .862 | .871 |
| hit@1, other adduct, same polarity ↑ | .000 | .029 | .046 |
| hit@1, opposite polarity ↑ | .000 | | |
| AUC, best reference against best bank row ↑ | .768 | .821 | .821 |
| best bank row cosine, mean | .987 | .884 | .855 |
| hit@1, pooled peak-token mean instead ↑ | .621 | .775 | .793 |

Empty cells: not read from those summaries. The pooled peak-token embedding is worse than the kNN query at every stage.

| Fingerprint: rank of the true structure among 268,643, from the molecule's predicted bits | Stage 2 | Stage 3 |
|---|---|---|
| Tanimoto (top round(Σp) bits) hit@1 ↑ | .043 | .044 |
| Tanimoto hit@10 ↑ | .389 | .420 |
| median rank, all / novel / relatives ↓ | 25.5 / 260 / 8 | 21 / 170 / 7 |
| cosine hit@10 ↑ | .420 | .446 |
| Bernoulli likelihood hit@10 ↑ | .272 | |

Per spectrum instead of per molecule, the fingerprint ranks are worse (stage 2 Tanimoto median 59). The 85.8M pool
is about 320 times larger than this reference set, so its ranks would be roughly that much larger (an estimate,
not measured).

## Condition probe

Script `scripts/adhoc/probe_conditions.py`; run `probe-conditions-debug` under `outputs/training/`. Encoder
`pre-wsd-cool1/encoder.pt` (GeMS only) with every condition input at GeMS's missing value. Features: the precursor
token and the mean of the peak tokens. Probes: linear and one hidden layer of 512, trained on 200,000 spectra of
structures outside fold 0. Held out: 50,000 spectra of other fold-0 structures (below) and the fold-0 validation
molecules (mostly non-timsTOF, a little lower: adduct .77, energy R² .64).

| Condition | MLP, both tokens | linear, both tokens | simple statistics, MLP | majority |
|---|---|---|---|---|
| polarity accuracy ↑ | .960 | .903 | .737 | .737 |
| adduct accuracy (macro-F1) ↑ | .897 (.579) | .823 (.473) | .679 (.177) | .532 (.063) |
| timsTOF accuracy ↑ | .981 | .952 | .817 | .575 |
| energy, 5 bins ↑ | .771 | .694 | .434 | .319 |
| energy R² (MAE, eV) ↑ | .720 (6.9) | .619 (8.1) | .179 (13.4) | .000 (15.1) |

Simple statistics: peak count, precursor m/z, intensity entropy. Polarity comes from the named adduct's charge;
instrument is the `timstof` flag; energy is the spectrum's mean with span 0 as a single value (the prepared table has
no raw `collision_energy_ev`).

## Controls: mass, instrument and candidate filters

Added 2026-11-11, stage-3 encoder `ft-gate-h` only. Scripts `scripts/adhoc/probe_retrieval_controls.py` (run
`probe-retrieval-controls-s3`) and `scripts/adhoc/probe_database_rank.py` (run `probe-database-rank-s3`), under
`outputs/training/`; the adduct overlap is a Polars count on `data/prepared/spectra-v2-9f0d26c510ae/spectra.parquet`.

**Spectra: the hit rate is recognition, not mass matching, but it is within one instrument kind.** Same-adduct
leave-one-out queries (14,476) against only the bank rows within the query's precursor window:

| Reference | window | rows in window, median | mass-only hit@1 ↑ | encoder hit@1, window rows ↑ | encoder hit@1, all rows ↑ |
|---|---|---|---|---|---|
| same adduct | ±10 ppm | 85 | .106 | .934 | .896 |
| same adduct | ±100 ppm | 528 | .019 | .931 | .896 |
| same adduct, same timsTOF flag (14,416) | ±10 ppm | 84 | .106 | .935 | .896 |
| same adduct, timsTOF against not (1,632) | ±10 ppm | 109 | .034 | .564 | .324 |

- 92.5% of queries have another structure's spectrum within ±10 ppm; picking at random among them gives .03 where
  the encoder gives .93.
- About 4% of failures are rows at other masses: a precursor filter on the bank lifts hit@1 from .896 to .934.
- Across instruments (a timsTOF spectrum against a non-timsTOF one of the same molecule and adduct) hit@1 falls to
  .32 (.56 with the filter).

**Adduct and instrument overlap of the closest-to-test library.** All 251 `enveda-np-examples` structures (1,184
spectra, timsTOF, the test pipeline) also have public spectra (non-`enveda` libraries). 95.3% of their spectra have
a public spectrum of the same structure and adduct (`[M+H]+` 100%, `[M-H]-` 95%, `[M+CH2O2-H]-` 90%, `[M+NH4]+`
93%, `[M+Na]+` 95%, the rarer adducts 43-69%); 98.8% of the molecules have at least one such match. Only 18.7% of
those matches include a timsTOF public spectrum (public spectra overall: 1.9% timsTOF). So for class 1 the adduct
usually matches and the instrument usually does not. The library is chosen to have public spectra, so this is an
estimate given class 1, not of the class share.

**Fingerprint: with a mass or formula filter the rank is mostly small, also at database scale.** Per molecule
(2,008), the predicted fingerprint ranked among candidates with the truth's exact mass (±10 ppm) or formula; the
truth is always a candidate, so this is the class-2 condition. Cosine (probabilities against bits) is a little
better than Tanimoto of the top round(Σp) bits throughout; cosine shown:

| Candidates | subset | candidates, median | hit@1 ↑ | hit@10 ↑ | hit@25 ↑ | median rank ↓ |
|---|---|---|---|---|---|---|
| labelled 268,643, no filter | all | 268,643 | .043 | .446 | | 16 |
| labelled, ±10 ppm | all | 11 | .579 | .948 | | 1 |
| pool 85.8M + labelled, ±10 ppm | all | 4,914 | .315 | .660 | .745 | 3 |
| pool 85.8M + labelled, ±10 ppm | novel | 5,914 | .146 | .472 | .575 | 13 |
| pool 85.8M + labelled, ±10 ppm | relatives | 3,671 | .459 | .821 | .889 | 2 |
| pool 85.8M + labelled, formula | all | 666 | .327 | .686 | .772 | 3 |
| pool 85.8M + labelled, formula | novel | 1,004 | .163 | .513 | .621 | 9 |

The pool is the decoder-pretraining cache (PubChem and COCONUT, labelled keys removed), so the truth enters only
from the labelled set. The mass window needs no formula: at inference it would come from the precursor m/z and the
adduct. For scale, CSI:FingerID reports 34.4% top-1 in formula-restricted PubChem
([retrieval research](same-molecule-retrieval-research.md)); this is the same order on different data.

## Retrieval MRR against de novo

Added 2026-11-11. Script `scripts/adhoc/probe_retrieval_mrr.py`, run `probe-retrieval-mrr-s3-r2` under
`outputs/training/` (`ranks.parquet`, `summary.md`); stage-3 encoder `ft-gate-h`, de novo from its 2,008 × 32
re-validation `rv-ft-gate-h`. The competition metric (MRR@25) of two retrieval lists, both limited to candidates
within ±10 ppm of the molecule's median measured neutral mass (no formula, no truth):

- **Spectral (class 1):** the molecule's spectra against the training bank and the other validation molecules'
  spectra, its own excluded; structures scored by their best cosine. Its truth is reachable only through the same
  structure's spectra from another library (308 molecules, "with references").
- **Fingerprint (class 2):** predicted probabilities by cosine against the 85.8M pool and the labelled structures
  (median 4,940 pool candidates); the truth is always in the database here.

| Subset | molecules | de novo MRR@25 ↑ | spectral MRR@25 ↑ | fingerprint MRR@25 ↑ | fingerprint hit@1 ↑ | best of the three per molecule ↑ |
|---|---|---|---|---|---|---|
| all | 2,008 | .147 | .136 | .440 | .322 | .538 |
| novel | 924 | .077 | .141 | .249 | .147 | .368 |
| relatives | 1,084 | .207 | .131 | .603 | .471 | .684 |
| with references | 308 | .100 | .884 | .343 | .224 | .897 |
| with references, timsTOF | 27 | .068 | .889 | .494 | .333 | .895 |
| without references | 1,700 | .156 | .000 | .457 | .339 | .473 |

- Given the structure is in PubChem or COCONUT, fingerprint retrieval scores three times de novo (.440 against .147),
  twice on novel molecules (.249 against .077). Given another library's spectra exist, spectral retrieval scores .884.
- "Best of the three" is a per-molecule oracle, a bound for a combination, not a method.
- Caveats: validation molecules are all labelled structures, so every one is "in the database" (the class mix of the
  test is hidden); references from other public libraries can be re-deposits of the same measurement, so the
  spectral number is optimistic for timsTOF test spectra against public references (per-spectrum cross-instrument
  hit@1 was .32 above); the timsTOF row has 27 molecules.

## Unified list under simulated classes

Added 2026-11-11. Script `scripts/adhoc/probe_unified_list.py`, run `probe-unified-list-s3` (`rows.parquet`,
`summary.md`); encoder `ft-gate-h`, 2,008 fold-0 molecules, de novo regenerated in the probe (32 samples, ranked by
count; .144 here against .147 in `rv-ft-gate-h`, different draws). The three lists of the retrieval-MRR probe, top 26
kept, merged with no threshold: round-robin interleaving (spectral, fingerprint, de novo or fingerprint first), or
every candidate by its predicted-fingerprint cosine. Simulated class 1: the 308 molecules with another library's
spectra, truth kept everywhere; class 2: truth dropped from the spectral list; class 3: dropped from the spectral and
fingerprint lists. MRR@25:

| Simulated class | molecules | de novo ↑ | spectral ↑ | fingerprint ↑ | interleave S, F, D ↑ | interleave F, S, D ↑ | fingerprint cosine ↑ |
|---|---|---|---|---|---|---|---|
| class 1 | 308 | .104 | .884 | .342 | .866 | .564 | .316 |
| class 2 | 2,008 | .144 | .000 | .438 | .240 | .391 | .377 |
| class 2, novel | 924 | .071 | .000 | .249 | .138 | .206 | .193 |
| class 3 | 2,008 | .144 | .000 | .000 | .056 | .056 | .148 |
| class 3, novel | 924 | .071 | .000 | .000 | .031 | .031 | .066 |
| mix 16/45/39 | | .138 | .142 | .252 | .268 | **.288** | .278 |
| mix 28/20/52 | | .133 | .248 | .183 | **.320** | .265 | .241 |

- Every merge roughly doubles de novo alone under both mixes (.27-.32 against .13-.14).
- No merge without a class decision serves all three classes: interleaving costs class 3 most of its de novo score
  (.144 → .056) and the second list's class; one fingerprint-cosine score keeps class 3 (.148) but loses class 1
  (.316 against .884).
- With the right list per class (spectral, fingerprint, de novo) the mixes would score .394 and .410, so the class
  decision is worth about .1 over the best fixed merge.
- Rescoring de novo candidates by predicted-fingerprint cosine instead of count is level (class 3 .148 against .144,
  novel .066 against .071).

## Class 1 at test conditions (`enveda-np-examples`)

Added 2026-11-11. Script `scripts/adhoc/probe_class1_timstof.py`, run `probe-class1-timstof-s3-r2`
(`ranks.parquet`, `summary.md`). The 245 `enveda-np-examples` structures (1,173 timsTOF spectra, the test pipeline)
query only public spectra (non-`enveda` libraries) within ±10 ppm of the molecule's median neutral mass (101,771
spectra), public spectra with one of the query's peak hashes removed; structures ranked by their best pair score.

| Subset | molecules | entropy MRR@25 ↑ | cosine MRR@25 ↑ | encoder MRR@25 ↑ | encoder, timsTOF flag off MRR@25 ↑ | encoder, flag off hit@1 ↑ |
|---|---|---|---|---|---|---|
| all | 245 | .923 | .931 | .921 | **.940** | .898 |
| held out from the encoder (fold 0) | 59 | .939 | .944 | .935 | **.963** | .932 |
| a timsTOF public spectrum exists | 71 | .991 | .991 | .979 | .993 | .986 |
| no timsTOF public spectrum | 174 | .895 | .906 | .898 | **.918** | .862 |

- At the molecule level class 1 works across instruments: .90-.94 MRR with no timsTOF reference, against .32 per
  spectrum earlier (several spectra per molecule, all adducts in the window, the mass filter).
- Training-free scores (spectral entropy and cosine on 0.01 Da bins) are as good as the encoder; the encoder with
  its queries' timsTOF input set to 0 is best (+.019 overall, +.028 held out), so the timsTOF input pushes timsTOF
  spectra away from their public references.
- Caveats: the library's structures are chosen to have public spectra, and most were in training (fold-0 rows are
  the clean ones, 59 molecules).

## Class separability

Added 2026-11-11. Script `scripts/adhoc/probe_class_separability.py` (CPU), run `probe-class-separability-s3`, on
the lists saved by `probe-unified-list-s3-lists` (same protocol as above, 4,324 molecule × simulated-class rows).

| Feature | AUC, class 1 against the rest ↑ | AUC, class 2 against class 3 ↑ |
|---|---|---|
| best spectral cosine | **.869** | .500 |
| best minus runner-up spectral cosine | .669 | .500 |
| best fingerprint cosine | .524 | .569 |
| best fingerprint cosine minus best de novo cosine | .557 | **.574** |
| best fingerprint candidate also generated de novo | .537 | .562 |
| de novo vote share of the top candidate | .496 | .500 |

- Class 1 is visible in the spectral score; class 2 and class 3 are nearly indistinguishable from these lists: with
  the truth absent from the database, the fingerprint list still offers candidates that look as good.
- A multinomial logistic regression on the 11 features (5-fold by structure), its probabilities adjusted to each mix,
  orders the lists. MRR@25 weighted by mix:

| Mix (1/2/3) | best fixed merge ↑ | probability-weighted reciprocal-rank fusion ↑ | round-robin by probability ↑ | true-class list ↑ |
|---|---|---|---|---|
| 16/45/39 | .288 (interleave F, S, D) | **.324** | .316 | .393 |
| 28/20/52 | .319 (interleave S, F, D) | .324 | **.328** | .408 |

- The learned ordering gains .005-.036 over the best fixed merge and works under both mixes; the remaining gap to
  the true-class oracle (.07-.08) is the class 2 / class 3 decision.

## Decoder likelihood of database candidates

Added 2026-11-11. Script `scripts/adhoc/probe_candidate_likelihood.py`, run `probe-candidate-likelihood-s3`
(`candidates.parquet`, `summary.md`), on the lists of `probe-unified-list-s3-smiles`. Each fold-0 molecule's top 6
fingerprint-list and top 5 de novo candidates (22,041 graphs) are scored by `ft-gate-h`'s denoiser conditioned on
the molecule's tokens: the mean over noise steps 5-25 and two seeds of the clean bonds' and hydrogens'
log-probabilities, plus the formula head's log density. No training.

| Feature | AUC, class 2 against class 3 ↑ |
|---|---|
| best database likelihood | .501 |
| best database likelihood minus best de novo | .541 |
| best per-pair likelihood | .540 |
| predicted-fingerprint cosine, for reference | .569 |

| Re-ranking class 2's database top 5 (truth among them, 1,159 molecules) | hit@1 ↑ |
|---|---|
| predicted-fingerprint cosine | **.557** |
| likelihood | .412 |
| per-pair likelihood | .402 |

- Negative: the decoder's fixed-noise likelihood does not tell whether the database holds the truth, and ranks the
  database candidates worse than the predicted fingerprint does. Pretraining on the pool has not made the decoder
  a usable judge of database membership in this form.
- Not tried: comparing only candidates of one formula, or higher noise levels (the summed score mixes molecule size
  and formula with structure).

## Notes

- The conditions probe failed twice with `CUDA driver error: device not ready` in `PackedLayout.unpack` and ran to
  completion with `CUDA_LAUNCH_BLOCKING=1`; an asynchronous-execution issue on that path, not yet diagnosed.
- Related: [pool memory retrieval](pool-memory-retrieval.md) (the structure-tower route, E1, failed tonight),
  [overnight log](../../ongoing/autoresearch/width-512-night.md).

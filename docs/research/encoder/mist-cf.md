# MIST-CF against our encoder for formula prediction (2026-11-14)

MIST-CF (Goldman et al. 2023, [arXiv 2307.08240](https://arxiv.org/abs/2307.08240), code MIT) ranks candidate
formula and adduct assignments for a spectrum with a formula transformer over subformula-annotated peaks. It does
not generate formulas: candidates come from mass decomposition, pruned by a fast filter model. Tested as the formula
step of the formula → MIST → decoder design; **closed, no go**: our encoder's formula head is better.

## Checkpoints and licence

| File | sha256 |
|---|---|
| `data/external/mist-cf/mist_cf_msg.ckpt` (formula transformer) | `53345744860a92ed2c3cb4a9326313d1d50d38011e178f33e02a12ac0dbea729` |
| `data/external/mist-cf/mist_cf_fast_filter.ckpt` (fast filter) | `7e26802251551a23904cd57f3f2f691dfd4aefc8fd4c8fba8e5ee2059c624791` |

From the Hugging Face dataset `roman-bushuiev/MassSpecGym` `models/` (MassSpecGym v1.5, MIT), trained on
MassSpecGym, so allowed. Port: `src/enveda_casmi/mist_cf/` (`model.py`, `annotation.py`, `inference.py`), removed
with `probe_mist_cf_formulas.py` and `build_mist_cf_annotations.py` on 2026-11-24 (in git history). A later review
found the port's attention added +1 to padded peaks' scores instead of masking them, so batched scoring of candidates
with different peak counts was off; the comparison below ran with that port.

## Comparison

`scripts/adhoc/probe_mist_cf_formulas.py`, released weights, validation-300 (485 spectra), the encoder
`encoder-screen-512-gems-3p`; output `outputs/experiments/mist-cf/validation-300/` (`summary-full.json`,
`summary-alphabet.json`). Formula top-1 ↑, same candidate list for both models:

| Candidates | Spectra | Encoder | MIST-CF | Fusion |
|---|---|---|---|---|
| Our full 10 ppm enumeration (`formulas.candidate_formulas`) | 485 | **.920** | .206 | .866 |
| Restricted to MIST-CF's element alphabet | 485 | **.901** | .831 | .897 |
| Alphabet, trained ions outside MassSpecGym training | 152 | **.855** | .789 | .842 |
| Alphabet, outside MassSpecGym, novel | 82 | **.854** | .829 | .841 |
| Alphabet, [M+K]+ / [M+NH4]+ | 29 / 24 | .897 / .917 | .483 / .500 | .828 / .875 |

- On our full lists MIST-CF collapses: it was trained on a narrower alphabet and shorter candidate lists.
- On its own alphabet it is 3-7 points below the encoder, and the fusion never beats the encoder alone.
- The fast filter keeps the truth for 78-84% of spectra, so it would also cap recall.
- The encoder scores every enumerated formula in closed form (median 84 within 10 ppm, 38,077 at 700-1,300 Da), so
  it needs no filter.

Fine-tuning MIST-CF on our data was not tried; nothing here suggests it would pass .90.

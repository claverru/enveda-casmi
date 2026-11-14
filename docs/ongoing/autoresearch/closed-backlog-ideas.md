# Closed backlog ideas

Moved from `docs/backlog/untried-ideas.md` on 2026-11-03; the full earlier text is in
`outputs/doc-snapshots/untried-ideas-2026-11-03.md`.

- Built and kept: isomer-weighted bit loss and same-formula rank rivals (`isomer-head-e5`), the light peak
  encoder with live kNN (`light-e5` onward), peak-difference attention bias, the kNN formula vote (top-1 .71
  to .78 on 299 molecules), the live-table refresh before each validation, Tier A plausibility rules
  (`inference/plausibility.py`), the hydrogen head and bond solver (`hydrogen-e5`, replacing post-hoc valence
  repair and the feasible-draw idea), FRIGID as a frozen draft decoder (`frigid-e5`), and decoder pretraining
  (`pretrain-coconut`).
- Training-data cleaning: exact repeats of a structure's top 100 peaks are .55% of training rows and are
  dropped; identical peaks under different formulas are .15% and kept; no training spectrum matches a validation
  spectrum exactly.
- SAFE string decoder (`safe-e5`, `hybrid-e5`): grammar-masked SAFE decoding from our tokens never gave usable
  drafts, 11% valid at epoch 1 of `hybrid-e5`. Superseded by FRIGID. Code removed on 2026-11-05; the last copy is
  `outputs/training/pretrain-5m-rewire/code/enveda_casmi/modeling/safe_decoder.py`.
- Pointer decoder (`modeling/pointer_decoder.py`, action sequences over atoms and bonds): no run of it is recorded
  here or in `outputs/training`; code removed on 2026-11-05, last copy beside the SAFE decoder's.
- Refactor of 2026-11-05: the SAFE, pointer and DreaMS removals above, plus the frozen kNN mode, with every config
  field, script and branch that only they used; duplicated training, data and inference code was merged
  (`training/losses.py`, `training/runs.py`), and maintained Python went from 7,621 to 6,212 lines. On CPU, in eager
  mode with fixed seeds, every behavioural check (model structure and initial weights, batches, losses and gradients,
  sampling, generation with and without FRIGID, validation logs, optimisers, the training scripts' trainers and
  outputs) matched the old code exactly, and both pretrained decoders loaded with the same missing keys;
  `torch.compile`, CUDA graphs and the GPU were not exercised. `outputs/backup-2026-11-05-before-refactor` is not the
  pre-refactor `src`: its `src` and `configs/baseline.yaml` predate joint hydrogens, while its `scripts/` and `docs/`
  match. The reference `src` is `outputs/training/pretrain-5m-rewire/code/enveda_casmi`. The CPU NaN those checks
  hit (the attention fast path under the `-inf` key mask) is avoided by `LightPeakEncoder`, which disables the fast
  path.
- Final-step sharpening: sampling temperature .5 or sharpened last steps did not recover medium molecules from
  t=20 and cut validity to 28% (size investigation on `intensity-e5`).
- Batch memory limit: `MAX_BATCH_PAIRS` is 150,000 and the light encoder replaced the live DreaMS runs that spilled
  VRAM.
- Deeper light encoder: `deep-e5`, worse and 13% slower. PubChem-absent validation: built as `just novelty`, kept
  out of validation because without retrieval every held-out structure is equally unseen.
- DreaMS: live fine-tuning collapsed (`live-b128-e5`), and the light encoder matched it, so its domain mismatch
  no longer matters. Code removed on 2026-11-05 with everything that only served it: the cached and live encoder
  modes, the frozen kNN files (`embed.py`, `neighbours.py`, `model.neighbours: frozen`), `extract_dreams_weights.py`
  and `trainer.encoder_learning_rate`. The last copies are `outputs/training/pretrain-5m-rewire/code/` for `src` and
  `outputs/backup-2026-11-05-before-refactor/scripts/` for the scripts.
- Encoder night 2026-11-03/04 (rows `massprior-e5` to `fold4096-e5`): the light encoder frequency grid became
  exact mass-defect banks (`massdefect-e5`, kept; doubling them in `dense-e5` added nothing); annotated peak tokens
  were built (`subformula-e5`) and gave nothing at 20% more training time. Also closed by measurement: focal,
  asymmetric and listwise fingerprint losses, test-time augmentation and other spectrum aggregation (research
  agent, [Light encoder ideas](../../research/encoder/light-encoder-ideas.md)).
- Formula draw split, measured 2026-11-04 on `unfold-e5` (scratchpad `diag_draws_*.py`): the truth ranks first for
  454 of 503 molecules, 2-5 for 32, 6-20 for 10, lower for 6, absent for 1; the top formula's probability is
  above .9 for 87%. Draws are with replacement from softmax(score), so 14.2 of 16 samples land on the truth on
  average. All 16 on the top formula adds 1.4% samples on the truth; spreading samples over ranks 2-5 raises
  coverage from .945 to .966 but costs 4-12 found molecules under an independent-sample model. Current rule
  kept; the formula headroom is ranking quality.
- Closed by the [generation audit](../../research/evaluation/generation-audit.md), 2026-11-04: reranking by decoder likelihood
  (MRR .38 against .60 for the rank score within the candidate pool), a formula-probability ranking term, scoring the
  spanning tree by bond probability, and decoding the sampled or argmax graph instead of the solver changed nothing
  or hurt.
- Exact hydrogen inputs, built 2026-11-07. `implicit_hydrogens` (smallest allowed valence that fits the bonds,
  clipped at 3) gave methane's carbon 3 hydrogens, hypervalent iodine (`O=I(=O)c1ccccc1`, valence 3 or 5 in RDKit) 3
  instead of 0, and bracket P/S hydrides whose valence is above the smallest fit (`O=[PH2]O`, `C[SH2]C`) too few.
  `chemistry.graph_hydrogens` replaces it: iodine gets valences 1, 3 and 5, the smallest-fit counts are raised by
  valence steps until they reach the stored formula total, and the per-atom classes go from 4 to 7 (0-6, the
  largest valence), so nothing is clipped. Collate (`data/dataset.py`) passes the stored totals, FRIGID repair
  (`inference/generation.py`) the draft's own; a graph that cannot reach its total raises. `MAX_VALENCES` follows
  `ALLOWED_VALENCES` (iodine 1 to 5, used by the capacity input and the solver's slack fallback); hydrogen marginals
  are unchanged, padded with zeros. Decoders trained before it cannot be loaded: the hydrogen head and input
  embedding change shape. Checked against RDKit `GetTotalNumHs` (scratchpad `measure.py`): all
  268,643 labelled structures are unchanged and exact before and after; 15,000 store rows, canonical tautomers in
  the cached atom order, exact after, 6 molecules (11 atoms) wrong before. Cache samples of 200,000: 62 molecules
  (65 atoms, .031%) change in the 5M cache and 59 (60 atoms) in the full one, all hypervalent iodine; a 60,000-row
  store sample had 20 hypervalent iodines, one P hydride and no atom above 3 hydrogens. Not exact when the missing
  hydrogens could sit on more than one P, S or I atom: the lowest-index one takes them (`OP(O)CC[PH2]=O` is
  misassigned); no such molecule in the 415,000 sampled. Making that exact needs per-atom data in the caches.
  Decoding still builds molecules with RDKit's default valences (`molecule_from_graph`), so a sampled hydride
  loses its extra hydrogens.
- Known structures and library search (closed 2026-11-11): built as the spectral and fingerprint lists of the
  inference (`src/enveda_casmi/inference/retrieval.py`): the kNN bank's structures by spectrum-embedding cosine, and
  the labelled set plus the 85.8M PubChem + COCONUT pool by predicted-fingerprint cosine, both within ±10 ppm.
  timsTOF evaluation set .381 → .607 ([timsTOF evaluation set](../../research/evaluation/timstof-eval-set.md)).
- Analogue channel (closed 2026-11-11): mass-shifted entropy analogues as ranking features, from the public
  notebooks. Strong on the validation fingerprint list (hit@1 .639 → .698), but inside the candidate scorer it did
  not transfer to the timsTOF set (natural-product subset .806 with it against .864 without) and cost 7.6 min of
  25.5 on the T4; removed ([analogue channel](../../research/encoder/analogue-channel.md)).


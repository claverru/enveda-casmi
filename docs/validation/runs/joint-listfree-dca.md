# Joint on the list-free encoder with DeepCrossAttention (2026-11-24)

Status: stopped at epoch 6 (below); history. Superseded by the definitive joint of the [upstream rebuild](upstream-rebuild-reads.md#definitive-joint-recipe).

The joint retrained on the encoder picked after the 2026-11-23 overnight queue and the 2026-11-24 bug fixes, with
DeepCrossAttention residuals (user, 2026-11-24).

- **Encoder:** `encoder-screen-roles-formula-chain-listfree/averages/e5-11-bank.ckpt`: run 5's epochs 5-11 weight
  average (list-free chain formula head, no detector), kNN bank rebuilt by `validate_encoder.py --save`. Against the
  previous encoder on the fixed reads: formula top-1 +.023 ± .006, top-4 NLL −.115, bits and isomer RR level, timsTOF
  retrieval 4.033 against 3.953 ([encoder queue](encoder-roles-queue.md)).
- **Formula path:** `modular/formulas.FormulaState` serves both heads (candidate scores, ranked lists, loss); ported in
  `modular/joint.py`, `train_joint_pipeline.py`, `evaluate_joint_pipeline.py`, `build_joint_annotations.py`,
  `scripts/pipeline/joint_novo.py` and `crossencoder/queries.py`. The chain's candidate log-probabilities match its
  exact enumerated scores; the joint's formula loss is the chain loss on jittered-mass masks.
- **Annotations:** `joint-annotations-64-roles-listfree` (truth plus the chain beam's best three with votes).
- **DeepCrossAttention** (arXiv 2502.06785, `model.cross_residuals`, `--cross-residuals`): in the encoder's three peak
  layers, MIST's four pair-attention layers and the decoder's five graph layers, each self-attention's query, key and value inputs are GRN-v3 mixtures
  (`attention.DepthMixer`: per-dimension weights plus a ReLU input gate) of all earlier layer outputs. Initialised as
  the plain residuals (encoder, pre-norm: ones over input and increments; decoder, post-norm: all weight on the latest
  output; gate N(0, 1e-5) so its gradient is alive); max output change at init 4e-5 (encoder) and 1.5e-4 (decoder);
  every mixer weight and gate gets a gradient and moves in a 300-step smoke. Edges and globals of the graph layers are
  not mixed. Cost: 1.42 steps/s against 1.30-1.41 for the previous joint (encoder and decoder only).
- **DCA in MIST too** (user, 2026-11-24 10:15): its four post-norm pair-attention layers get the same three mixtures
  (`Mist(cross_residuals=True)`, `Mist.with_cross_residuals()` in `JointModel.released`; 43,008 parameters, all weight
  on the latest output at the start). On the fine-tuned MIST the hidden state moves by at most .0028 (scale 1.48) at
  init, and every mixer parameter gets a gradient. The joint was restarted with it at 10:18; the first start
  (encoder and decoder only) was stopped in epoch 0.
- **Recipe:** as `joint-roles-1e-4`: encoder and decoder at 1e-4, MIST weight .5, 16 spectra a molecule, epoch
  validation; at least 6 epochs, then two epochs in a row below the best p̂ (counted from epoch 2), at most 12
  (22,812 steps); one-epoch cooldowns from the best two epochs; pick by p̂; then the 2,016 × 16 deciding read.
  Controller `outputs/training/logs/joint-dca-chain.py`, log `joint-dca.log`. Started 2026-11-24 10:18 (1.33 steps/s, about 24 min an
  epoch).
- **Baseline** (the previous joint `joint-roles-1e-4/cooldown-epoch/step-7604`, read on the fixed code,
  `joint-reads-fixed/joint-roles-1e-4`): deciding slice (503) found@16 .235, p̂ .101, MRR .179, formula top-1 .893.
- **Attribution:** this run changes the encoder, the formula head, DCA and the bug fixes at once; a no-DCA twin is the
  read that separates DCA.
- **Not ported yet:** the Kaggle kernel and `inference/pipeline.py`; the joint cannot ship until they read the chain
  head and DCA.

## Stopped at epoch 6 (user, 2026-11-24 13:05)

Stopped to finish the encoder first and train one final joint afterwards ([plan](one-model-ranker/pack-after-joint.md#strategy-user-2026-11-24)).
In-loop p̂ by epoch (256 molecules × 16): .068, .074, .077, .082, .091, .094 (still rising); found@16 .245, .237, .247,
.249, .274, .272; encoder formula top-1 .901-.909 throughout with no collapse (the previous joint fell to .821 at its
epoch 6); timsTOF retrieval 4.02-4.08. Epoch checkpoints 1-6 are kept (`checkpoints/step-1901` to `step-11406`); no
cooldown, pick or deciding read was run.

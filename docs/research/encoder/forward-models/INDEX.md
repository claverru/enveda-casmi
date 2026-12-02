# Forward models: GLACIER and ICEBERG

GLACIER and ICEBERG ([coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)) as a spectrum simulator and a same-formula
scoring channel, from the first CPU assessment (2026-11-13) to the ICEBERG intensity fine-tune (2026-11-19). The later
fine-tunes are in [GLACIER fine-tune](../../../validation/runs/glacier-finetune.md) and [ICEBERG generator fine-tune](../../../validation/runs/iceberg-generator-finetune.md); the bets are in [forward-model bets](../forward-model-bets.md).

| Read when | Document |
|---|---|
| Checking whether GLACIER and ICEBERG are usable (verdict, licences, adducts/instruments/CE, speed, 3090 port, isomer test, simulation), reading the **2026-12-02 natural-product bottleneck diagnosis**, or reading the **fold-0 sqrt retrain postmortem** (training curves, paired flip/bootstrap CIs, why `enveda-180` token did not fix `reframe` QTOF, ranker `height.sqrt()` & wider-store token cost, stop-retraining verdict) | [Assessment](assessment.md) ([NP bottleneck 2026-12-02](assessment.md#natural-product-bottleneck-and-what-could-fix-it-2026-12-02), [Fold-0 sqrt postmortem](assessment.md#fold-0-sqrt-retrain-why-it-did-not-help-2026-12-02)) |
| Reading the GLACIER rerank of the submission shortlist: the first probe, version 2 (fine-tuned GLACIER, four adducts) and its submission, same-formula pool candidates (headroom, design, full run), version 4 with MIST, version 5 with database memberships and on the joint de novo list | [GLACIER rerank versions](glacier-rerank.md) |
| Reading the ICEBERG port (DGL-free, speed), rule 6 and its end-to-end check, or the intensity fine-tune of 2026-11-19: environment, data and split, generator stage, training, results, port check, blend with fine-tuned GLACIER, open points | [ICEBERG port, rule 6 and intensity fine-tune](iceberg.md) |

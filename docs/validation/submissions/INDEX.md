# Submission records

Build notes, checks and diagnoses of single Kaggle submissions. Scores and lineage are in the [submission ledger](../submissions.yaml).

| Read when | Document |
|---|---|
| Reading the three ICEBERG submissions of 2026-11-19 (fine-tuned ICEBERG as rule 6 on submission 19's fast base, z-form term at w = .3): agreement, confidence and frozen rank-1 rules, the stand-in check, scores | [ICEBERG submissions](iceberg-submissions.md) |
| Asking why joint v4 (sub 19, .431) beat joint v6 (sub 23, .423): what differs (carrier MIST, residual code line, resumed run, v15 refit), matched reads of bits, adducts, de novo and tables, and the v6-only board test | [v4 against v6](v4-v6-comparison.md) |
| Reading the read-only code audit of submission 18: the kernel matches its design, four confirmed mismatches on the local side (`old` arm scored by a refitted scorer, `blend_cosine` from `ft-512-b3`, union fitted on those rows, gate pre-ranker on mined lists), the like-for-like read, plausible causes and the checks that would confirm them | [Submission 18 audit](submission-18-audit.md) |
| Finding why submission 18 dropped −.036 without spending submissions: what is ruled out (kernel files, pre-ranker refit, scorer revert, de novo crowding), what the commit outputs show, and the four-kernel E180 replay comparison | [Submission 18 diagnosis](sub18-diagnosis.md) |
| Reading the ICEBERG A/B (submission 12 plus a released-ICEBERG entropy term on the open-regime [M+H]+ top 25, rule 6): what changes, upload and commit-run steps for the Kaggle Inference session, checks before submitting, runtime | [Submission: ICEBERG A/B](submission-iceberg.md) |
| Reading the next submission candidate: version 3 GLACIER rerank plus same-formula pool candidates and the fine-tuned MIST fingerprint, refit, gate, packaging and checks | [Submission: bet 4 and MIST](submission-bet4-mist.md) |

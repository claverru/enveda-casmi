# Forum clues on tracking the board locally, 2026-11-18

Read-only sweep of the competition forum (all 167 threads with comments, fetched 2026-11-18), three notebooks
the threads link, and four public GitHub repositories found by web search. Nothing was run on project data.
Thread links are `D/<id>` = `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<id>`.
Grades: **[numbers, n]** figures given, with the number of board submissions behind them; **[claim]** no
figures; **[host]** organiser statement. All board figures are other teams' reports, unverified by us.

## Verdict

- **Nobody outside shows a local set that tracks the board in size.** The best evidence is ordering over three
  submissions, or one single-submission match. Reported local-to-board transfer runs from about 1/2 to 1/30,
  and three teams report sign flips. Several teams reach our conclusion in their own words (documented truths
  are too easy; D/745952, D/751300, D/759873, D/752735).
- **Hosts refused the class breakdown twice** (D/745758, D/750684) and said nothing on how class-2 molecules
  were chosen, their sources or documentation level.
- **New to us, and concrete:** list density in the class-2 simulation (row 1), a MassSpecGym-membership control
  for forward models (7), a truth-absent control for library evidence (8), and four teams' board reads that
  PubChem-only truths are close to absent (2). One unsupported claim of exact prediction over 15 submissions (15).

## Clues new to us

| # | Clue | Who, where | Evidence |
|---|---|---|---|
| 1 | **A class-2 simulation must keep production list density.** Shrinking the curated pool to make truths unreachable left tier 1 filling a median 10 of 25 slots where the real run fills 25, so lower tiers got ranks they never get in production: predicted +15%, board +.002 (.230 → .232); a tier-1 cap read flat locally and cost .003. Fix: remove from pool and library only the scored structures, keep everything else, half reachable and half not | Isaackjoshua, [README](https://raw.githubusercontent.com/Isaackjoshua/casmi-2026/main/README.md) | [numbers, 2] |
| 2 | **Reachable truths sit in the curated pool; PubChem-only truths are near absent.** Board effect of adding PubChem: +.002 and "implied reachable share .94-1.05" (Isaackjoshua); +.002 full, +.001 tail-only (DancingLumberjack, D/742088); +.113 local against +.003 with a 97M pool (Pathik Patel, D/752735); fixed-slot PubChem inserts +.01 to +.02 local, board .295 → .288, "almost none exist only in PubChem" (Bull, D/748524). Against a simple reading: ordering the curated pool first with PubChem at fixed slots lost too, .367 → .345 (Sophie, D/758541) | four teams | [numbers, 1-2 each] |
| 7 | **MassSpecGym-membership control.** ICEBERG re-ranking gave +.02 on simulated class 2, about 0 on structures outside MassSpecGym; class-2 and class-3 truths cannot be in it | Bull, D/748524 | [numbers, local only] |
| 8 | **Truth-absent control for library evidence.** A library bonus read +.09 to +.11 on 234 np-examples molecules with references; with the truth removed it cost .07 to .30, because 35% of queries have a wrong isomer at cosine ≥ .7. Board: .360 → .361 | Sophie, D/758541 | [numbers, 1] |
| 9 | Curated-database membership flags "looked great on public holdouts and hurt on the leaderboard"; holdout molecules are over-represented in curated databases | Udam Liyanage, D/743254 | [claim, about 30 submissions overall] |
| 10 | Two proxies, each right on different changes: a public-library class-2 holdout and a small timsTOF natural-product panel; the panel was the better predictor for natural-product chemistry changes. Offline gains under about .03 were invisible on the board. Panel gains shrink by the isomer-limited share (about a third) and by overlap with existing features | Udam Liyanage, D/743254 | [claim] |
| 11 | "Thin class 1" bench (truths keep 1-5 library spectra): added generated candidates pushed the truth off rank 1 in 18 of 270; this bench was their first to see a −.010 board loss. Used as a safety check, "not calibrated" | Aryan Awasthi, D/752356 | [numbers, 1] |
| 13 | Three-class simulation from every held-out structure (1,250: 250 np-examples, 600 in COCONUT and outside MassSpecGym, 400 outside COCONUT; class 3 removes Tanimoto ≥ .7 neighbours from library and pool; 5 draws). Shares 28/20/52 fitted on "several" submissions; the next submission read .334 against .322. Seed alone moves class 2 by about .02 | Bull, D/748524 | [numbers, 1 out of sample] |
| 14 | Ranker scored with a model other than the one its rows came from: board .216 → .199 | Aryan Awasthi, ranker notebook | [numbers, 1] |
| 15 | **A mock scorer tuned against own submissions.** Holds out "a few hundred" training molecules and tunes the scoring until predictions match; claims it "predicted exactly the last 15 or so submission scores". No set description, no figures. Same recipe in kind as the public line: fitted to the board, not derived | Tra Crew, D/751356 | [claim, 15] |

## Outside agreement and conflict with our sets

Same kind as sets we already hold (NP 59/60, E180, spike-ins; [local-board calibration](../evaluation/local-board-calibration.md)).
Our board reads cut both ways too: E180 put sub 18 above sub 16 (with rows 3-5, against row 6), and our
natural-product slices misordered other pairs (against row 3).

| # | Report | Who, where | Evidence |
|---|---|---|---|
| 3 | **Chemistry of the rows matters more than instrument or mask.** "Random timsTOF library compounds" held out of training (Enveda-180 by our inference) ordered three rankers opposite to the board; `enveda-np-examples` with own spectra hidden ordered them right (class 2 .663 / .736 / .758 against board .292 / .331 / .339). Ranker training rows moved more than the model (.061 against .014, both local on np-examples). Their caveats: the public ranker may be fit on np-examples-like rows, and a later +.028 there scored .339 → .336; they now treat gains under .03 as unproven | shiferaxa, [README](https://raw.githubusercontent.com/shiferaxa/casmi26/main/README.md), [plan log](https://raw.githubusercontent.com/shiferaxa/casmi26/main/docs/plan.md) | [numbers, 3 + 1] |
| 4 | Same direction: a non-timsTOF natural-product hard set (MassBank/MoNA) called the board "three times" where a timsTOF proxy over-promised. "Chemistry match matters more than instrument match" | Isaackjoshua, README | [numbers, 3] |
| 5 | Enveda-180 is Enamine screening compounds; "a plant isolate almost never has a library match there, only chemical neighbours" | Aaron Kanzer, D/755965 | [claim] |
| 6 | **Conflict with 3-5:** Aryan Awasthi decides only on 490 Enveda-180 structures without public spectra (S2), because priors fail there. Popularity alone ranks the truth first for 67% of np-examples, 18% of public-library molecules, about 0% of S2 (top 25: 99% / 53% / .7%). His board read of the prior sits between: +.50 on np-examples, +.075 on the board (.146 → .221). S2 gains had the right sign "every time" but +.14 on S2 gave +.016 to +.04 | D/748524, D/748068, [prior trap](https://www.kaggle.com/code/aryanawasthiteykik/casmi26-the-popularity-prior-trap), [ranker](https://www.kaggle.com/code/aryanawasthiteykik/casmi26-gpu-fingerprint-fragmentation-ranker) | [numbers, about 4] |
| 12 | Class 1 simulated by hiding the query's whole instrument family (timsTOF query, other-instrument references; median entropy similarity .90 against .99 between public libraries). Expected score .16 × class 1 + .45 × class 2 on np-examples / 1,000 COCONUT natural products: .39/.34, .42/.36, .43/.40 against board .263, .295, .313. Order right, level about .1 high | Yohann Roux, D/756504, [README](https://raw.githubusercontent.com/Majyles/kaggle-casmi-2026/main/README.md) | [numbers, 3] |

## Reports of failure, same as ours

| Report | Who | Evidence |
|---|---|---|
| Three changes with clear local gains: +.009 → +.019, +.113 → +.003, +.011 → −.011. "Stopped using local significance to decide" | Pathik Patel, D/752735 | [numbers, 3] |
| Locking confident picks: np-examples .63 → .89, board .413 → .409; "well-documented training structures do not behave like the test's class 2" | YahiaZakaria20, D/745952 | [numbers, 1] |
| Class-3 gains on carved validation never reach the board | Bull, Mansur Nurmukhambetov, D/751300; Antriksh Arya, D/748029 | [claim] |
| Deleting the truth from the database overstated generator reach about 3× against genuinely absent molecules | Udam Liyanage, D/743254 | [claim] |
| Local np-examples gains "shrink about half" (.521 → .570 class 2 for board .227 → .248) | wguesdon, quoted in shiferaxa's plan log | [numbers, 3] |
| Fragmentation gain +.065 on the tuning panel was +.023 on four held-out panels (1,000 molecules); board .341 → .336 | NeckBeard, D/743254 | [numbers, 1] |
| Re-measurement validation .78 against board .091 | suyuchuan, D/758596 | [numbers, 1] |
| October local set held out spectra of library compounds and moved against the board; a rebuilt November set agreed on 5 of 7 steps | manas joshi, D/760105, [write-up](https://www.researchforgehq.com/blog/enveda-casmi-2026-kaggle-run) | [numbers, 12] |
| "Has anyone a set that tracks the LB?" asked without a usable answer | D/759873 (2026-11-17, none), D/741597, D/751356 (only row 15) | — |

## Board noise and reproduction

- Public split estimated at 125-133 molecules; a paired difference between two submissions has a standard error of
  about .016 (Udam Liyanage, D/743254). Picking the best of 7 null variants gains about +.019 on public
  (Akhil nath reddy, D/753511, simulation). Admin: "a relatively low-observation test set" (inversion, D/745715) [host].
- A fork's page score is the best of many versions: a ".487" notebook gave .483 (Ishan Karnick, D/758596);
  identical code .437 and .440 (Aryan Awasthi, D/748029); an unpinned image .441 → .427 (D/749908); a ranker
  retrain swings the public pipeline by .05 (shiferaxa).
- Speculation only: the private split holds more class 3 (k256.dev, D/755039).

## Host statements not in `docs/metadata/competition.md`

- The class categories "were used to describe the test set and in no way impact scores"; snapshot dates and
  database versions behind the classes are withheld (Marie Killian, D/750684).
- Class 3 is absent from both PubChem and COCONUT (David Healey, D/742274; Marie Killian, D/748552).
- `collision_energy_ev` is the nominal method value, not the applied energy (David Healey, D/753419).
- No CCS or 1/K0 in the test set, deliberately (D/743368, D/743569).
- Training data re-issued 2026-09-15 with water-loss adducts added to some samples (inversion, D/741471).
- The 816 Zenodo Enveda-180 structures missing from train "likely were filtered out in the train.parquet
  preparation"; not confirmed or denied as test molecules (Marie Killian, D/745148).
- No overlap of ids between the dummy and rerun test (inversion, D/745715), against a participant report that
  hard-coding visible id → SMILES pairs moved a fork .402 → .417.

Already recorded and unchanged: shares 16/45/39 and 28/20/52, the electron-mass fix, timsTOF only, the visible
file as Enveda-180 training rows, external-data rulings.

## Routes

| Route | Result |
|---|---|
| Site's own endpoints, anonymous, with the XSRF cookie from one page load: `POST /api/i/discussions.DiscussionsService/GetTopicListByForumId` (forum 11293906) and `GetForumTopicById` with `includeComments` | **Worked**: all 167 threads with comments. Rate-limited (429) after about 55 calls; a 3-4 s pause between calls cleared it |
| `kaggle kernels pull` of notebooks linked from threads | Worked |
| Web search for the competition name | Found the GitHub READMEs; no forum pages |
| `site:` search of the discussion path | No forum pages returned |
| `GET /api/v1/competitions/<slug>/discussions`, `/discussions/<id>.json` | 404 |
| Plain fetch of a discussion page | Empty shell, no content |
| Markdown of the locally pulled notebooks | Two forum links only (D/749251, D/750241), nothing on validation |

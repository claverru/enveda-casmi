# Objective H: DINO-style self-distillation

## Objective H: DINO-style self-distillation

**Status, 2026-11-08.** Proposed for the overnight queue after A-G. Not built. One GeMS-A pass (81,923 steps at
batch 512) then one 5-epoch encoder-only screen (`encoder-screen-pre-dino`), read at the final epoch against
`encoder-screen-nopair` and `encoder-screen-electra-gemsa`.

**In one line.** Split each spectrum's isotope groups into two disjoint random halves, blind the precursor
everywhere, and train the precursor token (the kNN query) so that a student on one half, or on an m/z-window crop of
it, predicts an EMA teacher's soft assignment of the *other* half over 4,096 prototypes.

### Design rationale

- The novel-bit bottleneck is the kNN query's ranking of fetched neighbours (section 1.2). Of the queued objectives
  only C, D and F put a loss on that token. D is instance discrimination: every other spectrum in a same-run window
  is a negative, so co-eluting congeners, the analogues the kNN should rank high, are pushed apart. F predicts raw
  held-out masses against donor masses. H is **cluster-level** and has **no negatives**: related spectra may share
  prototypes, and the target is a learned, compressed code rather than raw masses.
- What makes it non-trivial is the view, not the loss. Two disjoint halves of one spectrum share no peak, so they can
  agree only through what the fragments imply about each other: which fragments and losses co-occur because they come
  from the same substructures. That is the chemistry a query needs to rank novel neighbours.
- It is the set analogue of DINO's crops: a crop of an image never repeats the other crop's pixels exactly
  (augmentations), but two overlapping peak subsets repeat exact masses, which is copying.

### Local evidence

Probes under `OMP_NUM_THREADS=4 nice -n 19`, numpy only, scripts not kept [local].

| Check | Data | Result |
|---|---|---|
| Exact precursor identifies a spectrum in a random 512 batch | 400k random GeMS-A precursors, 200 batches | 65.3% have no other spectrum within 10 ppm; 31.4% have a unique nominal mass |
| A peak within (precursor − 1.5 Da, precursor + 2 Da] | first 2,048 rows of `gems-rand50k` | 89.4% of spectra |
| GeMS-A precursor range | 400k random rows | median 224, 99th percentile 830.5, maximum 999.5; peak counts median 48, 18% at 100 |
| Partner top-1 in a batch of 512, √-strength binned cosine (0.01 Da, ±1 bin / 1 Da) | 2,048 rows of `gems-rand50k`, precursor-region peaks removed, isotope groups kept together | two 70% views (D style): **.803** / .502; disjoint halves, top 32 each: **.003** / .014; m/z-window crop of one half against the other half: .005 / .010; chance .002 |

- Overlapping views are matched 80% of the time by a hand-built cosine, so their invariance is copying. Disjoint
  halves are at chance: nothing in the input lets one half look up the other. Whatever agreement H reaches is learnt.
- The precursor is the shortcut DINO would find first: its Fourier features down to 5 mDa wavelengths are an
  almost unique, perfectly view-invariant hash, and centring rewards exactly that kind of uniform assignment. It also
  sits in the peak list for 89% of spectra.
- Rows are intensity-sorted in every checked spectrum, so a stable compaction keeps the strongest peaks of a view.

### Views

Built on the GPU from a normal shuffled batch of 512 (not windowed), each spectrum doubled to 1,024 view rows.

| View | Content | Peaks | Teacher | Student |
|---|---|---|---|---|
| Global A, B | Isotope groups (±1.00336 Da, ±5 mDa, chains of three) split 50/50 at random; the strongest 32 peaks of each half | about 21 on average | yes | yes |
| Local a, b | Peaks of half A (or B) inside a random m/z window of width 0.4 × precursor, starting uniformly in [0, 0.6 × precursor]; the strongest 16 | about 9; 2.5% empty | no | yes |

- Every view: precursor replaced by `RESCAN_PRECURSOR` (1,000; every GeMS-A precursor is below it, so all losses stay
  positive); peaks above precursor − 1.5 Da removed (precursor and its isotopes); strengths raised to a per-view power
  γ = exp(U(−.3, .3)) before the encoder renormalises.
- Loss pairs: student A ↔ teacher B, student B ↔ teacher A, student a ↔ teacher B, student b ↔ teacher A. A local
  crop is never scored against the half it came from.
- The window crop is the analogue of a local image crop: one mass region (diagnostic small ions, or the large
  fragments next to small neutral losses) must imply the whole compound's code.
- The peak budgets serve three purposes: they cap the peak-count cue (both halves of a 100-peak spectrum give 32
  peaks), they make views cheap (at most 33 and 17 tokens against about 101 for ELECTRA), and they give static widths
  under `torch.compile`.
- The γ jitter targets the one dense cue the halves still share, the spectrum's dynamic range (noise floor relative to
  the base peak), which tracks instrument and run rather than structure.

### Leak controls: why the precursor is blinded everywhere

| Option | Verdict |
|---|---|
| True precursor in all views | Rejected: a 10 ppm hash identifies 65% of a batch, and DINO's centring makes a uniform hash the ideal solution |
| Precursor jitter | Rejected: nominal mass alone is unique for 31% of a batch, so the jitter needed is several Da, which falsifies every loss feature |
| Precursor in the teacher only | Rejected: the teacher is an EMA of the student, so if the student never sees real precursors the teacher's weights never learn to use them, and its targets on sighted inputs are untrained |
| Mass-conditional centring (centre per precursor bin) | Rejected: removes bin-level mass, not the within-bin ppm hash |
| **Constant precursor (as D) plus removal of the precursor region** | **Chosen.** No input carries the precursor; the token 0 becomes a learnt summary token. The cost is that the loss channel only sees 1,000 − m/z during H, as in D; the fine-tune learns precursor use |

Disjointness already prevents the precursor peak from being shared, but removing the region makes the statement
unconditional: no view ever contains the precursor in any form.

### Loss

- Student and teacher: `SpectrumBackbone` and a `PrototypeHead` (256 → 1,024 → 1,024 → 128, GELU, L2-normalised,
  cosine against 4,096 L2-normalised prototypes, computed in fp32). The teacher is a frozen copy of both, updated by
  EMA after each step.
- Teacher: softmax((logits − centre) / .04) on the global views. The centre is an EMA (momentum .9) of the teacher's
  mean logits over non-empty views.
- Student: log-softmax(logits / .1); cross-entropy against the teacher target of the other half, averaged over
  spectra where both views are non-empty. Global and local terms weigh equally.
- KoLeo on the student's normalised global precursor tokens, separately per half: −mean log(nearest-neighbour
  distance + 1e-6), weight .1. It acts on the exact vector `EmbeddingMemory.encode` normalises, so it spreads the kNN
  query directly even if the head avoids collapse on its own.
- Not used: an iBOT patch loss on masked peak tokens, which would be C (data2vec) with prototype targets.

### Hyperparameters for one pass

| Parameter | Value | Why |
|---|---|---|
| Prototypes K | 4,096 | Enough for compound families at 82k steps; prototype use is measurable within a 1,024-row batch. DINO's 65,536 is for 1.3M images over many epochs |
| Student / teacher temperature | .1 / .04, constant | DINO's defaults; .04 is its stable setting, and a constant avoids recompiling |
| Centre momentum | .9 | DINO default; about 10 batches of memory |
| Teacher EMA | cosine from .996 to 1 over the run | DINO default; 82k steps is close to DINO's 100-epoch ViT-S schedule (125k steps) |
| Peak budgets / window | 32 global, 16 local / 0.4 × precursor | See Views |
| γ jitter | exp(U(−.3, .3)) | Dynamic range scrambled by about ×3 at a 1% floor |
| KoLeo weight | .1 | DINOv2 default |
| Optimiser | as the other objectives: AdamW 4e-4, cosine, 5% warmup, the shared clipping | Comparability |
| Cost [est.] | about 100 student tokens and 66 no-grad teacher tokens per spectrum, against about 101 ELECTRA tokens; about 1.2× ELECTRA, about 70 min per pass | |

### Collapse monitoring

Logged every `LOG_STEPS`. Log K = 8.32.

| Log | Meaning | Healthy | Alarm |
|---|---|---|---|
| `entropy` | Mean entropy of the teacher's per-spectrum target | falls from about 7 to 2-5 | above 7.5 after 5k steps: uniform collapse (the centre wins; the task may be too hard). Below .3: one-prototype collapse |
| `used` | exp(entropy of the batch-mean target): effective prototypes in use, at most about 1,024 | hundreds | below 50 |
| `agreement` | student global top prototype = teacher's top prototype of the other half | climbs slowly from 1/K | above .9 within 2k steps: a shortcut; below .01 with high `entropy`: uniform collapse |
| `koleo` | Spread of the kNN query | falls, then flat | rising steadily: the query collapses behind a healthy head |
| `global`, `local` | The two cross-entropies; `global − entropy` approximates the KL to the target | `local` ≥ `global` | `local` equal to `global` from the start means crops carry as much as halves (window too wide) |

### Expected transfer

- Through the prior: H shapes the normalised precursor token around "what the rest of this spectrum would look
  like", which is a structure-level summary, at the cluster level, with no pressure to separate close relatives.
  Primary readout: novel precision and novel true mass; secondary: stage 2's `val/retrieval` and, optionally, the
  within-32 Spearman CPU check (.151 on novel for today's query).
- Against D: D's positives are near-duplicate rescans with in-window negatives; H's positives are complementary
  halves with no negatives. If H beats D, cluster-level invariance helps the kNN more than instance identity.
- Against F: both predict the unseen half from the query. F's target is raw masses; H's is a code the teacher
  builds. If F wins, the explicit content target is what matters.
- Against donor ELECTRA (+.017 novel precision, no loss on the query): H trains the query; ELECTRA trains peak tokens.
  A level H with a lower `val/retrieval` would argue for combining the two later.

### Risks

| Risk | Reading |
|---|---|
| The disjoint task is too hard, so targets stay near uniform | `entropy` and `agreement` alarms. The hand-built cosine is at chance by design; learnt co-occurrence has to carry it |
| Coarse clusters only (lipids, peptides, glycosides) that the formula head already gives | Level novel precision with a good `agreement`. Larger K would not fix it |
| Instrument or run clustering through cues γ does not reach (mass accuracy, decimal precision) | Not measurable in a shuffled batch; a later CPU check is the prototype purity per run on a windowed slice |
| Set-size shift: views of at most 32 peaks, fine-tune spectra up to 100 | Shared in kind with D's dropout; the fine-tune adapts |
| Blind-precursor mismatch at fine-tune | Shared with D; the precursor token's input embedding is the only part never trained on real values |
| `torch.compile`: the in-place centre update and two view widths | Buffer mutation is supported (as in batch norm); two shapes compile once each |

### Code

`src/enveda_casmi/training/encoder_pretraining.py`. The dispatch calls `f"{objective}_losses"`, so the method is
`dino_losses`. Add `"dino"` to `EncoderPretrainingConfig.objective` in `config.py`. **Not** in `WINDOWED`: views come
from one spectrum, and shuffled batches keep the centre and KoLeo free of one run's chemistry.

```python
import math

DINO_PROTOTYPES = 4096
DINO_HIDDEN = 1024
DINO_BOTTLENECK = 128
DINO_STUDENT_TEMPERATURE = 0.1
DINO_TEACHER_TEMPERATURE = 0.04
DINO_CENTRE_MOMENTUM = 0.9
DINO_TEACHER_START = 0.996
DINO_GLOBAL_PEAKS = 32
DINO_LOCAL_PEAKS = 16
DINO_WINDOW = 0.4
DINO_GAMMA = 0.3
DINO_REGION = 1.5
KOLEO_WEIGHT = 0.1


def isotope_draws(mzs: torch.Tensor) -> torch.Tensor:
    valid = mzs > 0
    gaps = mzs.unsqueeze(2) - mzs.unsqueeze(1)
    lighter = ((gaps - ISOTOPE_SPACING).abs() < ISOTOPE_TOLERANCE) & (
        valid.unsqueeze(1) & valid.unsqueeze(2)
    )
    has = lighter.any(dim=2)
    source = lighter.float().argmax(dim=2)
    draws = torch.rand_like(mzs)
    for _ in range(2):
        draws = torch.where(has, draws.gather(1, source), draws)
    return draws


class PrototypeHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, DINO_HIDDEN),
            nn.GELU(),
            nn.Linear(DINO_HIDDEN, DINO_HIDDEN),
            nn.GELU(),
            nn.Linear(DINO_HIDDEN, DINO_BOTTLENECK),
        )
        self.prototypes = nn.Parameter(torch.randn(DINO_PROTOTYPES, DINO_BOTTLENECK))

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        points = self.layers(queries)
        with torch.autocast(points.device.type, enabled=False):
            return F.normalize(points.float(), dim=-1) @ F.normalize(
                self.prototypes.float(), dim=-1
            ).T


# EncoderPretrainingModule.__init__
        if self.objective == "dino":
            self.projector = PrototypeHead(dim)
            self.teacher = copy.deepcopy(self.backbone).requires_grad_(False)
            self.teacher_projector = copy.deepcopy(self.projector).requires_grad_(False)
            self.register_buffer("centre", torch.zeros(DINO_PROTOTYPES))


# EncoderPretrainingModule methods
    def dino_view(
        self, batch: dict, keep: torch.Tensor, budget: int
    ) -> tuple[dict, torch.Tensor]:
        order = (~keep).float().argsort(dim=1, stable=True)[:, :budget]
        kept = keep.gather(1, order)
        intensities = batch["intensities"]
        strengths = intensities / intensities.amax(dim=1, keepdim=True).clamp(min=1e-9)
        gamma = torch.exp(DINO_GAMMA * (2 * torch.rand_like(strengths[:, :1]) - 1))
        view = dict(batch)
        view["precursors"] = torch.full_like(batch["precursors"], RESCAN_PRECURSOR)
        view["mzs"] = batch["mzs"].gather(1, order).masked_fill(~kept, 0.0)
        view["intensities"] = (strengths.gather(1, order) ** gamma).masked_fill(
            ~kept, 0.0
        )
        return view, kept.any(dim=1)

    def dino_losses(self, batch: dict) -> dict:
        size = len(batch["precursors"])
        doubled = {key: torch.cat([value, value]) for key, value in batch.items()}
        mzs = doubled["mzs"]
        precursors = doubled["precursors"].unsqueeze(1)
        draws = isotope_draws(batch["mzs"])
        halves = torch.cat([draws < 0.5, draws >= 0.5])
        allowed = halves & (mzs > 0) & (mzs < precursors - DINO_REGION)
        starts = torch.rand_like(precursors) * (1 - DINO_WINDOW) * precursors
        window = (mzs >= starts) & (mzs < starts + DINO_WINDOW * precursors)
        wholes, whole_rows = self.dino_view(doubled, allowed, DINO_GLOBAL_PEAKS)
        crops, crop_rows = self.dino_view(doubled, allowed & window, DINO_LOCAL_PEAKS)
        present = whole_rows.float()
        with torch.no_grad():
            _, _, _, anchors = self.teacher.backbone_tokens(wholes)
            logits = self.teacher_projector(anchors)
            targets = torch.softmax(
                (logits - self.centre) / DINO_TEACHER_TEMPERATURE, dim=-1
            )
            share = present.unsqueeze(1) / present.sum().clamp(min=1)
            self.centre.lerp_((logits * share).sum(0), 1 - DINO_CENTRE_MOMENTUM)
            entropy = masked_mean(
                -(targets * targets.clamp(min=1e-12).log()).sum(-1), present
            )
            usage = (targets * share).sum(0)
            used = torch.exp(-(usage * usage.clamp(min=1e-12).log()).sum())
            targets = targets.roll(size, dims=0)
            paired = whole_rows.roll(size, dims=0)
        _, _, _, queries = self.backbone.backbone_tokens(wholes)
        _, _, _, glimpses = self.backbone.backbone_tokens(crops)
        scores = self.projector(queries) / DINO_STUDENT_TEMPERATURE
        glances = self.projector(glimpses) / DINO_STUDENT_TEMPERATURE
        terms = [
            masked_mean(
                -(targets * torch.log_softmax(values, dim=-1)).sum(-1),
                (rows & paired).float(),
            )
            for values, rows in ((scores, whole_rows), (glances, crop_rows))
        ]
        with torch.autocast(queries.device.type, enabled=False):
            points = F.normalize(queries.float(), dim=-1).view(2, size, -1)
            halved = whole_rows.view(2, size)
            similar = points @ points.transpose(1, 2)
            itself = torch.eye(size, dtype=torch.bool, device=similar.device)
            similar = similar.masked_fill(itself | ~halved.unsqueeze(1), -1.0)
            distance = (2 - 2 * similar.amax(dim=2)).clamp(min=0).sqrt()
            koleo = masked_mean(-torch.log(distance + 1e-6), halved.float())
        agreement = masked_mean(
            (scores.argmax(-1) == targets.argmax(-1)).float(),
            (whole_rows & paired).float(),
        )
        return {
            "loss": (terms[0] + terms[1]) / 2 + KOLEO_WEIGHT * koleo,
            "global": terms[0],
            "local": terms[1],
            "entropy": entropy,
            "used": used,
            "agreement": agreement,
            "koleo": koleo,
        }

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch: dict, batch_index: int) -> None:
        if self.objective == "latent":
            torch._foreach_lerp_(
                list(self.teacher.parameters()),
                list(self.backbone.parameters()),
                1 - TEACHER_DECAY,
            )
        if self.objective == "dino":
            progress = self.global_step / self.trainer.estimated_stepping_batches
            rate = (1 - DINO_TEACHER_START) * (1 + math.cos(math.pi * progress)) / 2
            torch._foreach_lerp_(
                [*self.teacher.parameters(), *self.teacher_projector.parameters()],
                [*self.backbone.parameters(), *self.projector.parameters()],
                rate,
            )
```

Queue lines (`outputs/experiments/encoder-screen/jobs.txt`):

```text
pre-dino||--paths.gems data/prepared/gems-a --encoder-pretraining.objective dino|scripts.pipeline.pretrain_encoder
encoder-screen-pre-dino||--trainer.encoder-only --validation.molecules 2048 --paths.encoder-weights outputs/training/pre-dino/encoder.pt
```

### Considered and not chosen

| Idea | Why not |
|---|---|
| Overlapping random subsets, peak dropout, ppm jitter as the views | A hand-built cosine matches two 70% views 80% of the time: copying. ppm jitter is moot once views share no peak |
| Same-run rescans as views | Near-duplicates (D's 87.5% for a random encoder), and windowed batches bias the centre and KoLeo towards one run |
| iBOT masked-peak loss | C with prototype targets; H stays a query-only objective |
| Strongest peaks as the global view, weak peaks as the local view | The weak tail is mostly noise in GeMS; random halves balance strength in expectation |
| A neutral-loss mirror view (peaks at precursor − m/z) | An input the encoder never sees at fine-tune |
| Teacher temperature warm-up (.04 → .07), last-layer freezing | One more schedule for a single pass; normalised prototypes already stabilise the last layer |

### Reproduction

Two numpy scripts under `OMP_NUM_THREADS=4 nice -n 19`, under a minute each, not kept. Precursor statistics:
400,000 random rows (seed 0) of `data/prepared/gems-a/{precursors,counts}.npy`, 200 random batches of 512. View
matching: the first 2,048 rows of `data/prepared/gems-rand50k/{mzs,intensities,precursors}.npy`, seed 0, isotope draws
as in `isotope_draws`, √-strength vectors binned at 0.01 Da (query side spread ±1 bin) or 1 Da, top-1 within each
block of 512.

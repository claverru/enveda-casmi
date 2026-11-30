> Part of [Overnight candidates, 2026-11-10](INDEX.md).

## 1. `ft-veto-h`: graph-conditioned token veto in every denoiser layer

**Hypothesis.** False tokens are the binding limit:
- silencing all of them gives p̂ +.065, and true bits alone give 48.5% found against 13.4%;
- every encoder-side source separates them no better than p does, and the learned gate is a sharper threshold
  (AUC .859 against .856).

The one input no detector has is the structure being denoised. At the focus steps (t 5-26 of 50, 80% of training
draws) the noisy graph already holds most of the true bonds, and the atoms are fixed by the formula. A false bit
names an environment that no part of the graph has. Spotting that needs the token to query the nodes.

Today only nodes query tokens. Each node's softmax can down-weight a token that is inconsistent with its own
neighbourhood, but no node can see that a token is absent from the whole molecule. A token-as-query check is the
missing mechanism. It is learned from the graph loss alone, and it runs inside every sampling step with no sampler
change.

**Evidence.**
- [False strength §5](../../encoder/false-strength.md#5-what-this-leaves): no measured encoder-side source separates the
  false tokens.
- Dose response: half silenced recovers .46 of the gain, a fifth .16. The return is convex, so a detector that
  becomes sure late in the trajectory still pays.
- The bit-token probe: padding the false tokens lifts found from 13.4% to 22.5%.

**Code spec** (`modeling/graph.py`).
- `GraphLayer.__init__`:
  - add `self.veto_norm = nn.LayerNorm(dim)`;
  - add `self.veto = nn.MultiheadAttention(token_dim, heads, batch_first=True, kdim=dim, vdim=dim)`;
  - add `self.veto_head = nn.Linear(token_dim, 1)` with weight and bias zero-initialised.
- Module constant: `VETO_OFFSET = math.log(2.0)`. Import `TOP_BITS` from `modeling/bits.py`.
- `GraphLayer.forward`, before `self.cross`:

  ```python
  bits = tokens.values[:, -TOP_BITS:]
  nodes_normed = self.veto_norm(nodes)
  seen, _ = self.veto(bits, nodes_normed, nodes_normed, key_padding_mask=~mask, need_weights=False)
  veto = F.logsigmoid(self.veto_head(seen).squeeze(-1).float()) + VETO_OFFSET
  base = (tokens.padding.float() if tokens.padding.is_floating_point()
          else torch.zeros(tokens.padding.shape, device=nodes.device).masked_fill(tokens.padding, -torch.inf))
  bias = torch.cat([base[:, :-TOP_BITS], base[:, -TOP_BITS:] + veto], dim=1).to(queried.dtype)
  ```

  Then call `self.cross(..., key_padding_mask=bias, ...)`.
- The last `TOP_BITS` positions are the bit tokens in fine-tuning (`encoder.py` concatenates spectrum, then bits) and
  in decoder pretraining (bits only).
- The veto is exactly 0 at initialisation, so step 0 equals the reference; the float mask equals the boolean one.
  A padded bit stays at −inf. The bias is capped at +.69, so a token can at most double its weight.
- `summary()` is unchanged, which keeps this a single change.
- In the `bias` branch, `tokens.padding` is already float, and the veto adds to it.

**Cost.** Per layer, 64 token queries attend over ≤ 80 nodes, small beside the 80 × 80 pair attention. About
0.7M parameters across 5 layers. Expect +1-3 min per fine-tune and no meaningful memory change.

**Expected** [est.]: p̂ +.003 to +.008, mostly on molecules found by both runs; novel at most half of that.

**Risk.** The decoder trains on noised true graphs. On a wrong sampling trajectory it may veto true tokens that are
missing from the wrong graph. That would show as found down with p̂ up, a sharper version of the gate's
concentration.

**Read.** The addition rule against the branch's reference. Report found and novel found next to p̂. If p̂ is up but
found drops by more than 2 SE, the veto is concentrating samples, not separating tokens.

**Queue line.**
```
ft-veto-h|E/veto|--paths.decoder-weights W|
```

## 2. `ft-prov-h`: neighbour provenance codes on the bit tokens

**Hypothesis.** 62% of false mass is on bits that some, but not all, neighbours carry. Within one molecule the
neighbours are mutually exclusive hypotheses. A per-token re-scorer sees only the vote, so it cannot exploit that
exclusivity. The decoder can, if it knows which tokens travel together.

**Local evidence** (this session; `encoder-screen-base`, 2,008 molecules; top 8 neighbours per molecule aggregated
by retrieval weight over spectra; 1,113 molecules with no fetched neighbour ≥ .7 Tanimoto):

| Token subset (novel) | False tokens kept | True tokens kept |
|---|---|---|
| Bits of the best of the 8 neighbours (oracle by true Tanimoto) | .198 | .816 |
| p threshold matched to the same false share | .199 | .676 |
| Bits of the top-weighted neighbour | .351 | .679 |
| p threshold matched | .351 | .776 |
| Weight-sampled neighbour (expected) | .305 | .626 |
| p threshold matched | .310 | .762 |

- **What the best neighbour is worth.** The right neighbour's bits keep 14 points more true tokens than p at an equal
  false share (all molecules: .878 against .725).
- **Why retrieval cannot pick it.** It ranks the best neighbour first in only 26% of novel molecules. Its rank
  correlation with true Tanimoto is .17.
- **Spectrum agreement is little better.** Each neighbour's mean spectrum term over its on-bits reaches .24
  correlation, but picks the best first only 20% of the time.
- **So the joint information is real but unidentified from encoder-side scores.** The provenance code hands that
  identification to the decoder and the detector, which also see the spectrum tokens and, with rank 1, the graph.
- **Relation to other work.** This is the cheapest test of the approved neighbour-graphs direction. It has the same
  identification problem, with no graph encoder and no copy path. It is the decoder-side counterpart of `msa`, which
  edits the prior in the encoder.

**Code spec.**
- `modeling/memory.py`: copy `EmbeddingMemory.neighbours` from
  `outputs/experiments/encoder-screen/msa/enveda_casmi/modeling/memory.py` (lines 159-192) and add
  `@torch.compiler.disable`.
- `modeling/encoder.py`:
  - `neighbour_prior` also returns `ids, kept = self.memory.neighbours(found, scores, owners, molecules,
    PROVENANCE_NEIGHBOURS)`, with `PROVENANCE_NEIGHBOURS = 8`.
  - `forward` passes `neighbour_bits = self.memory.unpack(ids.clamp(min=0)) * (ids >= 0).unsqueeze(-1)`
    (B × 8 × 4096, float) and `kept` to `self.predictor.tokens`.
- `modeling/bits.py`:
  - `__init__` adds `self.provenance = nn.Linear(2 * PROVENANCE_NEIGHBOURS, dim)`, zero-initialised.
  - In `tokens`, after `chosen` and before the detector:

    ```python
    has = neighbour_bits.gather(2, chosen.indices.unsqueeze(1).expand(-1, neighbour_bits.shape[1], -1)).transpose(1, 2)
    share = kept / kept.sum(1, keepdim=True).clamp(min=1e-12)
    values = values + self.provenance(torch.cat([has, has * share.unsqueeze(1)], -1).to(dtype))
    ```

  - Neighbours are sorted by weight, so column j means "the rank-j neighbour". Tokens that share neighbours get
    similar codes.
- The own structure is already excluded in `search`. Training and validation take the same path, and generation
  reads `values` through `select` unchanged.
- The code is exactly 0 at initialisation.

**Cost.** One 16 MB unpack per batch of 128 molecules and 4k parameters; the fine-tune time is unchanged.

**Expected** [est.]: level to +.005 p̂. Relatives should gain more than novel molecules, because their best
neighbour is a better hypothesis.

**Read.**
- The addition rule. Also check that `strength_auc` is unchanged and that `gate_auc` rises; the detector sees the
  codes.
- A gate AUC up ≥ .01 with p̂ level means the identification works but does not convert. Then the neighbour-graph
  build is not justified.

**Queue line.**
```
ft-prov-h|E/prov|--paths.decoder-weights W|
```

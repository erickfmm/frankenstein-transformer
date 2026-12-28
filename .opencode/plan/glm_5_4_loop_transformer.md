# Plan: GLM-5.4 Loop Transformer — `dsa` mixer, partial loop block, damp gates

**Source**: Z.ai, *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer*
(blog, 2026-11-23; alphaXiv `2611.glm-5`). Base model report: *GLM-5: from Vibe
Coding to Agentic Engineering*, arXiv:2602.15763. Official hyper-parameters:
`zai-org/GLM-5.4` `config.json` (`model_type: glm_loop`, `transformers_version:
5.28.0`). Attention reference implementation: `transformers`
`models/glm_moe_dsa/modeling_glm_moe_dsa.py` (5.27.1; the `indexed_attention`
GLM-5.4 inherits).

**Scope agreed with the user**: phases A+B+C below — the real loop topology
(prelude / looped core / coda) with per-iteration damp gates, plus a `dsa`
mixer (MLA + lightning indexer + top-k + cross-layer shared indexer groups),
materialised as a full-size preset and a tiny smoke-tested example.
**Out of scope** (documented as limitations): hybrid loop KV cache and sparse
index reuse across cycles (phase D), interleaved-RoPE style knob, MTP head,
vision tower / mRoPE, MXFP8, continued-training recipe from GLM-5 weights.

---

## 1. What GLM-5.4 is (paper / post extract)

GLM-5.4 is GLM-5 (750B, 78 layers) converted into a **Loop Transformer** by
continued training: the middle 28 layers run twice with shared weights.

```
prelude 26 layers (0–25)   run once
core    28 layers (26–53)  run loop_cycles = 2 times, weights shared
coda    24 layers (54–77)  run once
→ 78 physical layers, 106 layer passes (+36 % compute, +0 weights)
```

Three engineering fixes that make looping a pre-trained model viable:

1. **Gated progressive updates (damp gates)** — one independent per-token
   gate per iteration; the looped block writes its candidate update back into
   the residual stream proportionally instead of wholesale (prevents
   activation-norm blow-up). Checkpoint: `model.language_model.loop_damp_gates.{0,1}`
   (+ `.bias`) — two `Linear` layers at model level, one per cycle.
2. **Hybrid KV cache** — cycle 1 keeps its sparse (DSA top-k) KV; cycle 2 gets
   only its own sliding window of new KV (`loop_swa_window: 128`) and attends
   to both streams at the same positions.
3. **Sparse index reuse** — cycle 2 reuses the indexer top-k indices produced
   in cycle 1 (zero indexing overhead; "nearly identical" to recomputing).

Base attention (`layer_types: indexed_attention` × 78) = **DSA** on MLA with a
lightning indexer and **cross-layer top-k sharing** (`indexer_types`: layers
0,1,2 full; then one `full` + three `shared` repeating, i.e. group size 4).

Ablation (vendor, 30B iso-parameter, +10 % training compute): AIME25 19.17 →
30.42, GPQA-Diamond 47.58 → 56.26, AA-LCR 40.33 → 47.67, MMLU-Pro 71.65 →
75.05, IFBench 50.20 → 53.47; output length drops 12–15 %.

### 1.1 Official numbers (`glm_loop_text`)

| Group | HF key | Value | Repo key (after this plan) |
|---|---|---|---|
| Dims | `hidden_size` / `num_hidden_layers` / `num_attention_heads` | 6144 / 78 / 64 | `dims.hidden_size` / `dims.num_layers` / `dims.num_heads` |
| Loop | `loop_prelude_layers` / `loop_layers` / `loop_coda_layers` / `loop_cycles` | 26 / 28 / 24 / 2 | `loop.begin_layers` / `dims.num_layers − begin − end` / `loop.end_layers` / `dims.num_loops` |
| Loop | `loop_swa_window` | 128 | phase D (not implemented) |
| MLA | `q_lora_rank` / `kv_lora_rank` | 2048 / 512 | `attention.dsa.q_lora_rank` / `.latent_rank` |
| MLA | `qk_nope_head_dim` / `qk_rope_head_dim` / `v_head_dim` | 192 / 64 / 256 | `attention.dsa.qk_nope_head_dim` / `.qk_rope_head_dim` / `.v_head_dim` |
| Indexer | `index_n_heads` / `index_head_dim` / `index_topk` | 32 / 128 / 2048 | `attention.dsa.index_n_heads` / `.index_head_dim` / `.index_topk` |
| Indexer | `indexer_types` (1 full + 3 shared) | group 4 | `attention.dsa.indexer_group_size: 4` |
| Indexer | `indexer_rope_interleave` / `rope_interleave` | true | out of scope (style knob, gap 5) |
| MoE | `n_routed_experts` / `num_experts_per_tok` / `n_shared_experts` | 256 / 8 / 1 | `moe.num_experts` / `moe.top_k` / `moe.shared.count` |
| MoE | `moe_intermediate_size` | 2048 | `moe.expert_hidden_size`, `moe.shared.hidden_size` |
| MoE | `scoring_func` / `norm_topk_prob` / `routed_scaling_factor` | sigmoid / true / 2.5 | `moe.router.scoring` / `.renormalize` / `.routed_scaling_factor` |
| MoE | `topk_method: noaux_tc`, `n_group: 1`, `moe_router_dtype: float32` | — | `moe.balancing.aux_loss: none` + `bias_update: sign`; no grouping; `moe.router.dtype: float32` |
| MoE | `first_k_dense_replace` | 3 | `moe.layout.dense_layers: 3`, `every_n_layers: 1` |
| FFN | `intermediate_size` / `hidden_act` | 12288 / silu | `ffn.hidden_size: 12288`, `ffn.activation: swiglu` |
| Norm | RMSNorm `rms_norm_eps` | 1e-5 | `norm.type: rms_norm`, `norm.eps: 1e-5` |
| PE | `rope_theta` (`partial_rotary_factor` 1.0) | 8 000 000 | `positional_encoding: rope`, `rope.base: 8000000` |
| Misc | `vocab_size`, `attention_bias`, `tie_word_embeddings`, `max_position_embeddings` | 154 880, false, false, 1 048 576 | `dims.vocab_size` + `tokenizer.hf_repo`; no bias; untied head; n/a (relative PE) |
| Not covered | `num_nextn_predict_layers: 1`, `vision_config`, mrope, MXFP8 | — | out of scope |

---

## 2. Gap analysis against the repo (verified)

| # | Gap | Status today | Decision |
|---|---|---|---|
| 1 | Partial loop (prelude / core / coda) | `dims.num_loops` repeats the **whole** stack (`src/model/frankenstein_encoder.py:352-354`). A prelude/middle/coda partition exists (`n_begin/n_middle/n_end`, `:242-255`) but only under `mhc.hyperloop` (`src/model/_validation.py:263-303`). | **Implement** — new structural block `model.loop` |
| 2 | Damp gates per iteration | No per-cycle parameters outside Hyperloop's mHC wiring (`hyperloop.py`). | **Implement** — `loop.damp_gates` |
| 3 | DSA (`indexed_attention`) | No `dsa` mixer. Closest: `msa` (MiniMax block-sparse on GQA, indexer + KL attr, uncached), `nsa` (three-branch), `gmla`/`mla` (latent). `configs/glm_5.yaml` approximates DSA with dense `mla`. | **Implement** — mixer `dsa` |
| 4 | Hybrid loop KV cache + index reuse | Cache slots are keyed by `logical_layer_idx` (`src/model/cache/base.py:43-44`, D6): cycle 2 owns a separate slot and never sees cycle-1 KV. | Phase D — hook only (`layer_ctx.cycle`) |
| 5 | Interleaved RoPE | `rope` has no style knob. | Out of scope (weight-compat only) |
| 6 | MTP | Not implemented (one schema mention). | Out of scope |

Already expressible (no code): the whole MoE block, SwiGLU FFN, RMSNorm eps,
RoPE base, vocab/tokenizer, BitNet off, conv-embedding off, standard residual.

Observation on `configs/glm_5.yaml`: dense layers use `ffn.hidden_size: 2048`
(official `intermediate_size` of GLM-5.4 is 12288; 2048 is the expert width) —
fix in the new preset, leave the old preset untouched unless asked.

---

## 3. Design

### 3.1 Structural block `model.loop` (phase B)

**Schema** — new `src/schema/_model/_loop.yaml`, `$ref`'d from
`src/schema/_model.yaml` as `model.loop` (`additionalProperties: false`,
`title`/`title_es`/`description`/`description_es`, references
arXiv:2311.12424 and the GLM-5.4 post):

| Key | Type | Default | Rule |
|---|---|---|---|
| `loop.begin_layers` | int ≥ 0 | 0 | prelude layers, run once before the cycles |
| `loop.end_layers` | int ≥ 0 | 0 | coda layers, run once after the cycles |
| `loop.damp_gates` | bool | false | per-token/per-channel gate on the core update, one per cycle |

`dims.num_loops` keeps its meaning ("times the core runs"); with
`begin = end = 0` the behaviour is exactly today's whole-stack loop, so every
existing preset, checkpoint and test is unaffected.

**Logical depth** (one helper, replaces every `num_layers * num_loops`):

```
logical_depth = num_layers + (num_loops − 1) · (num_layers − begin − end)
GLM-5.4: 78 + 1 · 28 = 106
```

**Config** — `src/model/config.py`: `LoopConfig` dataclass (`begin_layers`,
`end_layers`, `damp_gates`), field `loop` on `FrankensteinModelConfig`, built
in `from_dict` with `_build(LoopConfig, raw.get("loop"))` (pattern of `:642`);
`DimsConfig.logical_depth` read-only property (or module-level
`logical_depth(config)`).

**Validation** — `src/model/_validation.py` (mirror `:275-288`):
`begin + end < num_layers`; `num_loops == 1` ⇒ `begin = end = 0` (error);
`damp_gates` ⇒ `num_loops ≥ 2`; non-empty `loop` (begin/end/damp) + 
`mhc.hyperloop: true` ⇒ error (Hyperloop owns its own begin/end and per-loop
parameters; do not combine in v1). `src/training/config_loader.py`: `begin`
or `end` > 0 with `frankenstein_vit` / `frankenstein_audio` ⇒ error (their
forwards duplicate the loop and are out of scope).

**Forward** — `src/model/frankenstein_encoder.py`:
- Factor the partition (`:242-255`) so `n_begin/n_end` come from
  `mhc.hyperloop_*` when Hyperloop is on, else from `config.loop`.
- Replace the plain branch (`:352-354`) with:

```python
x, idx = _run_layers(x, self.layers[:n_begin], idx)            # prelude
core = self.layers[n_begin : n_begin + n_middle]
for cycle in range(num_loops):
    x_in = x
    x_out, idx = _run_layers(x, core, idx)
    if self.loop_damp_gates is not None:
        g = torch.sigmoid(self.loop_damp_gates[cycle](x_in))
        x = x_in + g * (x_out - x_in)
    else:
        x = x_out
x, idx = _run_layers(x, self.layers[n_begin + n_middle :], idx)  # coda
```

  `begin = end = 0, damp_gates = false` ⇒ bit-identical to today.
- `LoopDampGates`: `nn.ModuleList([nn.Linear(hidden, hidden) for _ in
  range(num_loops)])`, plain FP `nn.Linear` (never `BitLinear` — same
  rationale as `cls_head`), params = `num_loops · H · (H + 1)`.
  Stateless per token ⇒ KV-cache safe; cycle-2 layers keep their own
  `logical_layer_idx` slots (no cache change in this phase).
- Param category: `loop_damp_gates` → `residual` in
  `src/utils/param_categories.py` (the `residual` optimizer group exists:
  `adamw-lr_residual`, …). Update the parameter estimator term
  (`full_tests/param_count_check.py` taxonomy).

**Open question O1 — exact gate form.** The post describes "an independent
per-token gate for each iteration" that scales the written update; the
checkpoint has two `Linear+bias` at model level. v1 assumes
`g = σ(W_c·x_in + b_c)` applied to the whole core delta (per channel).
Verify against `transformers/models/glm_loop/modeling_glm_loop.py` once
`transformers ≥ 5.28.0` is on PyPI (5.27.1 lacks `glm_loop`; GitHub is not
reachable from this environment) and reconcile: gate input (block input vs
pre-block stream), per-channel vs scalar, block-level vs sub-layer level.
Keep the gate module behind one class so the reconciliation is local.

### 3.2 Mixer `dsa` — DeepSeek Sparse Attention (phase C)

**File** `src/model/attention/sparse/dsa.py::DSAAttention`,
`builder(config, pos_encoder=None, params=None)`; exports in
`attention/sparse/__init__.py` and `attention/__init__.py`.

* **MLA trunk** (reuse the `gmla.py` formulation, no output gate):
  `q_a_proj: H→r_q` → `q_a_layernorm` (RMSNorm) → `q_b_proj: r_q→nH·(d_nope+d_rope)`;
  `kv_a_proj_with_mqa: H→(r_kv+d_rope)` → `kv_a_layernorm` → `kv_b_proj: r_kv→nH·(d_nope+d_v)`;
  `o_proj: nH·d_v→H`; RoPE on the `d_rope` slice only (repo RoPE style;
  interleave is gap 5). `q_a_proj`/`kv_a_proj`/`o_proj` follow `attention_bias`
  semantics of the repo (no bias, matching the official config).
* **Lightning indexer** (per *full* layer):
  `wq_b: r_q→n_i·d_i` (no bias, input = normalised `q_a_layernorm` output),
  `wk: H→d_i` (no bias), `k_norm: LayerNorm(d_i, eps=1e-6)`,
  `weights_proj: H→n_i` (no bias, **fp32**, `router_cls` precedent from
  `msa.py:104`). Score and selection:

```
I[t,s] = Σ_h w[t,h] · ReLU( q[t,h] · k[s] / √d_i )        (causal mask, s ≤ t)
topk   = min(index_topk, T)  highest-scoring keys per query   (int indices)
mask   = additive −inf outside the selected set               (dense reference)
out    = SDPA(q, [k_nope | k_rope], v) under mask · scaling  → o_proj
```

  Indexer keys get RoPE on their first `d_rope` dims (as in the reference).
  `indexer_freeze: true` (default, HF behaviour) runs the indexer under
  `torch.no_grad()`; `kl_loss_weight > 0` computes a KL alignment loss
  against the main attention and exposes `last_kl_alignment_loss` (same
  contract as `msa`; the trainer does not aggregate it today — documented).
* **Cross-layer shared indexer groups** (`indexer_group_size`, default 1 ⇒
  every `dsa` layer is *full*; GLM-5.4 uses 4 = 1 full + 3 shared): a new
  optional kwarg `layer_ctx` (small mutable per-forward object) is threaded
  `encoder._run_layers → HybridLayer.forward → mixer.forward`. `HybridLayer`
  passes it only to mixers declaring `uses_layer_ctx = True` (no change to
  the other 55 mixers). `layer_ctx` carries `cycle`, the running count of
  consecutive `dsa` layers and `prev_topk_indices`; the encoder resets it at
  the start of every forward and at every cycle boundary. A `dsa` layer whose
  position in the current run ≡ 0 (mod group size) runs its indexer and
  stores the indices; the others reuse them (phase D hook: reuse across
  cycles instead of resetting). With `index_topk ≥ T` the mixer reduces to
  dense MLA (exactness test).
* **Knobs** (fragment `src/schema/_model/_attention_sparse.yaml#/properties/dsa`):

| Key | Type | Default | Notes |
|---|---|---|---|
| `dsa.latent_rank` | int \| null | null → `hidden_size // 2` | `r_kv` (GLM-5.4: 512) |
| `dsa.q_lora_rank` | int \| null | null → `hidden_size // 3` | `r_q` (2048) |
| `dsa.num_heads` | int \| null | null → `dims.num_heads` | 64 |
| `dsa.qk_nope_head_dim` | int ≥ 1 | 128 | 192 |
| `dsa.qk_rope_head_dim` | int ≥ 1 | 64 | 64 |
| `dsa.v_head_dim` | int ≥ 1 | 128 | 256 |
| `dsa.index_n_heads` | int ≥ 1 | 32 | `n_i` |
| `dsa.index_head_dim` | int ≥ 1 | 128 | `d_i` |
| `dsa.index_topk` | int ≥ 1 | 2048 | clamped to `T` |
| `dsa.indexer_group_size` | int ≥ 1 | 1 | 1 full + (g−1) shared |
| `dsa.indexer_freeze` | bool | true | indexer under `no_grad` |
| `dsa.kl_loss_weight` | number ≥ 0 | 0.0 | KL alignment loss attr |

* **Registry** — `MixerSpec` in `src/registry/builtin/attention.py`:
  `name="dsa"`, builder as above, bilingual description, references
  `2502.11089` (NSA / lightning indexer), `2508.02524` (DeepSeek-V3.2 DSA),
  `2603.12201` (cross-layer top-k sharing), `2602.15763` (GLM-5),
  `params_schema` → the fragment, `defaults` = table above,
  `cache=CacheSpec(supported=True, slot_type="latent_kv", notes=…)` with
  `cache_implemented=False` (fallback, D5, until the indexer-key store and the
  parity test land), `qk_norm_supported=True`, `qk_clip_supported=True`,
  `use_pe` default **true** (`use_pe_for(config, "dsa", True)`). The enum,
  bilingual table row and `dsa_use_pe` key are registry-derived
  (`schema_assembly._inject_mixers`, `_append_missing_rows`) — no hand edits.

**Parameter inventory per `dsa` layer** (H, r_q, r_kv, nH, d_nope, d_rope,
d_v, n_i, d_i; no biases):

```
trunk     = H·r_q + r_q + r_q·nH·(d_nope+d_rope) + H·(r_kv+d_rope) + r_kv
           + r_kv·nH·(d_nope+d_v) + nH·d_v·H
indexer   = r_q·n_i·d_i + H·d_i + 2·d_i + H·n_i          (full layers only)
GLM-5.4:  trunk = 165 022 208, indexer = 9 371 904 → 174 394 112 per full layer
          (shared layers carry trunk only)
damp gates (model level) = num_loops · H · (H + 1) = 75 497 472 at H = 6144
```

---

## 4. Files to create / modify

**Create**
- `src/schema/_model/_loop.yaml`
- `src/model/attention/sparse/dsa.py`
- `tests/test_loop_block.py`
- `tests/test_dsa_attention.py`
- `configs/glm_5_4.yaml` (preset, §5.1)
- `configs/examples/decoder_glm_5_4_loop.yaml` (smoke example, §5.2)

**Modify**
- `src/schema/_model.yaml` — `$ref` the `loop` block.
- `src/schema/_model/_attention_sparse.yaml` — `dsa` fragment.
- `src/schema/_model/_dims.yaml` — `num_loops` description mentions the
  partial loop (`model.loop`).
- `src/model/config.py` — `LoopConfig`, `loop` field, `logical_depth`.
- `src/model/_validation.py` — loop rules; `max_blocks` uses `logical_depth`.
- `src/model/frankenstein_encoder.py` — partition factoring, partial loop,
  `LoopDampGates`, `layer_ctx` threading.
- `src/model/hybrid_layer.py` — `layer_ctx` kwarg (plain and mHC-checkpoint
  paths), opt-in pass-through to mixers.
- `src/model/residuals/factory.py`, `residuals/base.py`,
  `residuals/block_attn_res.py`, `residuals/full_attn_res.py` — logical depth.
- `src/model/cache/base.py` — docstring of the slot identity under partial loops.
- `src/model/attention/__init__.py`, `attention/sparse/__init__.py` — exports.
- `src/registry/builtin/attention.py` — `dsa` spec.
- `src/training/config_loader.py` — ViT/audio rejection of partial loops.
- `src/training/main.py`, `src/engine.py`, `src/training/trainer.py` — log
  `logical_depth` and the partition.
- `src/utils/param_categories.py` (+ estimator) — `loop_damp_gates → residual`,
  `dsa` formula.
- `docs/architecture.md` §5 (looped depth formula + partition), §7.1 (`loop`
  block), §7.4 (`dsa` row auto), §14 (limitations: no hybrid loop KV / index
  reuse; `dsa` uncached v1); `docs/schema.assembled.yaml` (regenerate with
  `python -m src.registry.snapshot --out docs/schema.assembled.yaml`).
- `configs/README.md` (`model.loop`, `attention.dsa.*`, preset row),
  `configs/examples/examples.md` (decoder count + row), `README.md` census
  (56 mixers), `INSTALL.md` (registry contract note, per hard rule 12).

---

## 5. YAMLs

### 5.1 `configs/glm_5_4.yaml` (750B preset; from `configs/glm_5.yaml`)

```yaml
# GLM-5.4 (Z.ai, 2026-11-23): Loop Transformer obtained by continued training
# of the GLM-5 base. 26-layer prelude | 28-layer core x2 | 24-layer coda =
# 78 physical / 106 logical layers. Numbers: zai-org/GLM-5.4 config.json.
model_class: frankenstein_text_decoder
tokenizer:
  hf_repo: zai-org/GLM-5.4
model:
  dims:
    vocab_size: 154880
    hidden_size: 6144
    num_layers: 78
    num_loops: 2
    num_heads: 64
    dropout: 0.0
    layer_pattern: [dsa]          # tiled over the 78 layers (glm_5.yaml precedent)
    mode: decoder
  loop:
    begin_layers: 26
    end_layers: 24
    damp_gates: true
  norm:
    type: rms_norm
    eps: 1.0e-5
  positional_encoding: rope
  positional_encoding_parameters:
    rope:
      base: 8000000.0
    use_pe:
      dsa_use_pe: true
  attention:
    dsa:
      latent_rank: 512
      q_lora_rank: 2048
      num_heads: 64
      qk_nope_head_dim: 192
      qk_rope_head_dim: 64
      v_head_dim: 256
      index_n_heads: 32
      index_head_dim: 128
      index_topk: 2048
      indexer_group_size: 4       # indexer_types: 1 full + 3 shared
  embedding:
    factorized: { enabled: false }
    conv: { enabled: false }
  moe:
    enabled: true
    num_experts: 256
    top_k: 8
    expert_hidden_size: 2048
    router:
      scoring: sigmoid
      renormalize: true
      routed_scaling_factor: 2.5
      dtype: float32
    balancing:
      aux_loss: none              # topk_method: noaux_tc
      bias_update: sign
      bias_update_rate: 0.001
    shared:
      count: 1
      hidden_size: 2048
      gate: none
    layout:
      dense_layers: 3             # first_k_dense_replace
      every_n_layers: 1
  bitnet: { enabled: false }
  residuals: { type: standard }
  ffn:
    hidden_size: 12288            # dense-layer intermediate_size
    activation: swiglu
training:
  task: causal_lm
  # runtime/optimizer block copied from configs/glm_5.yaml (LR schedule for the
  # 750B continued-training run is not published; the GLM-5 preset values are
  # placeholders)
```

### 5.2 `configs/examples/decoder_glm_5_4_loop.yaml` (tiny, smoke-tested)

```yaml
# Tiny GLM-5.4-shaped Loop Transformer: 2-layer prelude | 4-layer core x2 |
# 2-layer coda (8 physical / 12 logical layers), DSA on MLA, fine-grained MoE.
model_class: frankenstein_text_decoder
model:
  dims:
    vocab_size: 50000
    hidden_size: 256
    num_layers: 8
    num_loops: 2
    num_heads: 8
    dropout: 0.0
    layer_pattern: [dsa, dsa, dsa, dsa, dsa, dsa, dsa, dsa]
    mode: decoder
  loop:
    begin_layers: 2
    end_layers: 2
    damp_gates: true
  norm:
    type: rms_norm
    eps: 1.0e-5
  positional_encoding: rope
  positional_encoding_parameters:
    rope: { base: 8000000.0 }
    use_pe: { dsa_use_pe: true }
  attention:
    dsa:
      latent_rank: 64
      q_lora_rank: 64
      num_heads: 8
      qk_nope_head_dim: 16
      qk_rope_head_dim: 16
      v_head_dim: 16
      index_n_heads: 4
      index_head_dim: 32
      index_topk: 16
      indexer_group_size: 2
  embedding:
    conv: { enabled: false }
  moe:
    enabled: true
    num_experts: 8
    top_k: 2
    expert_hidden_size: 64
    router: { scoring: sigmoid, renormalize: true, routed_scaling_factor: 2.5 }
    balancing: { aux_loss: none, bias_update: sign, bias_update_rate: 0.001 }
    shared: { count: 1, hidden_size: 64 }
    layout: { dense_layers: 1, every_n_layers: 1 }
  bitnet: { enabled: false }
  ffn:
    hidden_size: 512
    activation: swiglu
training:
  task: causal_lm
  seed: 42
  batch_size: 2
  dataloader_workers: 2
  max_length: 128
  max_samples: 2000
  optimizer:
    optimizer_class: adamw
    parameters:                   # same shape as configs/examples/causal_lm_decoder.yaml
      adamw-lr_embeddings: 1e-6
      adamw-lr_norms: 5e-6
      adamw-lr_attention: 3e-6
      adamw-lr_other: 2e-6
      adamw-wd_embeddings: 0.01
      adamw-wd_norms: 0.001
      adamw-wd_attention: 0.01
      adamw-wd_other: 0.01
  scheduler_total_steps: 200
  scheduler_warmup_ratio: 0.1
  scheduler_type: cosine
  gradient_log_interval: 10
```

---

## 6. Tests

**`tests/test_loop_block.py`**
- `logical_depth(78, 2, 26, 24) == 106`; `begin = end = 0` ⇒ `num_layers * num_loops`.
- Partial loop runs prelude/coda once and the core twice (forward hooks per
  layer) on `frankenstein_text_decoder` with `standard` mixers.
- `begin = end = 0, damp_gates = false` ⇒ output identical to the legacy
  whole-stack loop with the same seed/weights (regression guard).
- Damp gates: bias initialised to a large negative value ⇒ gate ≈ 0 ⇒ output
  equals the no-gate path; gradients reach the gate parameters; parameter
  count = `num_loops · H · (H + 1)`.
- Validation errors: `begin + end ≥ num_layers`; `num_loops == 1` with
  `begin > 0`; `damp_gates` with `num_loops == 1`; `loop` + `mhc.hyperloop`;
  ViT/audio reject `begin/end > 0`.
- KV cache: with `use_cache=True` on a `standard`-mixer decoder, slot count
  equals the logical depth and prefill+decode parity holds.

**`tests/test_dsa_attention.py`**
- Shapes `(B,S,H) → (B,S,H)`; causal in decoder mode (perturbing future tokens
  leaves earlier outputs unchanged); symmetric selection in encoder mode.
- `index_topk ≥ S` ⇒ identical to the dense MLA path (same weights).
- `indexer_group_size = 2` ⇒ the second layer's indexer is not executed
  (spy) and the output equals forcing the first layer's indices.
- `indexer_freeze = true` ⇒ no gradients on indexer parameters; `false` ⇒
  gradients flow; `kl_loss_weight > 0` ⇒ `last_kl_alignment_loss` is a tensor.
- `use_pe` on/off (rope slice rotated or not); BitNet on/off (indexer stays
  `nn.Linear`); QK-norm attach works (`qk_norm_supported`).
- Parameter count matches the §3.2 formula (full and shared layers).

**Existing gates to keep green** (`uv run --extra cpu --extra train python -m
pytest tests/ --continue-on-collection-errors -v --tb=short -p no:warnings`):
`test_schema_consistency.py` (presets/examples validate, enum ↔ table,
`use_pe` keys registry-derived, schema defaults ↔ dataclass for the new
block), `test_yaml_examples.py`, `test_schema_attention_layers.py`,
`test_registry_core.py`, `test_registry_binding.py`, `test_schema_assembly.py`,
`test_kv_cache_*` (registry-derived coverage: `dsa` declares a `CacheSpec`
and falls back), `test_residuals.py`, `test_naming_conventions.py`,
`test_block_grad_norms.py` (new `residual` params), `test_model_variants.py`.
Load the `pytorch-patterns` and `python-testing-patterns` skills before
implementing (AGENTS.md Skills table).

---

## 7. Order of work

1. **B1–B3** schema + config + validation for `model.loop` (+ tests for the
   helper and the rules). No forward change yet — everything stays green.
2. **B4** encoder forward: partition factoring, partial loop, `LoopDampGates`,
   logical-depth replacements, param category. Tests + regression guard.
3. **C1–C2** `dsa` mixer, fragment, registry spec, exports, `layer_ctx`
   threading. Tests.
4. **YAMLs + docs**: preset, example, `docs/architecture.md`, READMEs,
   `INSTALL.md`, regenerate `docs/schema.assembled.yaml`; full gate run.
5. **O1 reconciliation** (when `transformers ≥ 5.28.0` is installable): read
   `GlmLoopModel.forward` and adjust `LoopDampGates` + its test.

---

## 8. Risks / open questions

- **O1** Damp-gate form (input, granularity, level) — inferred from the post
  and the checkpoint layout; verification step in §7.5.
- **O2** Indexer training: HF runs it under `no_grad`; DeepSeek trains it with
  a KL loss. v1: frozen by default, KL optional (not aggregated by the
  trainer, same as `msa`).
- **R1** `model.loop` × `mhc.hyperloop` — mutually exclusive in v1.
- **R2** Dense top-k mask is a CPU-first reference (memory grows with T),
  same stance as `lsa`/`fastconformer`; kernels out of scope.
- **R3** Train/infer parity of the loop: in v1 cycle 2 attends only to its own
  cycle-2 KV (no hybrid KV, no index reuse) — documented in §14; `layer_ctx`
  is the hook for phase D.
- **R4** `dsa` is uncached in v1 (fallback path); the indexer-key store and
  the parity test are follow-ups.

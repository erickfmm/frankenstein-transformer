"""DeepSeek Sparse Attention (DSA) on Multi-Head Latent Attention.

Implements the indexed attention used by GLM-5 / GLM-5.4 (Z.ai) and
DeepSeek-V3.2 (arXiv:2508.02524): an MLA trunk (low-rank queries, joint KV
latent, decoupled NoPE/RoPE key widths) plus a lightweight **lightning
indexer** that selects the top-k keys per query.

Formulation (per token ``x``):

    q_resid = RMSNorm(q_a_proj(x))                # query LoRA bottleneck
    q       = q_b_proj(q_resid)                   # heads x (nope + rope)
    c_KV, k_rope = split(kv_a_proj(x))            # latent + shared rotary key
    c_KV    = RMSNorm(c_KV)
    k_nope, v = split(kv_b_proj(c_KV))            # heads x (nope, v)
    k       = cat(k_nope, k_rope expanded)        # (rope slice rotated)

    I[t, s] = sum_h w[t, h] * ReLU(q_idx[t, h] . k_idx[s] / sqrt(d_i))
    J_t     = top-k keys by I[t, s]  (causal in decoder mode)
    out     = SDPA(q, k, v) restricted to J_t (* diagonal) -> o_proj

Indexer details mirror the reference Transformers implementation
(``GlmMoeDsaIndexer``): ``wq_b: q_lora_rank -> n_heads * head_dim``,
``wk: hidden -> head_dim``, ``k_norm: LayerNorm(head_dim, eps=1e-6)`` and a
per-query weight vector ``weights_proj: hidden -> n_heads``; the first
``qk_rope_head_dim`` dimensions of the indexer query/key are rotated, the
scores are computed in fp32, and the indexer runs under ``torch.no_grad()``
by default (``indexer_freeze``).

Cross-layer top-k sharing (arXiv:2603.12201): when ``indexer_group_size`` is
``g > 1`` the layer runs its indexer only once per consecutive group of ``g``
``dsa`` layers (position 0 in the group = *full*) and the remaining layers
reuse its top-k indices through the per-forward ``layer_ctx`` threaded by
``HybridLayer``. GLM-5.4 uses ``g = 4``.

Reference:
    DeepSeek-AI (2025). "DeepSeek-V3.2: Boosting Long-Context Efficiency with
    DeepSeek Sparse Attention". arXiv:2508.02524.
    Z.ai / GLM-5-Team (2026). "GLM-5: from Vibe Coding to Agentic Engineering".
    arXiv:2602.15763.
    "Cross-layer top-k sharing". arXiv:2603.12201.
    DeepSeek-AI (2024). "DeepSeek-V2". arXiv:2405.04434 (MLA).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..params import mixer_params, use_pe_for
from ..common import BitLinear, slice_rotary_encoder
from ...norm import RMSNorm, attach_qk_norm, record_qk_max_logits
from ...numerics import module_softmax


class DSAAttention(nn.Module):
    """DeepSeek Sparse Attention: MLA trunk + lightning indexer top-k.

    Args:
        config: Model configuration (``dims.hidden_size``, ``dims.mode``,
            ``bitnet.enabled``, positional-encoding settings, …).
        pos_encoder: Shared positional encoding module (rotates the rope slice
            of the attention and indexer queries/keys when the model-wide PE
            is enabled).
        params: Bound ``attention.dsa`` parameters.

    Attributes:
        hidden_size: Input embedding dimensionality.
        num_heads: Attention-head count.
        qk_dim: Per-head query/key width (``qk_nope + qk_rope``).
        latent_rank: Joint KV latent rank ``r_kv`` (``c_KV``).
        q_lora_rank: Query bottleneck width.
        v_head_dim: Value width per head.
        index_n_heads: Lightning-indexer head count ``n_i``.
        index_head_dim: Indexer head width ``d_i``.
        index_topk: Top-k budget per query (clamped to the sequence length).
        indexer_group_size: Cross-layer shared-indexer group size (1 = every
            layer runs its own indexer).
        indexer_freeze: Run the indexer under ``torch.no_grad()``.
        kl_loss_weight: Weight of the optional KL alignment loss.
        last_kl_alignment_loss: Most recent KL alignment loss (or ``None``).
        uses_layer_ctx: Opt-in flag read by :class:`HybridLayer`; the mixer
            consumes the per-forward ``layer_ctx`` for shared indexer groups.
    """

    uses_layer_ctx = True

    def __init__(self, config, pos_encoder=None, params=None, full_indexer: bool = True):
        """
        Args:
            config: Model configuration.
            pos_encoder: Shared positional encoding module.
            params: Bound ``attention.dsa`` parameters.
            full_indexer: When ``False`` the layer is a *shared* member of an
                indexer group: it allocates only the MLA trunk (no lightning
                indexer) and reuses the group's top-k indices at forward time.
                ``HybridLayer`` passes the per-layer role computed by
                ``FrankensteinModelConfig.dsa_full_indexer_mask()``.
        """
        params = mixer_params(config, "dsa", params)
        super().__init__()
        self.full_indexer = bool(full_indexer)
        self.hidden_size = int(config.dims.hidden_size)
        default_heads = max(1, int(config.dims.num_heads))
        self.num_heads = int(params.value("num_heads", default_heads) or default_heads)
        self.qk_nope_head_dim = int(params.value("qk_nope_head_dim", 128) or 128)
        self.qk_rope_head_dim = int(params.value("qk_rope_head_dim", 64) or 64)
        self.v_head_dim = int(params.value("v_head_dim", 128) or 128)
        latent = params.value("latent_rank", None)
        self.latent_rank = int(latent) if latent else max(1, self.hidden_size // 2)
        q_lora = params.value("q_lora_rank", None)
        self.q_lora_rank = int(q_lora) if q_lora else max(1, self.hidden_size // 3)
        self.index_n_heads = int(params.value("index_n_heads", 32) or 32)
        self.index_head_dim = int(params.value("index_head_dim", 128) or 128)
        self.index_topk = int(params.value("index_topk", 2048) or 2048)
        self.indexer_group_size = int(params.value("indexer_group_size", 1) or 1)
        self.indexer_freeze = bool(params.value("indexer_freeze", True))
        self.kl_loss_weight = float(params.value("kl_loss_weight", 0.0) or 0.0)

        self.qk_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_dim
        self.scale = self.qk_dim ** -0.5
        self.norm_eps = float(getattr(getattr(config, "norm", None), "eps", 1e-6) or 1e-6)

        proj_cls = BitLinear if config.bitnet.enabled else nn.Linear
        router_cls = (
            BitLinear
            if (config.bitnet.enabled and getattr(config.bitnet, "routers", False))
            else nn.Linear
        )

        # ---- MLA trunk ----
        self.q_down = proj_cls(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=self.norm_eps)
        self.q_up = proj_cls(self.q_lora_rank, self.num_heads * self.qk_dim, bias=False)
        self.kv_down = proj_cls(
            self.hidden_size, self.latent_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(self.latent_rank, eps=self.norm_eps)
        self.kv_b_proj = proj_cls(
            self.latent_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = proj_cls(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)

        # ---- Lightning indexer (kept in high precision: its weights_proj
        # stays plain nn.Linear even under BitNet with bitnet.routers) ----
        # Shared indexer-group layers carry the trunk only (no indexer
        # parameters); the forward reuses the full layer's top-k selection.
        if self.full_indexer:
            self.idx_q_proj = router_cls(
                self.q_lora_rank, self.index_n_heads * self.index_head_dim, bias=False
            )
            self.idx_k_proj = router_cls(self.hidden_size, self.index_head_dim, bias=False)
            self.idx_k_norm = nn.LayerNorm(self.index_head_dim, eps=1e-6)
            self.idx_weights = router_cls(self.hidden_size, self.index_n_heads, bias=False)
        else:
            self.idx_q_proj = None
            self.idx_k_proj = None
            self.idx_k_norm = None
            self.idx_weights = None

        self.dropout = nn.Dropout(config.dims.dropout)
        self.mode = getattr(config.dims, "mode", "encoder")
        self.last_kl_alignment_loss: Optional[torch.Tensor] = None

        self.pos_encoder = pos_encoder
        self.pe_type = str(getattr(config, "positional_encoding", "rope")).lower()
        self.use_pe = bool(use_pe_for(config, "dsa", True))
        self._rotary_pe = self.pe_type in ("rope", "hope", "sinusoidal_rotary")
        if self.use_pe and not self._rotary_pe:
            raise ValueError(
                "dsa supports rotary positional encodings (rope, hope, "
                f"sinusoidal_rotary) or NoPE (dsa_use_pe: false); got "
                f"positional_encoding={self.pe_type!r}."
            )
        # Rotate only the rope slice, so the frequencies are computed over
        # qk_rope_head_dim (not hidden_size // num_heads). The indexer rotates
        # its first min(qk_rope_head_dim, index_head_dim) dimensions.
        self._rope = None
        self._index_rope = None
        if self.use_pe:
            self._rope = slice_rotary_encoder(config, self.qk_rope_head_dim, pos_encoder)
            rot = min(self.qk_rope_head_dim, self.index_head_dim)
            self._index_rope = (
                self._rope
                if rot == self.qk_rope_head_dim
                else slice_rotary_encoder(config, rot, pos_encoder)
            )
        attach_qk_norm(self, config, self.qk_dim)

    # ------------------------------------------------------------------
    # Positional encoding helper
    # ------------------------------------------------------------------
    def _rotate(self, t: torch.Tensor, logical_layer_idx: Optional[int]) -> torch.Tensor:
        """Apply the slice-width rotary encoding to ``(B, H, T, D)``."""
        if self._rope is None:
            return t
        return self._rope(t, logical_layer_idx=logical_layer_idx or 0)

    # ------------------------------------------------------------------
    # Lightning indexer
    # ------------------------------------------------------------------
    def _indexer_scores(
        self,
        x: torch.Tensor,
        q_resid: torch.Tensor,
        logical_layer_idx: Optional[int],
    ):
        """Compute the lightning-indexer scores ``(B, T, T)``.

        Args:
            x: Hidden states ``(B, T, H)``.
            q_resid: Normalised query bottleneck ``(B, T, r_q)``.
            logical_layer_idx: Logical layer index (PE only needs interface).

        Returns:
            Float tensor ``I[t, s] = sum_h w[t,h] * ReLU(q[t,h] . k[s] / sqrt(d_i))``
            shape ``(B, T, T)`` with future keys masked to ``-inf`` in decoder
            mode.
        """
        bsz, seq_len, _ = x.shape
        n_i, d_i = self.index_n_heads, self.index_head_dim
        q = self.idx_q_proj(q_resid).view(bsz, seq_len, n_i, d_i)
        k = self.idx_k_norm(self.idx_k_proj(x)).view(bsz, seq_len, d_i)

        rot = min(self.qk_rope_head_dim, d_i)
        if self.use_pe and rot > 0 and self._index_rope is not None:
            q_rot, q_pass = q[..., :rot], q[..., rot:]
            k_rot, k_pass = k[..., :rot], k[..., rot:]
            q_rot = self._index_rope(
                q_rot.transpose(1, 2), logical_layer_idx=logical_layer_idx or 0
            ).transpose(1, 2)
            k_rot = self._index_rope(
                k_rot.unsqueeze(1), logical_layer_idx=logical_layer_idx or 0
            ).squeeze(1)
            q = torch.cat([q_rot, q_pass], dim=-1)
            k = torch.cat([k_rot, k_pass], dim=-1)

        scores = torch.einsum("bthd,bsd->bths", q.float(), k.float()) * (d_i ** -0.5)
        scores = F.relu(scores)
        weights = self.idx_weights(x).float() * (n_i ** -0.5)
        index_scores = torch.einsum("bth,bths->bts", weights, scores)
        if self.mode == "decoder":
            causal = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            index_scores = index_scores.masked_fill(causal, float("-inf"))
        return index_scores

    def _select_topk(self, index_scores: torch.Tensor) -> torch.Tensor:
        """Return top-k key indices per query, shape ``(B, T, k)``."""
        k_sel = max(1, min(self.index_topk, index_scores.shape[-1]))
        return torch.topk(index_scores, k_sel, dim=-1).indices

    def _selection_mask(self, topk: torch.Tensor, seq_len: int, device) -> torch.Tensor:
        """Build the boolean attention mask ``(B, T, T)`` from top-k indices."""
        bsz = topk.shape[0]
        allowed = torch.zeros(bsz, seq_len, seq_len, dtype=torch.bool, device=device)
        allowed.scatter_(2, topk, True)
        # Always keep the diagonal so a query row can never be fully masked.
        idx = torch.arange(seq_len, device=device)
        allowed[:, idx, idx] = True
        if self.mode == "decoder":
            causal = torch.tril(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
            )
            allowed = allowed & causal.unsqueeze(0)
        return allowed

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        logical_layer_idx: Optional[int] = None,
        pos_encoder=None,
        cache=None,
        cache_position: Optional[int] = None,
        layer_ctx=None,
    ) -> torch.Tensor:
        """Compute DeepSeek Sparse Attention.

        Args:
            x: Input ``(B, S, hidden_size)``.
            logical_layer_idx: Logical layer index (passed to the PE).
            pos_encoder: Optional PE override.
            cache: Unused in v1 — the mixer is registered with
                ``cache_implemented=False`` so the manager passes ``None``
                and the layer runs the full-recompute path (D5).
            cache_position: Absolute position of the first token (unused).
            layer_ctx: Optional :class:`~src.model.hybrid_layer.LayerContext`
                carrying the cross-layer shared-indexer state.

        Returns:
            Output ``(B, S, hidden_size)``.
        """
        if pos_encoder is not None:
            self.pos_encoder = pos_encoder
        bsz, seq_len, _ = x.shape

        # ---- MLA trunk ----
        q_resid = self.q_a_layernorm(self.q_down(x))
        q = self.q_up(q_resid).view(bsz, seq_len, self.num_heads, self.qk_dim)
        q = q.transpose(1, 2)
        q_nope, q_rope = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        if self.use_pe:
            q_rope = self._rotate(q_rope, logical_layer_idx)
        q = torch.cat([q_nope, q_rope], dim=-1)

        compressed = self.kv_down(x)
        c_kv, k_rope = torch.split(
            compressed, [self.latent_rank, self.qk_rope_head_dim], dim=-1
        )
        c_kv = self.kv_a_layernorm(c_kv)
        if self.use_pe:
            k_rope = self._rotate(k_rope.unsqueeze(1), logical_layer_idx).squeeze(1)
        kv = self.kv_b_proj(c_kv).view(
            bsz, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = torch.split(
            kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        k_rope_h = k_rope.unsqueeze(2).expand(-1, -1, self.num_heads, -1)
        k = torch.cat([k_nope, k_rope_h], dim=-1).transpose(1, 2)
        v = v.transpose(1, 2)

        if self.qk_norm is not None:
            q = self.qk_norm.normalize_q(q)
            k = self.qk_norm.normalize_k(k)

        scores = (q @ k.transpose(-2, -1)) * self.scale

        # ---- Indexer top-k selection (cross-layer shared groups) ----
        topk = None
        index_scores = None
        is_full = True
        if layer_ctx is not None and self.indexer_group_size > 1:
            is_full = (int(layer_ctx.dsa_run_length) % self.indexer_group_size) == 0
        if self.full_indexer and is_full:
            if self.indexer_freeze:
                with torch.no_grad():
                    index_scores = self._indexer_scores(x, q_resid, logical_layer_idx)
                    topk = self._select_topk(index_scores)
            else:
                index_scores = self._indexer_scores(x, q_resid, logical_layer_idx)
                topk = self._select_topk(index_scores)
            if layer_ctx is not None:
                layer_ctx.dsa_topk = topk
        elif layer_ctx is not None:
            # Shared layer: reuse the group's selection (or, standalone with
            # no selection available, fall through to dense attention).
            topk = layer_ctx.dsa_topk
        if layer_ctx is not None:
            layer_ctx.dsa_run_length = int(layer_ctx.dsa_run_length) + 1

        if topk is None:
            if self.mode == "decoder":
                allowed = torch.tril(
                    torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)
                ).unsqueeze(0).unsqueeze(0)
            else:
                allowed = torch.ones(
                    1, 1, seq_len, seq_len, dtype=torch.bool, device=x.device
                )
        else:
            allowed = self._selection_mask(topk, seq_len, x.device).unsqueeze(1)
        scores = scores.masked_fill(~allowed, float("-inf"))
        record_qk_max_logits(self, scores)
        attn = module_softmax(self, scores, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        out = self.o_proj(out)

        # ---- Optional KL alignment loss: KL(p_main || p_indexer) ----
        self.last_kl_alignment_loss = None
        if self.kl_loss_weight > 0.0 and index_scores is not None:
            p_main = module_softmax(self, scores.detach(), dim=-1).mean(dim=1)
            log_p_idx = F.log_softmax(index_scores, dim=-1)
            support = p_main > 0
            safe_main = torch.where(support, p_main, torch.ones_like(p_main))
            terms = p_main * (safe_main.log() - log_p_idx)
            terms = torch.where(support, terms, torch.zeros_like(terms))
            kl = terms.sum(dim=-1).mean()
            self.last_kl_alignment_loss = kl * self.kl_loss_weight
        return out


__all__ = ["DSAAttention"]

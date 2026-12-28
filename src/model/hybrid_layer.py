#!/usr/bin/env python3
"""Frankenstein Transformer: per-layer dispatcher module.

This module hosts :class:`HybridLayer`, the per-layer block that routes to
the configured attention mixer and FFN (dense or MoE), with optional
Mixture-of-Depths token routing and Manifold-constrained Hyper-Connections
(mHC).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FrankensteinModelConfig
from .attention.common import BitLinear
from .norm import FlashNormBitLinear, FlashNormLinear, get_norm, is_norm_fusable
from .activation_function import (
    GLU_VARIANTS,
    get_activation,
    make_gated_ffn,
)
from .mhc import ManifoldHyperConnections
from .moe import MoELayer
from src.registry import (
    ComponentFamily,
    bind_params,
    ensure_builtins,
    registry,
    resolve_builder,
)


@dataclass
class LayerContext:
    """Mutable per-forward context threaded across layers.

    The encoder creates one context per loop cycle and passes it to every
    layer. Mixers opt in with ``uses_layer_ctx = True`` (currently ``dsa``):
    ``dsa_run_length`` counts the consecutive ``dsa`` layers already run in
    this cycle (cross-layer shared-indexer groups, arXiv:2603.12201) and
    ``dsa_topk`` carries the last full indexer's top-k selection. Layers whose
    mixer does not opt in reset both fields, so a group never spans across a
    non-indexed layer. ``cycle`` is the loop iteration index (0-based).

    Attributes:
        cycle: Loop iteration index of the current pass.
        dsa_run_length: Consecutive ``dsa`` layers processed in this cycle.
        dsa_topk: Top-k token indices produced by the last full ``dsa``
            indexer in this cycle (``None`` before the first full layer).
    """

    cycle: int = 0
    dsa_run_length: int = 0
    dsa_topk: Optional[torch.Tensor] = None


class HybridLayer(nn.Module):
    """Per-layer dispatcher: attention mixer + FFN (dense or MoE) + optional Mixture-of-Depths.

    Each :class:`HybridLayer` instantiates the attention mixer specified by
    ``layer_type``, a normalization layer, and a feed-forward block. The FFN
    can be a standard dense MLP or a Mixture-of-Experts (MoE) block with
    top-k expert routing. When ``use_mixture_of_depths`` is enabled, only the
    top-capacity tokens are passed through the full layer; remaining tokens
    are scattered back unchanged.

    Mixers listed in :attr:`TRAINING_FREE_LAYERS` (``fasa``,
    ``sparge``) define only an inference-time sparse heuristic. In
    training mode this layer substitutes standard dense attention over the
    mixer's own projections (``mixer.dense_forward``), so they train from
    scratch and switch to the sparse path at eval time. A one-time warning is
    emitted the first time a layer takes the dense surrogate.

    Attributes:
        layer_type: The mixer type string (e.g. ``"retnet"``, ``"ode"``).
        norm1: Pre-attention normalization layer.
        norm2: Pre-FFN normalization layer.
        mixer: The instantiated attention mixer module.
        moe_layer: The :class:`~src.model.moe.layer.MoELayer` (None if the
            layer runs the dense FFN).
        top_k: Number of experts activated per token in MoE mode.
        ffn: Dense FFN sequential block (None if MoE mode).
        depth_router: Mixture-of-Depths token router (None if disabled).
        use_moe: Whether this physical layer runs the MoE FFN.
        use_hash: Whether this MoE layer uses the fixed token-id table.
        use_mixture_of_depths: Whether Mixture-of-Depths routing is active.
        mixture_of_depths_capacity_ratio: Fraction of tokens selected.
        mixture_of_depths_router_aux_loss_weight: Aux loss weight.
        last_mixture_of_depths_aux_loss: Aux loss from the most recent
            forward pass (None if MoD disabled).
        last_mixture_of_depths_selected_fraction: Fraction of tokens
            selected in the most recent forward pass.
        last_mixture_of_depths_capacity: Token capacity used in the most
            recent forward pass.
    """

    ensure_builtins()
    TRAINING_FREE_LAYERS = frozenset(
        registry.property_set(ComponentFamily.MIXER, "training_free")
    )

    def __init__(
        self,
        config: FrankensteinModelConfig,
        layer_type: str,
        pos_encoder=None,
        layer_index: int = 0,
    ):
        """Initialize a hybrid layer for the given mixer type.

        Args:
            config: :class:`FrankensteinModelConfig` instance with model hyperparameters.
            layer_type: String identifying the attention mixer. Must be one
                of the keys in the internal mixer registry or ``"mamba"``.
            pos_encoder: Optional shared positional encoding module forwarded
                to attention mixers that accept it. ``None`` leaves mixers
                to build/use their own PE.
            layer_index: Zero-based physical layer index. Decides whether the
                layer runs the dense FFN or the MoE FFN (``moe.layout``) and
                whether it uses hash routing.

        Raises:
            ValueError: If ``layer_type`` is not recognized.
        """
        super().__init__()
        self.layer_type = layer_type
        self.pos_encoder = pos_encoder
        self._dense_fallback_warned = False
        # Hyperloop (arXiv:2604.21254) replaces the per-sublayer mHC wiring
        # with loop-level hyper-connections owned by the encoder: layers run
        # the standard C-dimensional path, and MoD becomes compatible again
        # (the n-stream residual only exists between loop iterations).
        self.use_mhc = bool(getattr(config.mhc, "enabled", False)) and not bool(
            getattr(config.mhc, "hyperloop", False)
        )
        self.use_mixture_of_depths = bool(getattr(config.mixture_of_depths, "enabled", False))
        if self.use_mhc and self.use_mixture_of_depths:
            raise ValueError(
                "mHC (use_mhc) and Mixture-of-Depths (use_mixture_of_depths) "
                "are mutually exclusive: MoD token routing operates on a single "
                "C-dimensional stream, which conflicts with the n-stream residual."
            )
        self.norm1 = get_norm(config)
        self.layer_index = int(layer_index)
        # Per-layer layout (moe.layout): leading dense layers + interleaving.
        self.use_moe = bool(config.is_moe_layer(self.layer_index))
        if self.use_moe:
            moe_rank = sum(config.moe_layer_mask()[: self.layer_index])
            self.use_hash = moe_rank < int(getattr(config.moe.routing, "hash_layers", 0))
        else:
            self.use_hash = False
        self.mixture_of_depths_capacity_ratio = float(
            getattr(config.mixture_of_depths, "capacity_ratio", 1.0)
        )
        self.mixture_of_depths_router_aux_loss_weight = float(
            getattr(config.mixture_of_depths, "router_aux_loss_weight", 0.0)
        )
        self.last_mixture_of_depths_aux_loss: Optional[torch.Tensor] = None
        self.last_mixture_of_depths_selected_fraction: float = 1.0
        self.last_mixture_of_depths_capacity: Optional[int] = None

        proj_cls = BitLinear if config.bitnet.enabled else nn.Linear
        router_cls = BitLinear if (config.bitnet.enabled and getattr(config.bitnet, "routers", False)) else nn.Linear

        # Residual-connection strategy (arXiv:2603.15031). Decides whether
        # to add the layer output to the residual (standard / none / AttnRes
        # managed externally by the encoder).
        ensure_builtins()
        self.residual_type = str(getattr(config.residuals, "type", "standard")).lower()
        if self.residual_type not in registry.names(ComponentFamily.RESIDUAL):
            raise ValueError(
                f"Unknown residual_type {self.residual_type!r}; expected one of "
                f"{list(registry.names(ComponentFamily.RESIDUAL))}."
            )
        # AttnRes variants are handled by an external ResidualBase module
        # injected by FrankensteinEncoder — the layer itself never touches
        # the residual sum (the encoder passes the attended ``x`` in).

        ensure_builtins()
        canonical = registry.resolve_name(ComponentFamily.MIXER, layer_type)
        spec = registry.get(ComponentFamily.MIXER, canonical)
        attention_block = getattr(config, "attention", None)
        raw_params = {}
        if isinstance(attention_block, dict):
            raw_params = attention_block.get(canonical) or {}
        mixer_params = bind_params(spec, raw_params)
        builder = resolve_builder(spec.builder)
        if canonical == "dsa":
            # Cross-layer shared indexer groups: only the *full* layer of
            # each group allocates the lightning indexer (shared layers carry
            # the MLA trunk only; the forward reuses the group's top-k).
            full_indexer = bool(config.dsa_full_indexer_mask()[self.layer_index])
            self.mixer = builder(
                config,
                pos_encoder=pos_encoder,
                params=mixer_params,
                full_indexer=full_indexer,
            )
        else:
            self.mixer = builder(
                config, pos_encoder=pos_encoder, params=mixer_params
            )

        # Transversal fixed-numerics opt-in (arXiv:2610.31642): attached here so
        # every mixer (and the KV-cache hooks that receive it) can dispatch its
        # explicit softmax/log-softmax through ``numerics.module_softmax``.
        self.mixer.use_fixed_softmax = bool(getattr(config.numerics, "fixed_softmax", False))

        self.norm2 = get_norm(config)
        is_glu = config.ffn.activation in GLU_VARIANTS
        activation_name = str(config.ffn.activation)
        activation_cfg = getattr(config.ffn, "activation_config", None) or {}
        situ_beta_gate = (
            float(activation_cfg.get("situ_beta_gate", 4.0))
            if activation_name == "situ"
            else None
        )
        situ_beta_up = (
            float(activation_cfg.get("situ_beta_up", 25.0))
            if activation_name == "situ"
            else None
        )

        # FlashNorm fusion (Prop. 2 of arXiv:2407.09577): when norm_type is
        # flash_norm and the FFN is the simple elementwise non-MoE path,
        # fold norm2 into the FFN's first linear projection. The router in
        # MoE needs a normalized input, and GLU FFNs have two parallel
        # projections (gate + up) that would each need their own fusion;
        # those cases keep norm2 as a standalone FlashNorm.
        fuse_ffn_input = (
            is_norm_fusable(config) and not is_glu and not self.use_moe
        )
        flashnorm_partial_ratio = float(getattr(config.norm, "flashnorm_partial_ratio", 0.0))

        def _build_ffn(
            intermediate_size: Optional[int] = None,
            in_out_size: Optional[int] = None,
            clamp: float = 0.0,
        ):
            """Return a fresh FFN block (gated or elementwise activation).

            Args:
                intermediate_size: FFN width; defaults to
                    ``config.ffn.hidden_size``.
                in_out_size: Input/output width; defaults to
                    ``config.dims.hidden_size``. LatentMoE experts pass the latent
                    width here.
                clamp: Upper bound applied to the activation input; ``0``
                    disables it (``moe.experts.activation_clamp``).
            """
            width = int(intermediate_size or config.ffn.hidden_size)
            in_out = int(in_out_size or config.dims.hidden_size)
            if is_glu:
                # Gated FFN units own their projections; use the same
                # proj_cls (BitLinear when BitNet is on) for BitNet parity.
                return make_gated_ffn(
                    config.ffn.activation,
                    hidden_size=in_out,
                    intermediate_size=width,
                    bias=False,
                    dropout=float(getattr(config.dims, "dropout", 0.0) or 0.0),
                    proj_factory=proj_cls,
                    clamp_value=(float(clamp) if clamp else None),
                    beta_gate=situ_beta_gate,
                    beta_up=situ_beta_up,
                )
            if fuse_ffn_input and in_out == config.dims.hidden_size:
                # Fused first projection: FlashNorm + Linear in one module.
                # The bias-free path applies Prop. 2 (deferred scalar RMS).
                if config.bitnet.enabled:
                    first_proj = FlashNormBitLinear(
                        in_out,
                        width,
                        bias=False,
                        partial_ratio=flashnorm_partial_ratio,
                    )
                else:
                    first_proj = FlashNormLinear(
                        in_out,
                        width,
                        bias=False,
                        partial_ratio=flashnorm_partial_ratio,
                    )
            else:
                first_proj = proj_cls(in_out, width)
            layers = [first_proj]
            if clamp:
                layers.append(nn.Hardtanh(-float(clamp), float(clamp)))
            layers.append(get_activation(config, dim=width))
            layers.append(proj_cls(width, in_out))
            return nn.Sequential(*layers)

        if fuse_ffn_input:
            # norm2 is absorbed into the FFN's first projection.
            self.norm2 = nn.Identity()

        self.moe_layer = None
        if self.use_moe:
            self.top_k = int(config.moe.top_k)
            self.ffn = None
            # Router and latent projections share the MoE layer; the router
            # uses ``router_cls`` (BitLinear only with ``bitnet_routers``)
            # while the latent projections follow the regular projection class.
            self.moe_layer = MoELayer(
                config,
                expert_factory=_build_ffn,
                router_factory=lambda i, o, b: router_cls(i, o, bias=b),
                linear_factory=lambda i, o, b: proj_cls(i, o, bias=b),
                use_hash=self.use_hash,
            )
        else:
            self.top_k = 0
            self.ffn = _build_ffn()
        self.depth_router = (
            router_cls(config.dims.hidden_size, 1, bias=False) if self.use_mixture_of_depths else None
        )

        # mHC: one module per layer function (attention, then FFN). The n-stream
        # residual is shared and read/written by both sub-functions.
        if self.use_mhc:
            self.mhc_attn = ManifoldHyperConnections(
                hidden_size=config.dims.hidden_size,
                expansion_rate=config.mhc.expansion_rate,
                sinkhorn_iters=config.mhc.sinkhorn_iters,
                gating_init=config.mhc.gating_init,
                use_bitnet=config.bitnet.enabled,
                full_prec_under_bitnet=config.mhc.full_prec_under_bitnet,
            )
            self.mhc_ffn = ManifoldHyperConnections(
                hidden_size=config.dims.hidden_size,
                expansion_rate=config.mhc.expansion_rate,
                sinkhorn_iters=config.mhc.sinkhorn_iters,
                gating_init=config.mhc.gating_init,
                use_bitnet=config.bitnet.enabled,
                full_prec_under_bitnet=config.mhc.full_prec_under_bitnet,
            )
        else:
            self.mhc_attn = None
            self.mhc_ffn = None

    @property
    def router(self):
        """Legacy accessor for the MoE router (``None`` on dense layers)."""
        return self.moe_layer.router if self.moe_layer is not None else None

    @property
    def experts(self):
        """Legacy accessor for the routed experts (``None`` on dense layers)."""
        return self.moe_layer.experts if self.moe_layer is not None else None

    def _training_free_dense_forward(
        self,
        x: torch.Tensor,
        logical_layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Run the dense surrogate for a training-free mixer.

        Training-free mixers (``fasa``, ``sparge``) only implement
        their sparse heuristic for inference. During training the layer runs
        standard dense attention with the mixer's own projections so gradients
        land on the weights the eval path reads.

        Args:
            x: Input tensor of shape ``(batch, seq_len, hidden_size)``.
            logical_layer_idx: Logical layer index forwarded to the
                positional encoder.

        Returns:
            Output tensor of shape ``(batch, seq_len, hidden_size)``.
        """
        if not self._dense_fallback_warned:
            self._dense_fallback_warned = True
            warnings.warn(
                f"Layer '{self.layer_type}' is a training-free inference mixer: "
                "training now uses standard dense attention over the mixer's "
                "projections and the sparse path activates at eval time.",
                UserWarning,
                stacklevel=2,
            )
        return self.mixer.dense_forward(
            x, logical_layer_idx=logical_layer_idx, pos_encoder=self.pos_encoder
        )

    def _forward_dense(
        self,
        x,
        logical_layer_idx: Optional[int] = None,
        input_ids: Optional[torch.Tensor] = None,
        cache=None,
        cache_position: Optional[int] = None,
        layer_ctx: Optional[LayerContext] = None,
    ):
        """Run the full attention + FFN path for all tokens (no MoD routing).

        Args:
            x: Input tensor of shape ``(B, S, hidden_size)``.
            logical_layer_idx: Global logical layer index (0-based across
                loops). Passed to mixers that need positional awareness.
            input_ids: Original token IDs, required by Engram layers.
            cache: Optional :class:`~src.model.cache.manager.FrankensteinCache`
                (KV-cache manager). Mixers only receive a resolved slot when
                their capability spec + implementation status allow it (D5).
            cache_position: Absolute index of the first token in ``x``.
            layer_ctx: Optional per-forward :class:`LayerContext` (cross-layer
                mixer state such as DSA shared-indexer groups).

        Returns:
            Output tensor of shape ``(B, S, hidden_size)``.

        Raises:
            Nothing is raised for training-free mixers: they are trained via
                the dense surrogate.
        """
        # ---- mHC path: the stream is (B, S, n, C) across the whole layer.
        # Attention and FFN each act as a layer function on the C-dim pre-
        # projection, writing back onto the shared n-stream residual.
        if self.use_mhc:
            return self._forward_dense_mhc(
                x,
                logical_layer_idx=logical_layer_idx,
                input_ids=input_ids,
                cache=cache,
                cache_position=cache_position,
                layer_ctx=layer_ctx,
            )

        mixer_ctx = self._mixer_layer_ctx(layer_ctx)
        mixer_kwargs = {"layer_ctx": mixer_ctx} if mixer_ctx is not None else {}

        residual = x
        x = self.norm1(x)

        # Slot resolution is declarative: unsupported / unimplemented /
        # per-mixer-disabled mixers receive ``None`` and run the legacy path
        # (D5 — inference never fails because of the cache). The n-stream
        # mHC/hyperloop residual is per-token state; no cross-step carry is
        # assumed here (R6 — asserted by tests/test_kv_cache_mechanisms.py).
        slot = None
        if cache is not None:
            slot = cache.resolve_slot(logical_layer_idx or 0, self)

        if self.training and self.layer_type in self.TRAINING_FREE_LAYERS:
            # Training-free inference mixer: train as standard dense attention
            # over the mixer's own projections (training never uses a cache).
            x = self._training_free_dense_forward(x, logical_layer_idx=logical_layer_idx)
        elif self.layer_type == "mamba":
            x = x + self.mixer(x)
        elif self.layer_type in {"ode", "retnet"}:
            # Call shape S2: the mixer replaces x wholesale. State slots are
            # threaded when the mixer's spec supports them (F2).
            if slot is not None:
                x = self.mixer(
                    x,
                    logical_layer_idx=logical_layer_idx,
                    pos_encoder=self.pos_encoder,
                    cache=slot,
                    cache_position=cache_position,
                )
            else:
                x = self.mixer(x)
        elif self.layer_type == "engram":
            x = self.mixer(x, input_ids=input_ids, logical_layer_idx=logical_layer_idx, pos_encoder=self.pos_encoder)
        elif self.layer_type == "memory":
            # Memory Attention indexes a token-ID memory table, so it needs the
            # token IDs on every path (legacy and cached).
            x = self.mixer(
                x,
                input_ids=input_ids,
                logical_layer_idx=logical_layer_idx,
                pos_encoder=self.pos_encoder,
                cache=slot,
                cache_position=cache_position,
            )
        elif slot is not None:
            x = self.mixer(
                x,
                logical_layer_idx=logical_layer_idx,
                pos_encoder=self.pos_encoder,
                cache=slot,
                cache_position=cache_position,
                **mixer_kwargs,
            )
        else:
            x = self.mixer(
                x,
                logical_layer_idx=logical_layer_idx,
                pos_encoder=self.pos_encoder,
                **mixer_kwargs,
            )

        # Residual merge: standard adds the input, none drops it,
        # AttnRes variants receive the attended ``x`` from the encoder
        # (the encoder has already applied depth-wise attention via
        # the ResidualBase module).
        if self.residual_type == "none":
            # x is already the layer output; do not add the residual back.
            pass
        else:
            x = residual + x

        residual = x
        x = self.norm2(x)

        if self.use_moe:
            out = self.moe_layer(x, input_ids=input_ids)
            if self.residual_type == "none":
                return out
            return residual + out

        if self.residual_type == "none":
            x = self.ffn(x)
        else:
            x = residual + self.ffn(x)
        return x

    def _mixer_layer_ctx(self, layer_ctx: Optional[LayerContext]):
        """Return the layer context for this layer's mixer (``None`` unused).

        Mixers opt in with ``uses_layer_ctx = True`` (DSA indexer groups). A
        layer whose mixer does not opt in resets the run bookkeeping so an
        indexer group never spans across a non-indexed layer.

        Args:
            layer_ctx: The per-forward context threaded by the encoder.

        Returns:
            The context when the mixer consumes it, else ``None``.
        """
        if layer_ctx is None:
            return None
        if bool(getattr(self.mixer, "uses_layer_ctx", False)):
            return layer_ctx
        layer_ctx.dsa_run_length = 0
        layer_ctx.dsa_topk = None
        return None

    def _forward_dense_mhc(
        self,
        x,
        logical_layer_idx: Optional[int] = None,
        input_ids: Optional[torch.Tensor] = None,
        cache=None,
        cache_position: Optional[int] = None,
        layer_ctx: Optional[LayerContext] = None,
    ):
        """Run the attention + FFN path over an n-stream mHC residual.

        The input ``x`` is the ``(B, S, n, C)`` n-stream residual. The
        attention mixer and FFN each act as a layer function ``F`` on the
        C-dimensional pre-projection ``Fpre = H[pre] @ x``, writing their
        output back onto the shared stream via ``H[post]`` / ``H[res]``.

        Args:
            x: Input stream of shape ``(B, S, n, C)``.
            logical_layer_idx: Global logical layer index (0-based across
                loops). Passed to mixers that need positional awareness.
            input_ids: Original token IDs, required by Engram layers.
            cache: Optional KV-cache manager (mixers receive resolved slots
                only when their capability spec allows, D5).
            cache_position: Absolute index of the first token in ``x``.
            layer_ctx: Optional per-forward :class:`LayerContext`.

        Returns:
            Updated stream of shape ``(B, S, n, C)``.

        Raises:
            Nothing is raised for training-free mixers: they are trained via
                the dense surrogate.
        """
        # Slot resolution mirrors the dense path (declarative, D5).
        slot = None
        if cache is not None:
            slot = cache.resolve_slot(logical_layer_idx or 0, self)
        mixer_ctx = self._mixer_layer_ctx(layer_ctx)
        mixer_kwargs = {"layer_ctx": mixer_ctx} if mixer_ctx is not None else {}

        # Attention sub-function.
        fpre = self.mhc_attn.fpre(x)
        attn_in = self.norm1(fpre)
        if self.training and self.layer_type in self.TRAINING_FREE_LAYERS:
            # Training-free inference mixer: dense surrogate over the mixer's
            # own projections (training never uses a cache).
            attn_out = self._training_free_dense_forward(
                attn_in, logical_layer_idx=logical_layer_idx
            )
        elif self.layer_type == "mamba":
            attn_out = self.mixer(attn_in)
        elif self.layer_type in {"ode", "retnet"}:
            if slot is not None:
                attn_out = self.mixer(
                    attn_in,
                    logical_layer_idx=logical_layer_idx,
                    pos_encoder=self.pos_encoder,
                    cache=slot,
                    cache_position=cache_position,
                )
            else:
                attn_out = self.mixer(attn_in)
        elif self.layer_type == "engram":
            attn_out = self.mixer(
                attn_in,
                input_ids=input_ids,
                logical_layer_idx=logical_layer_idx,
                pos_encoder=self.pos_encoder,
            )
        elif self.layer_type == "memory":
            attn_out = self.mixer(
                attn_in,
                input_ids=input_ids,
                logical_layer_idx=logical_layer_idx,
                pos_encoder=self.pos_encoder,
                cache=slot,
                cache_position=cache_position,
            )
        elif slot is not None:
            attn_out = self.mixer(
                attn_in,
                logical_layer_idx=logical_layer_idx,
                pos_encoder=self.pos_encoder,
                cache=slot,
                cache_position=cache_position,
                **mixer_kwargs,
            )
        else:
            attn_out = self.mixer(
                attn_in,
                logical_layer_idx=logical_layer_idx,
                pos_encoder=self.pos_encoder,
                **mixer_kwargs,
            )
        x = self.mhc_attn.recombine(x, attn_out)

        # FFN sub-function.
        fpre = self.mhc_ffn.fpre(x)
        ffn_in = self.norm2(fpre)
        if self.use_moe:
            ffn_out = self.moe_layer(ffn_in, input_ids=input_ids)
        else:
            ffn_out = self.ffn(ffn_in)

        return self.mhc_ffn.recombine(x, ffn_out)

    def _mixture_of_depths_capacity(self, seq_len: int) -> int:
        """Compute the token capacity for Mixture-of-Depths routing.

        Args:
            seq_len: Sequence length of the current batch.

        Returns:
            Integer token capacity, at least 1.
        """
        return max(1, int(math.ceil(seq_len * self.mixture_of_depths_capacity_ratio)))

    def forward(
        self,
        x,
        logical_layer_idx: Optional[int] = None,
        input_ids: Optional[torch.Tensor] = None,
        cache=None,
        cache_position: Optional[int] = None,
        layer_ctx: Optional[LayerContext] = None,
    ):
        """Forward pass with optional Mixture-of-Depths token routing.

        When MoD is disabled, delegates directly to :meth:`_forward_dense`.
        When MoD is enabled, computes per-token router scores, selects the
        top-capacity tokens, runs the dense path on those tokens only, and
        scatters the updated tokens back into the original sequence. An
        auxiliary load-balancing loss is computed and stored in
        ``last_mixture_of_depths_aux_loss``.

        When a KV cache is active, MoD routing is **forced dense at prefill**
        (multi-token chunks): routing would produce ragged, token-dependent
        caches (D8). At decode the single token already degenerates to dense
        (capacity >= 1 = seq_len), so cached decode is safe by construction.

        Args:
            x: Input tensor of shape ``(B, S, hidden_size)``.
            logical_layer_idx: Global logical layer index (0-based across
                loops).
            input_ids: Original token IDs, required by Engram layers.
            cache: Optional KV-cache manager.
            cache_position: Absolute index of the first token in ``x``.
            layer_ctx: Optional per-forward :class:`LayerContext`.

        Returns:
            Output tensor of shape ``(B, S, hidden_size)``.

        Raises:
            ValueError: If MoD is active and the sequence length is 0.
        """
        if not self.use_mixture_of_depths:
            self.last_mixture_of_depths_aux_loss = None
            self.last_mixture_of_depths_selected_fraction = 1.0
            self.last_mixture_of_depths_capacity = x.size(1)
            return self._forward_dense(
                x,
                logical_layer_idx=logical_layer_idx,
                input_ids=input_ids,
                cache=cache,
                cache_position=cache_position,
                layer_ctx=layer_ctx,
            )

        # D8: forced-dense prefill when caching (ragged caches out of scope
        # for v1; documented train/inference divergence — it can only add
        # K/V, never attend to keys that do not exist).
        if cache is not None and cache.force_dense_prefill and x.size(1) > 1:
            self.last_mixture_of_depths_aux_loss = None
            self.last_mixture_of_depths_selected_fraction = 1.0
            self.last_mixture_of_depths_capacity = x.size(1)
            return self._forward_dense(
                x,
                logical_layer_idx=logical_layer_idx,
                input_ids=input_ids,
                cache=cache,
                cache_position=cache_position,
                layer_ctx=layer_ctx,
            )

        batch_size, seq_len, hidden_size = x.shape
        if seq_len == 0:
            raise ValueError("Mixture-of-Depths requires a non-empty token sequence")
        capacity = self._mixture_of_depths_capacity(seq_len)
        self.last_mixture_of_depths_capacity = capacity
        self.last_mixture_of_depths_selected_fraction = capacity / seq_len

        router_logits = self.depth_router(x).squeeze(-1)
        router_probs = torch.sigmoid(router_logits)
        self.last_mixture_of_depths_aux_loss = (
            (router_probs.mean(dim=1) - self.mixture_of_depths_capacity_ratio).pow(2).mean()
        )

        if capacity >= seq_len:
            return self._forward_dense(
                x, logical_layer_idx=logical_layer_idx, layer_ctx=layer_ctx
            )

        selected_indices = torch.topk(router_logits, k=capacity, dim=1).indices
        selected_indices, _ = torch.sort(selected_indices, dim=1)
        gather_index = selected_indices.unsqueeze(-1).expand(batch_size, capacity, hidden_size)
        selected_tokens = torch.gather(x, dim=1, index=gather_index)
        selected_input_ids = None
        if input_ids is not None:
            selected_input_ids = torch.gather(input_ids, dim=1, index=selected_indices)
        updated_tokens = self._forward_dense(
            selected_tokens,
            logical_layer_idx=logical_layer_idx,
            input_ids=selected_input_ids,
            layer_ctx=layer_ctx,
        )
        return torch.scatter(x, dim=1, index=gather_index, src=updated_tokens)

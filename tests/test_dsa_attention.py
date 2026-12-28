"""DeepSeek Sparse Attention (``dsa``) tests.

Covers the mixer used by GLM-5 / GLM-5.4 (arXiv:2508.02524, arXiv:2603.12201):

* shapes, causality (decoder) and gradient flow;
* ``index_topk >= T`` reduces to dense causal MLA;
* cross-layer shared indexer groups (1 full + g-1 shared);
* indexer freeze and the optional KL alignment loss;
* NoPE / RoPE (slice-width rotary frequencies) and BitNet;
* exact parameter-count formula;
* schema registration (enum, fragment) and fallback behaviour.
"""

import unittest
from importlib.util import find_spec

TORCH_AVAILABLE = find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn

    from src.model.attention.sparse.dsa import DSAAttention
    from src.model.config import FrankensteinModelConfig, merge_model_blocks
    from src.model.frankenstein_decoder import FrankensteinDecoder


def _config(**overrides):
    base = {
        "dims": {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_layers": 2,
            "num_loops": 1,
            "num_heads": 4,
            "dropout": 0.0,
            "layer_pattern": ["dsa", "dsa"],
            "mode": "decoder",
        },
        "attention": {
            "dsa": {
                "latent_rank": 16,
                "q_lora_rank": 8,
                "num_heads": 4,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 4,
                "v_head_dim": 8,
                "index_n_heads": 2,
                "index_head_dim": 8,
                "index_topk": 4,
                "indexer_group_size": 1,
            }
        },
        "bitnet": {"enabled": False},
        "moe": {"enabled": False},
        "positional_encoding": "rope",
        "norm": {"type": "rms_norm", "eps": 1e-5},
        "ffn": {"hidden_size": 64},
    }
    base = merge_model_blocks(base, overrides)
    return FrankensteinModelConfig.from_dict(base)


def _decoder(**overrides):
    torch.manual_seed(0)
    return FrankensteinDecoder(_config(**overrides)).eval()


@unittest.skipUnless(TORCH_AVAILABLE, "torch required")
class DSAMixerTests(unittest.TestCase):
    def _mixer(self, **overrides):
        cfg = _config(**overrides)
        layer = cfg.attention["dsa"]
        return DSAAttention(cfg, params=None), layer

    def test_forward_shapes_and_backward(self):
        cfg = _config()
        mixer = DSAAttention(cfg)
        x = torch.randn(2, 8, 32, requires_grad=True)
        out = mixer(x)
        self.assertEqual(tuple(out.shape), (2, 8, 32))
        out.pow(2).mean().backward()
        self.assertIsNotNone(x.grad)

    def test_causal_masking(self):
        model = _decoder()
        x = torch.randint(0, 64, (1, 8))
        x2 = x.clone()
        x2[0, 5] = (x2[0, 5] + 1) % 64
        with torch.inference_mode():
            a = model(x)
            b = model(x2)
        self.assertTrue(torch.allclose(a[:, :5], b[:, :5], atol=1e-6))
        self.assertFalse(torch.allclose(a[:, 5], b[:, 5], atol=1e-6))

    def test_large_topk_equals_dense_attention(self):
        cfg = _config(
            attention={"dsa": {"index_topk": 64}},
            dims={"layer_pattern": ["dsa"]},
        )
        mixer = DSAAttention(cfg)
        x = torch.randn(1, 8, 32)
        with torch.no_grad():
            sparse_out = mixer(x)
            # Force the selection mask to the full causal mask: with
            # index_topk >= T every causal key is selected anyway.
            original = mixer._selection_mask

            def _dense_mask(topk, seq_len, device):
                causal = torch.tril(
                    torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
                )
                return causal.unsqueeze(0).expand(topk.shape[0], -1, -1)

            mixer._selection_mask = _dense_mask
            dense_out = mixer(x)
            mixer._selection_mask = original
        self.assertTrue(torch.allclose(sparse_out, dense_out, atol=1e-6))

    def test_shared_indexer_group_allocates_and_runs_indexer_only_on_full(self):
        model = _decoder(
            attention={"dsa": {"indexer_group_size": 2}},
            dims={"layer_pattern": ["dsa", "dsa"]},
        )
        full_layer, shared_layer = model.backbone.layers
        self.assertIsNotNone(full_layer.mixer.idx_q_proj)
        self.assertIsNone(shared_layer.mixer.idx_q_proj)
        self.assertIsNone(shared_layer.mixer.idx_weights)
        calls = [0]
        handle = full_layer.mixer.idx_q_proj.register_forward_hook(
            lambda *a: calls.__setitem__(0, calls[0] + 1)
        )
        with torch.inference_mode():
            model(torch.randint(0, 64, (1, 6)))
        handle.remove()
        self.assertEqual(calls, [1])
        # Shared layer carries the trunk only: full - shared = indexer params.
        full_p = sum(p.numel() for p in full_layer.mixer.parameters())
        shared_p = sum(p.numel() for p in shared_layer.mixer.parameters())
        n_i, d_i = 2, 8
        expected_indexer = 8 * n_i * d_i + 32 * d_i + 2 * d_i + 32 * n_i
        self.assertEqual(full_p - shared_p, expected_indexer)

    def test_full_indexer_mask_partition(self):
        cfg = _config(
            dims={
                "num_layers": 8,
                "layer_pattern": ["dsa"] * 8,
                "num_loops": 2,
            },
            loop={"begin_layers": 2, "end_layers": 2},
            attention={"dsa": {"indexer_group_size": 2}},
        )
        # segments: prelude 2 (full at 0), core 4 (full at 0, 2), coda 2 (full at 0)
        self.assertEqual(
            cfg.dsa_full_indexer_mask(),
            [True, False, True, False, True, False, True, False],
        )
        glm = FrankensteinModelConfig.from_dict(
            {
                "dims": {
                    "hidden_size": 64,
                    "num_layers": 78,
                    "num_loops": 2,
                    "num_heads": 4,
                    "layer_pattern": ["dsa"],
                },
                "loop": {"begin_layers": 26, "end_layers": 24},
                "attention": {"dsa": {"indexer_group_size": 4}},
                "ffn": {"hidden_size": 64},
            }
        )
        mask = glm.dsa_full_indexer_mask()
        self.assertEqual(sum(mask), 20)  # 7 prelude + 7 core + 6 coda
        self.assertEqual(len(mask), 78)

    def test_group_size_one_runs_every_indexer(self):
        model = _decoder(attention={"dsa": {"indexer_group_size": 1}})
        calls = [0, 0]
        handles = []
        for i, layer in enumerate(model.backbone.layers):
            def _hook(module, args, output, _i=i):
                calls[_i] += 1
            handles.append(layer.mixer.idx_q_proj.register_forward_hook(_hook))
        with torch.inference_mode():
            model(torch.randint(0, 64, (1, 6)))
        for handle in handles:
            handle.remove()
        self.assertEqual(calls, [1, 1])

    def test_group_never_spans_a_non_dsa_layer(self):
        model = _decoder(
            attention={"dsa": {"indexer_group_size": 2}},
            dims={
                "num_layers": 3,
                "layer_pattern": ["dsa", "standard", "dsa"],
            },
        )
        calls = [0, 0]
        self.assertIsNotNone(model.backbone.layers[0].mixer.idx_q_proj)
        self.assertIsNotNone(model.backbone.layers[2].mixer.idx_q_proj)
        handles = [
            model.backbone.layers[0].mixer.idx_q_proj.register_forward_hook(
                lambda *a: calls.__setitem__(0, calls[0] + 1)
            ),
            model.backbone.layers[2].mixer.idx_q_proj.register_forward_hook(
                lambda *a: calls.__setitem__(1, calls[1] + 1)
            ),
        ]
        with torch.inference_mode():
            model(torch.randint(0, 64, (1, 6)))
        for handle in handles:
            handle.remove()
        # The standard layer resets the run, so the trailing dsa layer is a
        # new group start (full indexer).
        self.assertEqual(calls, [1, 1])

    def test_indexer_freeze_blocks_gradients(self):
        # The LM path selects tokens through discrete top-k indices, so the
        # only differentiable path to the indexer is the KL alignment loss.
        cfg = _config(attention={"dsa": {"kl_loss_weight": 0.1, "indexer_freeze": True}})
        mixer = DSAAttention(cfg)
        x = torch.randn(1, 6, 32)
        mixer(x)
        self.assertIsNotNone(mixer.last_kl_alignment_loss)
        self.assertFalse(mixer.last_kl_alignment_loss.requires_grad)
        for name, p in mixer.named_parameters():
            if name.startswith("idx_"):
                self.assertIsNone(p.grad, name)

        cfg2 = _config(attention={"dsa": {"kl_loss_weight": 0.1, "indexer_freeze": False}})
        mixer2 = DSAAttention(cfg2)
        mixer2(x)
        self.assertIsNotNone(mixer2.last_kl_alignment_loss)
        self.assertTrue(mixer2.last_kl_alignment_loss.requires_grad)
        mixer2.last_kl_alignment_loss.backward()
        for name, p in mixer2.named_parameters():
            if name.startswith("idx_"):
                self.assertIsNotNone(p.grad, name)

    def test_kl_alignment_loss_attribute(self):
        cfg_off = _config(attention={"dsa": {"kl_loss_weight": 0.0, "indexer_freeze": False}})
        mixer_off = DSAAttention(cfg_off)
        mixer_off(torch.randn(1, 6, 32))
        self.assertIsNone(mixer_off.last_kl_alignment_loss)
        cfg_on = _config(attention={"dsa": {"kl_loss_weight": 0.1, "indexer_freeze": False}})
        mixer_on = DSAAttention(cfg_on)
        mixer_on(torch.randn(1, 6, 32))
        self.assertIsInstance(mixer_on.last_kl_alignment_loss, torch.Tensor)
        self.assertGreater(float(mixer_on.last_kl_alignment_loss), 0.0)

    def test_rope_uses_slice_width_offsets(self):
        cfg = _config(positional_encoding_parameters={"use_pe": {"dsa_use_pe": True}})
        mixer = DSAAttention(cfg)
        self.assertEqual(mixer._rope.head_dim, 4)  # qk_rope_head_dim, not 32 // 4 = 8
        self.assertEqual(mixer._index_rope, mixer._rope)

    def test_nope_runs_without_rotary_encoder(self):
        cfg = _config(positional_encoding_parameters={"use_pe": {"dsa_use_pe": False}})
        mixer = DSAAttention(cfg)
        self.assertIsNone(mixer._rope)
        self.assertEqual(tuple(mixer(torch.randn(1, 6, 32)).shape), (1, 6, 32))

    def test_bitnet_indexer_stays_linear(self):
        cfg = _config(bitnet={"enabled": True, "routers": False})
        mixer = DSAAttention(cfg)
        self.assertIsInstance(mixer.idx_weights, nn.Linear)
        self.assertEqual(tuple(mixer(torch.randn(1, 6, 32)).shape), (1, 6, 32))

    def test_parameter_count_formula(self):
        cfg = _config()
        mixer = DSAAttention(cfg)
        H, nH = 32, 4
        r_q, r_kv = cfg.attention["dsa"]["q_lora_rank"], cfg.attention["dsa"]["latent_rank"]
        d_nope, d_rope, d_v = 8, 4, 8
        n_i, d_i = 2, 8
        trunk = (
            H * r_q
            + r_q  # q_a_layernorm
            + r_q * nH * (d_nope + d_rope)
            + H * (r_kv + d_rope)
            + r_kv  # kv_a_layernorm
            + r_kv * nH * (d_nope + d_v)
            + nH * d_v * H
        )
        indexer = r_q * n_i * d_i + H * d_i + 2 * d_i + H * n_i
        total = sum(p.numel() for p in mixer.parameters())
        self.assertEqual(total, trunk + indexer)

    def test_explicit_null_ranks_fall_back_to_defaults(self):
        cfg = _config(
            attention={
                "dsa": {
                    "latent_rank": None,
                    "q_lora_rank": None,
                    "num_heads": None,
                    "index_topk": 4,
                }
            }
        )
        mixer = DSAAttention(cfg)
        self.assertEqual(mixer.latent_rank, 16)
        self.assertEqual(mixer.q_lora_rank, 10)
        self.assertEqual(mixer.num_heads, 4)


@unittest.skipUnless(TORCH_AVAILABLE, "torch required")
class DSASchemaTests(unittest.TestCase):
    def test_schema_registers_dsa_fragment_and_enum(self):
        from src.utils.schema_loader import resolve_schema

        schema = resolve_schema("src/schema.yaml")
        attn = schema["properties"]["model"]["properties"]["attention"]["properties"]
        self.assertIn("dsa", attn)
        leaves = set(attn["dsa"]["properties"])
        for leaf in (
            "latent_rank", "q_lora_rank", "num_heads", "qk_nope_head_dim",
            "qk_rope_head_dim", "v_head_dim", "index_n_heads", "index_head_dim",
            "index_topk", "indexer_group_size", "indexer_freeze", "kl_loss_weight",
        ):
            self.assertIn(leaf, leaves)
        enum = schema["properties"]["model"]["properties"]["dims"]["properties"][
            "layer_pattern"
        ]["items"]["enum"]
        self.assertIn("dsa", enum)
        use_pe = schema["properties"]["model"]["properties"][
            "positional_encoding_parameters"
        ]["properties"]["use_pe"]["properties"]
        self.assertIn("dsa_use_pe", use_pe)

    def test_dsa_falls_back_under_kv_cache(self):
        from src.model.cache.capabilities import CACHE_SPECS, is_cacheable

        self.assertIn("dsa", CACHE_SPECS)
        self.assertTrue(CACHE_SPECS["dsa"].supported)
        self.assertFalse(is_cacheable("dsa"))


if __name__ == "__main__":
    unittest.main()

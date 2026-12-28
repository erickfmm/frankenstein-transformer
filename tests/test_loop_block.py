"""Loop Transformer tests: partial loop (prelude/core/coda) + damp gates.

Covers the ``model.loop`` block used by GLM-5.4 (Z.ai 2026):

* logical-depth partition: ``num_layers + (num_loops - 1) * core``;
* prelude/coda layers run once, the middle block runs ``num_loops`` times;
* whole-stack looping (``begin = end = 0``) equals a physical unroll with
  duplicated weights (regression guard for the legacy recursion);
* damp gates: sigmoid gate on the looped block's update, initialised closed,
  gradients reach the gate parameters, exact parameter count;
* cross-field validation errors (partition, num_loops, Hyperloop, ViT/audio);
* KV-cache slots are keyed by the logical depth and prefill/decode parity
  holds with a cacheable mixer (``standard``).
"""

import os
import tempfile
import unittest
from importlib.util import find_spec

TORCH_AVAILABLE = find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch
    import yaml

    from src.model.cache import FrankensteinCache
    from src.model.config import FrankensteinModelConfig, merge_model_blocks
    from src.model.frankenstein_decoder import FrankensteinDecoder
    from src.training.config_loader import load_training_config


def _base(**overrides):
    base = {
        "dims": {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_layers": 4,
            "num_loops": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "dropout": 0.0,
            "layer_pattern": ["standard"] * 4,
            "mode": "decoder",
        },
        "bitnet": {"enabled": False},
        "moe": {"enabled": False},
        "positional_encoding": "rope",
        "norm": {"type": "layer_norm"},
        "ffn": {"hidden_size": 64},
    }
    base = merge_model_blocks(base, overrides)
    return FrankensteinModelConfig.from_dict(base)


def _build(**overrides):
    torch.manual_seed(0)
    return FrankensteinDecoder(_base(**overrides)).eval()


@unittest.skipUnless(TORCH_AVAILABLE, "torch required")
class LoopPartitionTests(unittest.TestCase):
    def test_logical_depth_partition(self):
        cfg = FrankensteinModelConfig.from_dict(
            {
                "dims": {
                    "hidden_size": 64,
                    "num_layers": 78,
                    "num_loops": 2,
                    "num_heads": 4,
                    "layer_pattern": ["standard"],
                },
                "loop": {"begin_layers": 26, "end_layers": 24},
            }
        )
        self.assertEqual(cfg.logical_depth, 106)
        self.assertEqual(cfg.loop_partition, (26, 24))

    def test_logical_depth_default_is_whole_stack(self):
        cfg = _base()
        self.assertEqual(cfg.logical_depth, cfg.dims.num_layers * cfg.dims.num_loops)
        self.assertEqual(cfg.loop_partition, (0, 0))

    def test_prelude_coda_run_once_core_twice(self):
        model = _build(loop={"begin_layers": 1, "end_layers": 1, "damp_gates": True})
        calls = [0] * 4
        handles = []
        for i, layer in enumerate(model.backbone.layers):
            def _hook(module, args, output, _i=i):
                calls[_i] += 1
            handles.append(layer.register_forward_hook(_hook))
        with torch.inference_mode():
            model(torch.randint(0, 64, (1, 5)))
        for handle in handles:
            handle.remove()
        # 1 prelude + 4 core x 2 + 1 coda -> physical 4 layers: [1, 2, 2, 1]
        self.assertEqual(calls, [1, 2, 2, 1])

    def test_whole_stack_loop_equals_physical_unroll(self):
        # Shared-weights looping (begin = end = 0) must equal an explicit
        # physical unroll whose duplicated layers carry the same weights.
        looped = _build(
            dims={"num_layers": 2, "num_loops": 2},
            loop={"begin_layers": 0, "end_layers": 0, "damp_gates": False},
        )
        unrolled = _build(
            dims={
                "num_layers": 4,
                "num_loops": 1,
                "layer_pattern": ["standard"] * 4,
            },
            loop={"begin_layers": 0, "end_layers": 0, "damp_gates": False},
        )
        with torch.no_grad():
            for name, param in looped.state_dict().items():
                if name.startswith("backbone.layers.0."):
                    target = name.replace("backbone.layers.0.", "backbone.layers.2.")
                    unrolled.state_dict()[name].copy_(param)
                    unrolled.state_dict()[target].copy_(param)
                elif name.startswith("backbone.layers.1."):
                    target = name.replace("backbone.layers.1.", "backbone.layers.3.")
                    unrolled.state_dict()[name].copy_(param)
                    unrolled.state_dict()[target].copy_(param)
                elif not name.startswith("backbone.layers."):
                    unrolled.state_dict()[name].copy_(param)
        x = torch.randint(0, 64, (2, 6))
        with torch.inference_mode():
            self.assertTrue(torch.allclose(looped(x), unrolled(x), atol=1e-5))


@unittest.skipUnless(TORCH_AVAILABLE, "torch required")
class DampGateTests(unittest.TestCase):
    def _paired(self, gate_bias):
        gated = _build(loop={"begin_layers": 1, "end_layers": 1, "damp_gates": True})
        plain = _build(loop={"begin_layers": 1, "end_layers": 1, "damp_gates": False})
        with torch.no_grad():
            plain_state = plain.state_dict()
            for name, param in gated.state_dict().items():
                if name.startswith("backbone.loop_damp_gates."):
                    continue
                plain_state[name].copy_(param)
            if gate_bias is not None:
                for gate in gated.backbone.loop_damp_gates:
                    gate.bias.fill_(gate_bias)
        return gated, plain

    def test_open_gate_equals_no_gate(self):
        # sigmoid(+100) == 1: the damp gate becomes the identity update,
        # x_in + 1 * (x_out - x_in) = x_out, so the model equals the one
        # without damp gates (same weights).
        gated, plain = self._paired(gate_bias=100.0)
        x = torch.randint(0, 64, (2, 6))
        with torch.inference_mode():
            self.assertTrue(torch.allclose(gated(x), plain(x), atol=1e-5))

    def test_closed_gate_isolates_the_looped_core(self):
        gated, plain = self._paired(gate_bias=-100.0)
        x = torch.randint(0, 64, (2, 6))
        with torch.inference_mode():
            out_closed = gated(x)
            plain_out = plain(x)
        self.assertFalse(torch.allclose(out_closed, plain_out))
        # With the gate closed the looped core contributes nothing: perturbing
        # a core layer's weights must not change the output.
        core_layer = gated.backbone.layers[1]
        with torch.no_grad():
            core_layer.ffn[0].weight.add_(1.0)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(gated(x), out_closed, atol=1e-6))

    def test_open_gate_changes_output_and_receives_gradients(self):
        gated, plain = self._paired(gate_bias=2.0)
        x = torch.randint(0, 64, (2, 6))
        out = gated(x)
        with torch.inference_mode():
            plain_out = plain(x)
        self.assertFalse(torch.allclose(out, plain_out))
        out.float().logsumexp(-1).mean().backward()
        for gate in gated.backbone.loop_damp_gates:
            self.assertIsNotNone(gate.weight.grad)
            self.assertIsNotNone(gate.bias.grad)
            self.assertGreater(float(gate.weight.grad.abs().sum()), 0.0)

    def test_damp_gate_parameter_count(self):
        cfg = _base(loop={"begin_layers": 1, "end_layers": 1, "damp_gates": True})
        model = FrankensteinDecoder(cfg)
        expected = int(cfg.dims.num_loops) * cfg.dims.hidden_size * (cfg.dims.hidden_size + 1)
        actual = sum(p.numel() for p in model.backbone.loop_damp_gates.parameters())
        self.assertEqual(actual, expected)
        self.assertEqual(len(model.backbone.loop_damp_gates), cfg.dims.num_loops)

    def test_gates_fall_in_residual_param_category(self):
        from src.utils.param_categories import categorize_param

        self.assertEqual(categorize_param("backbone.loop_damp_gates.0.weight"), "residual")
        self.assertEqual(categorize_param("backbone.loop_damp_gates.1.bias"), "residual")


@unittest.skipUnless(TORCH_AVAILABLE, "torch required")
class LoopValidationTests(unittest.TestCase):
    def test_partition_must_leave_a_core_layer(self):
        with self.assertRaisesRegex(ValueError, "must be strictly less than num_layers"):
            _base(loop={"begin_layers": 2, "end_layers": 2})

    def test_partial_loop_requires_two_cycles(self):
        with self.assertRaisesRegex(ValueError, "num_loops >= 2"):
            _base(dims={"num_loops": 1}, loop={"begin_layers": 1})

    def test_damp_gates_require_two_cycles(self):
        with self.assertRaisesRegex(ValueError, "num_loops >= 2"):
            _base(dims={"num_loops": 1}, loop={"damp_gates": True})

    def test_loop_incompatible_with_hyperloop(self):
        with self.assertRaisesRegex(ValueError, "incompatible with mhc.hyperloop"):
            _base(
                mhc={
                    "enabled": True,
                    "hyperloop": True,
                    "hyperloop_begin_layers": 1,
                    "hyperloop_end_layers": 1,
                },
                loop={"begin_layers": 1, "end_layers": 1},
            )

    def test_vit_and_audio_reject_partial_loop(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src = os.path.join(repo, "configs", "examples", "vit_classification_adamw.yaml")
        with open(src, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh)
        doc["model"]["dims"]["num_loops"] = 2
        doc["model"]["loop"] = {"begin_layers": 1, "end_layers": 0}
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
            yaml.safe_dump(doc, tmp)
            path = tmp.name
        try:
            with self.assertRaisesRegex(ValueError, "only supported for text models"):
                load_training_config(path)
        finally:
            os.unlink(path)


@unittest.skipUnless(TORCH_AVAILABLE, "torch required")
class LoopCacheTests(unittest.TestCase):
    def test_cache_slots_follow_logical_depth_and_parity(self):
        torch.manual_seed(3)
        model = _build(
            dims={"num_layers": 4, "num_loops": 2},
            loop={"begin_layers": 1, "end_layers": 1, "damp_gates": True},
        )
        model.eval()
        prompt = torch.randint(0, 64, (1, 5))
        cache = FrankensteinCache.new(model)
        with torch.inference_mode():
            model(prompt, past_key_values=cache, use_cache=True)
        # 1 prelude + 2 core x 2 cycles + 1 coda = 6 logical layers -> 6 slots
        self.assertEqual(sorted(cache.slots.keys()), [0, 1, 2, 3, 4, 5])
        with torch.inference_mode():
            legacy = model.generate(prompt.clone(), max_new_tokens=3, greedy=True)
            cached = model.generate(
                prompt.clone(), max_new_tokens=3, greedy=True, use_cache=True
            )
        self.assertTrue(torch.equal(legacy, cached))


if __name__ == "__main__":
    unittest.main()

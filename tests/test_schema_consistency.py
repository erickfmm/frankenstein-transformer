"""Schema consistency and parity tests.

These tests lock in the invariants introduced by the schema audit:

* every preset in ``configs/`` and ``configs/examples/`` validates against the
  resolved JSON Schema;
* the ``layer_pattern`` enum (registry-derived at assembly) matches its
  bilingual documentation tables;
* the generated optimizer prefix map and ``if/then`` rules agree with the
  registry;
* ``use_pe`` exposes exactly the ``<mixer>_use_pe`` keys the runtime reads;
* the SBERT optimizer enum resolves to the canonical one (no duplication);
* schema defaults mirror ``FrankensteinModelConfig`` defaults for the fields
  where both are declared;
* optional rank fields accept an explicit ``null``;
* legacy flat feature keys and the deprecated titan PE subtree are gone.
"""

from __future__ import annotations

import pathlib

import pytest
import yaml
from jsonschema import Draft202012Validator

from src.model.config import FrankensteinModelConfig
from src.utils.schema_loader import resolve_schema

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCHEMA_ROOT = _REPO_ROOT / "src" / "schema"
_CONFIG_FILES = sorted((_REPO_ROOT / "configs").glob("*.yaml")) + sorted(
    (_REPO_ROOT / "configs" / "examples").glob("*.yaml")
)


@pytest.fixture(scope="module")
def schema():
    # Load config-declared plugins before assembling the schema so their
    # components (and parameter fragments) validate exactly like built-ins.
    from src.plugins.loader import load_plugins

    for path in _CONFIG_FILES:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if document.get("plugins"):
            load_plugins(document["plugins"])
    return resolve_schema(str(_REPO_ROOT / "src" / "schema.yaml"))


def _at(document, path):
    node = document
    for part in path.split("."):
        node = node[part]
    return node


def test_all_presets_validate(schema):
    validator = Draft202012Validator(schema)
    failures = []
    for path in _CONFIG_FILES:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        errors = sorted(validator.iter_errors(document), key=lambda e: list(e.path))
        if errors:
            failures.append((path.name, errors[0].message))
    assert not failures, failures


def test_schema_examples_validate(schema):
    examples = yaml.safe_load((_SCHEMA_ROOT / "_examples.yaml").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for index, example in enumerate(examples):
        errors = list(validator.iter_errors(example))
        assert not errors, f"examples[{index}]: {errors[0].message}"


def test_layer_pattern_enum_matches_documentation(schema):
    """The assembled enum (registry-derived) is documented in both tables."""
    layer_pattern = _at(schema, "properties.model.properties.dims.properties.layer_pattern")
    enum = set(layer_pattern["items"]["enum"])
    for language in ("description", "description_es"):
        table = layer_pattern[language]
        missing = sorted(value for value in enum if f"`{value}`" not in table)
        assert not missing, f"{language} table is missing {missing}"


def test_optimizer_prefixes_match_conditional_rules(schema):
    """The generated ``by_optimizer`` map and ``if/then`` rules agree with the registry."""
    from src.registry import ComponentFamily, ensure_builtins, registry

    ensure_builtins()
    names = {spec.name for spec in registry.specs(ComponentFamily.OPTIMIZER)}

    optimizer = _at(schema, "properties.training.properties.optimizer")
    by_optimizer = optimizer["properties"]["parameters"]["x_parameter_reference"][
        "by_optimizer"
    ]
    assert set(by_optimizer) == names
    for name, entry in by_optimizer.items():
        assert entry["prefix"] == name
        assert entry["specific_global_suffixes"] == sorted(
            registry.get(ComponentFamily.OPTIMIZER, name).param_bindings
        )

    rules = _at(schema, "properties.training")["allOf"]
    enforced = set()
    for rule in rules:
        const = rule["if"]["properties"]["optimizer"]["properties"][
            "optimizer_class"
        ]["const"]
        patterns = rule["then"]["properties"]["optimizer"]["properties"][
            "parameters"
        ]["patternProperties"]
        assert list(patterns) == [f"^{const}-"]
        enforced.add(const)
    assert enforced == names, {"missing_rule": sorted(names - enforced)}


def test_use_pe_keys_are_registry_derived(schema):
    """``use_pe`` exposes exactly the ``<mixer>_use_pe`` keys the runtime reads."""
    from src.registry import ComponentFamily, ensure_builtins, registry

    ensure_builtins()
    specs = list(registry.specs(ComponentFamily.MIXER))
    use_pe = _at(
        schema,
        "properties.model.properties.positional_encoding_parameters.properties.use_pe",
    )
    assert set(use_pe["properties"]) == {f"{spec.name}_use_pe" for spec in specs}
    for spec in specs:
        entry = use_pe["properties"][f"{spec.name}_use_pe"]
        assert entry["default"] == bool(spec.needs_pos_encoder)


def test_sbert_optimizer_enum_resolves_to_canonical(schema):
    canonical = _at(schema, "properties.training.properties.optimizer.properties.optimizer_class.enum")
    sbert = _at(schema, "properties.training.properties.sbert.properties.optimizer.properties.optimizer_class.enum")
    assert sbert == canonical


def test_model_class_enum_documents_every_class(schema):
    model_class = _at(schema, "properties.model_class")
    enum = list(model_class["enum"])
    assert enum == model_class["examples"]
    for value in enum:
        assert f"`{value}`" in model_class["description"], value
        assert f"`{value}`" in model_class["description_es"], value


def test_audio_blocks_validate(schema):
    audio_schema = _at(schema, "properties.audio")
    audio_dataset_schema = _at(schema, "properties.audio_dataset")

    audio_validator = Draft202012Validator(audio_schema)
    assert not list(audio_validator.iter_errors({}))
    assert not list(
        audio_validator.iter_errors(
            {
                "feature": "raw",
                "in_channels": 4,
                "conv_channels": 16,
                "num_classes": 5,
                "pooling_mode": "cls",
                "asr_loss": "transducer",
                "asr_decoder_dim": 64,
                "asr_decoder_layers": 1,
                "asr_decoder_dropout": 0.0,
                "spec_augment": {
                    "enabled": True,
                    "freq_mask_width": 13,
                    "time_masks": 2,
                    "time_mask_ratio": 0.05,
                },
            }
        )
    )
    assert list(audio_validator.iter_errors({"feature": "mel"}))
    assert list(audio_validator.iter_errors({"unknown_key": 1}))
    assert list(audio_validator.iter_errors({"spec_augment": {"bogus": 1}}))

    dataset_validator = Draft202012Validator(audio_dataset_schema)
    assert not list(
        dataset_validator.iter_errors(
            {
                "dataset_name": "astroza/chilean-jokes-festival-de-vina",
                "audio_column": "audio",
                "text_column": "text",
            }
        )
    )
    # SpecAugment moved to the model frontend (`audio.spec_augment`).
    assert list(dataset_validator.iter_errors({"spec_augment": {"enabled": True}}))


_DEFAULT_PAIRS = {
    "properties.model.properties.dims.properties.vocab_size": "vocab_size",
    "properties.model.properties.dims.properties.hidden_size": "hidden_size",
    "properties.model.properties.dims.properties.num_layers": "num_layers",
    "properties.model.properties.dims.properties.num_loops": "num_loops",
    "properties.model.properties.dims.properties.num_heads": "num_heads",
    "properties.model.properties.dims.properties.num_kv_heads": "num_kv_heads",
    "properties.model.properties.dims.properties.dropout": "dropout",
    "properties.model.properties.dims.properties.mode": "mode",
    "properties.model.properties.norm.properties.type": "norm_type",
    "properties.model.properties.norm.properties.partial_ratio": "prms_partial_ratio",
    "properties.model.properties.norm.properties.flashnorm_partial_ratio": "flashnorm_partial_ratio",
    "properties.model.properties.norm.properties.qk_norm.properties.enabled": "use_qk_norm",
    "properties.model.properties.norm.properties.qk_norm.properties.method": "qk_norm_method",
    "properties.model.properties.norm.properties.qk_norm.properties.clip_tau": "qk_clip_tau",
    "properties.model.properties.norm.properties.qk_norm.properties.clip_alpha": "qk_clip_alpha",
    "properties.model.properties.norm.properties.qk_norm.properties.quack_tau": "quack_tau",
    "properties.model.properties.norm.properties.qk_norm.properties.eps": "qk_norm_eps",
    "properties.model.properties.embedding.properties.factorized.properties.enabled": "use_factorized_embedding",
    "properties.model.properties.embedding.properties.factorized.properties.dim": "factorized_embedding_dim",
    "properties.model.properties.embedding.properties.dynamic.properties.enabled": "use_dynamic_embedding",
    "properties.model.properties.embedding.properties.dynamic.properties.ngram_max": "dynamic_embedding_ngram_max",
    "properties.model.properties.embedding.properties.dynamic.properties.bucket": "dynamic_embedding_bucket",
    "properties.model.properties.embedding.properties.dynamic.properties.seed": "dynamic_embedding_seed",
    "properties.model.properties.embedding.properties.dynamic.properties.precompute": "dynamic_embedding_precompute",
    "properties.model.properties.embedding.properties.conv.properties.enabled": "use_embedding_conv",
    "properties.model.properties.embedding.properties.conv.properties.kernel": "embedding_conv_kernel",
    "properties.model.properties.moe.properties.enabled": "use_moe",
    "properties.model.properties.moe.properties.num_experts": "num_experts",
    "properties.model.properties.moe.properties.top_k": "top_k_experts",
    "properties.model.properties.moe.properties.expert_hidden_size": "moe_expert_hidden_size",
    "properties.model.properties.moe.properties.router.properties.scoring": "moe_router_scoring",
    "properties.model.properties.moe.properties.router.properties.pre_softmax": "moe_router_pre_softmax",
    "properties.model.properties.moe.properties.router.properties.renormalize": "moe_router_renormalize",
    "properties.model.properties.moe.properties.router.properties.routed_scaling_factor": "moe_routed_scaling_factor",
    "properties.model.properties.moe.properties.router.properties.dtype": "moe_router_dtype",
    "properties.model.properties.moe.properties.router.properties.jitter_eps": "moe_router_jitter_eps",
    "properties.model.properties.moe.properties.router.properties.z_loss_coeff": "moe_router_z_loss_coeff",
    "properties.model.properties.moe.properties.routing.properties.type": "moe_routing_type",
    "properties.model.properties.moe.properties.routing.properties.capacity_factor": "moe_capacity_factor",
    "properties.model.properties.moe.properties.routing.properties.hash_layers": "moe_hash_layers",
    "properties.model.properties.moe.properties.routing.properties.hash_table": "moe_hash_table",
    "properties.model.properties.moe.properties.routing.properties.hash_seed": "moe_hash_seed",
    "properties.model.properties.moe.properties.balancing.properties.aux_loss": "moe_aux_loss_type",
    "properties.model.properties.moe.properties.balancing.properties.aux_loss_coeff": "moe_aux_loss_coeff",
    "properties.model.properties.moe.properties.balancing.properties.bias_update": "moe_bias_update",
    "properties.model.properties.moe.properties.balancing.properties.bias_update_rate": "moe_bias_update_rate",
    "properties.model.properties.moe.properties.shared.properties.count": "moe_shared_experts_count",
    "properties.model.properties.moe.properties.shared.properties.hidden_size": "moe_shared_expert_hidden_size",
    "properties.model.properties.moe.properties.shared.properties.gate": "moe_shared_expert_gate",
    "properties.model.properties.moe.properties.latent.properties.enabled": "moe_latent_enabled",
    "properties.model.properties.moe.properties.latent.properties.dim": "moe_latent_dim",
    "properties.model.properties.moe.properties.latent.properties.norm_before_up_proj": "moe_latent_norm_before_up_proj",
    "properties.model.properties.moe.properties.layout.properties.dense_layers": "moe_dense_layers",
    "properties.model.properties.moe.properties.layout.properties.every_n_layers": "moe_layer_frequency",
    "properties.model.properties.moe.properties.experts.properties.activation_clamp": "moe_activation_clamp",
    "properties.model.properties.bitnet.properties.enabled": "use_bitnet",
    "properties.model.properties.bitnet.properties.routers": "bitnet_routers",
    "properties.model.properties.bitnet.properties.conv": "use_bitnet_conv",
    "properties.model.properties.mixture_of_depths.properties.enabled": "use_mixture_of_depths",
    "properties.model.properties.mixture_of_depths.properties.capacity_ratio": "mixture_of_depths_capacity_ratio",
    "properties.model.properties.mixture_of_depths.properties.router_aux_loss_weight": "mixture_of_depths_router_aux_loss_weight",
    "properties.model.properties.ssmax.properties.enabled": "use_ssmax",
    "properties.model.properties.ssmax.properties.s_init": "ssmax_s_init",
    "properties.model.properties.numerics.properties.fixed_softmax": "fixed_softmax",
    "properties.model.properties.numerics.properties.fixed_cross_entropy": "fixed_cross_entropy",
    "properties.model.properties.ffn.properties.activation": "ffn_activation",
    "properties.model.properties.classification_head.properties.enabled": "classification_head.enabled",
    "properties.model.properties.classification_head.properties.pooling_mode": "encoder_pooling_mode",
    # ---- Loop Transformer (``model.loop``) ----
    "properties.model.properties.loop.properties.begin_layers": "loop.begin_layers",
    "properties.model.properties.loop.properties.end_layers": "loop.end_layers",
    "properties.model.properties.loop.properties.damp_gates": "loop.damp_gates",
    "properties.model.properties.attention.properties.ode.properties.solver": "ode_solver",
    "properties.model.properties.attention.properties.ode.properties.steps": "ode_steps",
    "properties.model.properties.attention.properties.retnet.properties.heads": "retention_heads",
    "properties.model.properties.attention.properties.swa.properties.window_size": "swa_window_size",
    "properties.model.properties.attention.properties.swa.properties.num_sinks": "swa_num_sinks",
    "properties.model.properties.attention.properties.ca.properties.learned_gain": "ca_learned_gain",
    "properties.model.properties.attention.properties.ca.properties.gain_init": "ca_gain_init",
    "properties.model.properties.attention.properties.fpa.properties.beta_init": "fpa_beta_init",
    "properties.model.properties.attention.properties.fpa.properties.tau": "fpa_tau",
    "properties.model.properties.attention.properties.fastconformer.properties.window_size": "fastconformer_window_size",
    "properties.model.properties.attention.properties.fastconformer.properties.global_tokens": "fastconformer_global_tokens",
    "properties.model.properties.attention.properties.fastconformer.properties.global_tokens_spacing": "fastconformer_global_tokens_spacing",
    "properties.model.properties.attention.properties.fastconformer.properties.global_attn_separate": "fastconformer_global_attn_separate",
    "properties.model.properties.attention.properties.lsa.properties.num_long_range": "lsa_num_long_range",
    "properties.model.properties.attention.properties.lsa.properties.num_buckets": "lsa_num_buckets",
    "properties.model.properties.attention.properties.lsa.properties.num_sinks": "lsa_num_sinks",
    "properties.model.properties.attention.properties.lsa.properties.pool_size": "lsa_pool_size",
    "properties.model.properties.attention.properties.lsa.properties.cluster_block": "lsa_cluster_block",
    "properties.model.properties.attention.properties.lsa.properties.keys_per_bucket": "lsa_keys_per_bucket",
    "properties.model.properties.attention.properties.lsa.properties.max_keys_per_bucket": "lsa_max_keys_per_bucket",
    "properties.model.properties.attention.properties.conformer.properties.kernel_size": "conformer_kernel_size",
    "properties.model.properties.attention.properties.conformer.properties.macaron": "conformer_macaron",
    "properties.model.properties.attention.properties.conformer.properties.conv_norm": "conformer_conv_norm",
    # ---- Audio frontend + ASR head (top-level ``audio:`` block) ----
    # NOTE: ``audio.num_classes`` and ``audio.pooling_mode`` are deliberately
    # absent: they map onto the shared ``num_classes`` / ``pooling_mode``
    # fields whose dataclass defaults are the ViT ones (1000 / "cls"), while
    # the audio block documents audio-task defaults (2 / "gap").
    "properties.audio.properties.sample_rate": "audio_sample_rate",
    "properties.audio.properties.n_mels": "audio_n_mels",
    "properties.audio.properties.window_ms": "audio_window_ms",
    "properties.audio.properties.stride_ms": "audio_stride_ms",
    "properties.audio.properties.n_fft": "audio_n_fft",
    "properties.audio.properties.feature": "audio_feature",
    "properties.audio.properties.in_channels": "audio_in_channels",
    "properties.audio.properties.conv_channels": "audio_conv_channels",
    "properties.audio.properties.asr_loss": "asr_loss",
    "properties.audio.properties.asr_decoder_dim": "asr_decoder_dim",
    "properties.audio.properties.asr_decoder_layers": "asr_decoder_layers",
    "properties.audio.properties.asr_decoder_dropout": "asr_decoder_dropout",
    # ---- SpecAugment moved to the model frontend (``audio.spec_augment``) ----
    "properties.audio.properties.spec_augment.properties.enabled": "audio_spec_augment_enabled",
    "properties.audio.properties.spec_augment.properties.freq_mask_width": "audio_spec_augment_freq_mask_width",
    "properties.audio.properties.spec_augment.properties.time_masks": "audio_spec_augment_time_masks",
    "properties.audio.properties.spec_augment.properties.time_mask_ratio": "audio_spec_augment_time_mask_ratio",
}


def _resolve_default(config, schema_path):
    """Resolve the runtime default for a schema path (nested blocks)."""
    from collections.abc import Mapping

    from src.model.config import AudioConfig, ImageConfig

    parts = [part for part in schema_path.split(".") if part != "properties"]
    if parts[0] in {"model"}:
        parts = parts[1:]
    node = config
    for part in parts:
        if isinstance(node, Mapping):
            if part in node:
                node = node[part]
                continue
            if parts[0] == "attention" and len(parts) >= 3:
                from src.registry import ComponentFamily, ensure_builtins, registry

                ensure_builtins()
                spec = registry.get(ComponentFamily.MIXER, parts[1])
                return dict(spec.defaults).get(parts[-1])
            return object()
        if part == "audio" and node is config and config.audio is None:
            node = AudioConfig()
            continue
        if part == "image" and node is config and config.image is None:
            node = ImageConfig()
            continue
        node = getattr(node, part)
    return node


def test_schema_defaults_match_dataclass(schema):
    config = FrankensteinModelConfig.from_dict({})
    mismatches = []
    for schema_path, attribute in _DEFAULT_PAIRS.items():
        field_schema = _at(schema, schema_path)
        assert "default" in field_schema, f"{schema_path} has no declared default"
        expected = _resolve_default(config, schema_path)
        if field_schema["default"] != expected:
            mismatches.append((schema_path, field_schema["default"], expected))
    assert not mismatches, mismatches


def test_optional_ranks_accept_explicit_null(schema):
    validator = Draft202012Validator(_at(schema, "properties.model"))
    model = {
        "dims": {
            "vocab_size": 100,
            "hidden_size": 64,
            "num_layers": 1,
            "num_loops": 1,
            "num_heads": 4,
            "layer_pattern": ["standard"],
        },
        "attention": {
            "mla": {"latent_rank": None},
            "gqla": {"latent_rank": None, "num_groups": None},
            "mlra": {"latent_rank": None},
            "tucker": {"query_rank": None, "key_rank": None, "value_rank": None},
            "iha": {"num_pseudo_heads": None},
            "gta": {"num_shared_groups": None, "value_latent_rank": None},
            "mtla": {"latent_rank": None, "stride": None},
            "cca": {"latent_rank": None},
            "ccgqa": {"query_latent_rank": None, "kv_latent_rank": None, "num_kv_heads": None},
            "gma": {"routing_dim": None},
        },
        "positional_encoding_parameters": {"alibi": {"num_heads": None}},
        "classification_head": {"num_labels": None},
    }
    errors = list(validator.iter_errors(model))
    assert not errors, [error.message for error in errors]


def test_legacy_flat_feature_keys_are_gone():
    model = yaml.safe_load((_SCHEMA_ROOT / "_model.yaml").read_text(encoding="utf-8"))
    properties = set(model["properties"])
    forbidden = {
        "use_moe",
        "num_experts",
        "top_k_experts",
        "use_bitnet",
        "bitnet_routers",
        "use_bitnet_conv",
        "use_mixture_of_depths",
        "mixture_of_depths_capacity_ratio",
        "mixture_of_depths_router_aux_loss_weight",
        "use_ssmax",
        "ssmax_s_init",
        "ffn_hidden_size",
        "ffn_activation",
        "ffn_activation_config",
        "num_labels",
        "encoder_pooling_mode",
        "ode_solver",
        "ode_steps",
        "retention_heads",
        "use_hope",
    }
    assert not (properties & forbidden), sorted(properties & forbidden)


def test_titan_pe_subtree_and_placeholders_are_removed():
    model = yaml.safe_load((_SCHEMA_ROOT / "_model.yaml").read_text(encoding="utf-8"))
    assert "titan" not in model["properties"]["attention"]["properties"]

    training = yaml.safe_load((_SCHEMA_ROOT / "_training.yaml").read_text(encoding="utf-8"))
    assert "patch_prediction" not in training["properties"]

    pe = yaml.safe_load((_SCHEMA_ROOT / "_model" / "_positional_encoding.yaml").read_text(encoding="utf-8"))
    alibi = pe["properties"]["positional_encoding_parameters"]["properties"]["alibi"]
    assert alibi["properties"], "alibi placeholder must expose at least num_heads"

    use_pe = pe["properties"]["positional_encoding_parameters"]["properties"]["use_pe"]
    assert use_pe["properties"] == {}, (
        "per-mixer use_pe keys are registry-injected at assembly time"
    )

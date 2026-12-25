"""Wameed configuration field derivation, independent of Transformers.

The legacy ``WameedConfig`` in ``model/model_wameed.py`` binds these fields onto
``PretrainedConfig``; this module owns the actual defaults, overrides and RoPE
scaling derivation without importing third-party libraries.
"""
import math

MODEL_TYPE = "wameed"


def init_wameed_config(config, hidden_size=768, num_hidden_layers=8, use_moe=False,
                       vocab_size=None, **kwargs):
    config.hidden_size = hidden_size
    config.num_hidden_layers = num_hidden_layers
    config.use_moe = use_moe
    config.dropout = kwargs.get("dropout", 0.0)
    # Vocabulary size comes from the tokenizer, never from a fixed guess: the size
    # follows (a) the explicit argument, (b) vocab_size in kwargs, and only falls
    # back to the legacy default when no tokenizer was supplied.
    # حجم المفردات يُؤخذ من المجزّئ لا من تقدير ثابت: من الوسيطة المصرَّح بها
    # أو من kwargs، ولا يُستخدم الافتراضي القديم إلا عند غياب المجزّئ.
    config.vocab_size = vocab_size if vocab_size is not None else kwargs.get("vocab_size", 6400)
    config.bos_token_id = kwargs.get("bos_token_id", 1)
    config.eos_token_id = kwargs.get("eos_token_id", 2)
    config.flash_attn = kwargs.get("flash_attn", True)
    config.num_attention_heads = kwargs.get("num_attention_heads", 8)
    config.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
    config.head_dim = kwargs.get("head_dim", config.hidden_size // config.num_attention_heads)
    config.hidden_act = kwargs.get("hidden_act", 'silu')
    config.intermediate_size = kwargs.get(
        "intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
    config.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
    config.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
    config.rope_theta = kwargs.get("rope_theta", 1e6)
    config.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
    config.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
    config.rope_scaling = {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 2048,
        "attention_factor": 1.0,
        "type": "yarn"
    } if config.inference_rope_scaling else None
    ### MoE specific configs (ignored if use_moe = False)
    config.num_experts = kwargs.get("num_experts", 4)
    config.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
    config.moe_intermediate_size = kwargs.get("moe_intermediate_size", config.intermediate_size)
    config.norm_topk_prob = kwargs.get("norm_topk_prob", True)
    config.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)
    return config

import math, os, shutil, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from .config import MODEL_TYPE as _MODEL_TYPE, init_wameed_config as _init_wameed_config
from .layers import (
    RMSNorm, precompute_freqs_cis, apply_rotary_pos_emb, repeat_kv,
    Attention, FeedForward, MOEFeedForward, set_activation_lookup,
)
from .transformer import WameedBlock, WameedModel
from .causal_lm import build_causal_lm as _build_causal_lm, causal_lm_forward as _causal_lm_forward
from .generation import generate as _generate

set_activation_lookup(ACT2FN.__getitem__)

# Packaging glue: the core modules live under wameed/model/, while Transformers'
# custom_object_save copies only this file and its relative-import siblings.
# Replacing the copied shims with the package sources keeps exports standalone.
_PACKAGE_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wameed", "model")
_PACKAGE_EXPORT_FILES = ("config.py", "layers.py", "transformer.py", "causal_lm.py", "generation.py")


def _sync_standalone_package(save_directory):
    folder = os.fspath(save_directory)
    if not os.path.isfile(os.path.join(folder, "model_wameed.py")):
        return
    for name in _PACKAGE_EXPORT_FILES:
        target = os.path.join(folder, name)
        source = os.path.join(_PACKAGE_MODEL_DIR, name)
        if os.path.isfile(target) and os.path.isfile(source):
            shutil.copyfile(source, target)


# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     Wameed Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class WameedConfig(PretrainedConfig):
    model_type = _MODEL_TYPE
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, vocab_size=None, **kwargs):
        super().__init__(**kwargs)
        _init_wameed_config(self, hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, use_moe=use_moe, vocab_size=vocab_size, **kwargs)

    def save_pretrained(self, save_directory, *args, **kwargs):
        result = super().save_pretrained(save_directory, *args, **kwargs)
        _sync_standalone_package(save_directory)
        return result

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     Wameed Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class WameedForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = WameedConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: WameedConfig = None):
        self.config = config or WameedConfig()
        super().__init__(self.config)
        self.model, self.lm_head = _build_causal_lm(self.config)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        out = _causal_lm_forward(
            self.model, self.lm_head, input_ids, attention_mask, past_key_values,
            use_cache, logits_to_keep, labels, **kwargs)
        return MoeCausalLMOutputWithPast(
            loss=out.loss, aux_loss=out.aux_loss, logits=out.logits,
            past_key_values=out.past_key_values, hidden_states=out.hidden_states)

    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, stopping_criteria=None, **kwargs):
        return _generate(
            self, inputs=inputs, attention_mask=attention_mask,
            max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
            top_k=top_k, eos_token_id=eos_token_id, streamer=streamer,
            use_cache=use_cache, num_return_sequences=num_return_sequences,
            do_sample=do_sample, repetition_penalty=repetition_penalty,
            stopping_criteria=stopping_criteria, **kwargs)

    def save_pretrained(self, save_directory, *args, **kwargs):
        result = super().save_pretrained(save_directory, *args, **kwargs)
        _sync_standalone_package(save_directory)
        return result

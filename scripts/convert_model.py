import os
import sys
import json
import re
import argparse

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from model.model_wameed import WameedConfig, WameedForCausalLM
from model.model_lora import apply_lora, merge_lora
from trainer.runtime_resolution import (load_verified_native, stage_for_task_mode,
                                        ResolutionError, E_INVALID, E_DIMS)

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

warnings.filterwarnings('ignore', category=UserWarning)


def _save_tokenizer_and_transformers5_compat(tokenizer, transformers_path, lm_config):
    tokenizer.save_pretrained(transformers_path)
    # ======= Backward-compatible writing for transformers 5.0 / صيغة متوافقة مع الإصدارات الأقدم من transformers 5.0 =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path = os.path.join(transformers_path, "tokenizer_config.json")
        config_path = os.path.join(transformers_path, "config.json")
        with open(tokenizer_config_path, 'r', encoding='utf-8') as f:
            tok_cfg = json.load(f)
        tok_cfg['tokenizer_class'] = 'PreTrainedTokenizerFast'
        tok_cfg['extra_special_tokens'] = {}
        with open(tokenizer_config_path, 'w', encoding='utf-8') as f:
            json.dump(tok_cfg, f, indent=2, ensure_ascii=False)
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        config['rope_theta'] = lm_config.rope_theta
        config['rope_scaling'] = None
        config.pop('rope_parameters', None)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)


def _export_qwen_verified(lm_model, tokenizer, transformers_path, dtype):
    """Export a model loaded through the verified strict CPU loader to standard Qwen3
    Transformers format. Source weights are never re-read or mutated."""
    lm_config = lm_model.config
    state_dict = {k: v.detach().cpu() for k, v in lm_model.state_dict().items()}
    common_config = {
        "vocab_size": lm_config.vocab_size,
        "bos_token_id": lm_config.bos_token_id,
        "eos_token_id": lm_config.eos_token_id,
        "hidden_size": lm_config.hidden_size,
        "intermediate_size": lm_config.intermediate_size,
        "num_hidden_layers": lm_config.num_hidden_layers,
        "num_attention_heads": lm_config.num_attention_heads,
        "num_key_value_heads": lm_config.num_key_value_heads,
        "head_dim": lm_config.hidden_size // lm_config.num_attention_heads,
        "max_position_embeddings": lm_config.max_position_embeddings,
        "rms_norm_eps": lm_config.rms_norm_eps,
        "rope_theta": lm_config.rope_theta,
        "tie_word_embeddings": lm_config.tie_word_embeddings,
    }
    if not lm_config.use_moe:
        qwen_config = Qwen3Config(
            **common_config,
            use_sliding_window=False,
            sliding_window=None
        )
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=lm_config.num_experts,
            num_experts_per_tok=lm_config.num_experts_per_tok,
            moe_intermediate_size=lm_config.moe_intermediate_size,
            norm_topk_prob=lm_config.norm_topk_prob
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        # ======= Backward-compatible writing for transformers 5.0 / صيغة متوافقة مع الإصدارات الأقدم من transformers 5.0 =======
        if int(transformers.__version__.split('.')[0]) >= 5:
            new_sd = {k: v for k, v in state_dict.items() if 'experts.' not in k or 'gate.weight' in k}
            for l in range(lm_config.num_hidden_layers):
                p = f'model.layers.{l}.mlp.experts'
                new_sd[f'{p}.gate_up_proj'] = torch.cat([torch.stack([state_dict[f'{p}.{e}.gate_proj.weight'] for e in range(lm_config.num_experts)]), torch.stack([state_dict[f'{p}.{e}.up_proj.weight'] for e in range(lm_config.num_experts)])], dim=1)
                new_sd[f'{p}.down_proj'] = torch.stack([state_dict[f'{p}.{e}.down_proj.weight'] for e in range(lm_config.num_experts)])
            state_dict = new_sd
    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(dtype)  # Convert model weight precision / تحويل دقة أوزان النموذج
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f'Model params: {model_params / 1e6} M = {model_params / 1e9} B (Billion) / معاملات النموذج: {model_params / 1e6} مليون = {model_params / 1e9} مليار')
    _save_tokenizer_and_transformers5_compat(tokenizer, transformers_path, lm_config)
    print(f"Model saved in Transformers format: {transformers_path} / تم حفظ النموذج بصيغة Transformers: {transformers_path}")
    return qwen_config

def convert_torch2transformers_wameed(torch_path, transformers_path, dtype=torch.float16,
                                      allow_legacy=False, expected_legacy_sha256=None):
    global lm_config
    WameedConfig.register_for_auto_class()
    WameedForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    m = re.match(r'^(.+)_(\d+)(_moe)?\.pth$', os.path.basename(str(torch_path)))
    if not m:
        raise ResolutionError(E_INVALID,
            'Wameed conversion requires a native weight name <weight>_<hidden>[_moe].pth; '
            'refusing a direct unverified load of %s' % torch_path)
    # Native Wameed path: resolve exactly ONE verified generation through the shared runtime
    # module (record-derived dims, weights_only CPU strict load) so the export matches the
    # certified artifact; an invalid record is a hard error, never a plain-file fall-through.
    lm_model, tokenizer, _info = load_verified_native(
        os.path.dirname(os.path.abspath(str(torch_path))), m.group(1), device='cpu',
        tokenizer_path=os.path.join(_REPO_ROOT, 'model'), hidden_size=int(m.group(2)),
        use_moe=bool(m.group(3)), allow_legacy=bool(allow_legacy),
        expected_legacy_sha256=expected_legacy_sha256, require_full_sft_for_chat=True)
    lm_config = lm_model.config
    lm_model = lm_model.to(dtype)  # Convert model weight precision / تحويل دقة أوزان النموذج
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'Model params: {model_params / 1e6} M = {model_params / 1e9} B (Billion) / معاملات النموذج: {model_params / 1e6} مليون = {model_params / 1e9} مليار')
    lm_model.save_pretrained(transformers_path, safe_serialization=False)
    _save_tokenizer_and_transformers5_compat(tokenizer, transformers_path, lm_config)
    print(f"Model saved in Transformers-Wameed-LLM format: {transformers_path} / تم حفظ النموذج بصيغة Transformers-Wameed-LLM: {transformers_path}")


# QwenForCausalLM/LlamaForCausalLM structure for ecosystem compatibility / بنية QwenForCausalLM/LlamaForCausalLM للتوافق مع منظومة الأدوات
def convert_torch2transformers(torch_path, transformers_path, dtype=torch.float16,
                               allow_legacy=False, expected_legacy_sha256=None,
                               expected_stage=None, num_hidden_layers=None,
                               num_attention_heads=None, num_key_value_heads=None,
                               tokenizer_path=None):
    m = re.match(r'^(.+)_(\d+)(_moe)?\.pth$', os.path.basename(str(torch_path)))
    if not m:
        raise ResolutionError(E_INVALID,
            'native conversion requires a weight name <weight>_<hidden>[_moe].pth; '
            'refusing a direct unverified load of %s' % torch_path)
    if tokenizer_path is None:
        tokenizer_path = os.path.join(_REPO_ROOT, 'model')
    lm_model, tokenizer, _info = load_verified_native(
        os.path.dirname(os.path.abspath(str(torch_path))), m.group(1), device='cpu',
        tokenizer_path=tokenizer_path, hidden_size=int(m.group(2)),
        use_moe=bool(m.group(3)), expected_stage=expected_stage,
        allow_legacy=bool(allow_legacy), expected_legacy_sha256=expected_legacy_sha256,
        num_hidden_layers=num_hidden_layers, num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads, require_full_sft_for_chat=False)
    return _export_qwen_verified(lm_model, tokenizer, transformers_path, dtype)


def convert_transformers2torch(transformers_path, torch_path):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, torch_path)
    print(f"Model saved in PyTorch format: {torch_path} / تم حفظ النموذج بصيغة PyTorch: {torch_path}")


def convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path, lora_rank=16):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm_model = WameedForCausalLM(lm_config).to(device)
    state_dict = torch.load(base_torch_path, map_location=device, weights_only=True)
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model, rank=lora_rank)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA merged and saved as base-model PyTorch format: {merged_torch_path} / تم دمج LoRA وحفظه بصيغة PyTorch للنموذج الأساسي: {merged_torch_path}")


def convert_jinja_to_json(jinja_path):
    with open(jinja_path, 'r') as f: template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path, output_path):
    with open(json_file_path, 'r') as f: config = json.load(f)
    template = config['chat_template']
    with open(output_path, 'w') as f: f.write(template)
    print(f"Template saved as jinja file: {output_path} / تم حفظ القالب كملف jinja: {output_path}")


def build_parser():
    parser = argparse.ArgumentParser(description='Convert a verified Wameed checkpoint to Transformers format')
    parser.add_argument('--save_dir', '--save-dir', dest='save_dir',
                        default=os.path.join(_REPO_ROOT, 'out'),
                        help='Native output directory containing the certified generation')
    parser.add_argument('--weight', default='full_sft',
                        help='Native weight prefix, e.g. full_sft, pretrain or a custom name')
    parser.add_argument('--torch_path', '--torch-path', dest='torch_path', default=None,
                        help='Optional explicit native weight path <weight>_<hidden>[_moe].pth')
    parser.add_argument('--output_dir', '--output-dir', '--transformers_path',
                        '--transformers-path', dest='output_dir',
                        default=os.path.join(_REPO_ROOT, 'wameed-3'))
    parser.add_argument('--dtype', default='float16', choices=['float16', 'float32', 'bfloat16'])
    parser.add_argument('--tokenizer_path', '--tokenizer-path', dest='tokenizer_path',
                        default=os.path.join(_REPO_ROOT, 'model'))
    parser.add_argument('--hidden_size', '--hidden-size', dest='hidden_size', type=int, default=None)
    parser.add_argument('--num_hidden_layers', '--num-hidden-layers', dest='num_hidden_layers',
                        type=int, default=None)
    parser.add_argument('--num_attention_heads', '--num-attention-heads',
                        dest='num_attention_heads', type=int, default=None)
    parser.add_argument('--num_key_value_heads', '--num-key-value-heads',
                        dest='num_key_value_heads', type=int, default=None)
    parser.add_argument('--use_moe', '--use-moe', dest='use_moe', type=int,
                        choices=[0, 1], default=None)
    parser.add_argument('--task_mode', '--task-mode', dest='task_mode',
                        choices=['auto', 'chat', 'pretrain', 'raw'], default='auto')
    parser.add_argument('--allow_legacy', '--allow-legacy', dest='allow_legacy',
                        nargs='?', const=1, default=0, type=int, choices=[0, 1])
    parser.add_argument('--expected_legacy_sha256', '--expected-legacy-sha256',
                        '--legacy_sha256', '--legacy-sha256',
                        dest='expected_legacy_sha256', default='')
    return parser


def _dtype_from_name(name):
    if name == 'float16':
        return torch.float16
    if name == 'float32':
        return torch.float32
    if name == 'bfloat16':
        return torch.bfloat16
    raise ResolutionError(E_DIMS, 'unsupported dtype %r' % (name,))


def main(argv=None):
    args = build_parser().parse_args(argv)
    dtype = _dtype_from_name(args.dtype)
    save_dir = os.path.abspath(args.save_dir)
    weight = args.weight
    hidden_size = args.hidden_size
    use_moe = None if args.use_moe is None else bool(args.use_moe)
    if args.torch_path:
        abs_path = os.path.abspath(args.torch_path)
        m = re.match(r'^(.+)_(\d+)(_moe)?\.pth$', os.path.basename(abs_path))
        if not m:
            raise ResolutionError(E_INVALID,
                'native conversion requires a weight name <weight>_<hidden>[_moe].pth: %s'
                % args.torch_path)
        save_dir = os.path.dirname(abs_path)
        weight = m.group(1)
        fname_hidden = int(m.group(2))
        fname_moe = bool(m.group(3))
        if hidden_size is not None and int(hidden_size) != fname_hidden:
            raise ResolutionError(E_DIMS,
                'explicit hidden_size %r contradicts weight filename hidden %r'
                % (hidden_size, fname_hidden))
        if use_moe is not None and use_moe != fname_moe:
            raise ResolutionError(E_DIMS,
                'explicit use_moe %r contradicts weight filename use_moe %r'
                % (use_moe, fname_moe))
        hidden_size = fname_hidden
        use_moe = fname_moe
    expected_stage = stage_for_task_mode(args.task_mode, weight)
    # Always load through the verified strict CPU loader: the export is bound to the exact
    # certified generation and source artifacts are never re-read or mutated.
    lm_model, tokenizer, _info = load_verified_native(
        save_dir, weight, device='cpu', tokenizer_path=os.path.abspath(args.tokenizer_path),
        hidden_size=hidden_size, use_moe=use_moe, expected_stage=expected_stage,
        allow_legacy=bool(args.allow_legacy),
        expected_legacy_sha256=(args.expected_legacy_sha256 or None),
        require_full_sft_for_chat=True, num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads)
    return _export_qwen_verified(lm_model, tokenizer, os.path.abspath(args.output_dir), dtype)


if __name__ == '__main__':
    main()

"""Protected model construction and actual artifact loading paths.

Owns selection binding validation, protected pretrain warm-start construction, SFT
base loading and native runtime loading. Config/model/tokenizer factories and
checkpoint services are injected by the existing composition points; a resolved
VerifiedSelection is loaded from its verified bytes without selecting again by
directory scan, alias, newest file or current pointer.
"""
import os

import torch

from wameed.runtime.loading import resolution


def check_selection_config(selection, lm_config, tokenizer_identity_sha=None, token_len=None,
                           expected_stage=None, expected_sha256=None, *, resume_error):
    """Bind a verified base selection's record metadata to the model configuration and
    the actually loaded tokenizer before any weight is applied."""
    meta = selection.run_meta
    if expected_stage is not None:
        rec = selection.record
        if rec.get('stage') != expected_stage:
            raise resume_error(8, f'[BASE] certified selection stage {rec.get("stage")!r} != required {expected_stage!r} / مرحلة غير مطابقة')
    if expected_sha256:
        exp = str(expected_sha256).strip().lower()
        if selection.weight_sha256 != exp:
            raise resume_error(8, f'[BASE] certified weight digest {selection.weight_sha256} != independent expected {exp}; refusing / عدم تطابق بصمة الوزن')
    if meta.get('hidden_size') is not None and int(meta['hidden_size']) != int(lm_config.hidden_size):
        raise resume_error(8, f'[BASE] certified hidden_size {meta.get("hidden_size")} != config {lm_config.hidden_size} / أبعاد غير مطابقة')
    if meta.get('num_hidden_layers') is not None and int(meta['num_hidden_layers']) != int(lm_config.num_hidden_layers):
        raise resume_error(8, f'[BASE] certified num_hidden_layers {meta.get("num_hidden_layers")} != config {lm_config.num_hidden_layers} / طبقات غير مطابقة')
    if bool(meta.get('use_moe', False)) != bool(lm_config.use_moe):
        raise resume_error(8, f'[BASE] certified use_moe {meta.get("use_moe")} != config {lm_config.use_moe} / بنية غير مطابقة')
    if token_len is not None and meta.get('vocab_size') is not None and int(meta['vocab_size']) != int(token_len):
        raise resume_error(8, f'[BASE] certified vocab_size {meta.get("vocab_size")} != tokenizer length {token_len} / حجم مفردات غير مطابق')
    if tokenizer_identity_sha is not None:
        rec_ident = meta.get('tokenizer_identity_sha256')
        if not isinstance(rec_ident, str) or not rec_ident.strip():
            raise resume_error(8, f'[BASE] certified base has no tokenizer identity; refusing to train against the current tokenizer identity {tokenizer_identity_sha} / هوية المجزّئ مفقودة في الأساس')
        if rec_ident != tokenizer_identity_sha:
            raise resume_error(8, f'[BASE] tokenizer identity {tokenizer_identity_sha} does not match the certified base {rec_ident}; refusing to train across tokenizer generations / هوية المجزّئ لا تطابق الأساس')
    return True


def init_model_protected(lm_config, from_weight='none', tokenizer_path='../model', save_dir='../out',
                         device='cuda', allow_legacy_base=False, legacy_base_sha256=None, *,
                         tokenizer_factory, model_factory, tokenizer_identity_fn,
                         ensure_utf8_console_fn, logger, get_model_params_fn,
                         inspect_completion_record_fn, ref_path_fn,
                         load_legacy_pinned_fn, resume_error):
    """Protected pretrain warm-start entry point (C11). Scratch, certified warm start and
    read-only legacy import stay separate. A raw historical weight without any record or
    generation reference is loaded only with explicit legacy opt-in, an independently
    supplied SHA-256 digest and finite, strictly compatible tensors. No completion record
    or generation reference is ever created for it and no tokenizer identity is inferred
    from it. / نقطة بداية محمية للتدريب المسبق تفصل البدء من الصفر والوزن الموثّق والاستيراد القديم."""
    ensure_utf8_console_fn()
    tokenizer = tokenizer_factory(tokenizer_path)
    if len(tokenizer) != lm_config.vocab_size:
        logger(f'Adjusting vocab_size {lm_config.vocab_size} -> {len(tokenizer)} from {tokenizer_path}')
        lm_config.vocab_size = len(tokenizer)
    if from_weight == 'none':
        logger('[INIT] explicit from-scratch pretrain: no base weight / بدء صريح من الصفر')
        model = model_factory(lm_config)
    else:
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        rr = inspect_completion_record_fn(weight_path)
        if rr.state == 'valid':
            sel = rr.selection
            check_selection_config(sel, lm_config, tokenizer_identity_fn(tokenizer), len(tokenizer),
                                   expected_stage='pretrain', resume_error=resume_error)
            weights = sel.load_weight()
            model = model_factory(lm_config)
            model.load_state_dict(weights, strict=True)
            del weights
            logger(f'[BASE] certified pretrain warm start verified via completion record: {weight_path}')
        elif rr.state == 'absent':
            if os.path.exists(ref_path_fn(weight_path)):
                raise resume_error(8, f'[BASE] {weight_path} has a committed generation reference but no completion record; an intermediate or unpublished output cannot seed training / مخرج أساس غير مكتمل')
            if not allow_legacy_base:
                raise resume_error(8, f'[STOP] {weight_path} has no completion record; raw legacy warm start is disabled. Pass --allow_legacy_base 1 WITH --legacy_base_sha256 to import a documented legacy weight READ-ONLY / الأساس غير موثّق')
            supplied = (legacy_base_sha256 or '').strip().lower()
            if not supplied:
                raise resume_error(8, '[STOP] legacy warm start requires independent operator evidence --legacy_base_sha256 identifying the approved weight; never derived from the candidate / دليل المشغّل مفقود')
            weights, actual_sha = load_legacy_pinned_fn(weight_path, supplied, 'warm-start weight')
            model = model_factory(lm_config)
            if not isinstance(weights, dict) or not weights:
                raise resume_error(8, f'[STOP] legacy warm-start weight {weight_path} payload is not a non-empty state dict / حمولة الوزن القديم غير صالحة')
            expected = model.state_dict()
            missing = sorted(set(expected) - set(weights))
            extra = sorted(set(weights) - set(expected))
            if missing or extra:
                detail = []
                if missing:
                    detail.append(f'missing={missing[:5]}')
                if extra:
                    detail.append(f'extra={extra[:5]}')
                raise resume_error(8, f'[STOP] legacy warm-start weight {weight_path} is not strictly compatible with the model: {", ".join(detail)} / وزن قديم غير مطابق')
            for k in sorted(expected):
                v = weights[k]
                if not isinstance(v, torch.Tensor):
                    raise resume_error(8, f'[STOP] legacy warm-start weight {weight_path} entry {k!r} is not a tensor / قيمة غير موتر')
                if tuple(v.shape) != tuple(expected[k].shape):
                    raise resume_error(8, f'[STOP] legacy warm-start weight {weight_path} entry {k!r} shape {tuple(v.shape)} != expected {tuple(expected[k].shape)} / شكل غير مطابق')
                if v.is_complex() or not bool(torch.isfinite(v).all()):
                    raise resume_error(8, f'[STOP] legacy warm-start weight {weight_path} entry {k!r} has non-finite values / قيم غير منتهية')
            model.load_state_dict(weights, strict=True)
            del weights
            logger(f'[LEGACY] warm-start weight {weight_path} has NO completion record; importing documented legacy weight READ-ONLY against operator evidence, bytes={os.path.getsize(weight_path)}, sha256={actual_sha}. No certificate is issued for it and no tokenizer identity is inferred / استيراد قراءة فقط دون شهادة')
        else:
            raise resume_error(8, f'[BASE] {weight_path} has a present but INVALID completion record ({rr.state}: {rr.reason}); refusing / سجل الأساس تالف')
    get_model_params_fn(model, lm_config)
    logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


def build_and_load_model(lm_config, from_weight, save_dir, tokenizer_path, device, strict=True,
                         tokenizer_json=None, selection=None, allow_legacy_canonical=False,
                         expected_stage=None, expected_sha256=None, *,
                         tokenizer_factory, model_factory, tokenizer_identity_fn,
                         ensure_utf8_console_fn, logger, get_model_params_fn,
                         resolve_weight_path_fn, inspect_completion_record_fn,
                         ref_path_fn, load_legacy_pinned_fn, resume_error,
                         sha256_file_fn):
    """Protected path (W01/R1): ONE verified base selection carried from validation through
    actual loading. A verified completion record yields an immutable VerifiedSelection whose
    pinned bytes are loaded (never a reopened alias or reselected pointer); a present-but-
    invalid record or a committed reference without a record is a hard refusal; a raw
    historical weight is loaded only with explicit authorization and an optional independent
    digest. from_weight='none' is an explicit, log-distinct scratch start. Returns (model, tok, info)."""
    ensure_utf8_console_fn()
    tokenizer = tokenizer_factory(tokenizer_path)
    weight_path = None
    weight_sha = None
    selection_out = None
    if len(tokenizer) != lm_config.vocab_size:
        logger(f'[INIT] tokenizer {tokenizer_path} len={len(tokenizer)} != config vocab {lm_config.vocab_size}; building table at tokenizer length')
        lm_config.vocab_size = len(tokenizer)
    identity = tokenizer_identity_fn(tokenizer)
    if from_weight != 'none':
        if selection is None:
            canonical = resolve_weight_path_fn(save_dir, from_weight, lm_config.hidden_size, lm_config.use_moe)
            rr = inspect_completion_record_fn(canonical, expected_stage=expected_stage)
            if rr.state == 'valid':
                selection = rr.selection
            elif rr.state == 'absent':
                if os.path.exists(ref_path_fn(canonical)):
                    raise resume_error(8, f'[BASE] {canonical} has a committed generation reference but no completion record; an intermediate or unpublished output cannot seed SFT and legacy import is not allowed / مخرج غير مكتمل')
                if not allow_legacy_canonical:
                    raise resume_error(8, f'[BASE] {canonical} has no completion record and legacy import was not authorized / الأساس غير موثّق')
                weights, weight_sha = load_legacy_pinned_fn(canonical, expected_sha256, 'base weight')
                model = model_factory(lm_config)
                model.load_state_dict(weights, strict=strict)
                del weights
                weight_path = canonical
            else:
                raise resume_error(8, f'[BASE] {canonical} has a present but INVALID completion record ({rr.state}: {rr.reason}); refusing / سجل الأساس تالف')
        if selection is not None:
            check_selection_config(selection, lm_config, identity, len(tokenizer),
                                   expected_stage, expected_sha256, resume_error=resume_error)
            weights = selection.load_weight()
            model = model_factory(lm_config)
            model.load_state_dict(weights, strict=strict)
            del weights
            weight_path = selection.weight_path
            weight_sha = selection.weight_sha256
            selection_out = selection
    else:
        logger('[INIT] explicit from-scratch start (no base weight) / بدء تجريبي صريح بلا أساس')
        model = model_factory(lm_config)
    get_model_params_fn(model, lm_config)
    info = {
        'tokenizer_path': tokenizer_path,
        'tokenizer_actual_len': len(tokenizer),
        'tokenizer_actual_class': type(tokenizer).__name__,
        'tokenizer_identity_sha256': identity,
        'vocab_size_used': lm_config.vocab_size,
        'weight_path': weight_path,
        'weight_sha256': weight_sha,
    }
    if selection_out is not None:
        info['selection'] = selection_out
    if tokenizer_json is not None:
        info['tokenizer_json_sha256'] = sha256_file_fn(tokenizer_json) if os.path.exists(tokenizer_json) else None
    return model.to(device), tokenizer, info


def _validate_state_dict(state, model):
    if not isinstance(state, dict) or not state:
        raise resolution.ResolutionError(resolution.E_DIMS, 'weight payload is not a non-empty tensor dict')
    msd = model.state_dict()
    for k, v in state.items():
        if not torch.is_tensor(v):
            raise resolution.ResolutionError(resolution.E_DIMS, 'non-tensor entry %r in weight file' % k)
        if not bool(torch.isfinite(v).all()):
            raise resolution.ResolutionError(resolution.E_DIMS, 'non-finite weight in %r' % k)
        if k in msd and tuple(msd[k].shape) != tuple(v.shape):
            raise resolution.ResolutionError(resolution.E_DIMS, 'shape mismatch on %r: ckpt %s model %s' % (k, tuple(v.shape), tuple(msd[k].shape)))


def load_verified_native(save_dir, weight, *, device='cpu', tokenizer_path=None,
                         hidden_size=None, use_moe=None, expected_stage=None,
                         allow_legacy=False, strict=True, inference_rope_scaling=False,
                         require_full_sft_for_chat=True, num_hidden_layers=None,
                         num_attention_heads=None, num_key_value_heads=None,
                         expected_sha256=None, expected_legacy_sha256=None,
                         default_tokenizer_path, tokenizer_factory, config_factory,
                         model_factory, tokenizer_identity_fn, resolve_weight_path_fn,
                         inspect_completion_record_fn, ref_path_fn, load_legacy_pinned_fn,
                         sha256_file_fn, resume_error, resolve_special_ids_fn):
    """Resolve a verified generation once, derive config from its record, strict-load on CPU
    with weights_only=True, validate against the tokenizer, then move to the device. The optional
    *_layers/*_heads overrides must agree with a verified record and apply to an explicit legacy
    (unrecorded, digest-pinned) weight. Unverified chat targets are always rejected."""
    if tokenizer_path is None:
        tokenizer_path = default_tokenizer_path
    tokenizer = tokenizer_factory(tokenizer_path)
    now_identity = tokenizer_identity_fn(tokenizer)
    resolved = resolution.resolve_native(
        save_dir, weight, hidden_size=hidden_size, use_moe=use_moe,
        expected_stage=expected_stage, allow_legacy=allow_legacy,
        expected_sha256=expected_sha256,
        expected_legacy_sha256=expected_legacy_sha256,
        resolve_weight_path=resolve_weight_path_fn,
        inspect_completion_record=inspect_completion_record_fn,
        ref_path=ref_path_fn, sha256_file=sha256_file_fn)
    if resolved.verified:
        selection = resolved.selection
        if selection is None:
            raise resolution.ResolutionError(
                resolution.E_INVALID, 'verified resolution did not expose an immutable selection')
        run_meta = selection.run_meta
        lm_config = resolution.resolve_verified_config(
            run_meta, len(tokenizer), now_identity,
            inference_rope_scaling=inference_rope_scaling, config_factory=config_factory,
            num_hidden_layers=num_hidden_layers, num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads)
    else:
        run_meta = None
        lm_config = resolution.resolve_legacy_config(
            resolved.weight_path, weight, len(tokenizer), hidden_size=hidden_size,
            use_moe=use_moe, expected_stage=expected_stage,
            require_full_sft_for_chat=require_full_sft_for_chat,
            inference_rope_scaling=inference_rope_scaling, config_factory=config_factory,
            num_hidden_layers=num_hidden_layers, num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads)
    model = model_factory(lm_config)
    if resolved.verified:
        try:
            state = selection.load_weight()
        except resume_error as exc:
            raise resolution.ResolutionError(
                resolution.E_MIXED,
                'certified generation changed after verification: %s' % exc.msg)
    else:
        try:
            state, actual = load_legacy_pinned_fn(
                resolved.weight_path, expected_sha256=resolved.legacy_sha256, label='weight')
        except resume_error as exc:
            raise resolution.ResolutionError(
                resolution.E_MIXED,
                'legacy weight could not be pinned to its verified digest: %s' % exc.msg)
        if actual != resolved.legacy_sha256:
            raise resolution.ResolutionError(
                resolution.E_MIXED,
                'legacy weight changed after digest verification: %s' % resolved.weight_path)
    _validate_state_dict(state, model)
    model.load_state_dict(state, strict=strict)
    del state
    embed = model.get_input_embeddings().weight.shape[0]
    if embed != len(tokenizer):
        raise resolution.ResolutionError(
            resolution.E_DIMS,
            'embedding rows %d != tokenizer length %d' % (embed, len(tokenizer)))
    head = model.get_output_embeddings().weight.shape[0]
    if head != len(tokenizer):
        raise resolution.ResolutionError(
            resolution.E_DIMS, 'output-head rows %d != tokenizer length %d' % (head, len(tokenizer)))
    special = resolve_special_ids_fn(tokenizer, strict=True)
    model = model.eval().to(device)
    info = {
        'resolved': resolved, 'state': resolved.state, 'verified': resolved.verified,
        'run_meta': run_meta, 'weight_path': resolved.weight_path,
        'tokenizer_path': tokenizer_path, 'tokenizer_identity_sha256': now_identity,
        'vocab_size_used': lm_config.vocab_size, 'special': special,
        'chat_stop_ids': special['chat_stop'], 'raw_stop_ids': special['raw_stop'],
        'weight_sha256': selection.weight_sha256 if resolved.verified else resolved.legacy_sha256,
    }
    if resolved.verified:
        info['selection'] = selection
    return model, tokenizer, info

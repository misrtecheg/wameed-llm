"""Full supervised fine-tuning strategy.

The official base must be a completed pretraining final output. Managed resume
never re-inspects or re-applies the base; it relies on the base selection frozen
in run.json. A genuinely absent completion record may enter read-only legacy
import only with explicit opt-in and independent operator SHA-256 evidence.

Base-verification and model-loading services (including the self-contained
synthetic-base guard) are supplied by the entry point.
"""

import os

from wameed.training.strategies.base import TrainingStrategy


class FullSFTStrategy(TrainingStrategy):
    """Startup, base verification, loading, dataset and metadata decisions for SFT."""

    stage = 'full_sft'

    def check_startup(self, lm_config, args, *, managed_resume, session, services):
        # Guards run before anything is loaded so a wrong base weight cannot be trained on.
        services.check_base_weight(lm_config, args, require_exists=not managed_resume)
        services.check_training_data(args)

    def check_output_paths(self, args, *, base_weight_path, out_weight_path,
                           out_resume_path, services):
        # Output must never alias the input base weight: refuse even with --overwrite so a
        # write cannot destroy the source it reads from. Compare canonical and resolved paths.
        if args.from_weight == 'none':
            return
        base_resume = base_weight_path[:-4] + '_resume.pth' if base_weight_path.endswith('.pth') else base_weight_path + '_resume.pth'
        if services.paths_same(out_weight_path, base_weight_path) or services.paths_same(out_resume_path, base_weight_path) \
                or services.paths_same(out_weight_path, base_resume):
            raise services.resume_error(
                7,
                f'[STOP] refusing to write SFT output onto its own base weight ({base_weight_path}); '
                f'choose a different --save_weight/--save_dir / لا تُكتب المخرجات فوق الوزن الأساسي')

    def prepare_startup(self, lm_config, args, *, managed_resume, session,
                        base_weight_path, services):
        # Official base must be a COMPLETED PRETRAIN final output. A full_sft record cannot
        # qualify. Only a genuinely ABSENT record may enter legacy import, and only with an
        # explicit opt-in plus independent operator-supplied SHA-256 evidence; a present-but-
        # invalid record is a hard reject (exit 8) even when legacy import is enabled.
        base_selection = None
        base_allow_legacy = False
        base_expected_sha = None
        base_tokenizer_identity = None
        frozen_weight_sha256 = None
        base_sel_meta = (session.run or {}).get('base_selection') if session is not None else None
        if managed_resume:
            # Frozen base selection lives in run.json; never re-inspect or re-load the base.
            if args.from_weight != 'none':
                if not isinstance(base_sel_meta, dict) or not base_sel_meta.get('weight_sha256'):
                    raise services.resume_error(8, '[SESSION] frozen base selection is missing from run.json / اختيار الأساس المجمّد مفقود')
                base_tokenizer_identity = base_sel_meta.get('tokenizer_identity_sha256')
                frozen_weight_sha256 = base_sel_meta.get('weight_sha256')
        elif args.from_weight != 'none' and os.path.exists(base_weight_path):
            rr = services.inspect_completion_record(base_weight_path, expected_stage='pretrain')
            if rr.ok:
                # One immutable selection carried from validation through actual loading.
                base_selection = rr.selection
                if session is not None:
                    # A managed start must honour the base selection frozen in run.json;
                    # reject if the base changed between CLI validation and trainer start.
                    frozen_sel = base_sel_meta if isinstance(base_sel_meta, dict) else None
                    if not frozen_sel or frozen_sel.get('weight_sha256') != rr.selection.weight_sha256 \
                            or frozen_sel.get('gid') != rr.selection.gid \
                            or frozen_sel.get('resume_sha256') != rr.selection.resume_sha256:
                        raise services.resume_error(8, '[SESSION] inspected base does not match the frozen base selection in run.json / الأساس لا يطابق الاختيار المجمّد')
                base_tokenizer_identity = (rr.record.get('run_meta') or {}).get('tokenizer_identity_sha256')
                services.logger(f'[BASE] official pretrain base verified via completion record: {base_weight_path}')
            elif rr.state == 'absent':
                if os.path.exists(services.genref_path(base_weight_path)):
                    raise services.resume_error(8, f'[STOP] official base {base_weight_path} has a committed generation reference but no completion record (intermediate or unpublished output); legacy import cannot override / مخرج أساس غير مكتمل')
                if args.allow_legacy_base == 1:
                    ev = services.legacy_base_evidence(base_weight_path)
                    supplied = (args.legacy_base_sha256 or '').strip().lower()
                    if not supplied:
                        raise services.resume_error(8, '[STOP] legacy import requires independent operator evidence --legacy_base_sha256 identifying the approved pretrain weight; never derived from the candidate / دليل المشغّل مفقود')
                    if supplied != ev['sha256']:
                        raise services.resume_error(8, f'[STOP] legacy base digest mismatch: operator evidence {supplied} != actual {ev["sha256"]}; refusing / عدم تطابق بصمة الوزن القديم')
                    if session is not None:
                        frozen_sel = base_sel_meta if isinstance(base_sel_meta, dict) else None
                        if not frozen_sel or frozen_sel.get('weight_sha256') != supplied:
                            raise services.resume_error(8, '[SESSION] legacy base digest does not match the frozen base selection in run.json / الأساس القديم لا يطابق الاختيار المجمّد')
                    base_allow_legacy = True
                    base_expected_sha = supplied
                    services.logger(f'[LEGACY] base {ev["path"]} has NO completion record; importing documented legacy pretrain base READ-ONLY against operator evidence, bytes={ev["bytes"]}, sha256={ev["sha256"]}. No certificate is issued for it / استيراد دون شهادة')
                else:
                    raise services.resume_error(8, f'[STOP] official base {base_weight_path} has no completion record and legacy import is not enabled. Finish/verify the pretrain base, or pass --allow_legacy_base 1 WITH --legacy_base_sha256 / الأساس غير موثّق')
            else:
                raise services.resume_error(8, f'[STOP] official base {base_weight_path} has a present but INVALID completion record ({rr.reason}); legacy import cannot override a corrupt/stale/wrong-stage record. Repair or re-verify the base / سجل الأساس تالف أو غير مطابق')
        return {
            'base_selection': base_selection,
            'allow_legacy': base_allow_legacy,
            'expected_sha256': base_expected_sha,
            'tokenizer_identity': base_tokenizer_identity,
            'frozen_weight_sha256': frozen_weight_sha256,
        }

    def load_model(self, lm_config, args, *, managed_resume, startup, services):
        if managed_resume:
            # Never apply the warm start again during a full resume: build a fresh model,
            # then overwrite it with the strictly verified committed generation.
            model, tokenizer, info = services.build_and_load_model(
                lm_config, 'none', args.base_dir, args.tokenizer_path, args.device,
                strict=True, tokenizer_json=args.tokenizer_json)
            if args.from_weight != 'none':
                info['weight_sha256'] = startup['frozen_weight_sha256']
        else:
            model, tokenizer, info = services.build_and_load_model(
                lm_config, args.from_weight, args.base_dir, args.tokenizer_path, args.device,
                strict=True, tokenizer_json=args.tokenizer_json,
                selection=startup['base_selection'],
                allow_legacy_canonical=startup['allow_legacy'],
                expected_stage='pretrain' if args.from_weight != 'none' else None,
                expected_sha256=startup['expected_sha256'])

        # The runtime tokenizer that will actually train must be the SAME identity certified in
        # the pretrain base record; a swapped mapping with unchanged vocab size is rejected.
        base_identity = startup['tokenizer_identity']
        if base_identity is not None and info.get('tokenizer_identity_sha256') != base_identity:
            raise services.resume_error(8, f'[STOP] runtime tokenizer identity {info.get("tokenizer_identity_sha256")} does not match the certified pretrain base {base_identity}; refusing to fine-tune across tokenizer generations / هوية المجزّئ لا تطابق الأساس')
        return model, tokenizer, info

    def build_run_metadata(self, lm_config, args, iters, *, tokenizer,
                           session_id, info, services):
        meta = super().build_run_metadata(
            lm_config, args, iters, tokenizer=tokenizer,
            session_id=session_id, info=info, services=services)
        if info.get('weight_sha256'):
            meta['base_weight_sha256'] = info['weight_sha256']
        meta['from_weight'] = args.from_weight
        meta['allow_legacy_base'] = bool(args.allow_legacy_base == 1)
        return meta

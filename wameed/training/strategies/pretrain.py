"""Pretraining stage strategy.

Pretraining allows starting from scratch or from an initial weight, but never
combines an explicit full resume with a warm start. Its model loader is the
protected initialization service supplied by the entry point.
"""

from wameed.training.strategies.base import TrainingStrategy


class PretrainingStrategy(TrainingStrategy):
    """Startup, loading, dataset and metadata decisions for pretraining."""

    stage = 'pretrain'

    def check_startup(self, lm_config, args, *, managed_resume, session, services):
        # Full resume and warm start are separate modes: never combine them.
        if args.from_resume == 1 and args.from_weight != 'none' and session is None:
            raise services.resume_error(
                5,
                f'[STOP] full resume cannot be combined with --from_weight {args.from_weight} warm start; '
                f'use --from_resume 1 with --from_weight none / لا تجمع بين الاستئناف والبداية الدافئة')

    def prepare_startup(self, lm_config, args, *, managed_resume, session,
                        base_weight_path, services):
        # During a managed full resume the checkpoint is the only weight authority:
        # the initial warm start is never applied again.
        return {'init_from': 'none' if managed_resume else args.from_weight}

    def load_model(self, lm_config, args, *, managed_resume, startup, services):
        model, tokenizer = services.init_model(
            lm_config, startup['init_from'], tokenizer_path=args.tokenizer_path,
            save_dir=args.save_dir, device=args.device,
            allow_legacy_base=(args.allow_legacy_base == 1),
            legacy_base_sha256=args.legacy_base_sha256)
        return model, tokenizer, {}

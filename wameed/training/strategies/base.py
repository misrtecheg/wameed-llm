"""Shared contract for stage-specific training decisions.

Entry points own argument parsing, managed-session setup, destination checks,
optimizer construction and the outer epoch loop; the shared ``TrainingEngine``
owns the batch loop. A strategy decides what is specific to one training stage:
startup guards, how the base model is verified and loaded, how datasets and
validation data are prepared, and which metadata describes the run.

Existing services are supplied explicitly by the entry point through a
namespace-like object so this package never imports ``trainer``, ``model``,
``dataset``, ``scripts`` or ``runtime.sessions``. Required service attributes:

``resume_error``, ``logger``, ``dataset_factory``, ``check_validation_data``,
``build_validation_dataset`` and ``build_run_meta``. Stage-specific methods
additionally consume the services they name from the entry point:
``init_model`` for pretraining and ``check_base_weight``, ``check_training_data``,
``inspect_completion_record``, ``legacy_base_evidence``, ``genref_path``,
``build_and_load_model`` and ``paths_same`` for full SFT.
"""


class TrainingStrategy:
    """Stage-specific policy used by the protected training entry points."""

    stage = None

    def check_startup(self, lm_config, args, *, managed_resume, session, services):
        """Refuse an invalid startup before destinations or data are touched."""
        raise NotImplementedError

    def check_output_paths(self, args, *, base_weight_path, out_weight_path,
                           out_resume_path, services):
        """Refuse output destinations that would overwrite stage inputs."""
        return None

    def prepare_startup(self, lm_config, args, *, managed_resume, session,
                        base_weight_path, services):
        """Resolve stage-specific base selection before the model is loaded."""
        raise NotImplementedError

    def load_model(self, lm_config, args, *, managed_resume, startup, services):
        """Return ``(model, tokenizer, info)`` for this attempt."""
        raise NotImplementedError

    def prepare_datasets(self, args, tokenizer, *, session, services):
        """Build the training dataset and optional independent validation set."""
        train_ds = services.dataset_factory(
            args.data_path, tokenizer, max_length=args.max_seq_len)
        val_ds = None
        if getattr(args, 'val_data_path', '') or '':
            try:
                services.check_validation_data(args.data_path, args.val_data_path)
            except ValueError as exc:
                raise services.resume_error(2, '[VAL] ' + str(exc))
            val_ds = services.build_validation_dataset(
                self.stage, args.val_data_path, tokenizer, args.max_seq_len)
            services.logger(
                f'[VAL] independent validation enabled: {args.val_data_path} / التحقق المستقل مفعّل')
            if session is not None:
                session.set_validation_status('pending first evaluation')
        else:
            services.logger('[VAL] unavailable (no validation file) / التحقق غير متاح')
            if session is not None:
                session.set_validation_status('unavailable (no validation file)')
        return train_ds, val_ds

    def build_run_metadata(self, lm_config, args, iters, *, tokenizer,
                           session_id, info, services):
        """Build the stage run metadata recorded in checkpoints and records."""
        return services.build_run_meta(
            lm_config, args, self.stage, iters, tokenizer=tokenizer,
            tokenizer_json=args.tokenizer_json, data_path=args.data_path,
            session_id=session_id)

"""Attempt-local training state shared by the protected trainers.

A ``TrainingContext`` is built once per trainer invocation and passed
explicitly into the training loop. It owns only attempt-local bookkeeping:
explicit references to the attempt's collaborators, the attempt position and
the publication expectations for the next committed generation. Durable
progress counters stay with the managed session and the committed checkpoint
payload; tensors, optimizer state and RNG state are never copied or mutated
here.
"""


class TrainingContext:
    """Attempt-local state for one training invocation."""

    STAGES = ("pretrain", "full_sft")

    __slots__ = (
        "stage",
        "session",
        "val_dataset",
        "weight_path",
        "resume_path",
        "run_meta",
        "_start_position",
        "_committed_position",
        "_expected_gid",
        "_expected_owner",
        "_allow_new",
        "_work_attempted",
        "_initialized",
    )

    def __init__(self, stage, *, session=None, val_dataset=None,
                 weight_path=None, resume_path=None, run_meta=None):
        if stage not in self.STAGES:
            raise ValueError("unknown training stage: %r" % (stage,))
        self.stage = stage
        self.session = session
        self.val_dataset = val_dataset
        self.weight_path = weight_path
        self.resume_path = resume_path
        self.run_meta = run_meta
        self._start_position = (0, 0)
        self._committed_position = None
        self._expected_gid = None
        self._expected_owner = None
        self._allow_new = False
        self._work_attempted = False
        self._initialized = False

    @staticmethod
    def _as_position(value):
        if value is None:
            return None
        if isinstance(value, dict):
            epoch = value.get("epoch")
            step = value.get("step")
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            epoch, step = value
        else:
            raise ValueError("invalid position: %r" % (value,))
        if isinstance(epoch, bool) or isinstance(step, bool) \
                or not isinstance(epoch, int) or not isinstance(step, int) \
                or epoch < 0 or step < 0:
            raise ValueError("invalid position: %r" % (value,))
        return (epoch, step)

    def initialize(self, *, start_epoch=0, start_step=0, committed_position=None,
                   expected_gid=None, expected_owner=None, allow_new=False):
        """Record the attempt position and publication expectations from preflight."""
        if self._initialized:
            raise RuntimeError("training context is already initialized")
        self._initialized = True
        self._start_position = self._as_position((start_epoch, start_step))
        self._committed_position = self._as_position(committed_position)
        self._expected_gid = expected_gid
        self._expected_owner = expected_owner
        self._allow_new = bool(allow_new)

    @property
    def start_position(self):
        return self._start_position

    @property
    def committed_position(self):
        return self._committed_position

    @property
    def expected_gid(self):
        return self._expected_gid

    @property
    def expected_owner(self):
        return self._expected_owner

    @property
    def allow_new(self):
        return self._allow_new

    @property
    def work_attempted(self):
        return self._work_attempted

    def note_optimizer_attempt(self):
        """Mark that optimizer work was attempted, even when the scaler skipped it.

        Applied-update counts remain owned by the managed session and committed
        checkpoint payload; this flag only decides whether this attempt published.
        """
        self._work_attempted = True

    def publication_kwargs(self):
        """Commit expectations handed to the next ``commit_generation`` call."""
        return {
            "allow_new_session": self._allow_new,
            "expected_prev_gid": self._expected_gid,
            "expected_owner_session": self._expected_owner,
        }

    def record_commit(self, new_gid, *, epoch, step):
        """Advance expectations only after a generation commit has succeeded."""
        if not isinstance(new_gid, str) or not new_gid:
            raise ValueError("committed generation id must be a nonempty string")
        position = self._as_position((epoch, step))
        self._committed_position = position
        self._expected_gid = new_gid
        self._expected_owner = None
        self._allow_new = False

    def should_publish(self, plan_completed=True):
        """Whether this attempt produced a publishable plan completion."""
        return bool(plan_completed and self._work_attempted)

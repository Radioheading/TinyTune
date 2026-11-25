"""``Trainer.run(max_steps=N)`` stops at N steps and saves the last adapter.

The demo trains the 500-step recipe to the end and its agent waits for the
``done`` event, so the stop must come from the step count, not the clock.
The model is replaced by a stub step: only the loop is under test.
"""
import json

from tinytune.sched import trainer as trainer_mod


class _StubTrainer(trainer_mod.Trainer):
    """The run loop of Trainer around a step that does no work."""

    def __init__(self, run_dir, adapter_every):  # pylint: disable=super-init-not-called
        self.run_dir = run_dir
        self.log = open(run_dir / "trainer.jsonl", "a", buffering=1)  # pylint: disable=consider-using-with
        self.warm_steps = 0
        self.check_grads = False
        self.checkpoint_every = 0
        self.adapter_every = adapter_every
        self.step_index = 0
        self.step_s = []
        self.peak_footprint = 0
        self.tier = "small"
        self.items = [None]
        self.saved_at = []

    def _control(self):
        return "block", "test", "small"

    def seg_step(self, item, seed, mode, arm, *, apply=True):
        return 0.5, None

    def _footprint(self):
        return 0.0

    def save_adapter(self):
        self.saved_at.append(self.step_index)


def _events(run_dir, kind):
    lines = (run_dir / "trainer.jsonl").read_text().splitlines()
    return [e for e in map(json.loads, lines) if e["kind"] == kind]


def test_run_stops_at_max_steps_with_the_last_adapter(tmp_path):
    """7 steps, adapter every 3: saved at 3, 6 and the final 7."""
    stub = _StubTrainer(tmp_path, adapter_every=3)
    stub.run(seconds=60, max_steps=7)
    assert len(_events(tmp_path, "step")) == 7
    assert stub.saved_at == [3, 6, 7]
    done = _events(tmp_path, "done")
    assert len(done) == 1 and done[0]["steps"] == 7
    assert done[0]["reached_max_steps"]


def test_run_saves_no_extra_adapter_on_a_multiple(tmp_path):
    """6 steps, adapter every 3: the step-6 adapter is not written twice."""
    stub = _StubTrainer(tmp_path, adapter_every=3)
    stub.run(seconds=60, max_steps=6)
    assert stub.saved_at == [3, 6]


def test_stop_file_ends_the_run_before_max_steps(tmp_path):
    """STOP still wins; the run did not reach its limit."""
    (tmp_path / trainer_mod.STOP).write_text("")
    stub = _StubTrainer(tmp_path, adapter_every=3)
    stub.run(seconds=60, max_steps=7)
    assert not _events(tmp_path, "step") and not stub.saved_at
    assert not _events(tmp_path, "done")[0]["reached_max_steps"]

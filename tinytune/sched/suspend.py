"""SIGSTOP/SIGCONT suspension of the training process (the ``N2`` baseline)."""
import os
import signal
import time


class Suspend:
    """Freeze one process inside a ``with`` block and measure the freeze."""

    def __init__(self, pid):
        self.pid = pid
        self.stopped_s = 0.0

    def __enter__(self):
        self._t0 = time.time()
        os.kill(self.pid, signal.SIGSTOP)
        return self

    def __exit__(self, *exc_info):
        os.kill(self.pid, signal.SIGCONT)
        self.stopped_s += time.time() - self._t0
        return False

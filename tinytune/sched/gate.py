"""File-flag yield protocol between the request proxy and the training loop.

The proxy raises ``REQ_FLAG`` when the first chat request arrives, waits up to
``ack_timeout`` for the trainer to write ``REQ_FLAG.ack`` (it has stopped
issuing GPU work), and clears the flag once the answer is sent. The trainer
calls ``checkpoint()`` at every yield point and blocks there while the flag is
up: after every block in the cooperative scheme, after a whole optimization
step in the ``N1'`` baseline. No work is lost in either placement.
"""
import time
from pathlib import Path

FLAG_NAME = "REQ_FLAG"
POLL_S = 0.002


class YieldGate:
    """One flag directory shared by the proxy (setter) and trainer (waiter)."""

    def __init__(self, run_dir):
        self.flag_path = Path(run_dir) / FLAG_NAME
        self.ack_path = Path(str(self.flag_path) + ".ack")

    def raise_flag(self):
        """Ask the trainer to stop at its next checkpoint."""
        self.ack_path.unlink(missing_ok=True)
        self.flag_path.write_text(str(time.time()))

    def clear_flag(self):
        """Let the trainer resume."""
        self.flag_path.unlink(missing_ok=True)

    def wait_ack(self, timeout):
        """Proxy side: seconds until acknowledged, ``None`` on timeout."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.ack_path.exists():
                return time.time() - t0
            time.sleep(POLL_S)
        return None

    def checkpoint(self, on_yield=None, on_resume=None):
        """Trainer side: ack and block while flagged.

        ``on_yield`` runs before the ack (e.g. release the frozen weights), and
        ``on_resume`` after the flag clears. Returns ``(seen, resumed)`` wall
        times, or ``None`` when there was nothing to yield to.
        """
        if not self.flag_path.exists():
            return None
        seen = time.time()
        if on_yield is not None:
            on_yield()
        self.ack_path.write_text(str(seen))
        while self.flag_path.exists():
            time.sleep(POLL_S)
        resumed = time.time()
        if on_resume is not None:
            on_resume()
        return seen, resumed

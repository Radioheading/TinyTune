"""File-flag yield protocol between the request proxy and the training loop.

The proxy raises ``REQ_FLAG`` when the first chat request arrives, waits up to
``ack_timeout`` for the trainer to write ``REQ_FLAG.ack`` (it has stopped
issuing GPU work), and clears the flag once the answer is sent. The trainer
calls ``checkpoint()`` at every yield point and blocks there while the flag is
up: after every block in the cooperative scheme, after a whole optimization
step in the ``N1'`` baseline. No work is lost in either placement.

While the flag is down, a ``THROTTLE`` file holding a number of milliseconds
makes the trainer sleep that long at every checkpoint: it trains on, at a
lower rate, beside an answer's decode.

``MultiGate`` lets one proxy hold several yielding processes at once (the
trainer and an image generator): each writes its pid to ``LIVE`` in its run
dir, and only live ones are flagged and waited for. A tool that holds a
yielding process itself (an image generator keeping the trainer paused)
writes ``HOLD`` in that run dir; the proxy then leaves its flag alone.
"""
import os
import time
from pathlib import Path

FLAG_NAME = "REQ_FLAG"
LIVE_NAME = "LIVE"
HOLD_NAME = "HOLD"
THROTTLE_NAME = "THROTTLE"
POLL_S = 0.002


class YieldGate:
    """One flag directory shared by the proxy (setter) and trainer (waiter)."""

    def __init__(self, run_dir):
        self.flag_path = Path(run_dir) / FLAG_NAME
        self.ack_path = Path(str(self.flag_path) + ".ack")
        self.throttle_path = Path(run_dir) / THROTTLE_NAME

    def raise_flag(self):
        """Ask the trainer to stop at its next checkpoint."""
        self.ack_path.unlink(missing_ok=True)
        self.flag_path.write_text(str(time.time()))

    def ensure_flag(self):
        """Raise the flag unless the waiter acknowledged this same flag and is
        still parked; returns whether it raised.

        Re-raising removes the ack, and a waiter already parked on a flag
        that never cleared does not acknowledge again, so the caller would
        wait out its timeout. The ack holds the time the waiter saw the flag,
        the flag the time it went up: an ack older than the flag is stale.
        """
        try:
            parked = (float(self.ack_path.read_text())
                      >= float(self.flag_path.read_text()))
        except (FileNotFoundError, ValueError):
            parked = False
        if not parked:
            self.raise_flag()
        return not parked

    def clear_flag(self):
        """Let the trainer resume."""
        self.flag_path.unlink(missing_ok=True)

    def throttle(self, milliseconds):
        """Let the trainer run, sleeping ``milliseconds`` at each checkpoint."""
        tmp = Path(str(self.throttle_path) + ".tmp")
        tmp.write_text(str(milliseconds))
        tmp.replace(self.throttle_path)

    def unthrottle(self):
        """Back to full speed."""
        self.throttle_path.unlink(missing_ok=True)

    def throttle_s(self):
        """Trainer side: the sleep per checkpoint in seconds, 0 if none."""
        try:
            return float(self.throttle_path.read_text()) / 1000
        except FileNotFoundError:
            return 0.0

    def flagged(self):
        """Trainer side: is a request waiting for this trainer?"""
        return self.flag_path.exists()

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


def mark_live(run_dir):
    """Yielding side: announce this process to a ``MultiGate``."""
    path = Path(run_dir) / LIVE_NAME
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(str(os.getpid()))
    tmp.replace(path)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class MultiGate:
    """Several ``YieldGate`` run dirs raised, waited for and cleared together.

    ``members`` maps a name to ``(run_dir, ack_timeout)``. A member takes part
    while its ``LIVE`` file names a running process and no ``HOLD`` is there;
    a dead one has its flag and ack removed, a held one is left as it is.
    Offers the three methods ``YieldProxy`` calls.
    ``on_wait(name, seconds or None)`` reports each member's own ack wait.
    """

    def __init__(self, members, on_wait=None):
        self.members = {
            name: (YieldGate(run_dir), timeout)
            for name, (run_dir, timeout) in members.items()
        }
        self.on_wait = on_wait
        self._raised = []

    def live(self):
        """Names of the members whose process is running and not held."""
        names = []
        for name, (gate, _) in self.members.items():
            if (gate.flag_path.parent / HOLD_NAME).exists():
                continue
            path = gate.flag_path.parent / LIVE_NAME
            pid = int(path.read_text()) if path.exists() else None
            if pid is not None and _alive(pid):
                names.append(name)
            else:
                gate.clear_flag()
                gate.ack_path.unlink(missing_ok=True)
        return names

    def raise_flag(self):
        """Flag every live member (``YieldGate.ensure_flag``)."""
        self._raised = self.live()
        for name in self._raised:
            self.members[name][0].ensure_flag()

    def clear_flag(self):
        """Clear every member's flag but the held ones'."""
        for gate, _ in self.members.values():
            if not (gate.flag_path.parent / HOLD_NAME).exists():
                gate.clear_flag()

    def wait_ack(self, timeout=None):  # pylint: disable=unused-argument
        """Wait for each flagged member up to its own timeout (the proxy's
        ``timeout`` is not used); the longest wait, ``None`` if any timed
        out."""
        started = time.time()
        waits = {}
        pending = set(self._raised)
        while pending:
            now = time.time() - started
            for name in sorted(pending):
                gate, limit = self.members[name]
                if gate.ack_path.exists():
                    waits[name] = now
                elif now >= limit:
                    waits[name] = None
                else:
                    continue
                pending.discard(name)
            time.sleep(POLL_S)
        if self.on_wait is not None:
            for name, waited in waits.items():
                self.on_wait(name, waited)
        if any(w is None for w in waits.values()):
            return None
        return max(waits.values(), default=0.0)

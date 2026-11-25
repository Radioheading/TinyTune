"""Tests for the preemption primitives."""
import http.client
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tinytune.sched import Suspend, YieldGate, YieldProxy
from tinytune.sched import gate as gate_lib
from tinytune.sched import memory


def test_checkpoint_blocks_until_release(tmp_path):
    """The trainer's checkpoint acknowledges and waits while the flag is up."""
    gate = YieldGate(tmp_path)
    gate.raise_flag()
    paused = []
    trainer = threading.Thread(target=lambda: paused.append(gate.checkpoint()))
    trainer.start()
    assert gate.wait_ack(1.0) is not None
    time.sleep(0.05)
    assert trainer.is_alive()
    gate.clear_flag()
    trainer.join(1.0)
    assert not trainer.is_alive()
    seen, resumed = paused[0]
    assert resumed - seen >= 0.05


def test_checkpoint_without_flag_does_not_block(tmp_path):
    """No request, no ack file, no pause."""
    gate = YieldGate(tmp_path)
    assert gate.checkpoint() is None
    assert not gate.ack_path.exists()


def test_throttle_is_read_by_the_trainer_side(tmp_path):
    """THROTTLE holds milliseconds; no file means full speed."""
    gate = YieldGate(tmp_path)
    assert gate.throttle_s() == 0.0
    gate.throttle(20)
    assert gate.throttle_s() == 0.02
    gate.unthrottle()
    assert gate.throttle_s() == 0.0


def test_wait_ack_times_out(tmp_path):
    """A trainer that never reaches a checkpoint lets the proxy give up."""
    gate = YieldGate(tmp_path)
    gate.raise_flag()
    t0 = time.time()
    assert gate.wait_ack(0.2) is None
    assert time.time() - t0 >= 0.2


def test_suspend_stops_and_resumes():
    """SIGSTOP freezes a child, SIGCONT resumes it; the freeze is measured."""
    child = subprocess.Popen(  # pylint: disable=consider-using-with
        [sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.1)
        with Suspend(child.pid) as suspend:
            time.sleep(0.1)
            assert _state(child.pid) == "T", _state(child.pid)
        assert _state(child.pid) != "T"
        assert suspend.stopped_s >= 0.1
    finally:
        child.kill()
        child.wait()


def _state(pid):
    out = subprocess.run(
        ["ps", "-o", "state=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=True)
    return out.stdout.strip()


class _Upstream(BaseHTTPRequestHandler):
    """Streams three SSE deltas and closes."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # pylint: disable=arguments-differ
        pass

    def do_POST(self):  # pylint: disable=invalid-name
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for _ in range(3):
            data = b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n'
            self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def test_proxy_relays_and_clears_flag(tmp_path):
    """A chat request is relayed; the flag is raised and cleared after."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    proxy = YieldProxy(f"127.0.0.1:{upstream.server_address[1]}",
                       tmp_path,
                       port=0,
                       ack_timeout=0.05)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1",
                                          proxy.address[1],
                                          timeout=5)
        conn.request("POST",
                     "/v1/chat/completions",
                     body=b'{"stream": true}',
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200
        assert b'"content"' in response.read()
        conn.close()
        time.sleep(0.1)
        with open(tmp_path / "proxy.jsonl") as log:
            kinds = [json.loads(line)["kind"] for line in log]
        assert {"flag_up", "ack", "flag_down"} <= set(kinds)
        assert not (tmp_path / "REQ_FLAG").exists()
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()


def test_state_checkpoint_roundtrip(tmp_path):
    """LoRA weights and AdamW moments survive save, drop and load."""
    # pylint: disable=import-outside-toplevel
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten
    import mlx.optimizers as optim
    from tinytune.sched.checkpoint import drop_trainable, load_state, save_state

    model = nn.Linear(4, 4)
    optimizer = optim.AdamW(learning_rate=1e-3)
    value_and_grad = nn.value_and_grad(
        model, lambda m: (m(mx.ones((2, 4))) * m(mx.ones((2, 4)))).mean())
    loss, grads = value_and_grad(model)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
    before = dict(tree_flatten(model.trainable_parameters()))
    opt_before = dict(tree_flatten(optimizer.state))
    path = tmp_path / "state.safetensors"
    save_state(path, model, optimizer)
    drop_trainable(model, optimizer)
    assert all(value.size == 0
               for _, value in tree_flatten(model.trainable_parameters()))
    assert not optimizer.state
    load_state(path, model, optimizer)
    after = dict(tree_flatten(model.trainable_parameters()))
    opt_after = dict(tree_flatten(optimizer.state))
    assert set(before) == set(after)
    assert all(mx.array_equal(before[key], after[key]) for key in before)
    assert set(opt_before) == set(opt_after)
    assert all(
        mx.array_equal(opt_before[key], opt_after[key]) for key in opt_before)
    del loss


def test_wait_released_waits_for_the_drop_to_settle():
    """Returns once the footprint fell by min_drop and stopped falling."""
    gib = 2**30
    seen = iter([20, 20, 19, 12, 8, 7.6, 7.58] + [7.58] * 1000)
    calls = []

    def footprint():
        calls.append(next(seen))
        return calls[-1] * gib

    assert memory.wait_released(footprint, 20 * gib, min_drop=4 * gib,
                                poll=0.0) < 1.0
    assert calls[-1] == 7.58 and len(calls) == 7
    stuck = memory.wait_released(lambda: 20 * gib,
                                 20 * gib,
                                 min_drop=4 * gib,
                                 timeout=0.05,
                                 poll=0.0)
    assert stuck >= 0.05


class _ReleaseUpstream(BaseHTTPRequestHandler):
    """Answers the release endpoint; nothing else."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # pylint: disable=arguments-differ
        pass

    def do_POST(self):  # pylint: disable=invalid-name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


def test_proxy_release_reports_the_settle_to_the_benchmark(tmp_path):
    """on_release gets the settle wait; the benchmark logs it to switch."""
    gib = 2**30
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _ReleaseUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    drops = iter([20, 20, 19, 12, 8, 7.6, 7.58] + [7.58] * 1000)
    released = []
    proxy = YieldProxy(f"127.0.0.1:{upstream.server_address[1]}",
                       tmp_path,
                       port=0,
                       upstream_footprint=lambda: next(drops) * gib,
                       release_drop=4 * gib,
                       on_release=lambda **fields: released.append(fields))
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        proxy._release_upstream(1)  # pylint: disable=protected-access
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
    assert len(released) == 1
    assert released[0]["rid"] == 1 and released[0]["settle_s"] > 0
    with open(tmp_path / "proxy.jsonl") as log:
        release = [
            json.loads(line)
            for line in log
            if json.loads(line)["kind"] == "llm_release"
        ]
    assert release and release[0]["settle_s"] == released[0]["settle_s"]


def test_proxy_close_waits_for_a_settling_release(tmp_path):
    """close() never closes the log under a release that is still settling."""
    gib = 2**30
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _ReleaseUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    drops = iter([20, 20, 19, 12, 8, 7.6, 7.58] + [7.58] * 1000)
    proxy = YieldProxy(f"127.0.0.1:{upstream.server_address[1]}",
                       tmp_path,
                       port=0,
                       upstream_footprint=lambda: next(drops) * gib,
                       release_drop=4 * gib)
    errors = []

    def release():
        try:
            proxy._release_upstream(1)  # pylint: disable=protected-access
        except (ValueError, OSError) as exc:  # the closed-log race
            errors.append(exc)

    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    time.sleep(0.05)
    worker = threading.Thread(target=release)
    worker.start()
    time.sleep(0.05)
    proxy.close()
    worker.join(1.0)
    upstream.shutdown()
    upstream.server_close()
    assert not worker.is_alive() and not errors
    with open(tmp_path / "proxy.jsonl") as log:
        assert any(json.loads(line)["kind"] == "llm_release" for line in log)


def test_proxy_keeps_the_flag_for_a_request_arriving_during_a_release(tmp_path):
    """The next request starting while Splash settles keeps the trainer held.

    The demo agent sends its next completion right after a tool round, within
    the release and settle of the previous one; clearing the flag then let the
    trainer restore its base beside a serving Splash (24.6 / 27.6 GiB).
    """
    gib = 2**30
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _ReleaseUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    settled_at = []

    def footprint():
        # 20 GiB until 0.3 s after the release starts, then 8 GiB.
        if not settled_at:
            settled_at.append(time.time() + 0.3)
        return (8 if time.time() > settled_at[0] else 20) * gib

    proxy = YieldProxy(f"127.0.0.1:{upstream.server_address[1]}",
                       tmp_path,
                       port=0,
                       ack_timeout=0.01,
                       release_upstream_after=True,
                       upstream_footprint=footprint,
                       release_drop=4 * gib)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    # pylint: disable=protected-access
    proxy._begin(1)
    first_end = threading.Thread(target=proxy._end, args=(1, "done"))
    first_end.start()
    time.sleep(0.1)
    proxy._begin(2)
    first_end.join(2.0)
    assert (tmp_path / "REQ_FLAG").exists(), "flag dropped under request 2"
    settled_at.clear()
    proxy._end(2, "done")
    assert not (tmp_path / "REQ_FLAG").exists()
    proxy.close()
    upstream.shutdown()
    upstream.server_close()
    with open(tmp_path / "proxy.jsonl") as log:
        kinds = [json.loads(line)["kind"] for line in log]
    assert kinds.count("flag_kept") == 1 and kinds[-1] == "flag_down", kinds


class _RecordingUpstream(BaseHTTPRequestHandler):
    """Records each POST (path, body); the first release answers 409."""

    protocol_version = "HTTP/1.1"
    posts = []

    def log_message(self, *args):  # pylint: disable=arguments-differ
        pass

    def do_POST(self):  # pylint: disable=invalid-name
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.posts.append((self.path, json.loads(body or b"{}")))
        releases = [p for p, _ in self.posts if p == "/v1/memory/release"]
        busy = self.path == "/v1/memory/release" and len(releases) == 1
        self.send_response(409 if busy else 200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


def _signal_proxy(tmp_path, misfire_s, linger_s=0.0):
    _RecordingUpstream.posts = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    proxy = YieldProxy(f"127.0.0.1:{upstream.server_address[1]}",
                       tmp_path,
                       port=0,
                       ack_timeout=1.0,
                       release_upstream_after=True,
                       release_keep_bytes=0,
                       misfire_s=misfire_s,
                       linger_s=linger_s)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    return proxy, upstream


def _ack_when_flagged(tmp_path):
    """A trainer stand-in: acknowledges the first flag it sees."""
    gate = YieldGate(tmp_path)
    while not gate.flagged():
        time.sleep(0.001)
    time.sleep(0.05)
    gate.ack_path.write_text(str(time.time()))


def test_signal_holds_the_trainer_and_restores_before_the_request(tmp_path):
    """The signal raises the flag once, restores after the ack; the request
    that follows takes the raised flag; the release keeps 0 bytes and is
    retried past a 409; then the flag clears."""
    proxy, upstream = _signal_proxy(tmp_path, misfire_s=5.0)
    trainer = threading.Thread(target=_ack_when_flagged, args=(tmp_path,))
    trainer.start()
    try:
        proxy.signal()
        trainer.join(1.0)
        assert (tmp_path / "REQ_FLAG").exists()
        # pylint: disable=protected-access
        proxy._begin(99)
        proxy._end(99, "done")
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
    assert not (tmp_path / "REQ_FLAG").exists()
    paths = [p for p, _ in _RecordingUpstream.posts]
    assert paths == [
        "/v1/chat/completions", "/v1/memory/release", "/v1/memory/release"
    ], paths
    assert _RecordingUpstream.posts[0][1]["max_tokens"] == 1
    assert _RecordingUpstream.posts[-1][1] == {"keep_bytes": 0}
    with open(tmp_path / "proxy.jsonl") as log:
        kinds = [json.loads(line)["kind"] for line in log]
    assert kinds.count("flag_up") == 1 and "hold_taken" in kinds, kinds
    assert kinds.index("ack") < kinds.index("llm_restore"), kinds


def test_signal_without_a_request_releases_after_misfire_s(tmp_path):
    """A signal no request takes ends with a release and a cleared flag."""
    proxy, upstream = _signal_proxy(tmp_path, misfire_s=0.1)
    trainer = threading.Thread(target=_ack_when_flagged, args=(tmp_path,))
    trainer.start()
    try:
        proxy.signal()
        trainer.join(1.0)
        time.sleep(0.5)
        assert not (tmp_path / "REQ_FLAG").exists()
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
    with open(tmp_path / "proxy.jsonl") as log:
        kinds = [json.loads(line)["kind"] for line in log]
    assert "hold_expired" in kinds and kinds[-1] == "flag_down", kinds


def _kinds(tmp_path):
    with open(tmp_path / "proxy.jsonl") as log:
        return [json.loads(line)["kind"] for line in log]


def test_key_presses_move_the_misfire_deadline_and_cancel_ends_it(tmp_path):
    """Keys every 0.1 s keep a 0.2 s hold up; clearing the box ends it."""
    proxy, upstream = _signal_proxy(tmp_path, misfire_s=0.2)
    trainer = threading.Thread(target=_ack_when_flagged, args=(tmp_path,))
    trainer.start()
    try:
        proxy.signal()
        trainer.join(1.0)
        for _ in range(5):
            time.sleep(0.1)
            proxy.signal()
        assert (tmp_path / "REQ_FLAG").exists(), "hold expired under typing"
        proxy.cancel()
        time.sleep(0.3)
        assert not (tmp_path / "REQ_FLAG").exists()
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
    kinds = _kinds(tmp_path)
    assert kinds.count("signal_key") == 5 and "signal_cancel" in kinds, kinds
    assert kinds[-1] == "flag_down", kinds


class _RestoringUpstream(BaseHTTPRequestHandler):
    """The restore request waits until its client goes; a release answers
    409 while it waits, as Splash does during a restore."""

    protocol_version = "HTTP/1.1"
    waiting = threading.Event()
    gone = threading.Event()

    def log_message(self, *args):  # pylint: disable=arguments-differ
        pass

    def do_POST(self):  # pylint: disable=invalid-name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/v1/chat/completions":
            self.waiting.set()
            # The client sends nothing more: recv returns b"" once it closes.
            self.connection.recv(1)
            self.gone.set()
            return
        busy = self.waiting.is_set() and not self.gone.is_set()
        self.send_response(409 if busy else 200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


def test_cancel_drops_the_restore_request_and_releases(tmp_path):
    """With cancel_restore, clearing the box during the restore closes the
    restore request, and the release that follows goes through at once."""
    _RestoringUpstream.waiting = threading.Event()
    _RestoringUpstream.gone = threading.Event()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _RestoringUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    proxy = YieldProxy(f"127.0.0.1:{upstream.server_address[1]}",
                       tmp_path,
                       port=0,
                       release_upstream_after=True,
                       release_keep_bytes=0,
                       misfire_s=5.0,
                       cancel_restore=True)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    trainer = threading.Thread(target=_ack_when_flagged, args=(tmp_path,))
    trainer.start()
    try:
        signal = threading.Thread(target=proxy.signal)
        signal.start()
        assert _RestoringUpstream.waiting.wait(2.0), "no restore request"
        started = time.monotonic()
        proxy.cancel()
        while (tmp_path / "REQ_FLAG").exists():
            assert time.monotonic() - started < 1.0, "flag still up"
            time.sleep(0.005)
        signal.join(1.0)
        assert not signal.is_alive(), "the restore request still waits"
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
    events = [json.loads(line) for line in open(tmp_path / "proxy.jsonl")]
    restore = [e for e in events if e["kind"] == "llm_restore"]
    release = [e for e in events if e["kind"] == "llm_release"]
    assert _RestoringUpstream.gone.is_set()
    assert restore and restore[0]["dropped"] and restore[0]["http"] is None
    assert release and release[0]["http"] == 200, release
    assert [e["kind"] for e in events][-1] == "flag_down"


def test_linger_keeps_the_upstream_for_the_next_turn(tmp_path):
    """An answer lingers; the next turn takes it with no flag, no restore and
    no release; the last answer releases once the linger runs out."""
    proxy, upstream = _signal_proxy(tmp_path, misfire_s=1.0, linger_s=0.3)
    trainer = threading.Thread(target=_ack_when_flagged, args=(tmp_path,))
    trainer.start()
    try:
        # pylint: disable=protected-access
        proxy._begin(1)
        trainer.join(1.0)
        proxy._end(1, "done")
        time.sleep(0.1)
        assert (tmp_path / "REQ_FLAG").exists()
        proxy._begin(2)
        proxy._end(2, "done")
        assert (tmp_path / "REQ_FLAG").exists()
        time.sleep(0.6)
        assert not (tmp_path / "REQ_FLAG").exists()
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
    kinds = _kinds(tmp_path)
    assert kinds.count("flag_up") == 1 and kinds.count("linger") == 2, kinds
    assert kinds.count("hold_taken") == 1 and kinds[-1] == "flag_down", kinds
    assert [p for p, _ in _RecordingUpstream.posts
           ].count("/v1/chat/completions") == 0


def test_multi_gate_flags_live_members_and_waits_for_each(tmp_path):
    """Only members with a running LIVE pid are flagged; each one's ack wait
    is reported, a missing ack times out on that member's own limit, and a
    dead member's leftover flag is removed."""
    dirs = {name: tmp_path / name for name in ("trainer", "gen", "gone")}
    for path in dirs.values():
        path.mkdir()
    gate_lib.mark_live(dirs["trainer"])
    gate_lib.mark_live(dirs["gen"])
    with subprocess.Popen([sys.executable, "-c", "pass"]) as dead:
        dead.wait()
    (dirs["gone"] / gate_lib.LIVE_NAME).write_text(str(dead.pid))
    (dirs["gone"] / gate_lib.FLAG_NAME).write_text("stale")
    waits = {}
    multi = gate_lib.MultiGate(
        {
            "trainer": (dirs["trainer"], 1.0),
            "gen": (dirs["gen"], 0.2),
            "gone": (dirs["gone"], 1.0)
        },
        on_wait=waits.__setitem__)
    multi.raise_flag()
    assert (dirs["trainer"] / gate_lib.FLAG_NAME).exists()
    assert (dirs["gen"] / gate_lib.FLAG_NAME).exists()
    assert not (dirs["gone"] / gate_lib.FLAG_NAME).exists()

    def ack_trainer():
        time.sleep(0.05)
        (dirs["trainer"] / (gate_lib.FLAG_NAME + ".ack")).write_text("")

    threading.Thread(target=ack_trainer).start()
    assert multi.wait_ack(5.0) is None
    assert 0.04 < waits["trainer"] < 0.5 and waits["gen"] is None
    assert set(waits) == {"trainer", "gen"}
    multi.clear_flag()
    assert not any((d / gate_lib.FLAG_NAME).exists() for d in dirs.values())


def _parked_trainer(run_dir):
    """A live member whose waiter parks on every flag in a thread."""
    gate_lib.mark_live(run_dir)
    stop = threading.Event()

    def loop():
        gate = YieldGate(run_dir)
        while not stop.is_set():
            gate.checkpoint()
            time.sleep(0.001)

    threading.Thread(target=loop, daemon=True).start()
    return stop


@pytest.mark.parametrize("proxy_first", [False, True])
def test_hold_and_proxy_share_the_flag(tmp_path, proxy_first):
    """The flag clears only once neither a request (WANT) nor a holder (HOLD)
    wants it, whichever came first; neither waits out a timeout."""
    trainer = tmp_path / "trainer"
    trainer.mkdir()
    stop = _parked_trainer(trainer)
    flag = trainer / gate_lib.FLAG_NAME
    multi = gate_lib.MultiGate({"trainer": (trainer, 1.0)})
    hold = gate_lib.Hold(trainer, 1.0)
    if proxy_first:
        multi.raise_flag()
        assert multi.wait_ack() is not None
        with hold:
            assert hold.held and hold.ack_s < 0.5
            multi.clear_flag()
            assert flag.exists()
            assert gate_lib.wait_idle(trainer) < 0.1
    else:
        with hold:
            multi.raise_flag()
            assert multi.wait_ack() < 0.5
        assert flag.exists()
        multi.clear_flag()
    assert not flag.exists()
    stop.set()


def test_ensure_flag_keeps_a_parked_waiters_ack(tmp_path):
    """A waiter parked on a flag that never cleared keeps its ack, so a second
    request does not wait out its timeout; a stale ack is not trusted."""
    gate = YieldGate(tmp_path)
    assert gate.ensure_flag()
    parked = threading.Thread(target=gate.checkpoint)
    parked.start()
    assert gate.wait_ack(1.0) is not None
    assert not gate.ensure_flag()
    assert gate.wait_ack(0.05) is not None
    gate.clear_flag()
    parked.join(1.0)
    assert gate.ensure_flag()
    assert gate.wait_ack(0.05) is None
    gate.clear_flag()


def test_a_request_finding_its_flag_kept_does_not_wait_for_a_new_ack(tmp_path):
    """The trainer parked on a flag that was never cleared acks only once;
    the next request must not re-raise and wait out ack_timeout."""
    proxy, upstream = _signal_proxy(tmp_path, misfire_s=1.0)
    trainer = threading.Thread(target=_ack_when_flagged, args=(tmp_path,))
    trainer.start()
    try:
        # pylint: disable=protected-access
        proxy._raise(1)
        trainer.join(1.0)
        started = time.time()
        proxy._raise(2)
        assert time.time() - started < 0.2, "re-raised a kept flag"
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
    kinds = _kinds(tmp_path)
    assert kinds.count("flag_up") == 1 and "flag_held" in kinds, kinds

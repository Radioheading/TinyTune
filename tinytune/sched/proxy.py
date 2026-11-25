"""OpenAI-compatible HTTP proxy that yields the GPU to an arriving request.

``client -> proxy -> gate.raise_flag() -> wait ack <= ack_timeout -> upstream``.
The flag stays up while any chat-completion request is in flight and is cleared
when the last response is fully relayed (``release="done"``) or as soon as the
first token arrives (``release="first"``). Non-generation requests pass through
untouched. Events go to ``<run_dir>/proxy.jsonl``.

``POST /tinytune/signal`` (a key press in the chat box) raises the flag ahead
of the request: once the trainer acknowledged, a one-token request restores
the upstream's weights, and the request that follows finds the flag up and the
weights resident. Every key press moves the misfire deadline to ``misfire_s``
from now; ``POST /tinytune/cancel`` (the box was cleared) ends it at once. A
signal that ends without its request ends as a request would: release, then
the flag clears. With ``cancel_restore`` it also drops the one-token request
if that is still waiting for the restore, so that an upstream that cancels a
restore no request waits for (splash-tt-k5) releases at once instead of
answering 409 until the restore ends.

With ``linger_s`` the last answer keeps the flag up and the upstream resident
for that long: an agent's next turn after a short tool call starts without a
restore. Both are holds: the flag up with no request in flight.
"""
import http.client
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tinytune.sched.gate import YieldGate
from tinytune.sched.memory import wait_released

SIGNAL_PATH = "/tinytune/signal"
CANCEL_PATH = "/tinytune/cancel"


class _Hold:
    """The flag up with no request in flight, until a deadline.

    ``kind`` is ``signal`` (waiting for the request a key press announced) or
    ``linger`` (an answer waiting for the agent's next turn). A request takes
    the hold; otherwise ``on_expire`` runs at the deadline.
    """

    def __init__(self, rid, kind, seconds, on_expire):
        self.rid = rid
        self.kind = kind
        self.acked = threading.Event()
        self._cond = threading.Condition()
        self._deadline = time.monotonic() + seconds
        self._taken = False
        self._on_expire = on_expire

    def start(self):
        threading.Thread(target=self._watch, daemon=True).start()

    def extend(self, seconds):
        with self._cond:
            self._deadline = max(self._deadline, time.monotonic() + seconds)
            self._cond.notify_all()

    def expire_now(self):
        with self._cond:
            self._deadline = 0.0
            self._cond.notify_all()

    def take(self):
        with self._cond:
            self._taken = True
            self._cond.notify_all()

    def _watch(self):
        with self._cond:
            while not self._taken:
                left = self._deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(left)
            if self._taken:
                return
        self._on_expire(self)


class YieldProxy:
    """Front end for one upstream LLM server; raises the gate for chat."""

    def __init__(self,
                 upstream,
                 run_dir,
                 *,
                 port=8150,
                 host="127.0.0.1",
                 ack_timeout=1.0,
                 release="done",
                 release_upstream_after=False,
                 upstream_footprint=None,
                 release_drop=0,
                 on_release=None,
                 release_keep_bytes=None,
                 misfire_s=2.0,
                 linger_s=0.0,
                 restore_model="",
                 cancel_restore=False):
        assert release in ("done", "first")
        self.upstream_host, upstream_port = upstream.rsplit(":", 1)
        self.upstream_port = int(upstream_port)
        self.gate = YieldGate(run_dir)
        self.port = port
        self.host = host
        self.ack_timeout = ack_timeout
        self.release = release
        self.release_upstream_after = release_upstream_after
        # With upstream_footprint (bytes), the trainer resumes only once the
        # upstream's footprint fell release_drop bytes (memory.wait_released).
        self.upstream_footprint = upstream_footprint
        self.release_drop = release_drop
        # Called with the release fields after every release, so the benchmark
        # can log the settle into switch.jsonl (this file logs proxy.jsonl).
        self.on_release = on_release
        # None: the upstream's own keep; bytes: what a release leaves resident
        # (the benchmark sets it per request).
        self.release_keep_bytes = release_keep_bytes
        self.misfire_s = misfire_s
        self.linger_s = linger_s
        self.restore_model = restore_model
        self.cancel_restore = cancel_restore
        # The one-token restore request's connection while it waits.
        self._restoring = None
        self._hold = None
        self._lock = threading.Lock()
        self._inflight = 0
        # Releases still settling when the run ends; close() waits for them.
        self._releases = 0
        self._release_idle = threading.Condition(self._lock)
        self._rid = 0
        self._log = open(  # pylint: disable=consider-using-with
            f"{run_dir}/proxy.jsonl",
            "a",
            buffering=1)
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._server.daemon_threads = True

    @property
    def address(self):
        return self._server.server_address

    def serve_forever(self):
        self._emit("start", port=self.port)
        self._server.serve_forever()

    def close(self):
        # The last response returns before its release has settled; closing the
        # log first makes that release's write fail, which skips clear_flag and
        # leaves the trainer paused until the benchmark times out (120 s).
        self._server.shutdown()
        self._server.server_close()
        with self._release_idle:
            while self._releases:
                self._release_idle.wait()
        self._log.close()

    def _emit(self, kind, **fields):
        with self._lock:
            self._log.write(
                json.dumps({
                    "kind": kind,
                    "wall": time.time(),
                    **fields
                }) + "\n")

    def _is_generation(self, method, path):
        return method == "POST" and path.startswith(
            "/v1/") and "chat/completions" in path

    def _begin(self, rid):
        """Count a new generation request; the first one raises the flag."""
        with self._lock:
            hold, self._hold = self._hold, None
            first = False
            if hold is None:
                self._inflight += 1
                first = self._inflight == 1
        if hold is not None:
            # The hold's count becomes this request's.
            hold.take()
            hold.acked.wait()
            self._emit("hold_taken",
                       rid=rid,
                       hold=hold.rid,
                       hold_kind=hold.kind)
            return
        # Counted before waiting, so the request whose release is settling
        # sees this one and keeps the flag up (back-to-back agent turns).
        self._wait_releases()
        if first:
            self._raise(rid)

    def _wait_releases(self):
        with self._release_idle:
            while self._releases:
                self._release_idle.wait()

    def _raise(self, rid):
        # A flag kept up for this request (it arrived during the last release)
        # already holds the trainer: raising it again would delete the ack the
        # parked trainer will not repeat, and the request would wait the
        # whole ack_timeout (07_K5_p3_* every, #1 K1f 13:5x).
        raised = self.gate.ensure_flag()
        self._emit("flag_up" if raised else "flag_held", rid=rid)
        waited = self.gate.wait_ack(self.ack_timeout)
        self._emit("ack", rid=rid, wait_s=waited)

    def signal(self):
        """A key press: hold the trainer and restore the upstream, or move
        the deadline of the hold already up. Ignored during a request."""
        with self._lock:
            self._rid += 1
            rid = self._rid
            hold = self._hold
            busy = hold is None and self._inflight > 0
            fresh = hold is None and not busy
            if fresh:
                self._inflight += 1
                hold = _Hold(rid, "signal", self.misfire_s, self._expire)
                self._hold = hold
        if busy:
            self._emit("signal_ignored", rid=rid)
            return
        if not fresh:
            hold.extend(self.misfire_s)
            self._emit("signal_key", rid=rid, hold=hold.rid)
            return
        self._emit("signal", rid=rid)
        self._wait_releases()
        self._raise(rid)
        hold.acked.set()
        hold.start()
        self._restore_upstream(rid)

    def cancel(self):
        """The chat box was cleared: end the hold now."""
        with self._lock:
            hold = self._hold
        if hold is not None:
            self._emit("signal_cancel", hold=hold.rid)
            hold.expire_now()

    def _expire(self, hold):
        with self._lock:
            if self._hold is not hold:
                return
            self._hold = None
        self._emit("hold_expired", rid=hold.rid, hold_kind=hold.kind)
        if self.cancel_restore and hold.kind == "signal":
            self._drop_restore(hold.rid)
        self._end(hold.rid, hold.kind, linger=False)

    def _drop_restore(self, rid):
        """Close the restore request's connection; the upstream cancels the
        request at its next disconnect poll."""
        with self._lock:
            conn, self._restoring = self._restoring, None
        if conn is not None and conn.sock is not None:
            conn.sock.shutdown(socket.SHUT_RDWR)
            self._emit("restore_dropped", rid=rid)

    def _post_upstream(self, path, body):
        conn = http.client.HTTPConnection(self.upstream_host,
                                          self.upstream_port,
                                          timeout=60)
        conn.request("POST",
                     path,
                     body=body,
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        conn.close()
        return response.status

    def _restore_upstream(self, rid):
        """One-token request: the upstream restores its weights to serve it."""
        started = time.time()
        conn = http.client.HTTPConnection(self.upstream_host,
                                          self.upstream_port,
                                          timeout=60)
        with self._lock:
            self._restoring = conn
        body = json.dumps({
                "model": self.restore_model,
                "messages": [{
                    "role": "user",
                    "content": "."
                }],
                "max_tokens": 1,
                "stream": False,
                "chat_template_kwargs": {
                    "enable_thinking": False
                },
            }).encode()
        try:
            conn.request("POST",
                         "/v1/chat/completions",
                         body=body,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            response.read()
            status = response.status
        except (OSError, http.client.HTTPException):
            # Only _drop_restore takes the connection; any other failure is
            # real.
            with self._lock:
                dropped = self._restoring is not conn
            if not dropped:
                raise
            status = None
        finally:
            with self._lock:
                if self._restoring is conn:
                    self._restoring = None
            conn.close()
        self._emit("llm_restore",
                   rid=rid,
                   s=time.time() - started,
                   http=status,
                   dropped=status is None)

    def _end(self, rid, why, linger=True):
        """Finish one generation request; the last one clears the flag, or
        with ``linger_s`` leaves it up as a hold."""
        hold = None
        with self._lock:
            if linger and self.linger_s > 0 and self._inflight == 1:
                hold = _Hold(rid, "linger", self.linger_s, self._expire)
                hold.acked.set()
                self._hold = hold
                last = False
            else:
                self._inflight -= 1
                last = self._inflight == 0
        if hold is not None:
            self._emit("linger", rid=rid, s=self.linger_s)
            hold.start()
        if last:
            # A release that fails still has to drop the flag; otherwise the
            # trainer stays paused and the next request waits for it.
            try:
                if self.release_upstream_after:
                    self._release_upstream(rid)
            finally:
                with self._lock:
                    idle = self._inflight == 0
                    if idle:
                        self.gate.clear_flag()
                self._emit("flag_down" if idle else "flag_kept",
                           rid=rid,
                           why=why)

    def _release_upstream(self, rid):
        """Ask the upstream to drop its weights before the trainer resumes."""
        with self._release_idle:
            self._releases += 1
        try:
            before = self.upstream_footprint() if self.upstream_footprint else 0
            keep = self.release_keep_bytes
            body = (b"{}" if keep is None else json.dumps({
                "keep_bytes": keep
            }).encode())
            started = time.time()
            refused = 0
            # 409: the upstream is still serving (a signal's restore request);
            # the trainer must not resume beside a resident server.
            while (status := self._post_upstream("/v1/memory/release",
                                                 body)) == 409:
                refused += 1
                assert time.time() - started < 30, "upstream refuses release"
                # A cancelled restore waits for at most one image's write
                # (<= 65 ms for the LLM's images, #6 K5g 14:0x).
                time.sleep(0.01 if self.cancel_restore else 0.05)
            released_s = time.time() - started
            settle_s = (wait_released(
                self.upstream_footprint, before, min_drop=self.release_drop)
                        if self.upstream_footprint else 0.0)
            self._emit("llm_release",
                       rid=rid,
                       s=released_s,
                       settle_s=settle_s,
                       http=status,
                       keep_bytes=keep,
                       refused=refused)
            if self.on_release is not None:
                self.on_release(rid=rid,
                                released_s=released_s,
                                settle_s=settle_s,
                                http=status,
                                keep_bytes=keep)
        finally:
            with self._release_idle:
                self._releases -= 1
                self._release_idle.notify_all()

    def _handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            # pylint: disable=protected-access
            """Relays one client connection to the upstream server."""

            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # pylint: disable=arguments-differ
                pass

            def do_POST(self):  # pylint: disable=invalid-name
                self._forward("POST")

            def do_GET(self):  # pylint: disable=invalid-name
                self._forward("GET")

            def _forward(self, method):
                if method == "POST" and self.path in (SIGNAL_PATH, CANCEL_PATH):
                    self._signal(proxy.signal if self.path ==
                                 SIGNAL_PATH else proxy.cancel)
                    return
                with proxy._lock:
                    proxy._rid += 1
                    rid = proxy._rid
                gen = proxy._is_generation(method, self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else None
                released = False
                if gen:
                    proxy._emit("req_in", rid=rid, path=self.path, bytes=length)
                    proxy._begin(rid)
                try:
                    released = self._relay(method, body, gen, rid)
                finally:
                    if gen and not released:
                        proxy._end(rid, "done")

            def _signal(self, action):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                threading.Thread(target=action, daemon=True).start()
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def _relay(self, method, body, gen, rid):
                conn = http.client.HTTPConnection(proxy.upstream_host,
                                                  proxy.upstream_port,
                                                  timeout=900)
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in ("host", "connection", "content-length")
                }
                if body is not None:
                    headers["Content-Length"] = str(len(body))
                conn.request(method, self.path, body=body, headers=headers)
                upstream = conn.getresponse()
                self.send_response(upstream.status)
                chunked = (upstream.getheader("Transfer-Encoding",
                                              "").lower() == "chunked" or
                           upstream.getheader("Content-Length") is None)
                for key, value in upstream.getheaders():
                    if key.lower() not in ("transfer-encoding", "connection",
                                           "content-length"):
                        self.send_header(key, value)
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                else:
                    self.send_header("Content-Length",
                                     upstream.getheader("Content-Length"))
                self.send_header("Connection", "close")
                self.end_headers()
                first_byte = True
                total = 0
                released = False
                t_in = time.time()
                while True:
                    chunk = upstream.read1(
                        65536) if chunked else upstream.read()
                    if not chunk:
                        break
                    if first_byte and gen:
                        proxy._emit("upstream_first_byte",
                                    rid=rid,
                                    s=time.time() - t_in)
                        first_byte = False
                    total += len(chunk)
                    if (gen and proxy.release == "first" and not released and
                        (b'"content":"' in chunk.replace(b'"content":""', b"")
                         or b'"reasoning_content":"' in chunk.replace(
                             b'"reasoning_content":""', b""))):
                        released = True
                        proxy._emit("first_token_release",
                                    rid=rid,
                                    s=time.time() - t_in)
                        proxy._end(rid, "first")
                    if chunked:
                        self.wfile.write(b"%x\r\n" % len(chunk) + chunk +
                                         b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                    if not chunked:
                        break
                if chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                conn.close()
                if gen:
                    proxy._emit("req_done",
                                rid=rid,
                                s=time.time() - t_in,
                                http=upstream.status,
                                bytes=total)
                self.close_connection = True
                return released

        return Handler

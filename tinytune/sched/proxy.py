"""OpenAI-compatible HTTP proxy that yields the GPU to an arriving request.

``client -> proxy -> gate.raise_flag() -> wait ack <= ack_timeout -> upstream``.
The flag stays up while any chat-completion request is in flight and is cleared
when the last response is fully relayed (``release="done"``) or as soon as the
first token arrives (``release="first"``). Non-generation requests pass through
untouched. Events go to ``<run_dir>/proxy.jsonl``.
"""
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tinytune.sched.gate import YieldGate
from tinytune.sched.memory import wait_released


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
                 on_release=None):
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
            self._inflight += 1
            first = self._inflight == 1
        # Counted before waiting, so the request whose release is settling
        # sees this one and keeps the flag up (back-to-back agent turns).
        with self._release_idle:
            while self._releases:
                self._release_idle.wait()
        if not first:
            return
        self.gate.raise_flag()
        self._emit("flag_up", rid=rid)
        waited = self.gate.wait_ack(self.ack_timeout)
        self._emit("ack", rid=rid, wait_s=waited)

    def _end(self, rid, why):
        """Finish one generation request; the last one clears the flag."""
        with self._lock:
            self._inflight -= 1
            last = self._inflight == 0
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
            started = time.time()
            conn = http.client.HTTPConnection(self.upstream_host,
                                              self.upstream_port,
                                              timeout=60)
            conn.request("POST",
                         "/v1/memory/release",
                         body=b"{}",
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            response.read()
            conn.close()
            released_s = time.time() - started
            settle_s = (wait_released(
                self.upstream_footprint, before, min_drop=self.release_drop)
                        if self.upstream_footprint else 0.0)
            self._emit("llm_release",
                       rid=rid,
                       s=released_s,
                       settle_s=settle_s,
                       http=response.status)
            if self.on_release is not None:
                self.on_release(rid=rid,
                                released_s=released_s,
                                settle_s=settle_s,
                                http=response.status)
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

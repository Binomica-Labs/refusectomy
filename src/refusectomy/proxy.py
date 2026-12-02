"""Observe-only local proxy: every model response's stop reason, from any agent.

Point an agent's API base URL at it --

    ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic      Claude Code, Anthropic SDKs
    OPENAI_BASE_URL=http://127.0.0.1:8787/openai/v1         OpenAI SDKs and compatibles
    <gemini base url> = http://127.0.0.1:8787/gemini        Gemini SDKs

-- and it forwards each request unchanged to the real API over verified TLS, relays the
response back chunk by chunk as it arrives, and reads the stop reason on the way past.

For each response it appends one JSON line to signals.jsonl in the state directory:
time, provider, route (path only), status, outcome, the provider's reason and category,
model, request id, whether output had begun, the client's User-Agent product, the session
id where the agent sends one, and -- for a refusal or block -- the digest and shape of the
last user message. It never records headers, bodies, query strings (Gemini can carry an
API key there) or text, and prints a line for anything that is not a plain success.

What it never does: change a request or a response, retry, re-route, or keep credentials.
It listens on loopback only, because every request through it carries an API credential.
"""
from __future__ import annotations

import argparse
import http.client
import http.server
import ipaddress
import json
import os
import queue
import re
import socket
import ssl
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone

from refusectomy.desktop import notify  # noqa: F401  (also its old home, for importers)
from refusectomy.providers import ResponseReader, Outcome, last_user_text

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailer", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
       "accept-encoding", "expect"}      # the proxy answers 100-continue itself
MAX_REQUEST = 128 << 20     # well above any provider's own request limit
MAX_CONNECTIONS = 64        # an agent's connection pool is a handful; this bounds the threads
IDLE_TIMEOUT_S = 600        # a client connection silent this long is closed
DEFAULT_ROUTES = {
    "anthropic": ("anthropic", "https://api.anthropic.com"),
    "openai": ("openai", "https://api.openai.com"),
    "gemini": ("gemini", "https://generativelanguage.googleapis.com"),
}
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
NOTEWORTHY = {"refusal", "filtered", "recitation", "error", "unknown"}


def signals_path() -> str:
    from refusectomy.claude_code import REPORT_DIR
    return os.path.join(REPORT_DIR, "signals.jsonl")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class SignalLog:
    """Thread-safe JSONL sink plus an optional per-signal callback (printing, notifying).

    Readable by its owner only, rotated to `<path>.1` past MAX_BYTES so a proxy left
    running for months cannot fill a disk, and never fatal: a failed write costs that
    line, not the response the agent is waiting for.

    The callback runs on a thread of its own, fed through a bounded queue. Printing blocks
    when nothing reads the terminal (a paused one, a pipe nobody drains), and it used to
    run on the connection's thread under the log's lock: every agent then stalled behind
    one stuck print. Past QUEUE_MAX waiting signals, a signal's display is dropped, and
    counted; its line in the log never is."""
    MAX_BYTES = 32 << 20
    QUEUE_MAX = 1024

    def __init__(self, path: str | None, on_signal=None):
        self.path, self.on_signal, self._lock = path, on_signal, threading.Lock()
        self.dropped = 0
        self._shown: queue.Queue | None = None
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if on_signal:
            self._shown = queue.Queue(self.QUEUE_MAX)
            threading.Thread(target=self._show, name="refusectomy-signals", daemon=True).start()

    def _show(self) -> None:
        while True:
            sig = self._shown.get()
            try:
                self.on_signal(sig)
            except Exception:
                pass
            finally:
                self._shown.task_done()

    def drain(self, timeout_s: float = 5.0) -> None:
        """Wait (up to timeout_s) until every signal so far has been shown."""
        if self._shown is None:
            return
        deadline = time.monotonic() + timeout_s
        while self._shown.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)

    def __call__(self, sig: dict) -> None:
        line = (json.dumps(sig) + "\n").encode()
        with self._lock:
            if self.path:
                try:
                    try:
                        if os.path.getsize(self.path) + len(line) > self.MAX_BYTES:
                            os.replace(self.path, self.path + ".1")
                    except FileNotFoundError:
                        pass
                    fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                    try:
                        os.write(fd, line)
                    finally:
                        os.close(fd)
                except OSError:
                    pass
        if self._shown is not None:
            try:
                self._shown.put_nowait(sig)
            except queue.Full:
                self.dropped += 1


def describe(sig: dict) -> str:
    """One line for a human: identifiers and enums only."""
    bits = [sig["ts"][11:19], sig.get("provider", "?"), sig.get("model") or "?",
            str(sig.get("kind", "?")).upper()]
    if sig.get("category"):
        bits.append(sig["category"])
    if sig.get("reason") and sig.get("reason") != sig.get("kind"):
        bits.append(f"({sig['reason']})")
    if sig.get("mid_stream") is not None and sig.get("kind") in ("refusal", "filtered"):
        bits.append("mid-stream" if sig["mid_stream"] else "before output")
    if sig.get("request_id"):
        bits.append(f"req={sig['request_id']}")
    if sig.get("agent"):
        bits.append(f"agent={sig['agent']}")
    if sig.get("prompt"):
        bits.append(f"prompt=sha256:{sig['prompt']['sha256_12']} {sig['prompt']['chars']}c")
    return "  ".join(bits)


class _TooLarge(Exception):
    pass


class _FinalResponse(http.client.HTTPResponse):
    """An upstream response with the informational ones before it (102, 103 Early Hints)
    read past. http.client skips only 100 Continue itself: a 103 was relayed as if it were
    the answer, with a body that never came, while the real answer was dropped."""

    def _read_status(self):
        while True:
            version, status, reason = super()._read_status()
            if not 100 < status < 200 or status == 101:
                return version, status, reason
            for _ in range(100):                 # that response's headers, then a blank line
                line = self.fp.readline(65537)
                if len(line) > 65536:
                    raise http.client.LineTooLong("header line")
                if line in (b"\r\n", b"\n", b""):
                    break
            else:
                raise http.client.HTTPException("too many headers")


class ProxyServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, routes: dict, sink, timeout_s: float = 900,
                 ssl_context: ssl.SSLContext | None = None, max_connections: int = MAX_CONNECTIONS):
        host = addr[0]
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__(addr, Handler)
        self.routes, self.sink, self.timeout_s = routes, sink, timeout_s
        self.ssl_context = ssl_context or ssl.create_default_context()
        self._slots = threading.BoundedSemaphore(max_connections)

    def process_request(self, request, client_address):
        # One thread per connection, up to a bound: past it, a plain 503 now beats a
        # thread per stuck client forever.
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n"
                                b"Connection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        # One line, never a traceback: what a traceback shows can include a request's path.
        print(f"refusectomy proxy: a connection failed ({sys.exc_info()[0].__name__})",
              file=sys.stderr, flush=True)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "refusectomy-proxy"
    timeout = IDLE_TIMEOUT_S    # an idle keep-alive connection otherwise holds its thread forever

    def log_message(self, *args) -> None:   # no access log: a path can carry a key
        pass

    def do_GET(self):
        self._answered = False
        try:
            self._relay()
        except Exception as e:
            # Whatever went wrong, the agent gets an answer -- unless one was under way, and
            # then a broken connection, never a stream that looks complete.
            self.close_connection = True
            if not self._answered:
                try:
                    self._reply(502, {"error": {"type": "refusectomy_proxy",
                                                "message": f"proxy error: {type(e).__name__}"}})
                except OSError:
                    pass

    do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = do_GET

    def _reply(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self._answered = True
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def handle_expect_100(self):
        # A client that announces its body first can be told it is too large before it
        # sends any of it -- the only way it ever sees the 413 rather than a broken pipe.
        n = (self.headers.get("Content-Length") or "").strip()
        if n.isascii() and n.isdigit() and int(n) > MAX_REQUEST:
            self.close_connection = True
            self._reply(413, {"error": {"type": "refusectomy_proxy", "message": "request body too large"}})
            return False
        return super().handle_expect_100()

    def _refuse_unread_body(self) -> None:
        """After answering a request whose body was not read, stop sending and drain a
        bounded amount, so the client reads the answer rather than a reset."""
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(2)
            left = 8 << 20
            while left > 0:
                data = self.connection.recv(min(65536, left))
                if not data:
                    break
                left -= len(data)
        except OSError:
            pass

    def _body(self) -> bytes | None:
        """The request body, framed strictly: anything ambiguous is a ValueError (400), not
        a guess -- a negative length once read until the client gave up."""
        te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
        cl = self.headers.get_all("Content-Length") or []
        if te and cl:
            raise ValueError("both Content-Length and Transfer-Encoding")
        if cl:
            vals = {v.strip() for v in ",".join(cl).split(",")}
            if len(vals) != 1:
                raise ValueError("conflicting Content-Length")
            v = vals.pop()
            if not (v.isascii() and v.isdigit()):
                raise ValueError("bad Content-Length")
            n = int(v)
            if n > MAX_REQUEST:
                raise _TooLarge()
            body = self.rfile.read(n)
            if len(body) != n:
                raise ValueError("body shorter than its Content-Length")
            return body
        if te:
            if te.split(",")[-1].strip() != "chunked":
                raise ValueError("unsupported transfer coding")
            out = bytearray()
            while True:
                line = self.rfile.readline(1024)
                size = line.split(b";")[0].strip()
                if not line.endswith(b"\n") or not size or \
                        any(c not in b"0123456789abcdefABCDEF" for c in size):
                    raise ValueError("bad chunk size")
                size = int(size, 16)
                if size == 0:
                    for _ in range(100):             # trailers, then the blank line
                        if self.rfile.readline(65537) in (b"\r\n", b"\n", b""):
                            return bytes(out)
                    raise ValueError("too many trailers")
                if len(out) + size > MAX_REQUEST:
                    raise _TooLarge()
                data = self.rfile.read(size)
                if len(data) != size or self.rfile.readline(3) not in (b"\r\n", b"\n"):
                    raise ValueError("bad chunk")
                out += data
        return None

    def _relay(self) -> None:
        t0 = time.time()
        name, _, rest = self.path.lstrip("/").partition("/")
        route = self.server.routes.get(name)
        if not route:
            # The body is not read, so the connection cannot carry another request.
            self.close_connection = True
            known = ", ".join("/" + r for r in self.server.routes)
            self._reply(404, {"error": {"type": "refusectomy_proxy",
                                        "message": f"unknown route /{name}; known: {known}"}})
            return self._refuse_unread_body()
        provider, base = route
        up = urllib.parse.urlsplit(base)
        target = up.path.rstrip("/") + "/" + rest
        if not target.isascii():
            # A request line carries ASCII; raw bytes past it cannot be sent on unchanged.
            self.close_connection = True
            self._reply(400, {"error": {"type": "refusectomy_proxy",
                                        "message": "request path is not ASCII"}})
            return self._refuse_unread_body()
        try:
            body = self._body()
        except _TooLarge:
            self.close_connection = True
            self._reply(413, {"error": {"type": "refusectomy_proxy",
                                        "message": "request body too large"}})
            return self._refuse_unread_body()
        except (ValueError, OSError):
            # Malformed framing must get an answer, not a dead thread and a client timeout.
            self.close_connection = True
            return self._reply(400, {"error": {"type": "refusectomy_proxy",
                                               "message": "malformed request body framing"}})
        headers: dict = {}
        names: dict = {}
        for k, v in self.headers.items():          # a repeated header is joined, not dropped
            if k.lower() in HOP:
                continue
            if k.lower() in names:
                headers[names[k.lower()]] += ", " + v
            else:
                names[k.lower()] = k
                headers[k] = v
        headers["Host"] = up.netloc
        headers["Accept-Encoding"] = "identity"   # read the stream as it is, not compressed
        conn = None
        try:
            if up.scheme == "https":
                conn = http.client.HTTPSConnection(up.hostname, up.port, timeout=self.server.timeout_s,
                                                   context=self.server.ssl_context)
            else:
                conn = http.client.HTTPConnection(up.hostname, up.port, timeout=self.server.timeout_s)
            conn.response_class = _FinalResponse
            conn.request(self.command, target, body=body, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            if conn is not None:
                conn.close()
            self._emit(provider, name, rest, 502, Outcome(provider, "error", type(e).__name__),
                       None, body, t0)
            return self._reply(502, {"error": {"type": "refusectomy_proxy",
                                               "message": f"upstream unreachable: {type(e).__name__}"}})
        reader = ResponseReader(provider, resp.getheader("Content-Type", ""),
                                resp.getheader("Content-Encoding", ""))
        has_body = self.command != "HEAD" and resp.status not in (204, 304) and resp.status >= 200
        # HTTP/1.0 has no chunked framing: there the body ends where the connection does.
        chunked = has_body and self.request_version != "HTTP/1.0"
        try:
            try:
                self._answered = True
                self.send_response_only(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                elif has_body:
                    self.close_connection = True
                    self.send_header("Connection", "close")
                elif self.command == "HEAD" or resp.status == 304:
                    # The length the body would have had, as the upstream gave it.
                    length = resp.getheader("Content-Length")
                    if length is not None:
                        self.send_header("Content-Length", length)
                elif resp.status != 204:          # a 204 carries no length at all
                    self.send_header("Content-Length", "0")
                self.end_headers()
            except OSError:
                has_body, self.close_connection = False, True      # the client already left
                reader.outcome.finish("client_closed")
            feeding = True
            while has_body:
                try:
                    data = resp.read1(65536)
                except (OSError, http.client.HTTPException) as e:
                    # The upstream failed mid-response. The client gets no terminating chunk,
                    # so it sees a broken stream rather than a short one that looks complete.
                    reader.outcome.mark("error", f"upstream_{type(e).__name__}")
                    self.close_connection = True
                    break
                if data and feeding:
                    try:
                        reader.feed(data)
                    except Exception:            # the reader is observation; never the relay
                        feeding = False
                        reader.outcome.mark("unknown", "reader_error")
                if not data and resp.length:
                    # End of body with bytes still owed: read1() returns b"" here instead of
                    # raising, and forwarding the end would pass a cut-off body off as whole.
                    reader.outcome.mark("error", "upstream_IncompleteRead")
                    self.close_connection = True
                    break
                try:
                    if chunked:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if data else b"0\r\n\r\n")
                    elif data:
                        self.wfile.write(data)
                    self.wfile.flush()
                except OSError:
                    self.close_connection = True          # the client left; record what was seen
                    reader.outcome.finish("client_closed")
                    break
                if not data:
                    break
        finally:
            conn.close()
        try:
            out = reader.close()
        except Exception:
            out = reader.outcome
            out.mark("unknown", "reader_error")
        if resp.status >= 400 and out.kind in ("ok", "unknown"):
            out.kind, out.reason = "error", f"http_{resp.status}"
        rid = resp.getheader("request-id") or resp.getheader("x-request-id")
        self._emit(provider, name, rest, resp.status, out, rid, body, t0)

    def _emit(self, *a) -> None:
        try:                                      # a signal that cannot be built costs itself only
            self._signal(*a)
        except Exception:
            pass

    def _signal(self, provider, name, rest, status, out: Outcome, rid, body, t0) -> None:
        ua = (self.headers.get("User-Agent") or "").split(" ")[0][:80]
        sig = {"ts": _now(), "source": "proxy", "provider": provider,
               "route": f"/{name}/{rest.split('?')[0]}", "method": self.command,
               "status": status, **out.as_dict(), "request_id": rid,
               "ms": int(1000 * (time.time() - t0)), "agent": ua or None,
               "session": self.headers.get("X-Claude-Code-Session-Id") or None}
        if out.kind in ("refusal", "filtered", "recitation") and body:
            try:
                text = last_user_text(provider, json.loads(body))
            except (ValueError, RecursionError):
                text = ""
            if text:
                from refusectomy.claude_code import fingerprint
                sha, _words, shape = fingerprint(text)
                sig["prompt"] = {"sha256_12": sha, "chars": len(text), "shape": shape}
        self.server.sink(sig)


def parse_routes(specs: list[str]) -> dict:
    routes = dict(DEFAULT_ROUTES)
    for spec in specs:
        name, sep, url = spec.partition("=")
        # Said back without any credentials it carries: an error message is printed.
        shown = re.sub(r"//[^/@]*@", "//", spec)
        provider = name.split(":")[0]
        if not sep or provider not in ("anthropic", "openai", "gemini"):
            raise SystemExit(f"--upstream wants PROVIDER=URL or PROVIDER:ROUTE=URL "
                             f"(provider anthropic|openai|gemini), got {shown!r}")
        route = name.split(":")[1] if ":" in name else provider
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("https", "http") or not u.hostname:
            raise SystemExit(f"--upstream {shown!r}: need an http(s) URL")
        if u.username is not None or u.password is not None:
            # It would travel in every Host header and print on the banner.
            raise SystemExit(f"--upstream {shown!r}: no credentials in the URL; the agent sends "
                             f"its own, in headers, and they pass through unchanged")
        try:
            u.port
        except ValueError:
            raise SystemExit(f"--upstream {shown!r}: not a valid port") from None
        if u.scheme == "http" and not _loopback(u.hostname):
            # Every request carries an API credential: only TLS may take it off this machine.
            raise SystemExit(f"--upstream {shown!r}: plain http only to this machine; use https")
        routes[route] = (provider, url.rstrip("/"))
    return routes


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="refusectomy proxy", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1", help="loopback only (127.0.0.1, ::1, localhost)")
    ap.add_argument("--upstream", action="append", default=[], metavar="PROVIDER[:ROUTE]=URL",
                    help="override or add an upstream, e.g. anthropic=https://gateway.example "
                         "or openai:azure=https://x.openai.azure.com")
    ap.add_argument("--log", help="signal log path (default: signals.jsonl in the state dir)")
    ap.add_argument("--notify", action="store_true", help="desktop notification per refusal")
    ap.add_argument("--all", action="store_true", help="print every response, not only the noteworthy")
    a = ap.parse_args(argv)
    if a.host not in LOOPBACK:
        print("refusectomy proxy listens on loopback only: every request through it carries "
              "an API credential.", file=sys.stderr)
        return 2
    routes = parse_routes(a.upstream)
    path = a.log or signals_path()

    def show(sig: dict) -> None:
        if a.all or sig.get("kind") in NOTEWORTHY:
            line = describe(sig)
            print(line, file=sys.stderr, flush=True)
            if a.notify and sig.get("kind") in ("refusal", "filtered"):
                notify("refusectomy", line)

    try:
        srv = ProxyServer((a.host, a.port), routes, SignalLog(path, show))
    except OSError as e:
        print(f"refusectomy proxy: cannot start on {a.host}:{a.port}: {e.strerror or e}",
              file=sys.stderr)
        return 2
    base = f"http://{'[' + a.host + ']' if ':' in a.host else a.host}:{srv.server_address[1]}"
    print(f"refusectomy proxy on {base} -- observe-only; signals -> {path}", file=sys.stderr)
    for route, (provider, url) in routes.items():
        hint = {"anthropic": "ANTHROPIC_BASE_URL=", "openai": "OPENAI_BASE_URL="}.get(provider, "base URL ")
        suffix = "/v1" if provider == "openai" and urllib.parse.urlsplit(url).path in ("", "/") else ""
        print(f"  {route:<10} -> {url:<44} {hint}{base}/{route}{suffix}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0

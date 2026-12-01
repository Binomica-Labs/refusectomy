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
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone

from refusectomy.providers import ResponseReader, Outcome, last_user_text

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailer", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
       "accept-encoding"}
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
    """Thread-safe JSONL sink plus an optional per-signal callback (printing, notifying)."""

    def __init__(self, path: str | None, on_signal=None):
        self.path, self.on_signal, self._lock = path, on_signal, threading.Lock()
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, sig: dict) -> None:
        with self._lock:
            if self.path:
                with open(self.path, "a") as fh:
                    fh.write(json.dumps(sig) + "\n")
            if self.on_signal:
                self.on_signal(sig)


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


def notify(title: str, line: str) -> None:
    """Best-effort desktop notification; never blocks, never raises."""
    try:
        if shutil.which("notify-send"):
            subprocess.Popen(["notify-send", title, line], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        elif sys.platform == "darwin" and shutil.which("osascript"):
            subprocess.Popen(["osascript", "-e", f"display notification {json.dumps(line)} "
                                                 f"with title {json.dumps(title)}"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


class ProxyServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, routes: dict, sink, timeout_s: float = 900,
                 ssl_context: ssl.SSLContext | None = None):
        host = addr[0]
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__(addr, Handler)
        self.routes, self.sink, self.timeout_s = routes, sink, timeout_s
        self.ssl_context = ssl_context or ssl.create_default_context()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "refusectomy-proxy"

    def log_message(self, *args) -> None:   # no access log: a path can carry a key
        pass

    def do_GET(self):
        self._relay()

    do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = do_GET

    def _reply(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _body(self) -> bytes | None:
        n = self.headers.get("Content-Length")
        if n is not None:
            return self.rfile.read(int(n))
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = bytearray()
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    return bytes(out)
                out += self.rfile.read(size)
                self.rfile.readline()
        return None

    def _relay(self) -> None:
        t0 = time.time()
        name, _, rest = self.path.lstrip("/").partition("/")
        route = self.server.routes.get(name)
        if not route:
            known = ", ".join("/" + r for r in self.server.routes)
            return self._reply(404, {"error": {"type": "refusectomy_proxy",
                                               "message": f"unknown route /{name}; known: {known}"}})
        provider, base = route
        up = urllib.parse.urlsplit(base)
        target = up.path.rstrip("/") + "/" + rest
        try:
            body = self._body()
        except (ValueError, OSError):
            # Malformed framing must get an answer, not a dead thread and a client timeout.
            self.close_connection = True
            return self._reply(400, {"error": {"type": "refusectomy_proxy",
                                               "message": "malformed request body framing"}})
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers["Host"] = up.netloc
        headers["Accept-Encoding"] = "identity"   # read the stream as it is, not compressed
        try:
            if up.scheme == "https":
                conn = http.client.HTTPSConnection(up.hostname, up.port, timeout=self.server.timeout_s,
                                                   context=self.server.ssl_context)
            else:
                conn = http.client.HTTPConnection(up.hostname, up.port, timeout=self.server.timeout_s)
            conn.request(self.command, target, body=body, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            self._emit(provider, name, rest, 502, Outcome(provider, "error", type(e).__name__),
                       None, body, t0)
            return self._reply(502, {"error": {"type": "refusectomy_proxy",
                                               "message": f"upstream unreachable: {type(e).__name__}"}})
        reader = ResponseReader(provider, resp.getheader("Content-Type", ""))
        self.send_response_only(resp.status, resp.reason)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        has_body = self.command != "HEAD" and resp.status not in (204, 304) and resp.status >= 200
        if has_body:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", "0")
        self.end_headers()
        try:
            while has_body:
                data = resp.read1(65536)
                if not data:
                    break
                reader.feed(data)
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            if has_body:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True    # the client left; still record what was seen
        finally:
            conn.close()
        out = reader.close()
        if resp.status >= 400 and out.kind == "ok":
            out.kind, out.reason = "error", f"http_{resp.status}"
        rid = resp.getheader("request-id") or resp.getheader("x-request-id")
        self._emit(provider, name, rest, resp.status, out, rid, body, t0)

    def _emit(self, provider, name, rest, status, out: Outcome, rid, body, t0) -> None:
        ua = (self.headers.get("User-Agent") or "").split(" ")[0][:80]
        sig = {"ts": _now(), "source": "proxy", "provider": provider,
               "route": f"/{name}/{rest.split('?')[0]}", "method": self.command,
               "status": status, **out.as_dict(), "request_id": rid,
               "ms": int(1000 * (time.time() - t0)), "agent": ua or None,
               "session": self.headers.get("X-Claude-Code-Session-Id") or None}
        if out.kind in ("refusal", "filtered", "recitation") and body:
            try:
                text = last_user_text(provider, json.loads(body))
            except ValueError:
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
        provider = name.split(":")[0]
        if not sep or provider not in ("anthropic", "openai", "gemini"):
            raise SystemExit(f"--upstream wants PROVIDER=URL or PROVIDER:ROUTE=URL "
                             f"(provider anthropic|openai|gemini), got {spec!r}")
        route = name.split(":")[1] if ":" in name else provider
        if urllib.parse.urlsplit(url).scheme not in ("https", "http"):
            raise SystemExit(f"--upstream {spec!r}: need an http(s) URL")
        routes[route] = (provider, url.rstrip("/"))
    return routes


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

    srv = ProxyServer((a.host, a.port), routes, SignalLog(path, show))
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

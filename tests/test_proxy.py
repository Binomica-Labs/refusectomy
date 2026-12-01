"""The proxy, end to end against a fake upstream on loopback."""
import http.client
import http.server
import json
import os
import socket
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from refusectomy import proxy  # noqa: E402
from tests.test_providers import ANTHROPIC_MIDSTREAM  # noqa: E402

DELAY = 0.6
GEMINI_SAFETY = json.dumps({"candidates": [{"finishReason": "SAFETY"}]}).encode()
CANNED = {
    "/v1/messages": (200, "text/event-stream", [ANTHROPIC_MIDSTREAM[:40], ANTHROPIC_MIDSTREAM[40:]],
                     {"request-id": "req_123"}),
    "/v1/chat/completions": (200, "application/json",
                             [json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()],
                             {"x-request-id": "oa_1"}),
    "/v1beta/models/g:generateContent": (200, "application/json", [GEMINI_SAFETY], {}),
}


class Upstream(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = self.headers.get("Content-Length")
        body = self.rfile.read(int(n)) if n else b""
        Upstream.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                              "body": body})
        status, ctype, parts, hdrs = CANNED[self.path.split("?")[0]]
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        for k, v in hdrs.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(sum(len(p) for p in parts)))
        self.end_headers()
        for i, p in enumerate(parts):
            if i:
                time.sleep(DELAY)
            self.wfile.write(p)
            self.wfile.flush()


def serve(srv):
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class Proxy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = serve(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream))
        base = f"http://127.0.0.1:{cls.up.server_address[1]}"
        dead = socket.socket(); dead.bind(("127.0.0.1", 0)); port = dead.getsockname()[1]; dead.close()
        cls.signals = []
        routes = {"anthropic": ("anthropic", base), "openai": ("openai", base), "gemini": ("gemini", base),
                  "dead": ("anthropic", f"http://127.0.0.1:{port}")}
        cls.px = serve(proxy.ProxyServer(("127.0.0.1", 0), routes, cls.signals.append, timeout_s=10))
        cls.port = cls.px.server_address[1]

    @classmethod
    def tearDownClass(cls):
        for s in (cls.px, cls.up):
            s.shutdown()
            s.server_close()

    def call(self, path, body, headers=None, first_only=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", path, body=body, headers=headers or {})
        r = c.getresponse()
        t0 = time.time()
        first = r.read1(65536)
        t_first = time.time() - t0
        rest = r.read()
        c.close()
        return r.status, dict(r.getheaders()), first + rest, t_first

    def test_relays_a_refusal_byte_for_byte_streams_it_and_records_only_metadata(self):
        n = len(self.signals)
        body = json.dumps({"messages": [{"role": "user", "content": "please refactor the parser for me"}]})
        status, hdrs, got, t_first = self.call("/anthropic/v1/messages", body,
                                               {"x-api-key": "sk-SECRET", "Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(got, ANTHROPIC_MIDSTREAM)                 # unchanged
        self.assertLess(t_first, DELAY / 2)                       # streamed, not buffered
        seen = Upstream.seen[-1]
        self.assertEqual(seen["path"], "/v1/messages")
        self.assertEqual(seen["headers"]["x-api-key"], "sk-SECRET")  # forwarded unchanged
        self.assertEqual(seen["body"], body.encode())
        self.assertEqual(seen["headers"]["host"], f"127.0.0.1:{self.up.server_address[1]}")
        time.sleep(0.05)
        sig = self.signals[n]
        self.assertEqual((sig["kind"], sig["category"], sig["mid_stream"], sig["request_id"], sig["route"]),
                         ("refusal", "bio", True, "req_123", "/anthropic/v1/messages"))
        self.assertIn("sha256_12", sig["prompt"])
        flat = json.dumps(sig)
        self.assertNotIn("SECRET", flat)
        self.assertNotIn("refactor", flat)

    def test_never_records_the_query_string(self):
        n = len(self.signals)
        status, _, got, _ = self.call("/gemini/v1beta/models/g:generateContent?key=AIzaSECRET", "{}")
        self.assertEqual((status, got), (200, GEMINI_SAFETY))
        self.assertIn("key=AIzaSECRET", Upstream.seen[-1]["path"])
        time.sleep(0.05)
        self.assertEqual(self.signals[n]["kind"], "filtered")
        self.assertNotIn("SECRET", json.dumps(self.signals[n]))

    def test_ok_response_and_request_id_header(self):
        n = len(self.signals)
        status, _, _, _ = self.call("/openai/v1/chat/completions", "{}")
        time.sleep(0.05)
        self.assertEqual((status, self.signals[n]["kind"], self.signals[n]["request_id"]), (200, "ok", "oa_1"))

    def test_chunked_request_body_arrives_intact(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", "/openai/v1/chat/completions", body=iter([b'{"a":', b' 1}']),
                  headers={"Transfer-Encoding": "chunked"}, encode_chunked=True)
        c.getresponse().read()
        c.close()
        self.assertEqual(Upstream.seen[-1]["body"], b'{"a": 1}')

    def test_malformed_framing_gets_an_answer_not_a_hang(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        s.sendall(b"POST /openai/v1/x HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n")
        self.assertIn(b" 400 ", s.recv(4096))
        s.close()

    def test_unknown_route_and_dead_upstream(self):
        status, _, got, _ = self.call("/nowhere/v1/x", "{}")
        self.assertEqual(status, 404)
        self.assertIn("unknown route", json.loads(got)["error"]["message"])
        n = len(self.signals)
        status, _, _, _ = self.call("/dead/v1/messages", "{}")
        self.assertEqual(status, 502)
        self.assertEqual(self.signals[n]["kind"], "error")

    def test_refuses_to_listen_beyond_loopback(self):
        self.assertEqual(proxy.main(["--host", "0.0.0.0", "--port", "0"]), 2)


if __name__ == "__main__":
    unittest.main()

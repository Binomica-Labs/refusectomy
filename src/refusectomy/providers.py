"""How each model API says "declined", read from the wire.

Each provider marks it differently, so each gets a small interpreter; everything above
this module is provider-neutral.

  anthropic  stop_reason "refusal" (stop_details.category names the classifier) in the
             message, or in the streamed message_delta; an "error" event otherwise
  openai     Chat Completions: finish_reason "content_filter", or a "refusal" on the
             message / delta. Responses: an output item of type "refusal", or status
             "incomplete" with incomplete_details.reason "content_filter"
  gemini     candidates[].finishReason SAFETY / PROHIBITED_CONTENT / BLOCKLIST / SPII /
             IMAGE_SAFETY, or promptFeedback.blockReason; RECITATION is reported apart

`ResponseReader` takes a response's bytes as they arrive -- server-sent events parsed
incrementally, or a JSON body buffered up to a cap -- and keeps an `Outcome`: enums and
identifiers only. Text never leaves the reader; the caller digests what it needs. Its
memory is bounded: one event, or one capped body, at a time.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

KINDS = ("ok", "unknown", "error", "recitation", "filtered", "refusal")
RANK = {k: i for i, k in enumerate(KINDS)}
GEMINI_BLOCKS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY",
                 "IMAGE_PROHIBITED_CONTENT"}
GEMINI_RECITATION = {"RECITATION", "IMAGE_RECITATION"}
# Server-sent events end a line at CRLF, LF or CR -- and nowhere else. str.splitlines() also
# splits at U+2028, U+0085 and friends, which JSON carries unescaped inside strings, so it
# cut events apart and dropped them.
_EOL = re.compile(rb"\r\n|\r|\n")
# OpenAI's codes for a request or output its usage policies blocked.
OPENAI_POLICY = {"content_filter", "content_policy_violation", "image_content_policy_violation",
                 "moderation_blocked"}


def _short(v) -> str | None:
    """A field a signal may carry: a short string, as every real API's enums and ids are.
    Anything else (a list where a string belongs, a dict, a page of text) becomes nothing,
    so it can never break whatever prints, keys or hashes a signal."""
    return v if isinstance(v, str) and 0 < len(v) <= 200 else None


@dataclass
class Outcome:
    provider: str
    kind: str = "ok"            # ok | unknown | error | recitation | filtered | refusal
    reason: str | None = None   # the provider's own enum: stop / finish / block reason
    category: str | None = None # classifier category, where the provider names one
    model: str | None = None
    response_id: str | None = None
    mid_stream: bool | None = None   # had output begun when it was declined?
    output_started: bool = False

    def mark(self, kind: str, reason: str | None = None, category: str | None = None) -> None:
        """Record a finding; the most severe one seen in a response wins."""
        if RANK[kind] > RANK[self.kind]:
            self.kind, self.reason = kind, reason
            self.category = category or self.category
            self.mid_stream = self.output_started

    def finish(self, reason: str | None) -> None:
        if reason and self.kind == "ok":
            self.reason = str(reason)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("output_started")
        for k in ("reason", "category", "model", "response_id"):
            d[k] = _short(d[k])
        return d


def _anthropic_stop(o: Outcome, stop, details) -> None:
    if stop == "refusal":
        cat = details.get("category") if isinstance(details, dict) else None
        o.mark("refusal", "refusal", cat)
    else:
        o.finish(stop)


def _anthropic(o: Outcome, ev: dict) -> None:
    t = ev.get("type")
    if t == "message_start":
        m = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        o.model, o.response_id = m.get("model") or o.model, m.get("id") or o.response_id
    elif t in ("content_block_start", "content_block_delta"):
        o.output_started = True
    elif t == "message_delta":
        d = ev.get("delta") if isinstance(ev.get("delta"), dict) else {}
        _anthropic_stop(o, d.get("stop_reason"), d.get("stop_details"))
    elif t == "message":
        o.model, o.response_id = ev.get("model") or o.model, ev.get("id") or o.response_id
        o.output_started = bool(ev.get("content"))
        _anthropic_stop(o, ev.get("stop_reason"), ev.get("stop_details"))
    elif t == "error":
        err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
        o.mark("error", str(err.get("type") or "error"))


def _openai(o: Outcome, ev: dict) -> None:
    o.model = ev.get("model") if isinstance(ev.get("model"), str) else o.model
    if isinstance(ev.get("id"), str):
        o.response_id = ev["id"]
    for ch in ev.get("choices") or []:                      # Chat Completions
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message") or ch.get("delta") or {}
        if isinstance(msg, dict):
            if msg.get("content") or msg.get("tool_calls"):
                o.output_started = True
            if msg.get("refusal"):
                o.mark("refusal", "refusal")
        fr = ch.get("finish_reason")
        if fr == "content_filter":
            o.mark("filtered", fr)
        else:
            o.finish(fr)
    t = ev.get("type") if isinstance(ev.get("type"), str) else ""
    if t.startswith("response.refusal"):                    # Responses, streamed
        o.mark("refusal", "refusal")
    elif t.startswith("response.output_text") or t.startswith("response.function_call"):
        o.output_started = True
    elif t == "error":                                      # Responses, streamed: code at the top
        code = ev.get("code") or "error"
        o.mark("filtered" if code in OPENAI_POLICY else "error", str(code))
    resp = ev.get("response") if isinstance(ev.get("response"), dict) else (
        ev if ev.get("object") == "response" else None)
    if resp:                                                # Responses, body or final event
        o.model = resp.get("model") or o.model
        o.response_id = resp.get("id") or o.response_id
        for item in resp.get("output") or []:
            for c in (item.get("content") or []) if isinstance(item, dict) else []:
                if isinstance(c, dict) and c.get("type") == "output_text":
                    o.output_started = True
                elif isinstance(c, dict) and c.get("type") == "refusal":
                    o.mark("refusal", "refusal")
        inc = resp.get("incomplete_details") if isinstance(resp.get("incomplete_details"), dict) else {}
        if resp.get("status") == "incomplete" and inc.get("reason") == "content_filter":
            o.mark("filtered", "content_filter")
        elif resp.get("status") == "failed":                # what failed is in response.error
            err = resp.get("error") if isinstance(resp.get("error"), dict) else {}
            code = err.get("code") or err.get("type") or "failed"
            o.mark("filtered" if code in OPENAI_POLICY else "error", str(code))
        else:
            o.finish(resp.get("status"))
    err = ev.get("error")
    if isinstance(err, dict):
        code = err.get("code") or err.get("type") or "error"
        o.mark("filtered" if code in OPENAI_POLICY else "error", str(code))


def _gemini(o: Outcome, ev: dict) -> None:
    o.model = ev.get("modelVersion") or o.model
    o.response_id = ev.get("responseId") or o.response_id
    pf = ev.get("promptFeedback") if isinstance(ev.get("promptFeedback"), dict) else {}
    br = pf.get("blockReason")
    if br and br != "BLOCK_REASON_UNSPECIFIED":
        o.mark("filtered", str(br), "prompt")
    for c in ev.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        if isinstance(c.get("content"), dict) and c["content"].get("parts"):
            o.output_started = True
        fr = c.get("finishReason")
        if fr in GEMINI_BLOCKS:
            o.mark("filtered", fr)
        elif fr in GEMINI_RECITATION:
            o.mark("recitation", fr)
        else:
            o.finish(fr)
    err = ev.get("error")
    if isinstance(err, dict):
        o.mark("error", str(err.get("status") or err.get("code") or "error"))


INTERPRET = {"anthropic": _anthropic, "openai": _openai, "gemini": _gemini}


class ResponseReader:
    """Feed it a response's bytes as they arrive; `close()` returns the Outcome.

    Server-sent events are parsed per the spec, one line at a time, so memory holds one
    event at most; a JSON body is buffered up to MAX_BODY. Anything past a cap, or a body
    still compressed despite the proxy asking for none, ends as "unknown" -- never as a
    false "ok" that was not actually read.
    """

    MAX_BODY = 32 << 20
    MAX_EVENT = 16 << 20       # one event's data; the largest real ones carry a whole response

    def __init__(self, provider: str, content_type: str = "", content_encoding: str = ""):
        if provider not in INTERPRET:
            raise ValueError(f"unknown provider {provider!r}")
        self.outcome = Outcome(provider)
        self.sse = "event-stream" in (content_type or "").lower()
        enc = (content_encoding or "").strip().lower()
        self._encoded = enc not in ("", "identity")
        self._buf = bytearray()
        self._data: list[bytes] = []       # data lines of the event being assembled
        self._size = 0
        self._skip_line = False            # inside a line longer than MAX_EVENT
        self._overflow = False
        self._odd = False                  # an event that parsed but could not be interpreted
        self._unread = False               # a body that parsed as nothing at all

    def feed(self, chunk: bytes) -> None:
        if self._encoded:
            return
        if not self.sse:
            if not self._overflow:
                self._buf += chunk
                if len(self._buf) > self.MAX_BODY:
                    self._overflow, self._buf = True, bytearray()
            return
        buf = self._buf
        # What is pending was scanned already and held no line end -- unless it ends in a
        # CR, which the next byte may make a CRLF. Rescanning all of it on every chunk was
        # quadratic in a long line: 28 s for one 16 MB event arriving in 16 KB pieces.
        resume = max(len(buf) - 1, 0)
        buf += chunk
        start = 0
        for m in _EOL.finditer(buf, resume):
            if m.group() == b"\r" and m.end() == len(buf):
                break                      # maybe the first half of a CRLF split across chunks
            self._line(buf, start, m.start())
            start = m.end()
        del buf[:start]
        if len(buf) > self.MAX_EVENT:      # a line with no end in sight: drop it, not memory
            buf.clear()
            self._skip_line = self._overflow = True

    def _line(self, buf: bytearray, a: int, b: int) -> None:
        if self._skip_line:
            self._skip_line = False        # this ends the oversized line
            return
        if a == b:
            self._dispatch()
            return
        if buf[a:a + 1] == b":":
            return                         # a comment
        line = bytes(buf[a:b])
        field, sep, value = line.partition(b":")
        if field != b"data":
            return                         # event / id / retry: the payload says it all
        if sep and value[:1] == b" ":
            value = value[1:]
        self._size += len(value) + 1
        if self._size > self.MAX_EVENT:
            self._overflow = True
            self._data, self._size = [], 0
            return
        self._data.append(value)

    def _dispatch(self) -> None:
        if not self._data:
            return
        payload = b"\n".join(self._data).strip()
        self._data, self._size = [], 0
        if payload and payload != b"[DONE]":
            self._interpret(payload)

    def _interpret(self, payload: bytes) -> bool:
        """One JSON payload into the outcome; False when it is not JSON. JSON of a shape no
        interpreter expected ("choices": 5, a list where a string belongs, nesting deep
        enough to recurse out) is skipped, and remembered -- the outcome then ends as
        "unknown" rather than "ok", and the response is never cut short over it."""
        try:
            ev = json.loads(payload.decode("utf-8", "replace"))
        except (ValueError, RecursionError):
            return False
        try:
            self._json(ev)
        except Exception:
            self._odd = True
        return True

    def _body(self, body: bytes) -> None:
        """A whole non-streamed body: one JSON value -- or, served under another content
        type, event-stream lines or one JSON value per line. Anything else was not read,
        so it can never end as "ok"."""
        if self._interpret(body):
            return
        if body.lstrip()[:6].startswith((b"data:", b"event:", b":")):
            self.sse, self._buf = True, bytearray()
            self.feed(body)
            self._finish_sse()
            return
        lines = [x for x in body.splitlines() if x.strip()]
        if not lines or not all([self._interpret(x) for x in lines]):
            self._unread = True

    def _finish_sse(self) -> None:
        if self._buf:                      # a last line with no line ending
            self._line(self._buf, 0, len(self._buf) - (1 if self._buf.endswith(b"\r") else 0))
        self._dispatch()                   # lenient: a stream cut before its final blank line

    def close(self) -> Outcome:
        if self._encoded:
            if self.outcome.kind == "ok":
                self.outcome.kind, self.outcome.reason = "unknown", "content_encoding"
            return self.outcome
        if self.sse:
            self._finish_sse()
        elif self._buf and not self._overflow:
            self._body(bytes(self._buf))
        if self._odd and self.outcome.kind == "ok":
            self.outcome.kind, self.outcome.reason = "unknown", "unreadable_event"
        if self._unread and self.outcome.kind == "ok":
            self.outcome.kind, self.outcome.reason = "unknown", "unparsed_body"
        if self._overflow and self.outcome.kind == "ok":
            self.outcome.kind = "unknown"
        self._buf = bytearray()
        return self.outcome

    def _json(self, ev) -> None:
        if isinstance(ev, list):          # Gemini's non-SSE stream is a JSON array
            for x in ev:
                self._json(x)
        elif isinstance(ev, dict):
            INTERPRET[self.outcome.provider](self.outcome, ev)


def _texts(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(b.get("text", "")) for b in content
                        if isinstance(b, dict) and b.get("type") in (None, "text", "input_text")
                        and isinstance(b.get("text"), str))
    return ""


def last_user_text(provider: str, body: dict) -> str:
    """The text of the last user message in a request body, to be digested -- never kept."""
    if not isinstance(body, dict):
        return ""
    if provider == "gemini":
        for c in reversed(body.get("contents") or []):
            if isinstance(c, dict) and c.get("role", "user") == "user":
                return " ".join(p.get("text", "") for p in c.get("parts") or []
                                if isinstance(p, dict) and isinstance(p.get("text"), str))
        return ""
    if provider == "openai" and "input" in body and "messages" not in body:
        inp = body.get("input")
        if isinstance(inp, str):
            return inp
        for m in reversed(inp if isinstance(inp, list) else []):
            if isinstance(m, dict) and m.get("role") == "user":
                return _texts(m.get("content"))
        return ""
    for m in reversed(body.get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return _texts(m.get("content"))
    return ""

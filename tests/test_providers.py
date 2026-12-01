"""Wire-format interpreters: each provider's way of saying "declined"."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from refusectomy.providers import ResponseReader, last_user_text  # noqa: E402


def sse(*events, crlf=False):
    nl = "\r\n" if crlf else "\n"
    out = ""
    for name, data in events:
        out += (f"event: {name}{nl}" if name else "") + f"data: {data if isinstance(data, str) else json.dumps(data)}{nl}{nl}"
    return out.encode()


def read(provider, raw, ctype, step=None):
    r = ResponseReader(provider, ctype)
    for i in range(0, len(raw), step or len(raw) or 1):
        r.feed(raw[i:i + (step or len(raw) or 1)])
    return r.close()


ANTHROPIC_MIDSTREAM = sse(
    ("message_start", {"type": "message_start", "message": {"id": "msg_1", "model": "m-x"}}),
    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "..."}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "refusal",
                       "stop_details": {"type": "refusal", "category": "bio", "explanation": None}}}),
    ("message_stop", {"type": "message_stop"}))


class Anthropic(unittest.TestCase):
    def test_streamed_refusal_mid_stream_at_any_chunking(self):
        for step in (1, 7, 64, None):
            o = read("anthropic", ANTHROPIC_MIDSTREAM, "text/event-stream", step)
            self.assertEqual((o.kind, o.category, o.mid_stream, o.model, o.response_id),
                             ("refusal", "bio", True, "m-x", "msg_1"), step)

    def test_streamed_refusal_before_output_and_crlf(self):
        raw = sse(("message_start", {"type": "message_start", "message": {"id": "msg_2", "model": "m"}}),
                  ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "refusal"}}), crlf=True)
        o = read("anthropic", raw, "text/event-stream; charset=utf-8", 5)
        self.assertEqual((o.kind, o.mid_stream, o.category), ("refusal", False, None))

    def test_json_bodies(self):
        ok = json.dumps({"type": "message", "id": "m", "model": "x", "content": [{"type": "text", "text": "hi"}],
                         "stop_reason": "end_turn"}).encode()
        self.assertEqual((read("anthropic", ok, "application/json").kind,
                          read("anthropic", ok, "application/json").reason), ("ok", "end_turn"))
        ref = json.dumps({"type": "message", "content": [], "stop_reason": "refusal",
                          "stop_details": {"category": "cyber"}}).encode()
        o = read("anthropic", ref, "application/json")
        self.assertEqual((o.kind, o.category, o.mid_stream), ("refusal", "cyber", False))

    def test_error_event_and_malformed_data(self):
        raw = sse(("error", {"type": "error", "error": {"type": "overloaded_error"}}), (None, "{not json"))
        o = read("anthropic", raw, "text/event-stream")
        self.assertEqual((o.kind, o.reason), ("error", "overloaded_error"))


class OpenAI(unittest.TestCase):
    def test_chat_completions(self):
        body = {"id": "c1", "model": "g", "choices": [{"message": {"content": None, "refusal": "no"}, "finish_reason": "stop"}]}
        self.assertEqual(read("openai", json.dumps(body).encode(), "application/json").kind, "refusal")
        body = {"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]}
        o = read("openai", json.dumps(body).encode(), "application/json")
        self.assertEqual((o.kind, o.reason), ("filtered", "content_filter"))

    def test_chat_stream_filtered_after_output(self):
        raw = sse((None, {"choices": [{"delta": {"content": "Hel"}}]}),
                  (None, {"choices": [{"delta": {}, "finish_reason": "content_filter"}]}), (None, "[DONE]"))
        o = read("openai", raw, "text/event-stream", 3)
        self.assertEqual((o.kind, o.mid_stream), ("filtered", True))

    def test_responses_api(self):
        body = {"object": "response", "id": "r1", "model": "g", "status": "completed",
                "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}
        self.assertEqual(read("openai", json.dumps(body).encode(), "application/json").kind, "refusal")
        body = {"object": "response", "status": "incomplete", "incomplete_details": {"reason": "content_filter"}}
        self.assertEqual(read("openai", json.dumps(body).encode(), "application/json").kind, "filtered")
        raw = sse(("response.refusal.delta", {"type": "response.refusal.delta", "delta": "no"}))
        self.assertEqual(read("openai", raw, "text/event-stream").kind, "refusal")


class Gemini(unittest.TestCase):
    def test_finish_and_block_reasons(self):
        def k(obj):
            o = read("gemini", json.dumps(obj).encode(), "application/json")
            return o.kind, o.reason, o.category
        self.assertEqual(k({"candidates": [{"finishReason": "SAFETY"}]}), ("filtered", "SAFETY", None))
        self.assertEqual(k({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}),
                         ("filtered", "PROHIBITED_CONTENT", "prompt"))
        self.assertEqual(k({"candidates": [{"finishReason": "RECITATION"}]})[0], "recitation")
        self.assertEqual(k({"candidates": [{"content": {"parts": [{"text": "x"}]}, "finishReason": "STOP"}]}),
                         ("ok", "STOP", None))

    def test_json_array_stream_and_sse(self):
        arr = [{"candidates": [{"content": {"parts": [{"text": "a"}]}}]}, {"candidates": [{"finishReason": "BLOCKLIST"}]}]
        o = read("gemini", json.dumps(arr).encode(), "application/json")
        self.assertEqual((o.kind, o.mid_stream), ("filtered", True))
        o = read("gemini", sse((None, arr[0]), (None, arr[1])), "text/event-stream", 2)
        self.assertEqual(o.kind, "filtered")


class LastUserText(unittest.TestCase):
    def test_each_request_shape(self):
        self.assertEqual(last_user_text("anthropic", {"messages": [
            {"role": "user", "content": "first"}, {"role": "assistant", "content": "x"},
            {"role": "user", "content": [{"type": "tool_result"}, {"type": "text", "text": "go"}]}]}), "go")
        self.assertEqual(last_user_text("openai", {"messages": [{"role": "user", "content": "hi"}]}), "hi")
        self.assertEqual(last_user_text("openai", {"input": [{"role": "user", "content": [
            {"type": "input_text", "text": "q"}]}]}), "q")
        self.assertEqual(last_user_text("gemini", {"contents": [{"role": "user", "parts": [{"text": "a"}, {"text": "b"}]}]}), "a b")
        self.assertEqual(last_user_text("anthropic", ["not a dict"]), "")


if __name__ == "__main__":
    unittest.main()

"""Agent log readers and the live watch, on fixtures for every source."""
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import refusectomy.claude_code as rd  # noqa: E402
from refusectomy import agents, watch  # noqa: E402

SECRET = "the confidential text of a prompt that must never be printed"


def iso(minutes_ago=0):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


class Sources(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = (rd.TRANSCRIPT_ROOT, rd.REPORT_DIR)
        rd.TRANSCRIPT_ROOT = os.path.join(self.tmp, "claude", "projects")
        rd.REPORT_DIR = os.path.join(self.tmp, "state")
        self.home = os.path.join(self.tmp, "home")

    def tearDown(self):
        rd.TRANSCRIPT_ROOT, rd.REPORT_DIR = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def jsonl(self, path, records, mode="w"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, mode) as fh:
            for r in records:
                fh.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
        return path

    def fixtures(self):
        cc = os.path.join(rd.TRANSCRIPT_ROOT, "-work-proj", "s1.jsonl")
        self.jsonl(cc, [
            {"type": "user", "sessionId": "s1", "timestamp": iso(5), "message": {"content": SECRET}},
            {"type": "assistant", "sessionId": "s1", "timestamp": iso(4), "requestId": "r1",
             "requestedModel": "m-old", "message": {"stop_reason": "refusal", "content": [],
                                                    "stop_details": {"category": "bio"}}},
            {"type": "system", "subtype": "model_refusal_no_fallback", "sessionId": "s1", "timestamp": iso(4),
             "requestId": "r1", "originalModel": "m-old", "apiRefusalCategory": "bio", "content": SECRET},
            {"type": "system", "subtype": "model_refusal_fallback", "sessionId": "s1", "timestamp": iso(3),
             "requestId": "r2", "originalModel": "m-new", "fallbackModel": "m-old", "apiRefusalCategory": "bio"},
            {"type": "assistant", "sessionId": "s1", "timestamp": iso(3), "requestId": "r9",
             "requestedModel": "<synthetic>", "message": {"stop_reason": "refusal", "content": [{"type": "text"}]}}])
        self.jsonl(os.path.join(self.home, ".copilot", "session-state", "c1", "events.jsonl"), [
            {"type": "tool.execution_complete", "timestamp": iso(2), "data": {"model": "gpt-x",
             "error": {"message": SECRET, "code": "failure"}}},
            {"type": "session.error", "timestamp": iso(2), "data": {"error": {"code": "rate_limited", "message": SECRET}}}])
        ag = os.path.join(self.home, ".gemini", "antigravity-cli", "brain", "g1", ".system_generated", "logs",
                          "transcript_full.jsonl")
        self.jsonl(ag, [{"type": "ERROR_MESSAGE", "created_at": iso(1), "error": f"blocked: SAFETY. {SECRET}"},
                        {"type": "ERROR_MESSAGE", "created_at": iso(1), "error": f"HTTP 429 RESOURCE_EXHAUSTED {SECRET}"}])
        self.jsonl(os.path.join(rd.REPORT_DIR, "signals.jsonl"), [
            {"ts": iso(1), "source": "proxy", "provider": "openai", "kind": "filtered", "reason": "content_filter",
             "agent": "my-agent/1.0", "model": "g", "request_id": "x1"},
            {"ts": iso(1), "source": "proxy", "provider": "anthropic", "kind": "ok"}])
        return cc

    def watched(self, **kw):
        lines = []
        w = watch.Watcher(agents.registry(self.home), out=lines.append, **kw)
        w.discover()
        w.poll()
        return w, lines

    def test_agents_reports_each_source(self):
        self.fixtures()
        found = {a.name: len(a.files()) for a in agents.registry(self.home)}
        self.assertEqual(found, {"claude-code": 1, "copilot": 1, "antigravity": 1, "proxy": 1})

    def test_recap_reports_each_decline_once_in_time_order_and_never_text(self):
        self.fixtures()
        _, lines = self.watched(since_minutes=60)
        out = "\n".join(lines)
        self.assertNotIn("confidential", out)
        heads = [l for l in lines if not l.startswith(" ")]
        kinds = [h.split()[4] if h.split()[1] == "claude-code" else h for h in heads]
        self.assertEqual(sum("REFUSAL" in h for h in heads), 2)            # r1 once, r2; notice skipped
        self.assertIn("moved this session from m-new to m-old", out)
        self.assertTrue(any("antigravity" in h and "FILTERED" in h and "SAFETY" in h for h in heads))
        self.assertTrue(any("antigravity" in h and "RESOURCE_EXHAUSTED" in h for h in heads))
        self.assertTrue(any("copilot" in h and "rate_limited" in h for h in heads))
        self.assertFalse(any("copilot" in h and "failure" in h for h in heads))   # tool errors hidden
        self.assertTrue(any("proxy" in h and "content_filter" in h for h in heads))
        times = [h.split()[0] for h in heads]
        self.assertEqual(times, sorted(times))
        self.assertIn("1st decline in this session", out)
        self.assertIn("2nd decline in this session", out)

    def test_start_from_the_end_then_follow_new_lines_and_partial_writes(self):
        cc = self.fixtures()
        w, lines = self.watched()                    # no --since: existing history is skipped
        self.assertEqual(lines, [])
        rec = json.dumps({"type": "assistant", "sessionId": "s1", "timestamp": iso(0), "requestId": "r5",
                          "requestedModel": "m-old", "message": {"stop_reason": "refusal", "content": [{"type": "text"}]}})
        with open(cc, "a") as fh:
            fh.write(rec[:30])                       # a writer caught mid-line
        w.poll()
        self.assertEqual(lines, [])
        with open(cc, "a") as fh:
            fh.write(rec[30:] + "\n")
        w.poll()
        self.assertEqual(sum("REFUSAL" in l for l in lines), 1)

    def test_a_new_session_file_is_read_whole_and_json_mode_has_no_advice(self):
        self.fixtures()
        lines = []
        w = watch.Watcher(agents.registry(self.home), out=lines.append, as_json=True)
        w.discover()
        self.jsonl(os.path.join(rd.TRANSCRIPT_ROOT, "-work-proj", "s2.jsonl"), [
            {"type": "system", "subtype": "model_refusal_no_fallback", "sessionId": "s2", "timestamp": iso(0),
             "requestId": "q1", "originalModel": "m", "apiRefusalCategory": "cyber"}])
        w.discover()
        w.poll()
        self.assertEqual([json.loads(l)["category"] for l in lines], ["cyber"])

    def test_readers_never_turn_free_text_into_fields(self):
        sig = agents._copilot({"type": "session.error", "data": {"error": {"code": "not a code: " + SECRET}}}, "/x/c/events.jsonl")
        self.assertNotIn("confidential", json.dumps(sig))
        sig = agents._antigravity({"type": "ERROR_MESSAGE", "error": "UPPERCASE WORDS LIKE SECRETPLAN"}, "/b/brain/g/x")
        self.assertEqual(sig[0]["reason"], None)


if __name__ == "__main__":
    unittest.main()

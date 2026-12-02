"""Hardening: bounded memory, incremental reads, exact copies, strict framing, and the
turn a refusal ends.

Each test pins one property or one fixed bug, on synthetic fixtures written the way Claude
Code writes them -- compact JSON, one record per line -- because the fast paths depend on
that layout. The spaced fixtures elsewhere exercise the slow path every other layout takes.
"""
import contextlib
import glob
import http.client
import http.server
import io
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import refusectomy.claude_code as rd  # noqa: E402
from refusectomy import agents, desktop, excise, providers, proxy, watch  # noqa: E402
from tests.test_claude_code import Base, user, asst, refusal, REFUSED, ts  # noqa: E402
from tests.test_providers import read  # noqa: E402


def compact(r) -> str:
    """As JSON.stringify writes a record: no spaces, non-ASCII kept, lone surrogates escaped."""
    s = json.dumps(r, separators=(",", ":"), ensure_ascii=False)
    return re.sub("[\ud800-\udfff]", lambda m: "\\u%04x" % ord(m.group()), s)


class Compact(Base):
    def put(self, sid, records, mode="w", project=None):
        d = os.path.join(rd.TRANSCRIPT_ROOT, project or self.proj)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, sid + ".jsonl")
        with open(path, mode, encoding="utf-8") as fh:
            for r in records:
                fh.write((r if isinstance(r, str) else compact(r)) + "\n")
        return path

    def declined(self, sid="s1"):
        c = self.cwd
        return self.put(sid, [user(sid, "u1", "start", 0, c), asst(sid, "r1", 1, c),
                              user(sid, "u2", REFUSED, 2, c), asst(sid, "r2", 3, c, stop="refusal"),
                              refusal(sid, "r2", 4, "u2", c), user(sid, "u3", "continue", 5, c),
                              asst(sid, "r3", 6, c)])


# ---------------------------------------------------------------- the parser

class Parser(Compact):
    def snapshot(self):
        events, turns, _ = rd.load_events(None)
        return ([(e.request_id, e.antecedent, e.antecedent_sha, e.joined, e.category) for e in events],
                sorted((k, t.model, t.stop_reason, t.context_tokens, t.content_types) for k, t in turns.items()))

    def test_the_byte_filters_read_exactly_what_a_full_parse_reads(self):
        c = self.cwd
        recs = [user("s1", "u1", "start", 0, c), asst("s1", "r1", 1, c),
                dict(user("s1", "u2", "", 2, c), message={"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "x" * 300_000}]}),
                user("s1", "u3", REFUSED, 3, c), asst("s1", "r2", 4, c, stop="refusal"),
                refusal("s1", "r2", 5, "u3", c), asst("s1", "r3", 6, c, model="m-old")]
        self.write("s1", recs)                    # spaced: every line parsed in full
        full = self.snapshot()
        self.put("s1", recs)                      # Claude Code's layout: the filters apply
        self.assertEqual(self.snapshot(), full)
        self.assertEqual(full[0][0][1], "real user text")     # found by uuid in the second pass

    def test_a_nested_user_type_never_hides_an_assistant_record(self):
        r = {"parentUuid": None, "toolUseResult": {"type": "user"},
             **asst("s1", "r1", 1, self.cwd, stop="refusal")}
        self.put("s1", [r])
        _, turns, _ = rd.load_events(None)
        self.assertEqual([t.stop_reason for t in turns.values()], ["refusal"])

    def test_offsets_read_only_new_lines_and_wait_for_a_partial_one(self):
        path = self.put("s1", [asst("s1", "r1", 1, self.cwd)])
        off = {}
        _, turns, _ = rd.load_events(files=[path], offsets=off, antecedents=False)
        self.assertEqual((list(turns), off[path]), (["r1"], os.path.getsize(path)))
        line = compact(asst("s1", "r2", 2, self.cwd, stop="refusal"))
        with open(path, "a") as fh:
            fh.write(line[:25])                   # a writer caught mid-line
        _, turns, _ = rd.load_events(files=[path], offsets=off, antecedents=False)
        self.assertEqual(list(turns), [])
        with open(path, "a") as fh:
            fh.write(line[25:] + "\n")
        _, turns, _ = rd.load_events(files=[path], offsets=off, antecedents=False)
        self.assertEqual([t.stop_reason for t in turns.values()], ["refusal"])
        self.assertEqual(off[path], os.path.getsize(path))

    def test_a_refused_message_is_found_in_another_transcript(self):
        c = self.cwd
        self.put("s1", [asst("s1", "r1", 1, c, stop="refusal"), refusal("s1", "r1", 2, "u9", c)])
        self.put("s0", [user("s1", "u9", REFUSED, 0, c)])
        events, _, _ = rd.load_events(None)
        self.assertEqual(events[0].antecedent, "real user text")

    def test_invalid_utf8_reads_as_text_mode_would(self):
        path = self.put("s1", [])
        rec = compact(asst("s1", "r1", 1, self.cwd, stop="refusal")).encode().replace(b"m-new", b"m-\xffnew")
        with open(path, "wb") as fh:
            fh.write(rec + b"\n")
        _, turns, _ = rd.load_events(None)
        self.assertEqual(turns["r1"].model, "m-�new")


# ---------------------------------------------------------------- the hook

class Hook(Compact):
    def hook(self, path, sid="s1", *flags, **payload):
        rc, out = self.run_cli("guard", *flags, stdin=json.dumps(
            {"session_id": sid, "transcript_path": path, "cwd": self.cwd, **payload}))
        self.assertEqual(rc, 0)
        return json.loads(out)["systemMessage"] if out.strip() else None

    def state(self, sid="s1"):
        with open(rd._guard_path(sid)) as fh:
            return json.load(fh)

    def test_each_turn_reads_only_what_was_appended(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        self.assertIsNone(self.hook(path))
        size = os.path.getsize(path)
        self.assertEqual(self.state()["files"][path][0], size)
        self.put("s1", [user("s1", "u2", REFUSED, 2, c), asst("s1", "r2", 3, c, stop="refusal"),
                        refusal("s1", "r2", 4, "u2", c)], mode="a")
        seen, real = [], rd.load_events

        def spy(*a, **kw):
            seen.append(dict(kw.get("offsets") or {}))
            return real(*a, **kw)
        rd.load_events = spy
        try:
            self.assertIn("1st decline", self.hook(path))
        finally:
            rd.load_events = real
        self.assertEqual(seen[0].get(path), size)          # resumed where the last turn ended
        self.put("s1", [asst("s1", "r3", 5, c)], mode="a")
        self.assertIsNone(self.hook(path))
        self.assertEqual(self.state()["files"][path][0], os.path.getsize(path))

    def test_a_transcript_rewritten_in_place_is_recounted_not_resumed(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u0", "p" * 5000, 0, c), user("s1", "u1", REFUSED, 1, c),
                               asst("s1", "r1", 2, c, stop="refusal"), refusal("s1", "r1", 3, "u1", c)])
        self.assertIsNotNone(self.hook(path))
        # Same name and inode, longer, with three new declines all before the old end:
        # resuming at the old offset would read none of them.
        self.put("s1", [user("s1", "u5", REFUSED, 0, c)]
                 + [asst("s1", f"x{i}", 1 + i, c, stop="refusal") for i in range(3)]
                 + [refusal("s1", "x2", 5, "u5", c), user("s1", "u6", "q" * 12000, 6, c), asst("s1", "r9", 7, c)])
        self.assertIsNotNone(self.hook(path))

    def test_malformed_saved_state_is_recounted_never_fatal(self):
        path = self.declined()
        self.assertIsNotNone(self.hook(path))
        later = "2099-01-01T00:00:00.000Z"            # newest, so a warning would render from it
        for i, bad in enumerate(({"ref": {"r2": [later, "m", "not-an-int", "bio", False]}},
                                 {"evs": {"e": [later, 5, True, "m"]}},
                                 {"files": {path: [10 ** 12, 1, 2, "x"]}}, {"last": "nope"},
                                 {"evs": []}, {"files": {path: "x"}})):
            st = self.state()
            with open(rd._guard_path("s1"), "w") as fh:
                json.dump(dict(st, **bad), fh)
            self.assertIsNone(self.hook(path), bad)        # recounted: nothing new, no crash
            st = self.state()
            with open(rd._guard_path("s1"), "w") as fh:
                json.dump(dict(st, **bad), fh)
            self.put("s1", [asst("s1", f"z{i}", 20 + i, self.cwd, stop="refusal")], mode="a")
            self.assertIsNotNone(self.hook(path), bad)     # and a warning is still rendered from it

    def test_a_compaction_is_not_a_resume(self):
        path = self.declined()
        self.assertIsNotNone(self.hook(path))
        self.assertIsNone(self.hook(path, hook_event_name="SessionStart", source="compact"))
        self.assertIn("already carries", self.hook(path, hook_event_name="SessionStart", source="resume"))

    def test_subagent_declines_are_named_not_called_retries(self):
        c = self.cwd                                    # as seen live: one rescued decline, then agents
        path = self.put("s1", [user("s1", "u1", REFUSED, 0, c),
                               refusal("s1", "r0", 1, "u1", c, orig="m-new", fallback="m-old"),
                               asst("s1", "r1", 2, c, model="m-old")])
        self.assertIn("1st decline", self.hook(path))
        self.subagent("s1", "a1", [asst("s1", f"k{i}", 3 + i, c, model="m-old", stop="refusal") for i in range(2)])
        msg = self.hook(path)
        self.assertIn("2 subagent requests declined", msg)
        self.assertIn("on m-old", msg)
        self.assertNotIn("harness retries", msg)
        self.assertNotIn("ABANDON", msg)

    def test_a_session_too_large_to_copy_in_the_hook_names_the_command(self):
        path = self.declined()
        saved, rd.EXCISE_IN_HOOK_MAX = rd.EXCISE_IN_HOOK_MAX, 10
        try:
            msg = self.hook(path, "s1", "--excise")
        finally:
            rd.EXCISE_IN_HOOK_MAX = saved
        self.assertIn("refusectomy excise", msg)
        self.assertEqual(excise.ledger(), [])

    def test_a_turn_a_refusal_ended_notifies_and_owes_the_warning(self):
        path = self.declined()
        sent, real = [], desktop.notify
        desktop.notify = lambda title, line, wait_s=0: sent.append(line)
        try:
            self.assertIsNone(self.hook(path, hook_event_name="StopFailure", error="invalid_request"))
            self.assertEqual(len(sent), 1)
            self.assertNotIn(REFUSED, sent[0])
            self.assertIs(self.state().get("owed"), True)
            self.assertIsNone(self.hook(path, hook_event_name="StopFailure", error="rate_limit"))
            self.assertEqual(len(sent), 1)                   # nothing new: no second notice
            self.assertIn("1st decline", self.hook(path))     # the next Stop delivers it in-app
            self.assertIsNone(self.hook(path))               # once
        finally:
            desktop.notify = real

    def test_a_turn_ending_decline_notifies_before_any_copy_is_attempted(self):
        path = self.declined()
        order, real_n, real_c = [], desktop.notify, excise.make_clean_copy

        def copy(*a, **kw):
            order.append("copy")
            return real_c(*a, **kw)
        desktop.notify = lambda title, line, wait_s=0: order.append("notify: " + line)
        excise.make_clean_copy = copy
        try:
            self.assertIsNone(self.hook(path, "s1", "--excise", hook_event_name="StopFailure"))
        finally:
            desktop.notify, excise.make_clean_copy = real_n, real_c
        self.assertEqual([o.split(":")[0] for o in order], ["notify", "copy", "notify"])
        self.assertIn("/resume", order[2])
        self.assertIs(self.state().get("owed"), True)

    def test_a_copy_killed_once_is_not_retried_after_a_turn_ending_decline(self):
        path = self.declined()
        self.assertIsNotNone(self.hook(path))
        st = self.state()
        with open(rd._guard_path("s1"), "w") as fh:
            json.dump(dict(st, owed="excising"), fh)              # a copy outlived the hook
        self.put("s1", [asst("s1", "r9", 9, self.cwd, stop="refusal")], mode="a")
        calls, real_n, real_c = [], desktop.notify, excise.make_clean_copy
        desktop.notify = lambda title, line, wait_s=0: None
        excise.make_clean_copy = lambda *a, **kw: calls.append(1) or {}
        try:
            self.hook(path, "s1", "--excise", hook_event_name="StopFailure")
            self.assertEqual(self.state().get("owed"), "excising")
            msg = self.hook(path, "s1", "--excise")
        finally:
            desktop.notify, excise.make_clean_copy = real_n, real_c
        self.assertEqual(calls, [])
        self.assertIn("outlasted the hook", msg)

    def test_a_recount_that_loses_old_keys_still_reports_a_new_decline(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        self.subagent("s1", "a1", [asst("s1", "k1", 2, c, stop="refusal"), asst("s1", "k2", 3, c, stop="refusal")])
        self.assertIsNotNone(self.hook(path))
        # The subagent log is rewritten: k1 is gone, k7 is new -- the same total of two.
        self.subagent("s1", "a1", [asst("s1", "k2", 3, c, stop="refusal"), asst("s1", "k7", 4, c, stop="refusal")])
        self.assertIn("1 subagent request declined", self.hook(path) or "")

    def test_notifications_can_be_turned_off(self):
        path = self.declined()
        os.makedirs(rd.REPORT_DIR, exist_ok=True)
        with open(os.path.join(rd.REPORT_DIR, "config.json"), "w") as fh:
            json.dump({"notify": False}, fh)
        sent, real = [], desktop.notify
        desktop.notify = lambda title, line, wait_s=0: sent.append(line)
        try:
            self.hook(path, hook_event_name="StopFailure", error="invalid_request")
        finally:
            desktop.notify = real
        self.assertEqual(sent, [])
        self.assertIs(self.state().get("owed"), True)


# ---------------------------------------------------------------- the copy

def R(u, p, typ, **kw):
    return {"parentUuid": p, "isSidechain": False, "type": typ, "uuid": u, "timestamp": ts(0),
            "sessionId": "s1", **kw}


def mixed():
    """A session holding every kind of debris, laid out as Claude Code writes it."""
    return [
        R("u1", None, "user", message={"role": "user", "content": "start é  ok"}),
        R("a1", "u1", "assistant", requestId="q1", message={"stop_reason": "end_turn", "content": [{"type": "text", "text": "fine"}]}),
        R("u2", "a1", "user", message={"role": "user", "content": REFUSED}),
        R("a2", "u2", "assistant", requestId="q2", message={"stop_reason": None, "content": [{"type": "tool_use", "id": "t1"}]}),
        R("a3", "a2", "assistant", requestId="q2", message={"stop_reason": "refusal", "content": [{"type": "text", "text": "partial"}]}),
        R("r1", "a3", "user", message={"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1"},
                                                                {"type": "tool_result", "tool_use_id": "keep"}]}),
        R("s1x", "r1", "system", subtype="model_refusal_no_fallback", requestId="q2"),
        R("n1", "s1x", "assistant", requestId="q2", requestedModel="<synthetic>",
          message={"stop_reason": "refusal", "content": [{"type": "text"}]}),
        R("m1", "n1", "user", isMeta=True, message={"role": "user", "content": f"API Error: {rd.REFUSAL_NOTICE}"}),
        R("t9", "m1", "attachment", attachment={"type": "queued_command", "commandMode": "task-notification",
                                                 "prompt": "agent failed: Request ID: req_AGENT1"}),
        R("t8", "t9", "attachment", attachment={"type": "queued_command", "commandMode": "task-notification",
                                                 "prompt": "agent done: Request ID: req_OTHER \ud83d"}),
        R("u3", "t8", "user", message={"role": "user", "content": "continue \ud83d"}),
        R("a4", "u3", "assistant", requestId="q3", message={"stop_reason": "end_turn", "content": []}),
        {"type": "queue-operation", "operation": "enqueue", "sessionId": "s1", "content": "x"},
    ]


class Copy(Compact):
    def setUp(self):
        super().setUp()
        self.recs = mixed()
        self.recs[0]["rate"] = 5e-07
        # JSON.stringify writes 5e-7 where Python writes 5e-07: only a copy that keeps the
        # source bytes keeps the former.
        self.path = self.put("s1", [compact(r).replace("5e-07", "5e-7") for r in self.recs])
        self.subagent("s1", "ag1", [asst("s1", "req_AGENT1", 1, self.cwd, stop="refusal")])

    def test_the_streamed_copy_is_the_reference_plan(self):
        res = excise.make_clean_copy(self.path, "s1")
        self.assertTrue(res["written"], res["problems"])
        got = excise._read(res["path"])
        want, n = excise.excise_records(self.recs, "s1", res["fork_session"], {"req_AGENT1"})
        self.assertEqual(got, want)
        self.assertEqual(excise.verify(self.recs, got, {"req_AGENT1"}), [])
        self.assertEqual([r.get("uuid") for r in got[1:]], ["u1", "a1", "u2", "r1", "t8", "u3", "a4", None])
        self.assertEqual(res["removed"], n)

    def test_every_untouched_line_is_the_source_bytes_but_for_the_session_id(self):
        res = excise.make_clean_copy(self.path, "s1")
        with open(self.path, "rb") as fh:
            src = {json.loads(l).get("uuid"): l for l in fh}
        with open(res["path"], "rb") as fh:
            lines = fh.readlines()[1:]
        swap = lambda l: l.replace(b'"sessionId":"s1"', b'"sessionId":"%s"' % res["fork_session"].encode())  # noqa: E731
        untouched = [l for l in lines if json.loads(l).get("uuid") in ("u1", "a1", "u2", "u3", "a4", None)]
        self.assertEqual(len(untouched), 6)
        for l in untouched:
            self.assertEqual(l, swap(src[json.loads(l).get("uuid")]))
        self.assertIn(b"\\ud83d", b"".join(lines))          # a lone surrogate, escaped, not lost
        self.assertIn(b'"rate":5e-7', lines[0])            # JavaScript's number, not Python's

    def test_a_partial_last_line_stays_out_and_a_damaged_one_stays_in(self):
        c = self.cwd
        path = self.put("s2", [user("s2", "u1", REFUSED, 0, c), "{not json at all",
                               asst("s2", "r1", 1, c, stop="refusal"), refusal("s2", "r1", 2, "u1", c),
                               asst("s2", "r2", 3, c)])
        partial = compact(asst("s2", "r3", 4, c))[:40]
        with open(path, "a") as fh:
            fh.write(partial)                              # a live writer mid-line
        res = excise.make_clean_copy(path, "s2")
        with open(res["path"], "rb") as fh:
            body = fh.read()
        self.assertIn(b"{not json at all\n", body)
        self.assertNotIn(partial.encode(), body)
        self.assertTrue(body.endswith(b"\n"))

    def test_the_retry_note_is_known_by_its_flag_not_its_wording(self):
        note = R("m9", "a4", "user", isMeta=True, refusalRetry=True, ownNote=True,
                 message={"role": "user", "content": "reworded in some future version"})
        child = R("u9", "m9", "user", message={"role": "user", "content": "next"})
        fork, n = excise.excise_records(self.recs + [note, child], "s1", "new", {"req_AGENT1"})
        self.assertNotIn("m9", [r.get("uuid") for r in fork])
        self.assertEqual(next(r for r in fork if r.get("uuid") == "u9")["parentUuid"], "a4")
        self.assertEqual(n["meta_notices"], 2)

    def test_one_writer_per_session_and_a_dead_holder_frees_it(self):
        with excise._lock("excise-s1", 0) as held:
            self.assertTrue(held)
            res = excise.make_clean_copy(self.path, "s1", wait_s=0)
            self.assertTrue(res.get("busy"))
            self.assertFalse(res["written"])
        if excise.fcntl is not None:                       # a holder killed mid-copy
            lock = os.path.join(rd.REPORT_DIR, "locks", "excise-s1.lock")
            subprocess.run([sys.executable, "-c", "import os, fcntl, sys\n"
                            "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR)\n"
                            "fcntl.flock(fd, fcntl.LOCK_EX)\nos._exit(9)", lock], check=False)
        self.assertTrue(excise.make_clean_copy(self.path, "s1", wait_s=0)["written"])

    def test_a_decline_only_a_background_agent_had_still_gets_a_copy(self):
        c = self.cwd
        path = self.put("s3", [R("u1", None, "user", sessionId="s3", message={"role": "user", "content": "go"}),
                               R("t1", "u1", "attachment", sessionId="s3", attachment={
                                   "type": "queued_command", "commandMode": "task-notification",
                                   "prompt": "agent failed: Request ID: req_BG1"}),
                               R("u2", "t1", "user", sessionId="s3", message={"role": "user", "content": "next"})])
        self.subagent("s3", "bg", [asst("s3", "req_BG1", 1, c, stop="refusal")])
        res = excise.make_clean_copy(path, "s3")
        self.assertTrue(res["written"], res)
        got = excise._read(res["path"])
        self.assertEqual([(r.get("uuid"), r.get("parentUuid")) for r in got[1:]], [("u1", None), ("u2", "u1")])

    def test_the_watch_keeps_the_copy_the_hook_just_named(self):
        named = excise.make_clean_copy(self.path, "s1")            # the hook's, in its warning
        with open(self.path, "a") as fh:                            # the hook's own bookkeeping
            fh.write(compact(R("h5", "a4", "attachment", attachment={"type": "hook_success", "stdout": "{}"})) + "\n")
            fh.write(compact(R("d5", "h5", "system", subtype="turn_duration", durationMs=5)) + "\n")
        watched = excise.make_clean_copy(self.path, "s1", wait_s=0, reuse="decline")
        self.assertEqual((watched["fork_session"], watched.get("reused")), (named["fork_session"], True))
        self.assertTrue(os.path.exists(named["path"]))

    def test_the_watch_cuts_a_new_copy_once_a_turn_was_added(self):
        named = excise.make_clean_copy(self.path, "s1")
        with open(self.path, "a") as fh:                            # the person carried on
            fh.write(compact(R("u5", "a4", "user", message={"role": "user", "content": "next"})) + "\n")
            fh.write(compact(R("a5", "u5", "assistant", requestId="q5", message={"stop_reason": "end_turn"})) + "\n")
        watched = excise.make_clean_copy(self.path, "s1", wait_s=0, reuse="decline")
        self.assertTrue(watched["written"])
        self.assertNotEqual(watched["fork_session"], named["fork_session"])
        self.assertIn("u5", [r.get("uuid") for r in excise._read(watched["path"])])

    def test_a_link_ahead_to_removed_debris_stops_the_copy_rather_than_dangle(self):
        recs = [R("u1", None, "user", message={"role": "user", "content": "go"}),
                R("k1", "x9", "user", message={"role": "user", "content": "points ahead"}),
                R("x9", "u1", "system", subtype="model_refusal_no_fallback", requestId="q1")]
        path = self.put("s4", [dict(r, sessionId="s4") for r in recs])
        res = excise.make_clean_copy(path, "s4")
        self.assertFalse(res["written"])
        self.assertTrue(any("ahead" in p for p in res["problems"]), res["problems"])

    def test_a_failed_copy_leaves_no_temp_file_and_stale_ones_are_swept(self):
        d = os.path.dirname(self.path)
        old = os.path.join(d, "12345678-1234-1234-1234-123456789abc.jsonl.4242.tmp")
        other = os.path.join(d, "notes.jsonl.4242.tmp")            # not ours by name
        for p in (old, other):
            with open(p, "w") as fh:
                fh.write("x")
            os.utime(p, (time.time() - 3600, time.time() - 3600))
        real = excise._stream

        def boom(path, out, *a):
            out.write(b"half a copy")
            raise OSError("disk full")
        excise._stream = boom
        try:
            with self.assertRaises(OSError):
                excise.make_clean_copy(self.path, "s1")
        finally:
            excise._stream = real
        left = os.listdir(d)
        self.assertEqual([n for n in left if n.endswith(".tmp")], ["notes.jsonl.4242.tmp"])

    def test_a_damaged_ledger_line_costs_only_that_line(self):
        first = excise.make_clean_copy(self.path, "s1")
        with open(excise.ledger_path(), "a") as fh:
            fh.write('{"ts": "a write cut sho')
        with open(self.path, "a") as fh:
            fh.write(compact(R("a5", "a4", "assistant", requestId="q5", message={"stop_reason": "end_turn"})) + "\n")
        second = excise.make_clean_copy(self.path, "s1")
        self.assertEqual([e["fork_session"] for e in excise.ledger()], [first["fork_session"], second["fork_session"]])
        self.assertFalse(os.path.exists(first["path"]))      # retirement still works


# ---------------------------------------------------------------- the watch

class Tails(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = (rd.TRANSCRIPT_ROOT, rd.REPORT_DIR)
        rd.TRANSCRIPT_ROOT = os.path.join(self.tmp, "projects")
        rd.REPORT_DIR = os.path.join(self.tmp, "state")

    def tearDown(self):
        rd.TRANSCRIPT_ROOT, rd.REPORT_DIR = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_chunks_needles_and_an_oversized_line(self):
        p = os.path.join(self.tmp, "log.jsonl")
        t = watch.Tail(p, from_end=False, needles=(b"refusal",))
        t.CHUNK, t.MAX_LINE = 7, 64
        lines = [b'{"a":"refusal 1"}', b'{"b":"nothing"}', b'{"c":"' + b"z" * 200 + b' refusal"}', b'{"d":"refusal 2"}']
        with open(p, "wb") as fh:
            fh.write(b"\n".join(lines) + b"\n")
        self.assertEqual(t.lines(), [lines[0], lines[3]])
        self.assertLessEqual(len(t.rem), t.MAX_LINE)

    def test_a_replaced_file_is_read_from_its_start(self):
        p, q = os.path.join(self.tmp, "a.jsonl"), os.path.join(self.tmp, "b.jsonl")
        with open(p, "wb") as fh:
            fh.write(b'{"x":"refusal old"}\n')
        t = watch.Tail(p, from_end=True, needles=(b"refusal",))
        with open(q, "wb") as fh:
            fh.write(b'{"y":"refusal new one"}\n{"y":"refusal new two"}\n')
        os.replace(q, p)                                  # rotated: a new inode, and longer
        self.assertEqual(t.lines(), [b'{"y":"refusal new one"}', b'{"y":"refusal new two"}'])

    def cc(self, sid, rid):
        d = os.path.join(rd.TRANSCRIPT_ROOT, "-p")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, sid + ".jsonl"), "w") as fh:
            fh.write(compact({"type": "assistant", "sessionId": sid, "requestId": rid, "requestedModel": "m",
                              "timestamp": ts(0), "message": {"stop_reason": "refusal", "content": []}}) + "\n")
        return os.path.join(d, sid + ".jsonl")

    def test_a_fork_repeats_history_but_not_the_report(self):
        self.cc("s1", "r1")
        lines = []
        w = watch.Watcher([a for a in agents.registry(self.tmp) if a.name == "claude-code"],
                          since_minutes=10 ** 7, out=lines.append)
        w.discover()
        w.poll()
        self.cc("s2", "r1")                               # a fork: same request, new session
        w.discover()
        w.poll()
        self.assertEqual(sum("REFUSAL" in l for l in lines), 1)

    def test_vanished_logs_are_dropped_and_cold_ones_checked_less_often(self):
        hot, cold = self.cc("s1", "r1"), self.cc("s2", "r2")
        os.utime(cold, (time.time() - 7200, time.time() - 7200))
        w = watch.Watcher([a for a in agents.registry(self.tmp) if a.name == "claude-code"], out=lambda s: None)
        w.discover()
        w.poll()
        self.assertEqual(w.tails[hot][1].due, 0.0)
        self.assertGreater(w.tails[cold][1].due, time.time())
        os.remove(hot)
        w.discover()
        self.assertNotIn(hot, w.tails)


# ---------------------------------------------------------------- the wire

class Wire(unittest.TestCase):
    REFUSE = {"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_details": {"category": "bio"}}}

    def test_line_separators_inside_json_keep_the_event(self):
        ev = dict(self.REFUSE, note="a b c\x85d\x1ce")
        raw = ("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode()
        for step in (1, 5, None):
            self.assertEqual(read("anthropic", raw, "text/event-stream", step).kind, "refusal", step)

    def test_multiline_data_with_any_line_ending_at_any_chunking(self):
        a, b = '{"type":"message_delta",', '"delta":{"stop_reason":"refusal"}}'
        for nl in ("\n", "\r\n", "\r"):
            raw = f"event: message_delta{nl}data: {a}{nl}data: {b}{nl}{nl}".encode()
            for step in (1, 2, 3, None):
                self.assertEqual(read("anthropic", raw, "text/event-stream", step).kind, "refusal", (nl, step))

    def test_an_oversized_event_is_unknown_and_the_stream_still_reads(self):
        saved = providers.ResponseReader.MAX_EVENT
        providers.ResponseReader.MAX_EVENT = 200       # past the padded event, not the refusal
        try:
            big = ("data: " + json.dumps({"type": "ping", "pad": "p" * 500}) + "\n\n").encode()
            self.assertEqual(read("anthropic", big, "text/event-stream", 7).kind, "unknown")
            tail = ("data: " + json.dumps(self.REFUSE) + "\n\n").encode()
            self.assertEqual(read("anthropic", big + tail, "text/event-stream", 7).kind, "refusal")
        finally:
            providers.ResponseReader.MAX_EVENT = saved

    def test_an_event_of_unexpected_shape_is_skipped_not_fatal(self):
        raw = (b'data: {"choices": 5}\n\n'
               b'data: {"choices": [{"finish_reason": ["odd"]}]}\n\n'
               b'data: {"choices": [{"finish_reason": "content_filter"}]}\n\n')
        self.assertEqual(read("openai", raw, "text/event-stream", 3).kind, "filtered")
        self.assertEqual(read("openai", b'data: {"choices": 5}\n\n', "text/event-stream").kind, "unknown")

    def test_a_compressed_body_is_unknown_not_ok(self):
        r = providers.ResponseReader("anthropic", "text/event-stream", "gzip")
        r.feed(b"\x1f\x8b\x08\x00garbage")
        o = r.close()
        self.assertEqual((o.kind, o.reason), ("unknown", "content_encoding"))


class Odd(http.server.BaseHTTPRequestHandler):
    """An OpenAI-compatible upstream whose events are not the shape the reader expects."""
    protocol_version = "HTTP/1.1"
    BODY = b'data: {"choices": 5}\n\ndata: {"id": "x", "choices": [{"delta": {"content": "hi"}}]}\n\n'

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(self.BODY)))
        self.end_headers()
        self.wfile.write(self.BODY)


class Dying(http.server.BaseHTTPRequestHandler):
    """Promises a long body, sends one event, and hangs up."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", "100000")
        self.end_headers()
        self.wfile.write(b'data: {"type":"message_start","message":{"id":"m","model":"x"}}\n\n')
        self.wfile.flush()
        self.close_connection = True


def serve(srv):
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class Framing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = serve(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Dying))
        cls.odd = serve(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Odd))
        cls.signals = []
        routes = {"anthropic": ("anthropic", f"http://127.0.0.1:{cls.up.server_address[1]}"),
                  "openai": ("openai", f"http://127.0.0.1:{cls.odd.server_address[1]}")}
        cls.px = serve(proxy.ProxyServer(("127.0.0.1", 0), routes, cls.signals.append, timeout_s=10))
        cls.port = cls.px.server_address[1]

    @classmethod
    def tearDownClass(cls):
        for s in (cls.px, cls.up, cls.odd):
            s.shutdown()
            s.server_close()

    def test_a_response_the_reader_cannot_parse_still_reaches_the_agent_whole(self):
        n = len(self.signals)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", "/openai/v1/chat/completions", body="{}")
        got = c.getresponse().read()
        c.close()
        self.assertEqual(got, Odd.BODY)
        for _ in range(50):
            if len(self.signals) > n:
                break
            time.sleep(0.02)
        self.assertIn(self.signals[n]["kind"], ("ok", "unknown"))

    def test_a_404_with_a_body_does_not_desync_the_connection(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(b"POST /nowhere/v1/x HTTP/1.1\r\nHost: x\r\nContent-Length: 13\r\n\r\n"
                      b'{"model":"x"}GET /nowhere/again HTTP/1.1\r\nHost: x\r\n\r\n')
            data = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
        finally:
            s.close()
        self.assertEqual(data.count(b"HTTP/1.1 "), 1, data)        # one answer, then closed
        self.assertNotIn(b" 501 ", data)
        self.assertIn(b"Connection: close", data)                   # and a pooling client is told

    def test_an_oversized_body_announced_with_expect_gets_its_413_first(self):
        saved, proxy.MAX_REQUEST = proxy.MAX_REQUEST, 10
        try:
            got = self.raw(b"POST /anthropic/v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: 1000000\r\n"
                           b"Expect: 100-continue\r\n\r\n")
        finally:
            proxy.MAX_REQUEST = saved
        self.assertIn(b" 413 ", got)
        self.assertNotIn(b" 100 ", got)

    def raw(self, request: bytes) -> bytes:
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        try:
            s.sendall(request)
            return s.recv(4096)
        finally:
            s.close()

    def test_hostile_or_ambiguous_framing_gets_400_at_once(self):
        head = b"POST /anthropic/v1/messages HTTP/1.1\r\nHost: x\r\n"
        for extra in (b"Content-Length: -1\r\n\r\n",         # read(-1): until the client gives up
                      b"Content-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\nabc",
                      b"Content-Length: 3\r\nContent-Length: 4\r\n\r\nabcd",
                      b"Content-Length: 1e3\r\n\r\n",
                      b"Transfer-Encoding: gzip\r\n\r\n"):
            t0 = time.time()
            self.assertIn(b" 400 ", self.raw(head + extra), extra)
            self.assertLess(time.time() - t0, 2)

    def test_a_body_past_the_cap_gets_413(self):
        saved, proxy.MAX_REQUEST = proxy.MAX_REQUEST, 10
        try:
            got = self.raw(b"POST /anthropic/v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: 11\r\n\r\n" + b"x" * 11)
        finally:
            proxy.MAX_REQUEST = saved
        self.assertIn(b" 413 ", got)

    def test_an_upstream_dying_mid_stream_is_recorded_and_not_passed_off_as_whole(self):
        n = len(self.signals)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", "/anthropic/v1/messages", body="{}")
        r = c.getresponse()
        with self.assertRaises(http.client.IncompleteRead):
            r.read()
        c.close()
        for _ in range(50):
            if len(self.signals) > n:
                break
            time.sleep(0.02)
        sig = self.signals[n]
        self.assertEqual(sig["kind"], "error")
        self.assertTrue(sig["reason"].startswith("upstream_"), sig)
        self.assertEqual(sig["model"], "x")

    def test_connections_past_the_cap_get_503(self):
        srv = serve(proxy.ProxyServer(("127.0.0.1", 0), {}, lambda s: None, max_connections=1))
        a = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
        b = None
        try:
            time.sleep(0.2)                                 # the first one holds the only slot
            b = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
            self.assertIn(b" 503 ", b.recv(200))
        finally:
            a.close()
            if b:
                b.close()
            srv.shutdown()
            srv.server_close()

    def test_the_signal_log_is_private_and_rotates(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "signals.jsonl")
            log = proxy.SignalLog(p)
            log.MAX_BYTES = 200
            for i in range(12):
                log({"ts": "t", "i": i, "pad": "x" * 30})
            self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
            self.assertTrue(os.path.exists(p + ".1"))
            self.assertLessEqual(os.path.getsize(p), 200)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------- notifications

class Desktop(unittest.TestCase):
    def notified(self, platform, have):
        seen = []

        class Popen:
            def __init__(self, argv, **kw):
                seen.append(argv)

            def wait(self, timeout=None):
                return 0
        saved = (desktop.shutil.which, desktop.subprocess.Popen, desktop.sys.platform)
        desktop.shutil.which = lambda name: f"/bin/{name}" if name in have else None
        desktop.subprocess.Popen, desktop.sys.platform = Popen, platform
        try:
            desktop.notify("refusectomy", 'A decline ended the turn in ~/Résumé "x" \\ y.', wait_s=1)
        finally:
            desktop.shutil.which, desktop.subprocess.Popen, desktop.sys.platform = saved
        return seen

    def test_macos_gets_the_text_as_an_argument_never_as_script(self):
        (argv,) = self.notified("darwin", {"osascript"})
        self.assertEqual(argv[0], "osascript")
        # The text arrives whole as an argument: no AppleScript quoting to get wrong.
        self.assertEqual(argv[-2:], ['A decline ended the turn in ~/Résumé "x" \\ y.', "refusectomy"])
        self.assertFalse(any("Résumé" in a or "\\u00e9" in a for a in argv[:-2]))

    def test_linux_uses_notify_send_and_nothing_else_says_nothing(self):
        self.assertEqual(self.notified("linux", {"notify-send"})[0][:2], ["notify-send", "refusectomy"])
        self.assertEqual(self.notified("win32", set()), [])

    def test_a_failing_notifier_never_raises(self):
        saved = desktop.shutil.which
        desktop.shutil.which = lambda name: (_ for _ in ()).throw(OSError("boom"))
        try:
            desktop.notify("t", "l")
        finally:
            desktop.shutil.which = saved


# ---------------------------------------------------------------- arguments

class Arguments(Compact):
    def test_a_session_id_names_one_file_and_never_a_pattern_or_a_path(self):
        path = self.declined()
        self.assertEqual(rd.session_transcript("s1"), path)
        for bad in ("*", "s?", "[s]1", "../-proj/s1", "/abs", "C:s1", "", ".", "..", None):
            self.assertIsNone(rd.session_transcript(bad), bad)
        # excise, which writes beside what the id names, says no such session.
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = excise.main(["--session", "*", "--cwd", self.cwd, "--json"])
        self.assertEqual((rc, json.loads(out.getvalue())["error"]), (2, "no such session transcript"))

    def test_a_config_dir_with_glob_characters_still_finds_everything(self):
        root = os.path.join(self.tmp, "cfg [x]", "projects")
        rd.TRANSCRIPT_ROOT = root
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        self.subagent("s1", "ag", [asst("s1", "k1", 2, c, stop="refusal")])
        self.assertTrue(path.startswith(root))
        self.assertEqual(len(rd.transcript_files()), 2)
        self.assertEqual(rd.session_transcript("s1", cwd="/elsewhere"), path)  # by search
        self.assertIn("subagent", self.guard("s1"))
        self.assertEqual(excise.agent_declines(path), {"k1"})

    def test_cwd_before_excise_is_used_and_elsewhere_is_an_error(self):
        from refusectomy import cli
        seen, real = [], excise.main
        excise.main = lambda argv: seen.append(argv) or 0
        try:
            cli.main(["--cwd", "/p", "excise", "--json"])
            cli.main(["--cwd=/p", "excise"])
            cli.main(["--cwd", "/p", "excise", "--cwd", "/q"])          # its own wins
        finally:
            excise.main = real
        self.assertEqual(seen, [["--cwd", "/p", "--json"], ["--cwd", "/p"], ["--cwd", "/q"]])
        for cmd in ("watch", "proxy", "agents"):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli.main(["--cwd", "/p", cmd]), 2)
            self.assertIn("--cwd", err.getvalue())


class Ordering(unittest.TestCase):
    def test_a_timestamp_without_milliseconds_still_orders_by_time(self):
        # As strings, "...05.500Z" sorts before "...05Z" ('.' < 'Z'), though it is later.
        early = rd.Turn(session="s", ts="2026-01-01T00:00:05Z", stop_reason="refusal")
        late = rd.Turn(session="s", ts="2026-01-01T00:00:05.500Z", stop_reason="end_turn")
        # The later turn follows a decline, so it is not an independent observation.
        self.assertEqual(rd._independent([late, early]), [early])


class Matching(Compact):
    """What a copy removes is matched by structure, not by words: a message that merely
    quotes a notice, or names a declined request, is kept."""

    def copy(self, recs, agents=None):
        path = self.put("s1", recs)
        for agent, rid in (agents or {}).items():
            self.subagent("s1", agent, [asst("s1", rid, 1, self.cwd, stop="refusal")])
        res = excise.make_clean_copy(path, "s1")
        self.assertTrue(res["written"], res["problems"])
        got = excise._read(res["path"])
        self.assertEqual(got[1:], excise.excise_records(recs, "s1", res["fork_session"],
                                                        excise.agent_declines(path))[0][1:])
        return res, [r.get("uuid") for r in got[1:]]

    def decline(self, parent):
        """A decline laid out as Claude Code writes one: the refused response, its warning,
        the informational line, and the meta notice that hangs off that line."""
        return [R("a2", parent, "assistant", requestId="q2", message={"stop_reason": "refusal", "content": []}),
                R("w2", "a2", "system", subtype="model_refusal_no_fallback", requestId="q2"),
                R("i2", "w2", "system", subtype="informational", level="notice",
                  content="Opus 5.5's safeguards stopped the response above"),
                R("m2", "i2", "user", isMeta=True,
                  message={"role": "user", "content": f"API Error: {rd.REFUSAL_NOTICE}."})]

    def test_a_skill_that_quotes_the_notice_is_kept_and_the_notice_goes(self):
        body = ("Base directory for this skill: /home/u/.claude/skills/triage\n\n# Triage\n"
                f"If a request was {rd.REFUSAL_NOTICE}, do not rephrase it; ask how to proceed.")
        recs = [R("u1", None, "user", message={"role": "user", "content": "/triage the assay plan"}),
                R("k1", "u1", "user", isMeta=True, message={"role": "user", "content": [{"type": "text", "text": body}]}),
                R("a1", "k1", "assistant", requestId="q1", message={"stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]}),
                R("u2", "a1", "user", message={"role": "user", "content": REFUSED}),
                *self.decline("u2"),
                R("u3", "m2", "user", message={"role": "user", "content": "continue"})]
        res, kept = self.copy(recs)
        self.assertIn("k1", kept)                                   # the skill's body stays
        self.assertNotIn("m2", kept)                                # the notice goes
        self.assertIn("i2", kept)                                   # a display line, never sent
        self.assertEqual(res["removed"]["meta_notices"], 1)

    def test_only_the_declined_agents_failed_notice_goes(self):
        tn = lambda u, p, text: R(u, p, "attachment", attachment={      # noqa: E731
            "type": "queued_command", "commandMode": "task-notification", "prompt": text})
        recs = [R("u1", None, "user", message={"role": "user", "content": "run A, B and C in the background"}),
                tn("tA", "u1", "<task-notification><task-id>agA</task-id><status>failed</status>"
                               "<summary>API Error ... Request ID: req_A</summary></task-notification>"),
                # B completed, and its report quotes A's request id: it is B's work.
                tn("tB", "tA", "<task-notification><task-id>agB</task-id><status>completed</status>"
                               "<result>Checked A's failure (req_A); here is the corrected layout</result>"
                               "</task-notification>"),
                # C failed for its own reasons and quotes A's id: C was never declined.
                tn("tC", "tB", "<task-notification><task-id>agC</task-id><status>failed</status>"
                               "<summary>gave up after seeing req_A fail</summary></task-notification>"),
                R("u2", "tC", "user", message={"role": "user", "content": "use B's layout"})]
        res, kept = self.copy(recs, agents={"agA": "req_A"})
        self.assertEqual(kept, ["u1", "tB", "tC", "u2"])
        self.assertEqual(res["removed"]["agent_notices"], 1)


class Retirement(Compact):
    def test_a_copy_someone_opened_is_never_retired_however_unchanged(self):
        path = self.declined()
        first = excise.make_clean_copy(path, "s1")
        # The person resumes it: the guard runs there (SessionStart) and keeps state for it,
        # while the copy itself is still the size it was written at.
        rc, _ = self.run_cli("guard", "--session", first["fork_session"], "--no-stdin")
        self.assertEqual(rc, 0)
        self.assertEqual(os.path.getsize(first["path"]), first["bytes"])
        c = self.cwd
        self.put("s1", [asst("s1", "r8", 8, c, stop="refusal"), refusal("s1", "r8", 9, "u3", c)], mode="a")
        second = excise.make_clean_copy(path, "s1")
        self.assertTrue(second["written"])
        self.assertEqual(second.get("replaced"), [])
        self.assertTrue(os.path.exists(first["path"]))

    def test_an_unopened_earlier_copy_is_still_retired(self):
        path = self.declined()
        first = excise.make_clean_copy(path, "s1")
        c = self.cwd
        self.put("s1", [asst("s1", "r8", 8, c, stop="refusal"), refusal("s1", "r8", 9, "u3", c)], mode="a")
        second = excise.make_clean_copy(path, "s1")
        self.assertEqual(second.get("replaced"), [first["fork_session"]])
        self.assertFalse(os.path.exists(first["path"]))

    def test_a_copy_is_on_disk_before_it_is_named(self):
        path = self.declined()
        synced, real = [], os.fsync
        os.fsync = lambda fd: synced.append(fd) or real(fd)
        try:
            res = excise.make_clean_copy(path, "s1")
        finally:
            os.fsync = real
        self.assertTrue(res["written"])
        self.assertTrue(synced)

    def test_no_room_for_a_copy_is_said_as_such_and_fails(self):
        self.declined()
        real = excise.shutil.disk_usage
        excise.shutil.disk_usage = lambda d: type("U", (), {"free": 0})()
        err, out = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = excise.main(["--session", "s1", "--cwd", self.cwd])
        finally:
            excise.shutil.disk_usage = real
        self.assertEqual(rc, 1)
        self.assertIn("not enough free disk space", err.getvalue())
        self.assertNotIn("no declines", out.getvalue())


class GuardReview(Compact):
    """What the independent review of the hook found, each pinned where it broke."""
    hook, state = Hook.hook, Hook.state

    def test_an_odd_line_never_stops_the_hook_for_the_rest_of_the_session(self):
        c = self.cwd
        # Nested deeper than Python 3.9's parser goes: written raw, as no parser could build it.
        deep = ('{"type":"assistant","sessionId":"s1","requestId":"rdeep","message":{'
                '"stop_reason":"end_turn","content":[{"type":"text","x":' + "[" * 1500 + "]" * 1500 + '}]}}')
        odd = [{"type": "assistant", "sessionId": ["s1"], "message": {"stop_reason": "refusal"}},
               {"type": "assistant", "sessionId": "s1", "requestId": {"r": 1}, "message": {"stop_reason": "refusal"}},
               {"type": "assistant", "sessionId": "s1", "uuid": ["u"], "requestId": "rx",
                "timestamp": {"t": 1}, "message": {"stop_reason": "end_turn", "content": [{"type": ["t"]}]}},
               {"type": "system", "subtype": "model_refusal_no_fallback", "sessionId": "s1",
                "uuid": ["w"], "requestId": ["q"], "timestamp": 5},
               {"type": "derived-from", "sessionId": "s1", "sessions": [{"id": ["x"]}]}]
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)] + odd + [deep])
        self.hook(path)                                      # no exception, whatever it says
        self.put("s1", [user("s1", "u2", REFUSED, 2, c), asst("s1", "r2", 3, c, stop="refusal"),
                        refusal("s1", "r2", 4, "u2", c)], mode="a")
        self.assertIn("decline in this session", self.hook(path))
        for cmd in ("scan", "profile", "audit"):
            with contextlib.redirect_stdout(io.StringIO()):
                rd.main([cmd])                               # the forensics read it too

    def test_a_decline_whose_warning_record_lands_a_turn_later_is_told_once(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c),
                               user("s1", "u2", REFUSED, 2, c), asst("s1", "r2", 3, c, stop="refusal")])
        self.assertIn("no warning record yet", self.hook(path))
        self.put("s1", [refusal("s1", "r2", 4, "u2", c)], mode="a")
        self.assertIsNone(self.hook(path))

    def test_and_the_other_way_round(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c),
                               user("s1", "u2", REFUSED, 2, c),
                               refusal("s1", "r2", 3, "u2", c, fallback="m-old")])
        self.assertIn("1st decline", self.hook(path))
        self.put("s1", [asst("s1", "r2", 4, c, stop="refusal")], mode="a")
        self.assertIsNone(self.hook(path))

    def test_the_copy_a_turn_ending_decline_was_given_is_the_one_named_after(self):
        path = self.declined()
        sent, real = [], desktop.notify
        desktop.notify = lambda title, line, wait_s=0: sent.append(line)
        try:
            self.assertIsNone(self.hook(path, "s1", "--excise", hook_event_name="StopFailure"))
        finally:
            desktop.notify = real
        copy = sent[-1].rsplit(" ", 1)[-1]
        self.assertEqual(self.state()["copy"], copy)
        c = self.cwd                                         # the person carries on a little
        self.put("s1", [user("s1", "u9", "and then?", 20, c), asst("s1", "r9", 21, c)], mode="a")
        msg = self.hook(path, "s1", "--excise")
        self.assertIn(f"/resume {copy}", msg)                # the copy the notification named
        self.assertEqual(len(excise.ledger()), 1)            # and no other was made
        self.assertTrue(os.path.exists(excise.ledger()[0]["path"]))
        self.assertIsNone(self.hook(path, "s1", "--excise"))

    def test_a_copy_still_being_written_is_not_called_lost_and_the_warning_comes_once(self):
        path = self.declined()
        os.makedirs(rd.REPORT_DIR, exist_ok=True)
        # The turn a refusal ended: its hook counted the decline and began a copy...
        rd._guard_store("s1", dict(self._counted(path), owed="excising"))
        with excise._lock("excise-s1", 0) as held:           # ...which it is still writing
            self.assertTrue(held)
            msg = self.hook(path, "s1", "--excise")          # the next turn's hook
        self.assertIn("being written now", msg)
        self.assertNotIn("outlasted", msg)
        rd._guard_settle("s1", "c0ffee00-0000-0000-0000-000000000000")   # the first hook ends
        self.assertNotIn("owed", self.state())
        self.assertIsNone(self.hook(path, "s1", "--excise"))  # and nothing is told twice

    def _counted(self, path):
        self.hook(path)
        return self.state()

    def test_a_huge_first_read_goes_on_over_the_next_turns(self):
        c = self.cwd
        recs = [user("s1", f"u{i}", "x" * 200, i, c) for i in range(50)]
        path = self.put("s1", recs + [user("s1", "uz", REFUSED, 60, c),
                                      asst("s1", "rz", 61, c, stop="refusal"), refusal("s1", "rz", 62, "uz", c)])
        saved, rd.GUARD_READ_BUDGET = rd.GUARD_READ_BUDGET, 4096
        try:
            said = [self.hook(path) for _ in range(6)]
        finally:
            rd.GUARD_READ_BUDGET = saved
        self.assertIsNone(said[0])                           # not read that far yet
        self.assertEqual(sum(1 for m in said if m), 1)       # told once, when it is reached
        self.assertEqual(self.state()["files"][path][0], os.path.getsize(path))

    def test_a_decline_met_part_way_through_a_recount_is_told_once_at_its_end(self):
        c = self.cwd
        head = [user("s1", f"u{i}", "x" * 200, i, c) for i in range(20)]
        tail = [user("s1", f"v{i}", "y" * 200, 40 + i, c) for i in range(20)]
        path = self.put("s1", head + [user("s1", "uz", REFUSED, 30, c), asst("s1", "rz", 31, c, stop="refusal"),
                                      refusal("s1", "rz", 32, "uz", c)] + tail)
        saved, rd.GUARD_READ_BUDGET = rd.GUARD_READ_BUDGET, 3000
        try:
            said = [self.hook(path) for _ in range(8)]
        finally:
            rd.GUARD_READ_BUDGET = saved
        self.assertEqual(sum(1 for m in said if m), 1, said)
        self.assertIsNone(said[0])

    def test_an_upgrade_recounted_over_several_turns_warns_of_nothing_old(self):
        c = self.cwd
        path = self.put("s1", [user("s1", f"u{i}", "x" * 200, i, c) for i in range(20)]
                        + [user("s1", "uz", REFUSED, 30, c), asst("s1", "rz", 31, c, stop="refusal"),
                           refusal("s1", "rz", 32, "uz", c)]
                        + [user("s1", f"v{i}", "y" * 200, 40 + i, c) for i in range(20)])
        os.makedirs(os.path.dirname(rd._guard_path("s1")), exist_ok=True)
        rd._guard_store("s1", {"v": 2, "n": 1, "ev": 1, "sub": 0})   # what 0.3.0 before this saved
        saved, rd.GUARD_READ_BUDGET = rd.GUARD_READ_BUDGET, 3000
        try:
            said = [self.hook(path) for _ in range(8)]
        finally:
            rd.GUARD_READ_BUDGET = saved
        self.assertEqual(said, [None] * 8)
        self.assertNotIn("partial", self.state())
        c2 = [user("s1", "uq", "next", 90, c), asst("s1", "rq", 91, c, stop="refusal"),
              refusal("s1", "rq", 92, "uq", c)]
        self.put("s1", c2, mode="a")
        self.assertIn("2nd decline", self.hook(path))        # and a new one is still news

    def test_states_go_when_unused_for_long_not_when_others_arrive(self):
        path = self.declined()
        self.assertIsNotNone(self.hook(path))
        d = os.path.dirname(rd._guard_path("s1"))
        for i in range(30):
            rd._guard_store(f"other-{i}", {"v": rd.GUARD_VERSION})
        saved = rd.GUARD_KEEP
        old = rd._guard_path("old")
        rd._guard_store("old", {"v": rd.GUARD_VERSION})
        os.utime(old, (time.time() - rd.GUARD_TTL_S - 60,) * 2)
        try:
            rd.GUARD_KEEP = 1000
            rd._guard_store("newest", {"v": rd.GUARD_VERSION})
        finally:
            rd.GUARD_KEEP = saved
        self.assertTrue(os.path.exists(rd._guard_path("s1")))
        self.assertFalse(os.path.exists(old))
        self.assertIsNone(self.hook(path))                   # no second warning
        self.assertTrue(os.listdir(d))

    def test_a_profile_of_an_unexpected_shape_costs_its_figures_not_the_warning(self):
        path = self.declined()
        os.makedirs(rd.REPORT_DIR, exist_ok=True)
        with open(os.path.join(rd.REPORT_DIR, "profile.json"), "w") as fh:
            json.dump({"events": 3, "p_after_refuse": 5, "p_after_ok": [1], "runs": {"(none)": 2}}, fh)
        self.assertIn("1st decline", self.hook(path))

    def test_untouched_subagent_logs_are_not_reopened_each_turn(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        for i in range(40):
            self.subagent("s1", f"ag{i}", [asst("s1", f"k{i}", 2, c)])
        self.hook(path)
        sums, real = [], rd._tail_sum
        rd._tail_sum = lambda f, off: sums.append(f) or real(f, off)
        try:
            self.put("s1", [user("s1", "u2", "next", 3, c), asst("s1", "r2", 4, c)], mode="a")
            self.hook(path)
        finally:
            rd._tail_sum = real
        self.assertEqual(sums, [path, path])                 # checked, then re-stamped: main only

    def test_the_latch_is_named_only_while_the_session_is_on_the_fallback_model(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c),
                               user("s1", "u2", REFUSED, 2, c),
                               refusal("s1", "r2", 3, "u2", c, orig="m-new", fallback="m-old"),
                               asst("s1", "r3", 4, c, model="m-old")])
        self.assertIn("from m-new to m-old", self.hook(path))
        # The person switches with /model; then a decline of the model they chose.
        self.put("s1", [user("s1", "u4", "go", 5, c), asst("s1", "r4", 6, c, model="m-user"),
                        user("s1", "u5", "next", 7, c), asst("s1", "r5", 8, c, model="m-user", stop="refusal"),
                        refusal("s1", "r5", 9, "u5", c, orig="m-user")], mode="a")
        msg = self.hook(path)
        self.assertNotIn("m-user", [w for line in msg.splitlines() if "moved this session" in line
                                    for w in line.split()])
        self.assertNotIn("refusal fallback", msg)

    def test_a_resumed_session_whose_only_declines_were_subagents_says_so(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        self.subagent("s1", "a1", [asst("s1", "k1", 2, c, stop="refusal")])
        self.hook(path, "s1", "--surface", "mod")
        rc, out = self.run_cli("guard", "--surface", "mod", stdin=json.dumps(
            {"session_id": "s1", "transcript_path": path, "cwd": c,
             "hook_event_name": "SessionStart", "source": "resume"}))
        msg = json.loads(out)["systemMessage"]
        self.assertIn("1 subagent decline", msg)
        self.assertNotIn("/excise", msg)


class Forensics(Compact):
    SHORT = "plate table for run 7 at 37C please"            # short, and not a control token

    def run_from(self, cwd, *argv, env=None):
        saved, here = dict(os.environ), os.getcwd()
        os.environ.update(env or {})
        os.chdir(cwd)
        try:
            return self.run_cli(*argv)
        finally:
            os.chdir(here)
            os.environ.clear()
            os.environ.update(saved)

    def test_trace_names_a_control_token_and_prints_no_other_refused_text_by_default(self):
        c = self.cwd
        self.put("s1", [user("s1", "u1", self.SHORT, 0, c), asst("s1", "r1", 1, c, stop="refusal"),
                        refusal("s1", "r1", 2, "u1", c), user("s1", "u2", "continue", 3, c),
                        asst("s1", "r2", 4, c, stop="refusal"), refusal("s1", "r2", 5, "u2", c)])
        rc, out = self.run_cli("trace", "--session", "s1", "--limit", "5")
        self.assertNotIn(self.SHORT, out)
        self.assertIn("'continue'", out)                     # naming it is the finding
        rc, out = self.run_cli("trace", "--session", "s1", "--limit", "5", "--inline-chars", "60")
        self.assertIn(self.SHORT, out)                        # asked for, it is shown

    def test_session_reads_the_session_named_from_anywhere_and_never_another(self):
        self.declined()
        elsewhere = os.path.join(self.tmp, "elsewhere")
        os.makedirs(elsewhere)
        rc, out = self.run_from(elsewhere, "session", "--session", "s1")
        self.assertIn("refusal events    1", out)
        self.assertNotIn("clean so far", out)
        rc, out = self.run_from(elsewhere, "session", "--live", env={"CLAUDE_CODE_SESSION_ID": "s1"})
        self.assertTrue(out.startswith("session s1"), out)
        rc, out = self.run_from(elsewhere, "session", "--session", "nope")
        self.assertEqual(rc, 1)
        self.assertIn("no transcript", out)

    def test_a_category_report_holds_that_category_alone_and_counts_one_way(self):
        c = self.cwd
        cy = asst("s1", "rc", 4, c, stop="refusal")
        cy["message"]["stop_details"]["category"] = "cyber"
        cyr = refusal("s1", "rc", 5, "u3", c)
        cyr["apiRefusalCategory"] = "cyber"
        self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c),
                        user("s1", "u2", REFUSED, 2, c), asst("s1", "rb", 3, c, stop="refusal"),
                        refusal("s1", "rb", 3, "u2", c), user("s1", "u3", "next", 4, c), cy, cyr,
                        user("s1", "u4", "again", 6, c),
                        refusal("s1", "rf", 7, "u4", c, fallback="m-old")])   # rescued: no turn
        rc, out = self.run_cli("report", "--category", "bio")
        self.assertEqual(rc, 0)
        self.assertIn("2 declines / 2 refused requests in 1 incident", out)
        js = sorted(glob.glob(os.path.join(rd.REPORT_DIR, "fp-report-bio-*.json")))[-1]
        with open(js) as fh:
            rep = json.load(fh)
        ids = [r["request_id"] for i in rep["incidents"] for r in i["requests"]]
        self.assertEqual(sorted(ids), ["rb", "rf"])           # not the cyber one
        self.assertEqual(rep["refused_requests"], len(ids))

    def test_a_memory_file_with_a_line_of_blanks_is_scanned_at_once(self):
        f = os.path.join(self.tmp, "MEMORY.md")
        with open(f, "w") as fh:
            fh.write("# notes\n" + " " * 50_000 + "\n- " + REFUSED + "\n")
        t0 = time.perf_counter()
        hits = rd.memory_leaks([f], {rd._sha12(REFUSED)})
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertEqual([h[1] for h in hits], [3])          # found, by line, not printed


# ---------------------------------------------------------------- proxy, reader, watch: review

class RawUpstream:
    """An upstream that answers each request with bytes a test chooses, on loopback."""

    def __init__(self, answer):
        self.answer, self.sock = answer, socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            with c:
                data = b""
                while b"\r\n\r\n" not in data:
                    d = c.recv(65536)
                    if not d:
                        break
                    data += d
                n = int(re.search(rb"(?i)content-length:\s*(\d+)", data).group(1)) if b"ength" in data else 0
                while len(data.partition(b"\r\n\r\n")[2]) < n:
                    data += c.recv(65536)
                c.sendall(self.answer(data))

    def close(self):
        self.sock.close()


def ask(port, request: bytes, timeout=5.0) -> bytes:
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.sendall(request)
    out = b""
    try:
        while True:
            d = s.recv(65536)
            if not d:
                break
            out += d
    except socket.timeout:
        out += b"<<timeout>>"
    s.close()
    return out


class ProxyReview(unittest.TestCase):
    def relay(self, answer, request):
        up = RawUpstream(answer)
        signals = []
        px = serve(proxy.ProxyServer(("127.0.0.1", 0), {"openai": ("openai", f"http://127.0.0.1:{up.port}")},
                                     signals.append, timeout_s=5))
        try:
            return ask(px.server_address[1], request), signals
        finally:
            px.shutdown()
            px.server_close()
            up.close()

    def test_an_early_hint_is_read_past_and_the_answer_relayed(self):
        body = b'{"choices":[{"finish_reason":"stop","message":{"content":"hi"}}]}'
        got, sig = self.relay(
            lambda req: b"HTTP/1.1 103 Early Hints\r\nLink: </x>; rel=preload\r\n\r\n"
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                        b"Connection: close\r\n\r\n%s" % (len(body), body),
            b"POST /openai/v1/x HTTP/1.1\r\nHost: p\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
        self.assertTrue(got.startswith(b"HTTP/1.1 200"), got[:80])
        self.assertIn(b'"hi"', got)
        self.assertEqual(sig[0]["status"], 200)

    def test_head_keeps_its_length_and_204_carries_none(self):
        got, _ = self.relay(lambda req: b"HTTP/1.1 200 OK\r\nContent-Length: 12345\r\n\r\n",
                            b"HEAD /openai/v1/x HTTP/1.1\r\nHost: p\r\nConnection: close\r\n\r\n")
        self.assertIn(b"Content-Length: 12345", got)
        got, _ = self.relay(lambda req: b"HTTP/1.1 204 No Content\r\n\r\n",
                            b"POST /openai/v1/x HTTP/1.1\r\nHost: p\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        self.assertTrue(got.startswith(b"HTTP/1.1 204"))
        self.assertNotIn(b"Content-Length", got)
        self.assertNotIn(b"Transfer-Encoding", got)

    def test_an_http10_client_gets_a_body_it_can_read(self):
        got, _ = self.relay(lambda req: b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
                            b"POST /openai/v1/x HTTP/1.0\r\nContent-Length: 0\r\n\r\n")
        head, _, body = got.partition(b"\r\n\r\n")
        self.assertNotIn(b"chunked", head)
        self.assertEqual(body, b"hello")

    def test_a_path_that_is_not_ascii_gets_an_answer(self):
        got, _ = self.relay(lambda req: b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
                            b"GET /openai/v1/\xe9t\xe9 HTTP/1.1\r\nHost: p\r\nConnection: close\r\n\r\n")
        self.assertTrue(got.startswith(b"HTTP/1.1 400"), got[:60])

    def test_upstreams_are_checked_when_the_proxy_starts(self):
        for bad in ("openai:x=http://127.0.0.1:99999", "openai=https://user:secret@api.example.com",
                    "anthropic=http://api.anthropic.com", "openai=ftp://x"):
            with self.assertRaises(SystemExit) as cm:
                proxy.parse_routes([bad])
            self.assertNotIn("secret", str(cm.exception))
        self.assertEqual(proxy.parse_routes(["openai:local=http://127.0.0.1:11434"])["local"][1],
                         "http://127.0.0.1:11434")
        proxy.parse_routes(["openai:l=http://localhost:1", "openai:v6=http://[::1]:1"])

    def test_a_terminal_that_stops_reading_never_stalls_the_relay(self):
        release, shown = threading.Event(), []
        log = proxy.SignalLog(None, lambda sig: (release.wait(10), shown.append(sig)))
        t0 = time.monotonic()
        for i in range(proxy.SignalLog.QUEUE_MAX + 50):
            log({"i": i})
        self.assertLess(time.monotonic() - t0, 2.0)          # no call waited on the display
        self.assertGreater(log.dropped, 0)                   # displays past the bound: dropped
        release.set()
        log.drain()
        self.assertTrue(shown)

    def test_a_bare_log_file_name_is_fine_and_a_busy_port_is_one_line(self):
        d = tempfile.mkdtemp()
        here = os.getcwd()
        try:
            os.chdir(d)
            proxy.SignalLog("signals.jsonl")({"x": 1})
            self.assertTrue(os.path.exists(os.path.join(d, "signals.jsonl")))
            busy = socket.socket()
            busy.bind(("127.0.0.1", 0))
            busy.listen(1)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = proxy.main(["--port", str(busy.getsockname()[1]), "--log", "s.jsonl"])
            busy.close()
            self.assertEqual(rc, 2)
            self.assertEqual(len(err.getvalue().strip().splitlines()), 1, err.getvalue())
        finally:
            os.chdir(here)
            shutil.rmtree(d, ignore_errors=True)


class ReaderReview(unittest.TestCase):
    def test_openai_failures_are_never_ok(self):
        failed = providers.ResponseReader("openai", "text/event-stream")
        failed.feed(b'data: {"type":"response.failed","response":{"id":"r","status":"failed",'
                    b'"error":{"code":"server_error"}}}\n\n')
        self.assertEqual((failed.close().kind, failed.outcome.reason), ("error", "server_error"))
        policy = providers.ResponseReader("openai", "text/event-stream")
        policy.feed(b'data: {"type":"error","code":"content_policy_violation","message":"no"}\n\n')
        self.assertEqual(policy.close().kind, "filtered")

    def test_a_body_that_would_not_parse_is_unknown_and_mislabeled_streams_are_read(self):
        r = providers.ResponseReader("openai", "application/json")
        r.feed(b"<html>bad gateway</html>")
        self.assertEqual(r.close().kind, "unknown")
        r = providers.ResponseReader("openai", "text/plain")
        r.feed(b'data: {"choices":[{"finish_reason":"content_filter"}]}\n\ndata: [DONE]\n\n')
        self.assertEqual(r.close().kind, "filtered")
        r = providers.ResponseReader("openai", "application/x-ndjson")
        r.feed(b'{"id":"a"}\n{"choices":[{"finish_reason":"content_filter"}]}\n')
        self.assertEqual(r.close().kind, "filtered")

    def test_a_long_event_arriving_in_pieces_is_read_in_linear_time(self):
        event = b'data: {"type":"message_delta","delta":{"stop_reason":"refusal"},"pad":"' \
            + b"x" * (8 << 20) + b'"}\n\n'
        r = providers.ResponseReader("anthropic", "text/event-stream")
        t0 = time.monotonic()
        for i in range(0, len(event), 8192):
            r.feed(event[i:i + 8192])
        self.assertEqual(r.close().kind, "refusal")
        self.assertLess(time.monotonic() - t0, 1.5)

    def test_fields_of_an_unexpected_type_never_reach_a_signal(self):
        r = providers.ResponseReader("anthropic", "application/json")
        r.feed(json.dumps({"type": "message", "model": ["m"], "id": {"x": 1}, "stop_reason": "refusal",
                           "stop_details": {"category": ["bio", "chem"]}}).encode())
        d = r.close().as_dict()
        self.assertEqual((d["kind"], d["category"], d["model"], d["response_id"]), ("refusal", None, None, None))


class WatchReview(unittest.TestCase):
    def setUp(self):
        self.out = []
        self.w = watch.Watcher([], out=self.out.append)

    def test_declines_with_no_session_are_not_counted_as_one_run(self):
        for client in ("OpenAI/Python", "GeminiCLI/0.9"):
            self.w.handle({"agent": "proxy", "client": client, "kind": "filtered", "ts": "2026-01-01T00:00:00Z",
                           "request_id": f"r-{client}"})
        self.assertFalse(any("decline in this session" in o for o in self.out), self.out)

    def test_one_request_seen_by_the_proxy_and_the_transcript_is_reported_once(self):
        for agent in ("proxy", "claude-code"):
            self.w.handle({"agent": agent, "kind": "refusal", "session": "s1", "request_id": "req_9",
                           "ts": "2026-01-01T00:00:00Z"})
        self.assertEqual(sum(1 for o in self.out if "REFUSAL" in o), 1)

    def test_a_signal_of_odd_shape_is_shown_or_skipped_never_fatal(self):
        self.w.handle({"agent": "proxy", "kind": "refusal", "session": ["x"], "request_id": ["r"],
                       "category": ["bio"], "model": {"m": 1}, "ts": 5})
        self.assertTrue(self.out)

    def test_json_mode_notifies_too(self):
        sent, real = [], desktop.notify
        desktop.notify = lambda title, line, wait_s=0: sent.append(line)
        try:
            w = watch.Watcher([], out=lambda s: None, as_json=True, notify=True)
            w.handle({"agent": "claude-code", "kind": "refusal", "session": "s", "request_id": "r1", "ts": ""})
        finally:
            desktop.notify = real
        self.assertEqual(len(sent), 1)

    def test_a_rewrite_in_place_is_read_again_and_a_huge_read_is_spread_out(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "t.jsonl")
            with open(p, "w") as fh:
                fh.write('{"refusal": "r-old"}\n')
            t = watch.Tail(p, from_end=False, needles=(b"refusal",))
            self.assertEqual(len(t.lines()), 1)
            time.sleep(0.01)
            with open(p, "r+") as fh:                         # same inode, same length or more
                fh.write('{"refusal": "r-new"}\n{"refusal": "r-more"}\n')
            got = t.lines()
            self.assertIn(b'{"refusal": "r-new"}', got)
            with open(p, "w") as fh:
                for i in range(2000):
                    fh.write('{"refusal": "%s"}\n' % ("x" * 500))
            t = watch.Tail(p, from_end=False, needles=(b"refusal",))
            t.BUDGET = 100_000
            sizes = []
            while True:
                got = t.lines()
                if not got:
                    break
                sizes.append(sum(len(x) for x in got))
            self.assertGreater(len(sizes), 5)
            self.assertLessEqual(max(sizes), 100_000)
            self.assertEqual(sum(sizes), 2000 * len('{"refusal": "%s"}' % ("x" * 500)))
        finally:
            shutil.rmtree(d, ignore_errors=True)

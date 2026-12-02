"""Claude Code engine: regression tests on synthetic transcripts.  python3 -m unittest discover -s tests

Every fixture is synthetic and deliberately mundane. The point is the record SHAPES that
Claude Code writes -- deduped requestIds, retracted fallback records, system refusal
records, partial lines -- not any real refused content, which this repository never holds.
"""
import contextlib
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import refusectomy.claude_code as rd  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Synthetic. No default surface may print a refused message: only a bare control token
# such as "continue" is named, and `trace --inline-chars N` is the opt-in for short ones.
REFUSED = "please refactor the parser, add tests for it, and document every edge case"


def ts(i):
    return (T0 + timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def user(sid, uid, text, i, cwd):
    return {"type": "user", "uuid": uid, "sessionId": sid, "timestamp": ts(i), "cwd": cwd,
            "message": {"role": "user", "content": text}}


def asst(sid, rid, i, cwd, model="m-new", stop="end_turn"):
    msg = {"role": "assistant", "model": model, "stop_reason": stop,
           "content": [] if stop == "refusal" else [{"type": "text", "text": "ok"}],
           "usage": {"input_tokens": 1000, "output_tokens": 10,
                     "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}
    if stop == "refusal":
        msg["stop_details"] = {"type": "refusal", "category": "bio", "explanation": None}
    return {"type": "assistant", "uuid": f"a-{rid}", "sessionId": sid, "timestamp": ts(i),
            "cwd": cwd, "requestId": rid, "requestedModel": model, "message": msg,
            "serverClassifierRequest": f"cls-{rid}"}


def refusal(sid, rid, i, refused_uuid, cwd, orig="m-new", fallback=None):
    r = {"type": "system", "uuid": f"s-{rid}", "sessionId": sid, "timestamp": ts(i), "cwd": cwd,
         "subtype": "model_refusal_fallback" if fallback else "model_refusal_no_fallback",
         "requestId": rid, "originalModel": orig, "apiRefusalCategory": "bio",
         "apiRefusalExplanation": None, "refusedUserMessageUuid": refused_uuid,
         "content": "declined", "level": "warning"}
    if fallback:
        r.update(fallbackModel=fallback, scope="session", direction="retry", trigger="refusal")
    return r


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = (rd.TRANSCRIPT_ROOT, rd.REPORT_DIR, rd.GUARD_STATE)
        rd.TRANSCRIPT_ROOT = os.path.join(self.tmp, "projects")
        rd.REPORT_DIR = os.path.join(self.tmp, "reports")
        rd.GUARD_STATE = os.path.join(rd.REPORT_DIR, "guard-state.json")
        os.makedirs(rd.TRANSCRIPT_ROOT)
        self.cwd = os.path.join(self.tmp, "work", "proj")
        os.makedirs(self.cwd)
        self.proj = "-proj"

    def tearDown(self):
        rd.TRANSCRIPT_ROOT, rd.REPORT_DIR, rd.GUARD_STATE = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, sid, records, project=None):
        d = os.path.join(rd.TRANSCRIPT_ROOT, project or self.proj)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, sid + ".jsonl")
        with open(path, "w") as fh:
            for r in records:
                fh.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
        return path

    def fallback_session(self, sid="s1", rescued_only=False):
        """m-new works, declines once (record retracted), falls back to m-old and latches."""
        c = self.cwd
        recs = [user(sid, "u1", "start", 0, c), asst(sid, "r1", 1, c),
                user(sid, "u2", "next step", 2, c), asst(sid, "r2", 3, c),
                asst(sid, "r3", 4, c),
                user(sid, "u3", REFUSED, 5, c),
                # r4 on m-new was declined; the harness retracts its assistant record
                refusal(sid, "r4", 6, "u3", c, orig="m-new", fallback="m-old"),
                asst(sid, "r5", 7, c, model="m-old")]
        if not rescued_only:
            recs += [user(sid, "u4", "continue", 8, c),
                     asst(sid, "r6", 9, c, model="m-old", stop="refusal"),
                     refusal(sid, "r6", 10, "u4", c, orig="m-old"),
                     user(sid, "u5", "continue", 11, c),
                     asst(sid, "r7", 12, c, model="m-old")]
        return self.write(sid, recs)

    def run_cli(self, *argv, stdin=None):
        out, old = io.StringIO(), sys.stdin
        if stdin is not None:
            sys.stdin = io.StringIO(stdin)
        try:
            with contextlib.redirect_stdout(out):
                rc = rd.main(list(argv))
        finally:
            sys.stdin = old
        return rc, out.getvalue()

    def answered(self):
        events, turns, _ = rd.load_events(None)
        return events, [t for t in turns.values() if not t.synthetic and t.stop_reason is not None]

    def guard(self, sid):
        rc, out = self.run_cli("guard", "--session", sid, "--no-stdin")
        self.assertEqual(rc, 0)
        return json.loads(out)["systemMessage"] if out.strip() else None

    def subagent(self, sid, agent, records):
        d = os.path.join(rd.TRANSCRIPT_ROOT, self.proj, sid, "subagents")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"agent-{agent}.jsonl"), "w") as fh:
            for r in records:
                r = dict(r, isSidechain=True, agentId=agent)
                fh.write(json.dumps(r) + "\n")


class Parsing(Base):
    def test_dedupes_streamed_records_by_request_id(self):
        c = self.cwd
        self.write("s1", [asst("s1", "r1", 1, c), asst("s1", "r1", 2, c), asst("s1", "r2", 3, c)])
        _, turns, _ = rd.load_events(None)
        self.assertEqual(sorted(turns), ["r1", "r2"])

    def test_tolerates_partial_malformed_and_null_records(self):
        path = self.write("s1", [asst("s1", "r1", 1, self.cwd), '["a", "list"]', "{trunc"])
        with open(path, "ab") as fh:
            fh.write(b'\xff\xfe not utf-8\n')
            nul = refusal("s1", "r9", 3, "nope", self.cwd)
            nul["timestamp"] = None
            nul["cwd"] = None
            fh.write((json.dumps(nul) + "\n").encode())
            # a second event, so sorting has to compare the null timestamp with a real one
            fh.write((json.dumps(refusal("s1", "r8", 2, "nope", self.cwd)) + "\n").encode())
            fh.write(b'{"type": "assistant", "message": {"stop_reason": "end_tu')  # live, partial
        events, turns, _ = rd.load_events(None)
        self.assertEqual(list(turns), ["r1"])
        self.assertEqual([e.request_id for e in events], ["r9", "r8"])   # null sorts first
        self.assertEqual(events[0].cwd, "")


class Measures(Base):
    def test_first_decline_attributes_the_retracted_decline_and_ignores_latched_turns(self):
        self.fallback_session()
        events, ans = self.answered()
        rows = {r[0]: r for r in rd._first_decline(ans, events)}
        self.assertEqual(rows["m-new"][1:3], [1, 4])     # 3 clean requests + the declined one
        self.assertNotIn("m-old", rows)                   # every m-old turn is post-decline
        self.assertEqual(rows["m-new"][5:8], [1, 1, 0])   # started, declined, not by request 3

    def test_decline_without_a_warning_record_still_ends_the_clean_stretch(self):
        c = self.cwd
        self.write("s1", [asst("s1", "r1", 1, c), asst("s1", "r2", 2, c, stop="refusal"),
                          asst("s1", "r3", 3, c)])
        events, ans = self.answered()
        self.assertEqual(rd._first_decline(ans, events)[0][1:3], [1, 2])

    def test_fallback_outcomes_count_the_retry_then_the_latched_rest(self):
        self.fallback_session()
        events, ans = self.answered()
        fo = rd._fallback_outcomes(ans, events)
        self.assertEqual(fo["sessions"], 1)
        self.assertEqual(fo["retry"], {"end_turn": 1})
        self.assertEqual(fo["latched"], [1, 2])
        self.assertEqual(fo["latched_models"], {"m-old": 2})

    def test_poisson_interval_matches_garwood(self):
        lo, hi = rd._poisson_ci(10, 1000)
        self.assertAlmostEqual(lo * 1000, 4.7954, places=3)
        self.assertAlmostEqual(hi * 1000, 18.3904, places=3)
        lo, hi = rd._poisson_ci(0, 100)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi * 100, 3.6889, places=3)

    def test_timestamps_order_by_time_not_by_string(self):
        self.assertLess(rd._ts("2026-01-01T00:00:05Z"), rd._ts("2026-01-01T00:00:05.500Z"))
        self.assertGreater("2026-01-01T00:00:05Z", "2026-01-01T00:00:05.500Z")  # the trap
        self.assertEqual(rd._ts(None), rd._ts("garbage"))

    def test_confounds_survive_a_corpus_with_one_model(self):
        # Section 4 used a name defined only inside section 3's two-model branch.
        c = self.cwd
        self.write("s1", [user("s1", "u1", REFUSED, 0, c), asst("s1", "r1", 1, c, stop="refusal"),
                          refusal("s1", "r1", 2, "u1", c)] +
                   [asst("s1", f"k{i}", 3 + i, c) for i in range(5)])
        events, ans = self.answered()
        with contextlib.redirect_stdout(io.StringIO()):
            out = rd._print_confounds(ans, {}, lambda t: "b", events)
        self.assertIn("model_hazard", out)
        self.assertNotIn("paired_model", out)


class Guard(Base):
    def test_warns_on_a_decline_the_fallback_rescued(self):
        # The refused record is retracted and the retry succeeded: no refused turn at all.
        self.fallback_session(rescued_only=True)
        msg = self.guard("s1")
        self.assertIsNotNone(msg, "guard stayed silent through a fallback decline")
        self.assertIn("from m-new to m-old", msg)
        self.assertIn("/clear", msg)
        self.assertIsNone(self.guard("s1"), "warned twice for the same decline")

    def test_never_carries_refused_text(self):
        self.fallback_session()
        self.assertNotIn(REFUSED, self.guard("s1"))

    def test_corrupt_state_costs_a_rewarning_not_the_guard(self):
        self.fallback_session()
        own = rd._guard_path("s1")
        for target in (rd.GUARD_STATE, own):          # the legacy shared file, then our own
            for bad in ('{"s1": 7, "x": [1]}', '{"s1": {"n": "two"}}', '{"n": "two"}',
                        "{trunc", "[]"):
                for f in (rd.GUARD_STATE, own):
                    if os.path.exists(f):
                        os.remove(f)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "w") as fh:
                    fh.write(bad)
                self.assertIsNotNone(self.guard("s1"), (target, bad))

    def test_sessions_do_not_overwrite_each_others_state(self):
        self.fallback_session("s1")
        self.fallback_session("s2")
        self.assertIsNotNone(self.guard("s1"))
        self.assertIsNotNone(self.guard("s2"))
        self.assertIsNone(self.guard("s1"))

    def test_silent_on_clean_unknown_and_garbage(self):
        self.write("s1", [asst("s1", "r1", 1, self.cwd)])
        self.assertIsNone(self.guard("s1"))
        self.assertIsNone(self.guard("no-such-session"))
        for junk in ("{not json", '["list"]', ""):
            rc, out = self.run_cli("--cwd", self.cwd, "guard", stdin=junk)
            self.assertEqual((rc, out.strip()), (0, ""))

    def test_message_degrades_without_a_profile(self):
        msg = rd.guard_message(1, 1, ["bio"], "", 0, None, fallback=("m-new", "m-old"))
        self.assertIn("profile", msg)
        self.assertNotRegex(msg, r"\d+(?:\.\d+)?\s?%")


class ReviewRegressions(Base):
    """One test per finding of the 2026-12-01 adversarial review, built to its repro."""

    def test_01_a_synthetic_notice_never_replaces_or_joins_the_refused_record(self):
        c = self.cwd
        notice = asst("s1", "r1", 3, c, model="<synthetic>")
        self.write("s1", [user("s1", "u1", REFUSED, 1, c),
                          asst("s1", "r1", 2, c, stop="refusal"),   # empty: before any output
                          notice, refusal("s1", "r1", 4, "u1", c)])
        events, turns, _ = rd.load_events(None)
        self.assertFalse(turns["r1"].synthetic)
        self.assertTrue(events[0].joined)
        self.assertEqual(events[0].content_types, [])

    def test_02_the_report_names_a_decline_known_only_from_its_warning_record(self):
        self.fallback_session(rescued_only=True)
        events, turns, _ = rd.load_events(None)
        ref = [t for t in turns.values() if t.stop_reason == "refusal" and not t.synthetic]
        incs = rd._incidents(events, ref)
        self.assertEqual([[r["request_id"] for r in i["requests"]] for i in incs], [["r4"]])
        md = rd.render_fp_report(incs, ref, events, None)
        self.assertIn("`r4`", md)
        self.assertNotIn(REFUSED, md)

    def test_03_stickiness_is_sequenced_per_thread(self):
        c = self.cwd
        self.write("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c, stop="refusal"),
                          refusal("s1", "r1", 2, "u1", c), asst("s1", "r3", 6, c, stop="refusal")])
        self.subagent("s1", "a1", [asst("s1", "k1", 4, c)])   # between the two refusals
        self.run_cli("profile")
        with open(os.path.join(rd.REPORT_DIR, "profile.json")) as fh:
            self.assertEqual(json.load(fh)["p_after_refuse"], [1, 1])

    def test_04_content_types_are_the_union_of_streamed_records(self):
        a = asst("s1", "r1", 1, self.cwd, stop="refusal")
        b = asst("s1", "r1", 2, self.cwd, stop="refusal")
        a["message"]["content"] = [{"type": "thinking", "thinking": "x"}]
        b["message"]["content"] = [{"type": "text", "text": "y"}]
        self.write("s1", [a, b])
        _, turns, _ = rd.load_events(None)
        self.assertEqual(turns["r1"].content_types, ["thinking", "text"])

    def test_05_a_scoped_profile_never_overwrites_the_machine_profile(self):
        self.fallback_session()
        self.run_cli("profile")
        path = os.path.join(rd.REPORT_DIR, "profile.json")
        with open(path) as fh:
            whole = json.load(fh)
        self.run_cli("--cwd", "/nowhere/else", "profile")
        with open(path) as fh:
            self.assertEqual(json.load(fh), whole)
        self.assertTrue(glob.glob(os.path.join(rd.REPORT_DIR, "profile-*.json")))

    def test_06_slug_matches_claude_code(self):
        self.assertEqual(rd.slug_for("/tmp/x/my_proj"), "-tmp-x-my-proj")
        self.assertEqual(rd.slug_for("/a b/c.d"), "-a-b-c-d")
        self.assertEqual(rd._js_hash("hello"), 99162322)               # Java/JS hashCode
        self.assertEqual(rd._base36(abs(rd._js_hash("polygenelubricants"))), "zik0zk")
        out = rd.slug_for("/" + "x" * 250)
        self.assertEqual(out[:200], "-" + "x" * 199)       # slice(0, 200) of the slug
        self.assertRegex(out[200:], r"^-[0-9a-z]+$")

    def test_07_guard_sees_subagent_declines(self):
        c = self.cwd
        self.write("s1", [asst("s1", "r1", 1, c)])
        self.subagent("s1", "a1", [asst("s1", f"k{i}", 2 + i, c, stop="refusal") for i in range(2)])
        msg = self.guard("s1")
        self.assertIsNotNone(msg, "subagent declines were invisible")
        self.assertIn("subagent", msg)

    def test_09_the_memory_scan_matches_reflowed_refused_text(self):
        c, multi = self.cwd, "first line of the message\nsecond line of it here\nthird and last line"
        long = " ".join(f"word{i}" for i in range(150))
        recs = []
        for i, text in enumerate((multi, long, REFUSED + " ")):
            recs += [user("s1", f"u{i}", text, 3 * i, c),
                     asst("s1", f"r{i}", 3 * i + 1, c, stop="refusal"),
                     refusal("s1", f"r{i}", 3 * i + 2, f"u{i}", c)]
        self.write("s1", recs)
        events, _, _ = rd.load_events(None)
        refused = {x for e in events for x in (e.antecedent_sha, e.antecedent_nsha) if x}
        rewrapped = "first line of the\nmessage second line of it\nhere third and last line"
        note = "\n".join(["# kept", "", "> " + multi.replace("\n", "\n> "), "",
                          " ".join(multi.split()), "", "`" + long + "`", "", REFUSED, "",
                          rewrapped, ""])
        self.assertEqual(len(rd._leak_spans(note, refused)), 5)

    def test_10_a_forked_session_does_not_count_a_decline_twice(self):
        recs = [user("s1", "u1", REFUSED, 0, self.cwd),
                asst("s1", "r1", 1, self.cwd, stop="refusal"), refusal("s1", "r1", 2, "u1", self.cwd)]
        self.write("s1", recs)
        self.write("s2", [dict(r, sessionId="s2") for r in recs])
        events, _, _ = rd.load_events(None)
        self.assertEqual(len(events), 1)

    def test_11_newest_session_ignores_subagent_files(self):
        slug = rd.slug_for(self.cwd)
        self.write("s1", [asst("s1", "r1", 1, self.cwd)], project=slug)
        d = os.path.join(rd.TRANSCRIPT_ROOT, slug, "s1", "subagents")
        os.makedirs(d)
        agent = os.path.join(d, "agent-a1.jsonl")
        with open(agent, "w") as fh:
            fh.write("{}\n")
        os.utime(agent, (time.time() + 60, time.time() + 60))
        self.assertEqual(rd.newest_session(self.cwd)[0], "s1")

    def test_12_turns_remember_whether_the_record_carried_a_request_id(self):
        r = asst("s1", "r1", 1, self.cwd)
        del r["requestId"]
        self.write("s1", [r])
        _, turns, _ = rd.load_events(None)
        self.assertEqual([t.has_request_id for t in turns.values()], [False])

    def test_13_a_rescued_decline_cannot_hide_behind_earlier_retries(self):
        c = self.cwd
        base = [user("s1", "u1", "a", 0, c)] + \
               [asst("s1", f"r{i}", 1 + i, c, stop="refusal") for i in range(3)] + \
               [refusal("s1", "r2", 5, "u1", c)]
        self.write("s1", base)
        self.assertIsNotNone(self.guard("s1"))
        self.write("s1", base + [asst("s1", "r9", 6, c), user("s1", "u2", REFUSED, 7, c),
                                 refusal("s1", "r10", 8, "u2", c, fallback="m-old"),
                                 asst("s1", "r11", 9, c, model="m-old")])
        self.assertIsNotNone(self.guard("s1"))

    def test_16_remedy_renders_the_measured_explanation_count(self):
        c = self.cwd
        rec = refusal("s1", "r1", 2, "u1", c)
        rec["apiRefusalExplanation"] = "because"
        self.write("s1", [user("s1", "u1", REFUSED, 0, c), asst("s1", "r1", 1, c, stop="refusal"), rec])
        self.run_cli("profile")
        _, out = self.run_cli("remedy", "--category", "bio")
        self.assertIn("Supplied on 1 of 1", out)
        self.assertNotIn("Null on all", out)

    def test_18_config_dir_moves_the_transcript_root(self):
        out = subprocess.run([sys.executable, "-c", "import refusectomy.claude_code as rd; print(rd.TRANSCRIPT_ROOT)"],
                             env=dict(os.environ, CLAUDE_CONFIG_DIR="/x/cfg", PYTHONPATH=os.path.join(REPO, "src")), cwd=REPO,
                             capture_output=True, text=True).stdout.strip()
        self.assertEqual(out, os.path.join("/x/cfg", "projects"))

    def test_18_guard_prefers_the_payload_transcript_path(self):
        elsewhere = os.path.join(self.tmp, "elsewhere")
        os.makedirs(elsewhere)
        path = os.path.join(elsewhere, "s9.jsonl")
        with open(path, "w") as fh:
            for r in (user("s9", "u1", REFUSED, 0, self.cwd),
                      asst("s9", "r1", 1, self.cwd, stop="refusal"),
                      refusal("s9", "r1", 2, "u1", self.cwd)):
                fh.write(json.dumps(r) + "\n")
        _, out = self.run_cli("guard", stdin=json.dumps(
            {"session_id": "s9", "transcript_path": path, "cwd": self.cwd}))
        self.assertIn("systemMessage", out)


class Memory(Base):
    def test_finds_a_refused_message_in_memory_and_replaces_it_by_digest(self):
        self.fallback_session()
        events, _ = self.answered()
        refused = {e.antecedent_sha for e in events if e.antecedent_sha}
        memdir = os.path.join(rd.TRANSCRIPT_ROOT, self.proj, "memory")
        os.makedirs(memdir)
        note = os.path.join(memdir, "note.md")
        with open(note, "w") as fh:
            fh.write(f'# note\nIt was "{REFUSED}" and then "continue".\n')
        with open(os.path.join(self.cwd, "CLAUDE.md"), "w") as fh:
            fh.write(f"- {REFUSED}\n")
        files = rd.memory_files({self.cwd})
        self.assertIn(note, files)
        leaks = rd.memory_leaks(files, refused)
        self.assertEqual(sorted((os.path.basename(p), ln) for p, ln, *_ in leaks),
                         [("CLAUDE.md", 1), ("note.md", 2)])   # "continue" is a control token
        with open(note) as fh:
            t = fh.read()
        for a, b, d, n in reversed(rd._leak_spans(t, refused)):
            t = t[:a] + f"`sha256:{d}` ({n}c)" + t[b:]
        self.assertNotIn(REFUSED, t)
        self.assertEqual(rd._leak_spans(t, refused), [])


class EndToEnd(Base):
    def test_profile_remedy_audit_scan_session_report_on_a_fixture(self):
        self.fallback_session("s1")
        self.fallback_session("s2", rescued_only=True)
        c = self.cwd
        self.write("s3", [asst("s3", f"q{i}", i, c, model="m-old") for i in range(60)] +
                   [asst("s3", f"p{i}", 100 + i, c) for i in range(60)])
        for argv in (["profile"], ["remedy", "--category", "bio"], ["scan", "--json"],
                     ["session", "--session", "s1"], ["report", "--session", "s1"],
                     ["trace", "--session", "s1"]):
            rc, out = self.run_cli(*argv)
            self.assertIn(rc, (0, None), argv)
            self.assertNotIn(REFUSED, out, argv)
        prof = json.load(open(os.path.join(rd.REPORT_DIR, "profile.json")))
        self.assertIn("model_hazard", prof["confounds"])
        self.assertNotIn("paired_model", prof["confounds"])
        rc, out = self.run_cli("audit")
        lines = {l.split("]", 1)[1].strip().split("  ")[0]: l for l in out.splitlines()
                 if l.strip().startswith("[")}
        for check in ("profile reports controlled estimates, not marginal rates alone",
                      "models are compared only before each session's first decline",
                      "every fallback event names the model that declined",
                      "no memory or CLAUDE.md that loads into a session reproduces a refused message"):
            self.assertIn("[PASS]", lines.get(check, "missing"), check)
        prof["confounds"]["paired_model"] = {"models": ["a", "b"]}
        with open(os.path.join(rd.REPORT_DIR, "profile.json"), "w") as fh:
            json.dump(prof, fh)
        rc, out = self.run_cli("audit")
        self.assertIn("[FAIL] profile reports controlled estimates", out)
        self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

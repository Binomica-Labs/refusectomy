"""Excision: the decline's debris out, everything else kept, the copy resumable."""
import hashlib
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import refusectomy.claude_code as rd  # noqa: E402
from refusectomy import excise, watch, agents  # noqa: E402
from tests.test_claude_code import Base, user, asst, refusal, REFUSED, ts  # noqa: E402


def R(u, parent, typ, **kw):
    return {"uuid": u, "parentUuid": parent, "type": typ, "sessionId": "src", **kw}


def notice_turn(prefix, parent):
    """A decline as Claude Code writes it: declined response, refusal record, notice response,
    meta notice. Returns the records and the uuid the next message chains to."""
    return [R(f"{prefix}a", parent, "assistant", requestId=f"{prefix}q", message={"stop_reason": "refusal",
              "content": [{"type": "thinking"}]}),
            R(f"{prefix}s", f"{prefix}a", "system", subtype="model_refusal_no_fallback", requestId=f"{prefix}q"),
            R(f"{prefix}n", f"{prefix}s", "assistant", requestId=f"{prefix}q", requestedModel="<synthetic>",
              message={"stop_reason": "refusal", "content": [{"type": "text"}]}),
            R(f"{prefix}m", f"{prefix}n", "user", isMeta=True,
              message={"role": "user", "content": f"API Error: ... {rd.REFUSAL_NOTICE} ..."})], f"{prefix}m"


class Plan(unittest.TestCase):
    def test_removes_only_the_debris_and_relinks_the_chain(self):
        recs = [R("u1", None, "user", message={"role": "user", "content": "start"}),
                R("a1", "u1", "assistant", requestId="q1", message={"stop_reason": "end_turn", "content": []})]
        debris, tail = notice_turn("x", "a1")
        recs += debris + [R("u2", tail, "user", message={"role": "user", "content": "continue"}),
                          R("a2", "u2", "assistant", requestId="q2", message={"stop_reason": "end_turn", "content": []})]
        fork, n = excise.excise_records(recs, "src", "new")
        self.assertEqual([r.get("uuid") for r in fork[1:]], ["u1", "a1", "u2", "a2"])
        self.assertEqual(next(r for r in fork if r.get("uuid") == "u2")["parentUuid"], "a1")
        self.assertEqual(fork[0], {"type": "derived-from", "v": 1, "sessionId": "new",
                                   "sessions": [{"id": "src", "type": "claude_code_session", "via": "fork"}]})
        self.assertEqual({r["sessionId"] for r in fork}, {"new"})
        self.assertEqual(excise.verify(recs, fork), [])
        self.assertEqual((n["declined_records"], n["notice_responses"], n["refusal_records"], n["meta_notices"]),
                         (1, 1, 1, 1))

    def test_a_declined_tool_call_and_its_result_go_together(self):
        recs = [R("u1", None, "user", message={"role": "user", "content": "go"}),
                R("a1", "u1", "assistant", requestId="q1", message={"stop_reason": "refusal", "content": [
                    {"type": "tool_use", "id": "bad"}]}),
                R("r1", "a1", "user", message={"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "bad"}, {"type": "tool_result", "tool_use_id": "fine"}]}),
                R("u2", "r1", "user", message={"role": "user", "content": "next"})]
        fork, n = excise.excise_records(recs, "src", "new")
        mixed = next(r for r in fork if r.get("uuid") == "r1")
        self.assertEqual([b["tool_use_id"] for b in mixed["message"]["content"]], ["fine"])
        self.assertEqual((n["tool_results"], n["tool_calls_that_ran"]), (1, 1))
        self.assertEqual(mixed["parentUuid"], "u1")

    def test_streamed_siblings_of_a_declined_request_go_too(self):
        recs = [R("u1", None, "user", message={"role": "user", "content": "go"}),
                R("a1", "u1", "assistant", requestId="q1", message={"stop_reason": None, "content": [{"type": "text"}]}),
                R("a2", "a1", "assistant", requestId="q1", message={"stop_reason": "refusal", "content": [{"type": "text"}]}),
                R("u2", "a2", "user", message={"role": "user", "content": "again"})]
        fork, _ = excise.excise_records(recs, "src", "new")
        self.assertEqual([r.get("uuid") for r in fork[1:]], ["u1", "u2"])
        self.assertEqual(fork[-1]["parentUuid"], "u1")

    def test_your_words_are_kept_even_when_they_quote_the_notice(self):
        quoting = R("u2", "u1", "user", message={"role": "user", "content": f"why '{rd.REFUSAL_NOTICE}'?"})
        recs = [R("u1", None, "user", message={"role": "user", "content": "a"}), quoting]
        debris, _ = notice_turn("x", "u2")
        fork, _ = excise.excise_records(recs + debris, "src", "new")
        self.assertIn(quoting["message"], [r.get("message") for r in fork])

    def test_a_fallback_retry_is_kept_and_relinked(self):
        recs = [R("u1", None, "user", message={"role": "user", "content": "go"}),
                R("s1", "u1", "system", subtype="model_refusal_fallback", requestId="gone"),
                R("a1", "s1", "assistant", requestId="retry", message={"stop_reason": "end_turn", "content": []})]
        fork, _ = excise.excise_records(recs, "src", "new")
        self.assertEqual([(r.get("uuid"), r.get("parentUuid")) for r in fork[1:]], [("u1", None), ("a1", "u1")])


class Copies(Base):
    def declined(self, sid="s1"):
        c = self.cwd
        return self.write(sid, [user(sid, "u1", "start", 0, c), asst(sid, "r1", 1, c),
                                user(sid, "u2", REFUSED, 2, c), asst(sid, "r2", 3, c, stop="refusal"),
                                refusal(sid, "r2", 4, "u2", c), user(sid, "u3", "continue", 5, c),
                                asst(sid, "r3", 6, c)])

    def test_writes_beside_the_source_and_never_touches_it(self):
        path = self.declined()
        with open(path, "rb") as fh:
            before = hashlib.sha256(fh.read()).hexdigest()
        res = excise.make_clean_copy(path, "s1")
        self.assertTrue(res["written"])
        with open(path, "rb") as fh:
            self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), before)
        self.assertEqual(os.path.dirname(res["path"]), os.path.dirname(path))
        with open(res["path"]) as fh:
            first = json.loads(fh.readline())
        self.assertEqual(first["sessions"][0]["id"], "s1")
        self.assertEqual(excise.ledger()[-1]["fork_session"], res["fork_session"])
        self.assertFalse(excise.make_clean_copy(res["path"], res["fork_session"])["written"])  # nothing left

    def test_retires_only_its_own_unresumed_copies(self):
        path = self.declined()
        first = excise.make_clean_copy(path, "s1")
        again = excise.make_clean_copy(path, "s1")          # nothing new: that copy, not a second
        self.assertEqual((again["fork_session"], again.get("reused")), (first["fork_session"], True))
        self.assertTrue(os.path.exists(first["path"]))
        with open(path, "a") as fh:                          # the session went on
            fh.write(json.dumps(asst("s1", "r8", 8, self.cwd)) + "\n")
        second = excise.make_clean_copy(path, "s1")
        self.assertNotEqual(second["fork_session"], first["fork_session"])
        self.assertFalse(os.path.exists(first["path"]))      # an unresumed copy of ours: retired
        with open(second["path"], "a") as fh:                # the user resumed it: it grew
            fh.write(json.dumps(asst(second["fork_session"], "r9", 9, self.cwd)) + "\n")
        with open(path, "a") as fh:
            fh.write(json.dumps(asst("s1", "r10", 10, self.cwd)) + "\n")
        third = excise.make_clean_copy(path, "s1")
        self.assertTrue(os.path.exists(second["path"]))      # a resumed copy is a session now
        self.assertTrue(os.path.exists(third["path"]))

    def test_copied_history_is_credited_to_the_session_it_was_asked_in(self):
        path = self.declined("s1")
        for name in ("00000000-fork", "zzzzzzzz-fork"):       # sorts before and after the source
            res = excise.excise_records(excise._read(path), "s1", name)[0]
            res.append(asst(name, f"new-{name}", 7, self.cwd))
            self.write(name, res)
        _, turns, _ = rd.load_events(None)
        self.assertEqual(turns["r1"].session, "s1")
        self.assertEqual(turns["r3"].session, "s1")
        self.assertEqual(turns["new-zzzzzzzz-fork"].session, "zzzzzzzz-fork")

    def test_the_hook_writes_a_copy_and_names_it(self):
        self.declined()
        rc, out = self.run_cli("guard", "--session", "s1", "--no-stdin", "--excise")
        msg = json.loads(out)["systemMessage"]
        fork = excise.ledger()[-1]["fork_session"]
        self.assertIn(f"/resume {fork}", msg)
        self.assertNotIn(REFUSED, msg)

    def test_watch_excises_once_the_session_is_quiet(self):
        self.declined()
        lines = []
        w = watch.Watcher(agents.registry(self.tmp), since_minutes=10 ** 7, out=lines.append,
                          excise=True, quiet_s=0)
        w.discover()
        w.poll()
        self.assertTrue(any("/resume" in line for line in lines), lines)

    def test_profile_measures_what_happened_after_resume(self):
        path = self.declined()
        res = excise.make_clean_copy(path, "s1")
        from datetime import datetime, timedelta, timezone
        soon = lambda m: (datetime.now(timezone.utc) + timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        later = [dict(asst(res["fork_session"], "f1", 0, self.cwd), timestamp=soon(1)),
                 dict(asst(res["fork_session"], "f2", 0, self.cwd, stop="refusal"), timestamp=soon(2))]
        with open(res["path"], "a") as fh:
            for r in later:
                fh.write(json.dumps(r) + "\n")
        self.run_cli("profile")
        with open(os.path.join(rd.REPORT_DIR, "profile.json")) as fh:
            ex = json.load(fh)["excision"]
        self.assertEqual((ex["resumed"], ex["declined_again"], ex["declined_within_3"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()

"""The Claude Code plugin's side of the engine: the guard's `--surface mod`, the JSON that
`excise --json` hands the plugin, and the launcher the plugin runs.

The plugin's own module (hooks/refusectomy.ts) has its tests beside it, which run in
Claude Code's test kit: `claude plugin test .`.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import refusectomy  # noqa: E402
import refusectomy.claude_code as rd  # noqa: E402
from refusectomy import desktop, excise  # noqa: E402
from tests.test_claude_code import REFUSED, asst, refusal, user  # noqa: E402
from tests.test_hardening import Compact, R, compact  # noqa: E402

MOD = ("--surface", "mod")


class Surface(Compact):
    def guard(self, path, *flags, **payload):
        rc, out = self.run_cli("guard", *flags, stdin=json.dumps(
            {"session_id": "s1", "transcript_path": path, "cwd": self.cwd, **payload}))
        self.assertEqual(rc, 0)
        return json.loads(out) if out.strip() else None

    def state(self):
        with open(rd._guard_path("s1")) as fh:
            return json.load(fh)

    def setUp(self):
        super().setUp()
        self.sent, self.real = [], desktop.notify
        desktop.notify = lambda title, line, wait_s=0: self.sent.append(line)

    def tearDown(self):
        desktop.notify = self.real
        super().tearDown()

    def test_a_turn_a_refusal_ended_is_shown_by_the_plugin_at_once(self):
        path = self.declined()
        out = self.guard(path, *MOD, hook_event_name="StopFailure", error="invalid_request")
        self.assertIn("1st decline", out["systemMessage"])
        self.assertNotIn(REFUSED, json.dumps(out))
        self.assertEqual(out["refusectomy"], {"session": "s1", "declines": 1, "subagentDeclines": 0})
        self.assertNotIn("owed", self.state())                # shown now, so nothing is owed
        self.assertEqual(len(self.sent), 1)                    # and the desktop notification too
        self.assertNotIn(REFUSED, self.sent[0])
        again = self.guard(path, *MOD)                         # once: then only the count
        self.assertEqual(again, {"refusectomy": {"session": "s1", "declines": 1, "subagentDeclines": 0}})

    def test_the_plugin_is_pointed_at_excise_and_no_copy_is_made_in_the_hook(self):
        path = self.declined()
        os.makedirs(rd.REPORT_DIR, exist_ok=True)
        with open(os.path.join(rd.REPORT_DIR, "config.json"), "w") as fh:
            json.dump({"excise": True}, fh)
        msg = self.guard(path, *MOD)["systemMessage"]
        self.assertIn("/excise switches to a clean", msg)
        self.assertNotIn("/resume", msg)
        # Its user may have no `refusectomy` command on PATH.
        self.assertNotIn("refusectomy session --live", msg)
        self.assertNotIn("refusectomy profile", msg)
        self.assertEqual(excise.ledger(), [])

    def test_a_warning_an_older_settings_hook_owes_is_shown_once_with_one_notification(self):
        path = self.declined()
        # Claude Code runs the settings hook first: it counts the decline, notifies, owes.
        self.assertIsNone(self.guard(path, hook_event_name="StopFailure"))
        self.assertEqual(len(self.sent), 1)
        self.assertIs(self.state().get("owed"), True)
        # Then the plugin: it shows what is owed, and does not notify a second time.
        out = self.guard(path, *MOD, hook_event_name="StopFailure")
        self.assertIn("1st decline", out["systemMessage"])
        self.assertEqual(len(self.sent), 1)
        self.assertNotIn("owed", self.state())
        self.assertIsNone(self.guard(path))                    # the settings hook's next Stop
        self.assertNotIn("systemMessage", self.guard(path, *MOD))

    def test_notifications_off_holds_for_the_plugin_too(self):
        path = self.declined()
        os.makedirs(rd.REPORT_DIR, exist_ok=True)
        with open(os.path.join(rd.REPORT_DIR, "config.json"), "w") as fh:
            json.dump({"notify": False}, fh)
        self.assertIsNotNone(self.guard(path, *MOD, hook_event_name="StopFailure"))
        self.assertEqual(self.sent, [])

    def test_a_decline_the_fallback_rescued_raises_no_notification(self):
        path = self.declined()
        self.assertIsNotNone(self.guard(path, *MOD, hook_event_name="Stop"))
        self.assertEqual(self.sent, [])

    def test_resuming_a_declined_session_names_excise(self):
        path = self.declined()
        self.assertIsNotNone(self.guard(path, *MOD))
        msg = self.guard(path, *MOD, hook_event_name="SessionStart", source="resume")["systemMessage"]
        self.assertIn("already carries", msg)
        self.assertIn("/excise", msg)

    def test_a_look_gives_the_count_and_leaves_the_news_for_the_next_check(self):
        # The plugin installed or reloaded mid-session: no hook payload, just the id.
        path = self.declined()
        rc, out = self.run_cli("guard", *MOD, "--peek", "--session", "s1", "--no-stdin")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out),
                         {"refusectomy": {"session": "s1", "declines": 1, "subagentDeclines": 0}})
        self.assertFalse(os.path.exists(rd._guard_path("s1")))   # nothing stored
        self.assertEqual(self.sent, [])
        self.assertIn("1st decline", self.guard(path, *MOD)["systemMessage"])

    def test_a_look_at_a_session_with_no_transcript_yet_says_nothing(self):
        rc, out = self.run_cli("guard", *MOD, "--peek", "--session", "s-new", "--no-stdin")
        self.assertEqual((rc, out), (0, ""))

    def test_where_excise_cannot_be_run_it_is_not_offered(self):
        path = self.declined()
        msg = self.guard(path, *MOD, "--excise-command", "")["systemMessage"]
        self.assertIn("1st decline", msg)
        self.assertNotIn("/excise", msg)
        self.assertNotIn("refusectomy profile", msg)            # still no command-line hints
        self.assertNotIn("refusectomy session --live", msg)

    def test_a_clean_session_reports_its_zero_count_and_nothing_else(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        self.assertEqual(self.guard(path, *MOD),
                         {"refusectomy": {"session": "s1", "declines": 0, "subagentDeclines": 0}})
        self.assertIsNone(self.guard(path))                    # a settings hook prints nothing

    def test_a_resume_is_warned_about_once_however_many_guards_run(self):
        path = self.declined()
        self.assertIsNotNone(self.guard(path))                 # counted on an earlier turn
        # Claude Code runs an older settings hook first, then the plugin, on one resume.
        first = self.guard(path, hook_event_name="SessionStart", source="resume")
        self.assertIsNotNone(first)
        second = self.guard(path, *MOD, hook_event_name="SessionStart", source="resume")
        self.assertNotIn("systemMessage", second)
        self.assertEqual(second["refusectomy"]["declines"], 1)  # the status line still has it
        # A resume later on is warned about again.
        st = self.state()
        st["resume_warned"] -= rd.RESUME_QUIET_S + 1
        with open(rd._guard_path("s1"), "w") as fh:
            json.dump(st, fh)
        self.assertIn("already carries", self.guard(path, *MOD, hook_event_name="SessionStart",
                                                     source="resume")["systemMessage"])

    def test_a_new_decline_on_resume_is_never_held_back(self):
        path = self.declined()
        self.assertIsNotNone(self.guard(path, hook_event_name="SessionStart", source="resume"))
        self.put("s1", [asst("s1", "r9", 9, self.cwd, stop="refusal")], mode="a")
        out = self.guard(path, *MOD, hook_event_name="SessionStart", source="resume")
        self.assertIn("systemMessage", out)

    def test_subagent_only_declines_do_not_offer_excise(self):
        c = self.cwd
        path = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        self.subagent("s1", "a1", [asst("s1", "k1", 2, c, stop="refusal")])
        out = self.guard(path, *MOD)
        self.assertIn("subagent", out["systemMessage"])
        self.assertNotIn("/excise", out["systemMessage"])
        self.assertEqual(out["refusectomy"]["declines"], 0)
        self.assertEqual(out["refusectomy"]["subagentDeclines"], 1)


class ExciseJson(Compact):
    def excise(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = excise.main(list(argv))
        return rc, json.loads(out.getvalue())

    def test_a_written_copy_comes_with_its_summary(self):
        self.declined()
        rc, res = self.excise("--session", "s1", "--cwd", self.cwd, "--json")
        self.assertEqual(rc, 0)
        self.assertTrue(res["written"])
        self.assertTrue(res["summary"].startswith(f"clean copy {res['fork_session']} -- removed"))
        self.assertNotIn(REFUSED, json.dumps(res))

    def test_a_session_with_nothing_to_remove_has_no_summary(self):
        c = self.cwd
        self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        rc, res = self.excise("--session", "s1", "--cwd", self.cwd, "--json")
        self.assertFalse(res["written"])
        self.assertNotIn("summary", res)

    def test_a_session_that_is_not_there_is_an_error_in_json_too(self):
        rc, res = self.excise("--session", "nope", "--cwd", self.cwd, "--json")
        self.assertEqual(rc, 2)
        self.assertEqual(res, {"error": "no such session transcript", "source_session": "nope"})


GUARD_SAID = json.dumps({"systemMessage": "refusectomy: 1st decline in this session (bio).",
                         "suppressOutput": True})


def own_notices():
    """A declined session carrying this tool's own warnings, as Claude Code records them,
    beside look-alikes that are not its warnings and must stay."""
    return [
        R("u1", None, "user", message={"role": "user", "content": "start"}),
        R("a1", "u1", "assistant", requestId="q1",
          message={"stop_reason": "end_turn", "content": [{"type": "text", "text": "fine"}]}),
        R("u2", "a1", "user", message={"role": "user", "content": REFUSED}),
        R("a2", "u2", "assistant", requestId="q2", message={"stop_reason": "refusal", "content": []}),
        R("s2", "a2", "system", subtype="model_refusal_no_fallback", requestId="q2"),
        # An older settings hook's Stop warning: the record of its run, and its message.
        R("h1", "s2", "attachment", attachment={"type": "hook_success", "hookEvent": "Stop",
                                                 "toolUseID": "t1", "command": "command hook",
                                                 "stdout": GUARD_SAID, "exitCode": 0}),
        R("h2", "h1", "attachment", attachment={"type": "hook_system_message", "hookEvent": "Stop",
                                                 "toolUseID": "t1",
                                                 "content": "refusectomy: 1st decline in this session (bio)."}),
        # The plugin's line in the transcript, kept under the plugin's name.
        R("p1", "h2", "system", subtype="informational", level="info",
          content="refusectomy: this session already carries 1 decline (bio)."),
        # An earlier /excise: the line echoing it, and its answer under the plugin's name.
        R("x1", "p1", "system", subtype="local_command",
          content="<command-name>/excise</command-name>\n            "
                  "<command-message>excise</command-message>\n            <command-args></command-args>"),
        R("x2", "x1", "system", subtype="local_command",
          content="<local-command-stdout>refusectomy: moving this window to a clean copy of the "
                  "session (c1).</local-command-stdout>"),
        # Look-alikes, all kept: the person's words, the model's, another plugin's line,
        # another hook's message, and a hook run whose output is not the guard's.
        R("u3", "x2", "user", message={"role": "user", "content": "refusectomy: what does it do?"}),
        R("o1", "u3", "system", subtype="informational", level="info",
          content="other: refusectomy: was mentioned"),
        R("o2", "o1", "attachment", attachment={"type": "hook_system_message", "content": "lint: ok"}),
        R("o3", "o2", "attachment", attachment={"type": "hook_success",
                                                 "stdout": "refusectomy: plain words, not the guard's"}),
        R("o4", "o3", "system", subtype="local_command", content="refusectomy: not a notice kind"),
        R("o5", "o4", "system", subtype="local_command",
          content="<command-name>/model</command-name>\n            <command-args>opus</command-args>"),
        R("o6", "o5", "system", subtype="local_command",
          content="<local-command-stdout>other: refusectomy: moving</local-command-stdout>"),
        R("o7", "o6", "system", subtype="away_summary", content="refusectomy: the recap names it"),
        R("u4", "o7", "user", message={"role": "user",
                                       "content": "<command-name>/excise</command-name> is what I typed"}),
        R("a3", "u4", "assistant", requestId="q3",
          message={"stop_reason": "end_turn", "content": [{"type": "text", "text": "refusectomy: a tool"}]}),
    ]


class OwnNotices(Compact):
    def test_the_copy_leaves_out_this_tools_own_lines_and_nothing_like_them(self):
        recs = own_notices()
        path = self.put("s1", recs)
        res = excise.make_clean_copy(path, "s1")
        self.assertTrue(res["written"], res["problems"])
        got = excise._read(res["path"])
        self.assertEqual([r.get("uuid") for r in got[1:]],
                         ["u1", "a1", "u2", "u3", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "u4", "a3"])
        self.assertEqual(res["removed"]["own_notices"], 5)
        self.assertEqual(next(r for r in got if r.get("uuid") == "u3")["parentUuid"], "u2")
        want, n = excise.excise_records(recs, "s1", res["fork_session"])
        self.assertEqual(got, want)                          # the reference plan agrees
        self.assertEqual(res["removed"], n)
        self.assertEqual(excise.verify(recs, got), [])
        self.assertIn("5 of refusectomy's own line(s)", excise.describe(res))

    def test_warnings_alone_are_no_reason_for_a_copy(self):
        recs = [r for r in own_notices() if r["uuid"] not in ("a2", "s2")]
        path = self.put("s1", recs)
        res = excise.make_clean_copy(path, "s1")
        self.assertFalse(res["written"])


class Launcher(unittest.TestCase):
    """hooks/launch.py: the engine the plugin carries, run with `python3 -I`."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.plug = os.path.join(self.tmp, "plugin")
        os.makedirs(os.path.join(self.plug, "hooks"))
        shutil.copy(os.path.join(REPO, "hooks", "launch.py"), os.path.join(self.plug, "hooks"))
        shutil.copytree(os.path.join(REPO, "src"), os.path.join(self.plug, "src"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        cfg = os.path.join(self.tmp, "cfg")
        proj = os.path.join(cfg, "projects", "-p")
        os.makedirs(proj)
        self.transcript = os.path.join(proj, "s1.jsonl")
        c = "/p"
        with open(self.transcript, "w") as fh:
            for r in [user("s1", "u1", "start", 0, c), asst("s1", "r1", 1, c),
                      user("s1", "u2", REFUSED, 2, c), asst("s1", "r2", 3, c, stop="refusal")]:
                fh.write(compact(r) + "\n")
        # Never the real state directory, whatever the launcher decides.
        self.env = {k: v for k, v in os.environ.items() if k != "REFUSECTOMY_HOME"}
        # HOME and LOCALAPPDATA too: on macOS and Windows the default state folder is under
        # them, not XDG_STATE_HOME, and a test must never write to the real one.
        self.env.update(CLAUDE_CONFIG_DIR=cfg, XDG_STATE_HOME=os.path.join(self.tmp, "xdg"),
                        HOME=self.tmp, LOCALAPPDATA=self.tmp,
                        REFUSECTOMY_NOTIFY="0")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def default_state(self):
        """Where the engine keeps state by default on this platform, inside the test's home."""
        if sys.platform == "darwin":
            return os.path.join(self.tmp, "Library", "Application Support", "refusectomy")
        if os.name == "nt":
            return os.path.join(self.tmp, "refusectomy")
        return os.path.join(self.tmp, "xdg", "refusectomy")

    def run_hook(self, env):
        payload = {"session_id": "s1", "transcript_path": self.transcript, "cwd": "/p",
                   "hook_event_name": "Stop"}
        p = subprocess.run([sys.executable, "-I", os.path.join(self.plug, "hooks", "launch.py"),
                            "hook", "claude-code", "--surface", "mod"],
                           input=json.dumps(payload), capture_output=True, text=True, env=env,
                           cwd=self.tmp, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_it_runs_the_engine_it_carries(self):
        p = subprocess.run([sys.executable, "-I", os.path.join(self.plug, "hooks", "launch.py"),
                            "--version"], capture_output=True, text=True, env=self.env, timeout=60)
        self.assertEqual(p.stdout.strip(), f"refusectomy {refusectomy.__version__}")

    def test_state_goes_where_the_engine_puts_it_by_default(self):
        out = self.run_hook(self.env)
        self.assertIn("1st decline", out["systemMessage"])
        self.assertTrue(os.path.isfile(os.path.join(self.default_state(), "guard", "s1.json")))

    def test_a_reports_folder_beside_a_checkout_is_never_taken_for_the_state(self):
        # It once was, when the checkout had .git: then the plugin kept one record and the
        # command line another, and one decline was told twice.
        os.makedirs(os.path.join(self.plug, ".git"))
        os.makedirs(os.path.join(self.plug, "reports"))
        self.run_hook(self.env)
        self.assertTrue(os.path.isfile(os.path.join(self.default_state(), "guard", "s1.json")))
        self.assertEqual(os.listdir(os.path.join(self.plug, "reports")), [])

    def test_an_installed_copy_does_not_use_the_reports_it_was_copied_with(self):
        # Claude Code copies a plugin's folder, ignored files too, without .git: a reports/
        # there is a snapshot of the checkout's, so the state goes where it always goes.
        os.makedirs(os.path.join(self.plug, "reports"))
        self.run_hook(self.env)
        self.assertTrue(os.path.isfile(os.path.join(self.default_state(), "guard", "s1.json")))
        self.assertEqual(os.listdir(os.path.join(self.plug, "reports")), [])

    def test_refusectomy_home_wins_over_a_reports_folder(self):
        os.makedirs(os.path.join(self.plug, ".git"))
        os.makedirs(os.path.join(self.plug, "reports"))
        home = os.path.join(self.tmp, "home")
        self.run_hook(dict(self.env, REFUSECTOMY_HOME=home))
        self.assertTrue(os.path.isfile(os.path.join(home, "guard", "s1.json")))
        self.assertEqual(os.listdir(os.path.join(self.plug, "reports")), [])


class Manifest(unittest.TestCase):
    def load(self, *parts):
        with open(os.path.join(REPO, *parts)) as fh:
            return json.load(fh)

    def test_the_plugin_is_the_package_at_the_same_version(self):
        plugin = self.load(".claude-plugin", "plugin.json")
        self.assertEqual(plugin["name"], "refusectomy")
        self.assertEqual(plugin["version"], refusectomy.__version__)

    def test_the_repository_is_its_own_marketplace(self):
        market = self.load(".claude-plugin", "marketplace.json")
        self.assertEqual([(p["name"], p["source"]) for p in market["plugins"]], [("refusectomy", "./")])

    def test_the_hooks_module_named_is_there(self):
        modules = self.load("hooks", "hooks.json")["modules"]
        self.assertEqual(modules, ["./refusectomy.ts"])
        self.assertTrue(os.path.isfile(os.path.join(REPO, "hooks", "refusectomy.ts")))

    def test_the_readme_installs_it_in_one_line(self):
        with open(os.path.join(REPO, "README.md")) as fh:
            line = "/plugin install refusectomy --marketplace Binomica-Labs/refusectomy"
            self.assertTrue(line in fh.read(), "the README lacks the plugin's install line")


if __name__ == "__main__":
    unittest.main()


class DeclinedAgain(Compact):
    """A clean copy that declines too: the debris was not the cause, so nothing offers or
    makes another copy of it, and the advice is to start fresh."""

    def setUp(self):
        super().setUp()
        self.sent, self.real = [], desktop.notify
        desktop.notify = lambda title, line, wait_s=0: self.sent.append(line)
        self.source = self.declined()
        res = excise.make_clean_copy(self.source, "s1")
        self.assertTrue(res["written"], res["problems"])
        self.copy, self.copy_path = res["fork_session"], res["path"]

    def tearDown(self):
        desktop.notify = self.real
        super().tearDown()

    def decline_in_copy(self):
        c, sid = self.cwd, self.copy
        with open(self.copy_path, "a", encoding="utf-8") as fh:
            for r in [user(sid, "u9", "continue", 20, c), asst(sid, "r9", 21, c, stop="refusal"),
                      refusal(sid, "r9", 22, "u9", c)]:
                fh.write(compact(r) + "\n")

    def guard(self, *flags, **payload):
        rc, out = self.run_cli("guard", *flags, stdin=json.dumps(
            {"session_id": self.copy, "transcript_path": self.copy_path, "cwd": self.cwd, **payload}))
        self.assertEqual(rc, 0)
        return json.loads(out) if out.strip() else None

    def test_an_untouched_copy_is_just_a_session(self):
        self.assertEqual(self.guard(*MOD),
                         {"refusectomy": {"session": self.copy, "declines": 0, "subagentDeclines": 0}})
        res = excise.make_clean_copy(self.copy_path, self.copy)
        self.assertFalse(res["written"])
        self.assertNotIn("declined_again", res)            # nothing to excise, not "again"

    def test_the_plugin_says_start_fresh_and_offers_no_copy(self):
        self.decline_in_copy()
        out = self.guard(*MOD)
        msg = out["systemMessage"]
        self.assertIn("clean copy, and it declined too", msg)
        self.assertIn("/clear", msg)
        self.assertNotIn("/excise", msg)
        self.assertEqual(out["refusectomy"], {"session": self.copy, "declines": 1,
                                              "subagentDeclines": 0, "copyDeclined": True})
        resumed = self.guard(*MOD, hook_event_name="SessionStart", source="resume")
        self.assertIn("already carries", resumed["systemMessage"])
        self.assertIn("/clear", resumed["systemMessage"])
        self.assertNotIn("/excise", resumed["systemMessage"])
        self.assertTrue(resumed["refusectomy"]["copyDeclined"])

    def test_excise_makes_no_copy_of_it_anywhere(self):
        self.decline_in_copy()
        before = sorted(os.listdir(os.path.dirname(self.copy_path)))
        res = excise.make_clean_copy(self.copy_path, self.copy)
        self.assertFalse(res["written"])
        self.assertTrue(res["declined_again"])
        self.assertEqual(res["problems"], [excise.DECLINED_AGAIN])
        self.assertTrue(excise.make_clean_copy(self.copy_path, self.copy, dry_run=True)["declined_again"])
        # The command line says why, and so does the JSON the plugin's /excise reads.
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = excise.main(["--session", self.copy, "--cwd", self.cwd])
        self.assertEqual(rc, 1)
        self.assertIn("/clear", err.getvalue())
        self.assertNotIn("nothing to excise", out.getvalue())
        with contextlib.redirect_stdout(out := io.StringIO()):
            excise.main(["--session", self.copy, "--cwd", self.cwd, "--json"])
        self.assertTrue(json.loads(out.getvalue())["declined_again"])
        # ... nor does the watch, or a settings hook with --excise.
        from refusectomy import watch
        w = watch.Watcher([], quiet_s=0, excise=True, out=lambda s: None)
        w.pending[self.copy_path] = self.copy
        w._excise_pending()
        msg = self.guard("--excise")["systemMessage"]
        self.assertIn("declined too", msg)
        self.assertNotIn("/resume", msg)
        self.assertEqual(sorted(os.listdir(os.path.dirname(self.copy_path))), before)
        self.assertEqual(len(excise.ledger()), 1)

    def test_a_turn_it_ended_says_so_in_the_notification_and_copies_nothing(self):
        self.decline_in_copy()
        self.assertIsNone(self.guard("--excise", hook_event_name="StopFailure"))
        self.assertEqual(len(self.sent), 1)
        self.assertIn("clean copy that declined too", self.sent[0])
        self.assertEqual(len(excise.ledger()), 1)

    def test_the_session_it_was_copied_from_is_unaffected(self):
        self.decline_in_copy()
        out = self.guard(*MOD)
        self.assertTrue(out["refusectomy"]["copyDeclined"])
        rc, src = self.run_cli("guard", *MOD, stdin=json.dumps(
            {"session_id": "s1", "transcript_path": self.source, "cwd": self.cwd}))
        self.assertIn("/excise", json.loads(src)["systemMessage"])
        self.assertNotIn("copyDeclined", json.loads(src)["refusectomy"])


class Elsewhere(Compact):
    """Windows refusectomy is not running in: open before the plugin was installed or updated.
    Each is told once from a window it does run in, and its declines are watched from there."""

    def setUp(self):
        super().setUp()
        self.sent, self.real = [], desktop.notify
        desktop.notify = lambda title, line, wait_s=0: self.sent.append(line)
        self.reg = os.path.join(os.path.dirname(rd.TRANSCRIPT_ROOT), "sessions")
        os.makedirs(self.reg)
        self.kids = []
        c = self.cwd
        self.here = self.put("s1", [user("s1", "u1", "a", 0, c), asst("s1", "r1", 1, c)])
        self.there = self.put("s2", [user("s2", "v1", "a", 0, c), asst("s2", "q1", 1, c),
                                     user("s2", "v2", REFUSED, 2, c), asst("s2", "q2", 3, c, stop="refusal"),
                                     refusal("s2", "q2", 4, "v2", c), user("s2", "v3", "continue", 5, c),
                                     asst("s2", "q3", 6, c, stop="refusal"), refusal("s2", "q3", 7, "v3", c)])

    def tearDown(self):
        desktop.notify = self.real
        for k in self.kids:
            k.kill()
            k.wait()
        super().tearDown()

    def window(self, sid, started_s_ago=3600, alive=True, **extra):
        """A running Claude Code window, as its register records it."""
        kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.kids.append(kid)
        if not alive:
            kid.kill()
            kid.wait()
        rec = {"pid": kid.pid, "sessionId": sid, "cwd": self.cwd, "kind": "interactive",
               "startedAt": int((time.time() - started_s_ago) * 1000), "version": "2.1.334"}
        if os.path.exists(f"/proc/{kid.pid}/stat"):
            with open(f"/proc/{kid.pid}/stat") as fh:
                rec["procStart"] = fh.read().rsplit(")", 1)[1].split()[19]
        rec.update(extra)
        with open(os.path.join(self.reg, f"{kid.pid}.json"), "w") as fh:
            json.dump(rec, fh)
        return kid

    def check(self, *flags, sid="s1", path=None, **payload):
        rc, out = self.run_cli("guard", *flags, stdin=json.dumps(
            {"session_id": sid, "transcript_path": path or self.here, "cwd": self.cwd, **payload}))
        self.assertEqual(rc, 0)
        return json.loads(out) if out.strip() else {}

    @unittest.skipUnless(os.name == "posix", "the register is read on POSIX only")
    def test_open_windows_are_read_from_claude_codes_register(self):
        live = self.window("s2")
        self.window("s3", alive=False)                         # its process is gone
        self.window("s4", kind="sdk")                          # not a window anyone types in
        with open(os.path.join(self.reg, "999.json"), "w") as fh:
            fh.write("{not json")
        if os.path.exists("/proc/self/stat"):                  # a pid reused by another process
            self.window("s5", procStart="1")
        self.assertEqual([(w["pid"], w["session"]) for w in rd.open_sessions()], [(live.pid, "s2")])

    @unittest.skipUnless(os.name == "posix", "the register is read on POSIX only")
    def test_a_window_it_is_not_running_in_is_told_once_and_then_each_new_decline(self):
        self.window("s2")
        out = self.check("--surface", "mod", hook_event_name="SessionStart", source="startup")
        (w,) = out["elsewhere"]
        self.assertIn("2 declines in the window in", w["text"])
        self.assertIn("/reload-plugins", w["text"])
        self.assertNotIn(REFUSED, json.dumps(out))
        self.assertEqual(len(self.sent), 1)                    # it declined unseen: a notification
        self.assertNotIn("elsewhere", self.check("--surface", "mod"))   # told once
        self.put("s2", [user("s2", "v4", "go on", 8, self.cwd), asst("s2", "q4", 9, self.cwd, stop="refusal"),
                        refusal("s2", "q4", 10, "v4", self.cwd)], mode="a")
        (w,) = self.check("--surface", "mod")["elsewhere"]
        self.assertIn("a new decline in the window in", w["text"])
        self.assertIn("3rd so far", w["text"])
        self.assertEqual(len(self.sent), 2)

    @unittest.skipUnless(os.name == "posix", "the register is read on POSIX only")
    def test_a_window_with_no_declines_is_still_told_once_without_a_notification(self):
        c = self.cwd
        self.put("s3", [user("s3", "w1", "a", 0, c), asst("s3", "x1", 1, c)])
        self.window("s3")
        (w,) = self.check("--surface", "mod")["elsewhere"]
        self.assertIn("started before refusectomy was installed or updated", w["text"])
        self.assertEqual(self.sent, [])

    @unittest.skipUnless(os.name == "posix", "the register is read on POSIX only")
    def test_a_window_it_runs_in_a_new_one_and_this_one_are_not_told(self):
        self.window("s2")
        self.check("--surface", "mod", sid="s2", path=self.there)   # the plugin runs there too
        self.window("s3", started_s_ago=5)                     # just started: its check comes
        self.window("s1")                                      # this very session
        self.assertNotIn("elsewhere", self.check("--surface", "mod"))

    @unittest.skipUnless(os.name == "posix", "the register is read on POSIX only")
    def test_a_window_checked_lately_is_not_called_unwatched_though_unmarked(self):
        # Just after an update nothing is marked yet; a window whose check keeps up with its
        # transcript (the plugin's, an older engine's, a settings hook's) is watched.
        self.window("s2")
        self.check(sid="s2", path=self.there)               # a settings hook's check there
        self.assertNotIn("elsewhere", self.check("--surface", "mod"))
        hours_ago = time.time() - 3 * 3600                  # ...but none for hours since:
        os.utime(rd._guard_path("s2"), (hours_ago, hours_ago))
        self.assertIn("elsewhere", self.check("--surface", "mod"))

    @unittest.skipUnless(os.name == "posix", "the register is read on POSIX only")
    def test_a_settings_hook_neither_marks_nor_looks(self):
        self.window("s2")
        self.check()
        self.assertFalse(os.path.exists(rd._watched_path("s1")))
        self.assertEqual(self.sent, [])
        self.check("--surface", "mod", "--peek", "--no-stdin", "--session", "s1")
        self.assertTrue(os.path.exists(rd._watched_path("s1")))   # a look at load marks it

    @unittest.skipUnless(os.name == "posix", "the register is read on POSIX only")
    def test_agents_names_the_windows_the_plugin_is_not_running_in(self):
        from refusectomy import agents
        self.window("s2")
        self.window("s1")
        self.check("--surface", "mod")                     # the plugin runs for s1
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            agents.windows()
        self.assertIn("Claude Code windows open now: 2; refusectomy is checking 1 of them.", out.getvalue())
        self.assertIn("(session s2)", out.getvalue())
        self.assertNotIn("(session s1)", out.getvalue())

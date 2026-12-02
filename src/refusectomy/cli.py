"""The `refusectomy` command.

Forensics over Claude Code transcripts (scan, profile, trace, audit, session, remedy,
report) is the engine in `refusectomy.claude_code`, reached unchanged. Three
commands work across agents: `watch` tails every supported agent's session logs live,
`proxy` sits between any agent and its API and reads each response's stop reason as it
streams, and `agents` says what each agent on this machine can and cannot report.
"""
from __future__ import annotations

import sys

from refusectomy import __version__

ENGINE_FLAGS_WITH_VALUE = {"--cwd"}
ENGINE_FLAGS = {"--include-synthetic"}

HELP = f"""refusectomy {__version__} -- find, explain and live-monitor model refusals in CLI agents

live, any agent
  watch      tail every supported agent's session logs and report refusals as they happen
  proxy      observe-only local proxy: point an agent's API base URL at it to see every
             response's stop reason (Anthropic, OpenAI, Gemini wire formats)
  agents     which agents are installed here, and what each one's logs can tell you

Claude Code (transcript forensics; --cwd DIR before the command limits to one project)
  audit      self-check every invariant the numbers depend on
  profile    base rates, stickiness, model comparison, confounds -> profile.json
  scan       every refusal event (--json writes refusals.json)
  trace      which messages were refused, by digest (--verbatim writes a 0600 file)
  session    the declines in one session (--live: the current one)
  remedy     the playbook for a refusal category, rendered from profile.json
  report     support-ticket bundle for a classifier false positive, digest-only
  excise     write a clean copy of a declined session -- the decline's debris removed, your
             messages and work kept -- to resume with /resume (--dry-run to preview)
  hook       hook entry points:  refusectomy hook claude-code [--excise]
             (Stop / StopFailure / SessionStart)

refusectomy COMMAND --help for each command's options.  refusectomy --version
"""


def _command(argv: list[str]) -> tuple[str | None, int]:
    """The subcommand and its index, skipping the engine's top-level flags."""
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ENGINE_FLAGS_WITH_VALUE:
            i += 2
            continue
        if a in ENGINE_FLAGS or (a.startswith("--") and "=" in a):
            i += 1
            continue
        return (None if a.startswith("-") else a), i
    return None, i


def _top_cwd(top: list[str]) -> str | None:
    """The --cwd given before the command, in either spelling, if any."""
    for j, a in enumerate(top):
        if a == "--cwd" and j + 1 < len(top):
            return top[j + 1]
        if a.startswith("--cwd="):
            return a[len("--cwd="):]
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd, i = _command(argv)
    if not argv or (cmd is None and set(argv) & {"-h", "--help"}):
        print(HELP)
        return 0
    rest = argv[i + 1:]
    cwd = _top_cwd(argv[:i])
    if cwd is not None and cmd in ("watch", "proxy", "agents"):
        # Read before the command, it used to be dropped without a word.
        print(f"refusectomy: --cwd limits the Claude Code commands to one project; "
              f"{cmd} has no such limit.", file=sys.stderr)
        return 2
    if cmd == "watch":
        from refusectomy.watch import main as run
        return run(rest)
    if cmd == "proxy":
        from refusectomy.proxy import main as run
        return run(rest)
    if cmd == "agents":
        from refusectomy.agents import main as run
        return run(rest)
    if cmd == "excise":
        from refusectomy.excise import main as run
        # `refusectomy --cwd DIR excise` means the session in DIR, as it does for the
        # engine's commands; excise's own --cwd, after the command, still wins.
        has_own = any(a == "--cwd" or a.startswith("--cwd=") for a in rest)
        return run(rest if cwd is None or has_own else ["--cwd", cwd, *rest])
    from refusectomy import claude_code
    if cmd == "hook":
        if not rest or rest[0] in {"-h", "--help"}:
            print("usage: refusectomy hook claude-code [--excise] [--session ID] [--no-stdin]\n"
                  "                                    [--surface hook|mod] [--peek]\n"
                  "                                    [--excise-command CMD]\n\n"
                  "Claude Code Stop / StopFailure / SessionStart hook: warns the user\n"
                  "(systemMessage only, never the model) when the session's decline count\n"
                  "rises. With --excise (or REFUSECTOMY_EXCISE=1, or {\"excise\": true} in\n"
                  "config.json) it also writes a clean copy of the session and names it, to\n"
                  "resume with /resume. --surface mod is the Claude Code plugin's call: it\n"
                  "shows the warning itself and makes clean copies on /excise; --peek gives\n"
                  "only the counts for its status line, and --excise-command names the\n"
                  "command its warning offers (empty: none, outside a terminal).")
            return 0
        if rest[0] != "claude-code":
            print(f"refusectomy: no hook for {rest[0]!r} yet -- only claude-code. "
                  f"For other agents, run `refusectomy watch` beside them.", file=sys.stderr)
            return 2
        return claude_code.main(argv[:i] + ["guard"] + rest[1:])
    return claude_code.main(argv)

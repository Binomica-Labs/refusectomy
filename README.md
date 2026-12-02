# Refusectomy

[![PyPI](https://img.shields.io/pypi/v/refusectomy.svg)](https://pypi.org/project/refusectomy/)
[![Standard library only](https://img.shields.io/badge/dependencies-none-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/Binomica-Labs/refusectomy/actions/workflows/test.yml/badge.svg)](https://github.com/Binomica-Labs/refusectomy/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](https://github.com/Binomica-Labs/refusectomy)

**Find, explain and live-monitor model refusals in CLI coding agents.**

By Sebastian S. Cocioba, Binomica Labs.

> **Read this first.** Refusectomy is for legitimate work that a safety classifier declined by
> mistake. The name refers to cutting a decline's leftovers out of a conversation, not to getting
> around the decline.
>
> - It does not bypass, disable or weaken any safeguard. Every request still goes to the same
>   models through the same classifiers.
> - It never rewrites, hides or rephrases what you asked, never resends a declined request, and
>   sends no requests of its own.
> - `/excise` removes only Claude Code's records of a decline. Everything you asked stays, so if
>   your content is what the classifier flags, the clean copy is declined again, and a copy
>   that is declined again is never copied.
> - If Anthropic's [Usage Policy](https://www.anthropic.com/legal/aup) prohibits what you asked,
>   this tool won't help and isn't meant to.
> - Report declines you believe are mistaken to Anthropic: `refusectomy report` bundles the
>   request ids for a support ticket.
>
> Refusectomy is independent and not affiliated with or endorsed by Anthropic.

When a safety classifier declines legitimate work, the next request in that session is far
more likely to be declined too. Refusectomy flags each decline as it happens, lets you continue
in a clean copy of the session, and measures what actually helps, on your own transcripts. It
identifies refused text by digest and never prints it.

## Quick start (Claude Code)

You need Claude Code 2.1.275 or later and Python 3.9 or newer (macOS's developer tools include
it). In Claude Code, type:

```
/plugin install refusectomy --marketplace Binomica-Labs/refusectomy
```

Answer `y`, then press Enter to install it for all your projects. It is active immediately in
that window. If the session you install it in has already declined, the status line shows it
within a couple of seconds.

Claude Code windows that were already open don't load it: type `/reload-plugins` in each. The
same goes after an update. Until you do, refusectomy names those windows from one it runs in,
and tells you when one of them declines.

When a session declines, a line in the transcript says so, and the status line keeps count:

```
refusectomy: 1 decline in this session · /excise for a clean copy
```

Type `/excise` to continue in a clean copy of the session: your messages and work, without the
decline's debris. The window switches to the copy by itself.

If the copy declines too, the debris wasn't the cause, and the plugin says so: it points you
to `/clear` instead of offering another copy, and `/excise` won't copy that session again.
Start fresh and bring only what the next step needs.

## What the plugin does

- It checks for declines at the end of every turn, including a turn that a refusal ended.
  Claude Code reports those as API errors and hides what settings hooks print for them; the
  plugin shows them, and sends a desktop notification as well.
- It counts subagent declines separately. Claude Code doesn't warn about them.
- Resuming a declined session reminds you once.
- A window open from before it was installed or updated runs without it until
  `/reload-plugins` there. From a window it does run in, it names each such window once, and
  tells you (with a desktop notification) when one of them declines. `refusectomy agents`
  lists them too.
- Nothing it shows is sent to the model. Telling the model it was declined would feed the
  context that declined.
- Each check reads only what the session added since the last one, so it costs the same in a
  100 MB session as in a new one.

`/excise` works in the terminal; if the window can't switch right away, type it again. In the
desktop app and VS Code the plugin can't switch sessions, so it warns and counts without
offering `/excise`.

To turn off desktop notifications, put `{"notify": false}` in `config.json` in the
[state folder](https://github.com/Binomica-Labs/refusectomy#privacy).

## What /excise removes

Only the debris of each decline:

- the declined response, Claude Code's placeholder notice and its refusal record;
- the hidden notice Claude Code sends back to the model after a decline;
- the results of tool calls made inside the declined response (anything they already changed
  on disk stays changed, and the summary says how many ran);
- the completion notice of a declined background subagent, matched by the agent and the
  request it was declined on;
- Refusectomy's own warnings and earlier `/excise` lines.

A foreground subagent's decline stays, because it is the answer to the model's own tool call.

Everything else is kept unchanged apart from the session id (and any link that pointed at a
removed record). That includes your messages, even ones that quote the notice. Nothing is
reworded, and nothing is removed because a classifier might react to it. The original session
is never modified. The copy starts on your default model, which undoes Claude Code's switch to
its fallback model.

Whether a clean copy avoids the next decline is not established. `refusectomy profile` reports
how the copies on your machine fared. Abandoning the session is still the step with evidence
behind it.

## Command-line tool

For forensics, live monitoring and the proxy:

```bash
pipx install refusectomy           # or: uv tool install refusectomy
```

```bash
refusectomy audit                  # check the parser's assumptions against your transcripts
refusectomy profile                # decline rates, stickiness, model comparison, confounds
refusectomy remedy --category bio  # the playbook, with your own figures
refusectomy watch                  # every agent's declines, live, in a second terminal
refusectomy report --project DIR   # a support-ticket bundle of request ids and digests
refusectomy excise --dry-run       # what /excise would remove from the current session
```

The plugin and the command-line tool share one state folder, so the plugin's warnings quote the
figures from your last `profile`.

### Claude Code without the plugin

Where the plugin can't be installed (it needs Claude Code 2.1.275 or later), add this hook to
`~/.claude/settings.json`:

```json
{ "hooks": {
    "Stop":         [{ "hooks": [{ "type": "command", "timeout": 10,
                       "command": "refusectomy hook claude-code 2>/dev/null || true" }] }],
    "StopFailure":  [{ "hooks": [{ "type": "command", "timeout": 10,
                       "command": "refusectomy hook claude-code 2>/dev/null || true" }] }],
    "SessionStart": [{ "hooks": [{ "type": "command", "timeout": 10,
                       "command": "refusectomy hook claude-code 2>/dev/null || true" }] }] } }
```

The hook shows each warning as a `systemMessage`. When a refusal ends a turn, Claude Code hides
what the hook prints, so the hook sends a desktop notification and the warning follows at the
next turn end. Add `--excise` to the command to have it write a clean copy and name it for
`/resume`.

Once every open window runs the plugin (new windows do; type `/reload-plugins` in older ones),
the hook can go. A settings hook reaches every open window at once; a plugin doesn't, so
removing the hook first leaves older windows with nothing watching them. While both run, with
the command-line tool at 0.3.0 or later, each decline is reported once.

## Other agents

| agent | how | what you get |
|---|---|---|
| any agent whose API base URL you can set | `refusectomy proxy` | each response's stop reason as it streams, request ids, the prompt's digest |
| GitHub Copilot CLI | `refusectomy watch` reads its log | tool failures and session errors; it doesn't log stop reasons |
| Antigravity CLI | `refusectomy watch` reads its log | error steps; a safety block only if it is logged as an error |

`refusectomy agents` shows what each agent installed on your machine can report.

```bash
refusectomy proxy                                   # loopback only; prints a URL per provider
ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic  your-agent
OPENAI_BASE_URL=http://127.0.0.1:8787/openai/v1     your-agent
```

The proxy forwards each request's body unchanged over verified TLS and relays responses as
they stream. It recognises Anthropic's `refusal` stop reason, OpenAI's content-filter finishes,
refusals and policy errors, and Gemini's safety finishes and blocked prompts. It doesn't
intercept TLS, so agents that only talk to their vendor's own backend can't be proxied.
`--upstream openai:local=http://127.0.0.1:11434` adds a route: https to anywhere, plain http
only to this machine.

## What the evidence says

These held on the corpus the tool was built on. `refusectomy profile` re-measures each on yours.

1. Declines cluster. After one, the session's next request is far more likely to decline than
   a request in a fresh session. Abandon the session instead of rephrasing in it.
2. The refused message is rarely the cause. Most are a single word such as "continue"; the
   trigger is the work accumulated in context.
3. When Opus 5.5 or Fable declines, Claude Code retries on Opus 5 and keeps the session there
   until `/clear` or `/model`. The retry usually rescues the turn, but the session stays prone
   to declines.
4. Compare models only before a session's first decline; after it, the fallback picks the
   model. Measured that way, there was no evidence that switching models helps.
5. Context size and memory files weren't levers. The apparent context-size effect was
   survivorship.
6. The durable fix is institutional: Anthropic's verification programs for life sciences and
   cyber, and false-positive reports with request ids, which `refusectomy report` assembles.

## Privacy

- Refused text is never printed, beyond naming a bare control token such as `continue`. It is
  identified by a sha256 digest and a character shape; `--verbatim` writes it to a file only
  you can read.
- Everything stays local: no telemetry, and no network traffic except the proxy forwarding your
  agent's own requests.
- The proxy listens on loopback only and logs metadata only: no headers, bodies, query strings
  or text.
- State and reports go in `$REFUSECTOMY_HOME`, or by default `~/.local/state/refusectomy`
  (Linux), `~/Library/Application Support/refusectomy` (macOS) or `%LOCALAPPDATA%\refusectomy`
  (Windows).

## Development

```bash
python3 -m unittest discover -s tests -t .
claude plugin validate . && claude plugin test .
PYTHONPATH=src python3 -m refusectomy audit
```

- `src/refusectomy/`: the engine. `claude_code.py` parses transcripts and runs the forensics,
  `excise.py` writes clean copies, `providers.py` holds each provider's refusal signals,
  `proxy.py`, `agents.py` and `watch.py` do the live monitoring, and `cli.py` is the command.
- `.claude-plugin/` and `hooks/`: the Claude Code plugin. `refusectomy.ts` runs the engine
  through `launch.py`, shows what it reports, and switches the window on `/excise`.
  `claude --plugin-dir .` loads it from a checkout.
- `analysis/`: exploratory scripts.

`audit` checks the invariants the figures depend on and exits non-zero if any fail. Every figure
a warning quotes comes from your last `profile`. Each fixed bug has a regression test, and each
of those tests was checked by putting the bug back.

## License

MIT, copyright 2026 Sebastian S. Cocioba, Binomica Labs. See
[LICENSE](https://github.com/Binomica-Labs/refusectomy/blob/main/LICENSE).

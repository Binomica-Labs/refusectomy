# Refusectomy

[![PyPI](https://img.shields.io/pypi/v/refusectomy.svg)](https://pypi.org/project/refusectomy/)
[![Standard library only](https://img.shields.io/badge/dependencies-none-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/Binomica-Labs/refusectomy/actions/workflows/test.yml/badge.svg)](https://github.com/Binomica-Labs/refusectomy/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](https://github.com/Binomica-Labs/refusectomy)

**Find, explain and live-monitor model refusals in CLI coding agents.**

By Sebastian S. Cocioba, Binomica Labs.

When a safety classifier declines legitimate work, an agent session rarely fails just once. It
keeps failing, and the obvious fixes (rephrasing, switching models, trimming context) mostly
don't help. Refusectomy measures what actually happened on your machine, watches for it as it
happens, and tells you what the evidence supports. It identifies refused text by digest, never by
printing it.

## What it can see, per agent

| agent | how Refusectomy reads it | what you get |
|---|---|---|
| **Claude Code** | its session logs, plus a plugin (or a hook) | every refusal, subagents' included, with the classifier's category, the model, Claude Code's switch to a fallback model, and the refused message (as a digest); full forensics |
| **Any agent whose API base URL you can set** (Anthropic, OpenAI or Gemini wire format) | `refusectomy proxy` | every response's stop reason as it streams, request ids, and the prompt's digest |
| **GitHub Copilot CLI** | its session log | tool failures and session errors only: it does not log the model's stop reason |
| **Antigravity CLI** | its session log | error steps; a safety block only when the agent logs it as an error |

`refusectomy agents` prints this table for your own machine.

## Install

Python 3.9 or newer (macOS ships 3.9), no dependencies.

In Claude Code, type:

```
/plugin install refusectomy --marketplace Binomica-Labs/refusectomy
```

Answer `y` to add the marketplace, then press Enter for the user scope (every project). The
plugin carries its own copy of the engine, so that is the whole installation: it starts in
that session at once, and if the session has already declined, the status line says so with
`/excise` beside it. From a shell, the same is
`claude plugin install refusectomy --marketplace Binomica-Labs/refusectomy`.

The command-line tool, for the forensics, the live monitor and the proxy:

```bash
pipx install refusectomy          # or: uv tool install refusectomy
pipx install .                    # from a checkout
```

## Claude Code

### The plugin

- **A decline is shown as the turn ends**, in the transcript, and the status line keeps the
  count: `refusectomy: 1 decline in this session · /excise for a clean copy`. Nothing it shows
  is sent to the model: feeding "you were just declined" back into the context that declined
  is how one decline turns into a run of them.
- **`/excise` moves you to a clean copy of the session**: the decline's debris removed, your
  messages and work kept (see [Excise](#excise-a-clean-copy-of-a-declined-session)). There is
  no session id to copy. `/excise` is a terminal command: in the desktop app and VS Code the
  plugin warns and counts, and doesn't offer it.
- **A turn a refusal ended is shown too.** Claude Code treats such a refusal as an API error and
  fires `StopFailure` instead of `Stop`, and it ignores anything a settings hook prints for that
  event. The plugin shows it anyway, and sends a desktop notification (`{"notify": false}` in
  `config.json` turns that off).
- **Subagents' declines are named as theirs.** Claude Code gives subagents no warning record of
  their own, so the plugin reads their transcripts too.
- **Resuming a declined session says so**, once.

Each check reads only what was appended since the last one, so it costs the same per turn in a
100 MB session as in a new one. The plugin shares its state directory with the command-line
tool, whose `profile` supplies the figures the warning quotes.

### Forensics, from the command line

```bash
refusectomy audit                 # check the parser's assumptions against your transcripts
refusectomy profile               # rates, stickiness, the model comparison, confounds
refusectomy remedy --category bio # the playbook, rendered from your own profile
refusectomy watch                 # live, in a second terminal
refusectomy report --project DIR  # a support-ticket bundle: request ids and digests
```

### Without the plugin

Where the plugin can't be installed (the one-line install needs Claude Code 2.1.275 or later),
add the hook to `~/.claude/settings.json` instead:

```json
{ "hooks": {
    "Stop":         [{ "hooks": [{ "type": "command", "timeout": 10,
                       "command": "refusectomy hook claude-code 2>/dev/null || true" }] }],
    "StopFailure":  [{ "hooks": [{ "type": "command", "timeout": 10,
                       "command": "refusectomy hook claude-code 2>/dev/null || true" }] }],
    "SessionStart": [{ "hooks": [{ "type": "command", "timeout": 10,
                       "command": "refusectomy hook claude-code 2>/dev/null || true" }] }] } }
```

The warning is shown to you as a `systemMessage`, never added to the model's context. On
`StopFailure`, where Claude Code shows nothing a hook prints, the hook sends the desktop
notification and the warning appears at the next turn end. If you later install the plugin,
there is nothing to undo: the plugin speaks first, and the hook, which shares its state, finds
nothing new and stays quiet. Remove it whenever you like.

## Excise: a clean copy of a declined session

In Claude Code with the plugin, type `/excise`. From a shell:

```bash
refusectomy excise --dry-run      # what would be removed from the current session
refusectomy excise                # write the clean copy and print its /resume command
```

With the settings hook instead of the plugin, add `--excise` to the hook command (or put
`{"excise": true}` in `config.json` in the state directory, or set `REFUSECTOMY_EXCISE=1`), and
when a session declines the warning names a clean copy to `/resume`. `refusectomy watch
--excise` does the same from the monitor, waiting until the session's log has gone quiet.

**What it removes: the decline's own debris, nothing else.**

- Every record of the declined response: the partial output that the refusal docs say to discard.
- The harness's placeholder notice and its refusal record.
- The hidden "meta" notice message that Claude Code otherwise sends back to the model.
- The results of any tool calls made inside the declined response. A call that had already run
  keeps its effects on disk, and the report says how many did.
- A background subagent's completion notice, when that subagent was declined. It would carry the
  API's decline message into the main conversation. It is matched by the request id of the
  subagent's own refused record, never by its wording. A foreground subagent's decline is the
  result of the main model's own tool call, so it stays (removing it would orphan the call), and
  the report counts it.
- Refusectomy's own lines: its warnings about the decline, and an earlier `/excise` with its
  answer, so the copy doesn't open on them. These are display records the model never reads,
  each recognised by its kind and its `refusectomy: ` or `/excise` start; nothing you wrote or
  the model said is ever one of them.

**What it keeps: everything else, byte for byte.** That covers your messages, including any that
quote the notice, every response that wasn't declined, and all the work material. Each kept line
is the source's own bytes, with only the session id changed (and a parent link, where it pointed
at something removed). Excision never rewords anything, and never removes content because a
classifier reacts to it, so the classifier still sees everything you actually asked.

**How the copy behaves.** The source session is never modified. The copy is made in two passes
that each read one line at a time, so memory stays flat however large the session is. Asking
again when nothing has changed returns the same copy, and only one copy of a session is written
at a time. Resuming the copy starts on your default model, which also releases the
refusal-fallback lock. The hook makes copies of sessions up to 150 MB itself; for a larger one it
names `refusectomy excise` rather than risk its timeout. When a refusal ends the turn, the
notification goes out before the copy starts, and a second one names the copy.

This was verified end to end: Claude Code resumes a cleaned copy. Asked whether any earlier message
mentioned a safety classifier, the model in the cleaned copy says no, and the same session
uncleaned says yes.

**Whether it prevents the next decline is not yet known.** The run of declines could come from the
debris, or from the material that is still in context. `profile` reports what happened after each
clean copy was resumed. Until there is data, abandoning the session remains the measured lever.

## Any other agent, through the proxy

```bash
refusectomy proxy                 # loopback only; prints the URL for each provider
# then point the agent at it, e.g.
ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic   your-agent
OPENAI_BASE_URL=http://127.0.0.1:8787/openai/v1      your-agent
refusectomy watch                 # in another terminal: every agent, one timeline
```

The proxy forwards each request unchanged to the real API over verified TLS. It relays the
response back as it streams, reading the stop reason as it goes by. It recognises:

- Anthropic: `stop_reason: "refusal"`, with its category.
- OpenAI: a `content_filter` finish, a `refusal` field, or a Responses refusal or content-filter
  cut-off.
- Gemini: a safety finish reason or a blocked prompt.

Agents that only talk to their vendor's own backend, such as Copilot CLI and Antigravity, can't
be proxied without intercepting TLS, which Refusectomy doesn't do.

It is built to be left running:
- **Requests:** bodies over 128 MB get a 413. Ambiguous framing (a negative or doubled length,
  or both length headers at once) gets a 400 instead of a hung thread.
- **Connections:** at most 64 at a time, and an idle keep-alive connection is closed after 10
  minutes.
- **Truncated responses:** if the API hangs up mid-response, the agent sees a broken stream
  rather than one that looks complete, and the log records an error.

## What the evidence says

These come from the corpus this tool was built on. `profile` re-measures each of them on yours.

1. **Declines cluster within a session.** Once one lands, the next request in that session is
   far more likely to decline than a request in a fresh session. Abandon the session; don't
   rephrase inside it.
2. **The refused message is rarely the problem.** Most refused messages are a single word, like
   "continue". The decline is about the work accumulated in the context, not the phrasing.
3. **Claude Code moves a declined session to another model.** When Opus 5.5 or Fable declines,
   Claude Code retries on Opus 5 and keeps the session there until `/clear` or `/model`. The
   retry usually rescues the turn, but the session stays hot.
4. **Compare models only before a session's first decline.** After it, the fallback and the
   cascade decide which model you're on, so turn-level comparisons measure the fallback, not the
   model. Measured the clean way, this corpus showed no evidence that switching models helps.
5. **Context size and memory files weren't levers.** The apparent effect of context size was
   survivorship. No memory file was read more often before early declines than in clean
   sessions.
6. **The real fix is institutional.** For legitimate work, that means Anthropic's verification
   programs for life sciences and for cyber, plus false-positive reports filed with request ids.
   `report` builds that bundle.

`refusectomy profile` prints the numbers behind each one for your own machine, beside the controls
that keep them honest.

## Privacy and safety

- **Refused text is never printed.** It's identified by a sha256 digest and a character shape.
  `--verbatim` writes it to a mode-0600 file for you to read; it never goes to stdout.
- **Everything stays local.** There is no telemetry and no network access, except the proxy
  forwarding your agent's own requests to the API it was already calling.
- **The proxy records metadata only.** It listens on loopback only, and never records headers,
  bodies, query strings (where Gemini can carry an API key) or text. Its log is readable by you
  alone and rotates at 32 MB.
- **It only observes.** It never rewrites, retries, or searches for phrasings that get past a
  classifier. `bisect` reports what reproduces a decline, nothing more.
- **Where files go.** Reports and state live in `$REFUSECTOMY_HOME`, or by default in
  `~/.local/state/refusectomy` (Linux), `~/Library/Application Support/refusectomy` (macOS) or
  `%LOCALAPPDATA%\refusectomy` (Windows).

## How it keeps itself honest

- `audit` checks the invariants its numbers depend on, against your own transcripts, and exits
  non-zero if any fail.
- Every figure that `remedy` and the hook quote comes from your last `profile`; none is typed
  into the source.
- Each bug fix has a regression test on synthetic transcripts. Each of those tests was checked by
  putting the bug back and watching it fail.

## Development

```bash
python3 -m unittest discover -s tests -t .
PYTHONPATH=src python3 -m refusectomy audit
claude plugin validate . && claude plugin test .   # the plugin, in Claude Code's own test kit
```

The code is in `src/refusectomy/`:

- `claude_code.py`: the transcript engine and forensics
- `providers.py`: each provider's refusal signals
- `proxy.py`, `agents.py`, `watch.py`: the live monitoring
- `cli.py`: the command

The Claude Code plugin is `.claude-plugin/` and `hooks/`: `refusectomy.ts` shows what the
engine says and moves the window on `/excise`, and `launch.py` runs the engine the plugin
carries, keeping its state where the command-line tool does. `claude --plugin-dir .` loads it
from a checkout.

`analysis/` holds exploratory scripts that build on the package.

## License

MIT, copyright 2026 Sebastian S. Cocioba, Binomica Labs. See
[LICENSE](https://github.com/Binomica-Labs/refusectomy/blob/main/LICENSE).

# Changelog

## 0.3.1 — 2026-12-02

Windows that were open when the plugin was installed (or updated) are no longer left with
nothing watching them.

- Claude Code loads a plugin into a window when the window starts, or on `/reload-plugins`.
  Installed while other windows were open, the plugin did not run in them. The README also
  said the settings hook could go once the plugin was in, and a settings hook does reach
  every open window at once. So those windows could decline with no warning, no status line
  and no `/excise`. Found in use: a window open since the day before declined three times
  that way.
- Now, from every window the plugin runs in, it finds the open windows no refusectomy check
  is running in. It reads Claude Code's own register of running windows, and a window counts
  as unchecked once it has gone on writing for 20 minutes past its last check of any kind.
  It names each such window once, and tells you of each decline there. A decline also gets a
  desktop notification, since you may be looking at that window, not this one. It points you
  to `/reload-plugins` there.
- `refusectomy agents` lists the open Claude Code windows and the ones nothing is checking.
- The README says to `/reload-plugins` in windows that were already open, and to keep a
  settings hook until every window runs the plugin.

## 0.3.0 — 2026-12-02

A Claude Code plugin that installs in one line and needs nothing copied; lighter and harder
to break; and a refusal that ends a turn is no longer missed.

### In Claude Code: one line to install, nothing to copy
- `/plugin install refusectomy --marketplace Binomica-Labs/refusectomy` installs it. The
  plugin runs the engine it carries, so it needs only Python 3.9 or newer on `PATH` (3.9 is
  what macOS's developer tools ship): no settings file to edit, nothing to install with pip.
- A decline is shown in the transcript as the turn ends, a turn a refusal ended included,
  which no settings hook can show, and the status line keeps the session's count. Neither
  reaches the model.
- Installed in a session that has already declined, it puts that session's count on the
  status line straight away, with `/excise` beside it.
- `/excise` writes a clean copy of the session and moves the window to it. No session id has
  to be copied into `/resume`; if the window can't move just then, `/excise` again does it.
- A clean copy that declines too is never copied. Everything but the debris is still in it,
  so its decline shows the debris wasn't the cause, and another copy would only send the same
  material again. The warning and the status line say to start fresh with `/clear`, and
  `/excise` there (like `refusectomy excise`, `watch --excise` and the hook's `--excise`)
  says why and makes no copy. The session it was copied from is unaffected.
- Clean copies leave out refusectomy's own lines (its warnings, and an earlier `/excise` with
  its answer), so a copy no longer opens on a warning that it still carries the decline. They
  are display records the model never reads.
- An older settings hook needs no editing out: the plugin speaks first, and the hook, which
  shares its state, finds nothing new and stays quiet.
- Outside a terminal (the desktop app, VS Code), where `/excise` can't run, nothing offers it.
- Verified end to end in a real terminal: resume a declined session, `/excise`, and the window
  is in the clean copy, with none of the command's own lines in it. Each behaviour has a test
  that fails when it is put back wrong: 32 of 32.

### Removed
- `bisect`. It was a stub that never sent a request, but its plan was to replay declined
  conversations against the API to isolate what triggers a decline. That is probing the
  classifier, and this tool doesn't do it. The README now opens with what Refusectomy is for
  and what it never does.

### Found while using it
- The plugin keeps its state where the command-line tool does (`$REFUSECTOMY_HOME`, else the
  platform's state folder), never in a `reports/` folder beside it. Claude Code copies a
  folder it installs from, ignored files included, so such a folder was a stale snapshot; and
  in a checkout it split one record in two, so one decline was told twice.
- A refusal that ends a turn fires Claude Code's `StopFailure` hook event, not `Stop`, and
  Claude Code ignores what a hook prints there. So the warning never appeared at the moment it
  mattered most. Register the hook for `StopFailure` too (see the README). There it counts the
  decline, writes the clean copy, sends a desktop notification, and leaves the in-app warning
  for the next turn end.
- Subagent declines were reported as "harness retries inside the declined turns". They are now
  named as subagent declines, with the model they ran on.
- `excise` left a declined background subagent's notice, which carries the API's decline message,
  in the main conversation. It is now removed, matched by the refused record's request id.

### Lighter
Measured on a 324-transcript, 1.7 GB corpus, both versions on the same day:

| | 0.2.0 | 0.3.0 |
|---|---|---|
| hook, per turn, sessions of 144 MB, and of 119 MB with 109 MB of subagent logs | 0.55–0.89 s, 177–272 MB | 0.08 s, 21 MB |
| `profile` | 9.4 s, 2.07 GB | 4.6 s, 74 MB |
| `audit` | 15.0 s, 2.07 GB | 4.7 s, 74 MB |
| `excise`, 119 MB session | 1.0 s, 186 MB | 1.0 s, 38 MB |

- The transcript reader no longer keeps every record to look up refused messages. It parses
  only the lines that can matter, using byte tests that are never wrong when they rule a line
  out, and fetches the refused messages in a second, byte-level pass.
- The hook resumes where it stopped and reads only what was appended. It recounts from scratch
  if the transcript was replaced, truncated or rewritten, which a checksum of the bytes just
  before the saved offset catches.
- `excise` streams the source in two passes. It keeps every kept line as the source's own bytes
  (session id aside); before, every line was re-serialized.
- `watch` reads logs in bounded chunks, parses only lines naming a refusal, checks logs idle for
  an hour every 5 s instead of every second, and drops logs that were deleted.
- `audit`'s memory-file check used regexes that were quadratic in line length. Whole lines are
  no longer matched with one at all (a line of 24,000 blanks took 2.7 s), with identical
  results on 200,000 fuzzed inputs.

### Harder to break
An independent review of this release found ten problems, all fixed here. Each fix, like every
other in this release, has a test that fails when the bug is put back: 38 of 38.

- `excise`:
  - A lone UTF-16 surrogate (half an emoji, cut off) no longer crashes the copy.
  - A failed copy leaves no temp file, and stale ones are swept.
  - It checks for free disk space first.
  - One writer per session, under a kernel lock that a killed holder cannot leave behind.
  - Asking again with nothing new returns the same copy, and `watch` reuses the copy the hook
    already named rather than replacing it, until a turn is added after it.
  - A session whose only decline was a background agent's now gets a copy.
  - A parent link that points ahead to removed debris stops the copy instead of dangling.
  - Claude Code's refusal-retry note is recognised by its flag, whatever its wording.
  - The ledger survives a damaged line.
- Hook:
  - Its saved state is type-checked; anything malformed is recounted, never fatal.
  - A copy that outlives the hook's timeout leaves the warning owed rather than retried forever.
  - On `StopFailure` the notification goes out before any copy starts, so a slow copy can't
    cost the only warning possible there.
  - Sessions over 150 MB are not copied inside the hook.
  - New declines are found by key, not by total, so a recount that loses old keys can't hide
    one.
  - A `SessionStart` after a compaction no longer repeats the resume warning.
- `watch`:
  - A fork's copied history is not reported again.
  - A replaced log is reread from its start.
  - Lines over 64 MB are skipped, not buffered.
- Proxy, stream parsing:
  - The event-stream parser follows the spec. Lines end only at CR, LF or CRLF, so a U+2028
    inside JSON no longer drops an event; that event could be the one carrying the refusal.
  - A CRLF split across reads is handled, and multi-line data is joined.
  - Event size is bounded.
  - A compressed body is reported as `unknown` rather than `ok`.
- Proxy, connections:
  - An upstream response of an unexpected shape is relayed whole and logged as `unknown`. It
    used to cut the stream off mid-response.
  - A 404 closes its connection, so the request after it is not misread.
  - Strict request framing (400) and a 128 MB request cap (413), announced before the upload
    when the client sends `Expect: 100-continue`.
  - An upstream that hangs up mid-response is recorded as an error, and the agent sees a broken
    stream instead of a clean end.
  - At most 64 connections, and idle keep-alive connections time out.
  - The signal log is created 0600 and rotates.

### Found in a pre-release audit
Three more independent reviews (the engine and its hook; the copy and the plugin; the proxy,
reader and watch) found 38 problems, all fixed here. Each fix has a test that fails on the
code before it. Where a fix changes what a copy removes, it was checked against every declined
session on record: the same decisions on all 135.

- In Claude Code:
  - After `/excise`, the window moves to the copy only from where `/excise` left it. A turn
    that ended there in the meantime (the copy lacks it) asks for `/excise` again; a window
    the person took to another session stays there; a newer `/excise` takes over.
  - It finds Python as `py -3` where `python3` and `python` are only placeholders (Windows).
  - Its manifest states the floor it really has (Python 3.9, not 3.10) and that it reaches
    no network host.
- The hook:
  - One odd line in a transcript (an id that is not a string, nesting deeper than Python
    3.9's parser goes) no longer silences it for the rest of the session.
  - A decline is told once, even when its refused turn and its warning record are written
    on either side of a turn's end.
  - A first look at a huge session goes on over the next turns, from the offsets it saved,
    instead of being cut off by the timeout every turn and saving none. It says nothing until
    it is through, so no old decline is told as new.
  - Subagent logs nobody wrote to since cost a stat each per turn, not a read.
  - Its per-session state is kept while in use and dropped after 30 days unused. By count,
    500 scripted sessions evicted a long-lived one, which then warned of old declines again.
  - A `profile.json` of an unexpected shape costs its figures, never the warning.
  - The refusal-fallback latch is named only while it holds, and by the model it fell back
    to: the person's own `/model` switch is not credited to it.
  - A resumed session whose only declines were subagents' says so, and offers no `/excise`.
  - As a settings hook with `--excise`: the copy a turn-ending decline was given is the copy
    the warning names afterwards, and a copy still being written is not reported lost.
- The clean copy:
  - Claude Code's notice of a decline is matched by what it hangs off as well as its words. A
    skill's body or a command's prompt that quotes the notice stays.
  - A declined background agent's notice is matched by the agent and its failed status:
    another agent's report that mentions the request id stays.
  - A copy someone opened is never retired, though it is unchanged until they type.
  - A copy is written to disk in full before it is named. No room for one is said as such.
- Forensics:
  - `trace` no longer prints a short refused message by default; only a bare control token
    such as `continue` is named, as the README says. `--inline-chars N` asks for short ones.
  - `session` reads the session named, wherever its transcript lives. Run from another
    folder, it reported a declined session as clean, and `--live` could name another one.
  - `report --category` keeps that category's requests, and counts them the same way in the
    bundle, its JSON and the terminal.
  - Session ids and folder names are never read as glob patterns: `--session '*'` could
    name another project's session, and a config folder holding `[` found nothing.
  - `refusectomy --cwd DIR excise` uses DIR; before `watch`, `proxy` or `agents` it is an error.
  - `--include-synthetic`, which nothing ever read, is no longer offered.
- Proxy:
  - A terminal that stops reading (paused, or a pipe nobody drains) no longer stalls every
    agent behind it: signals are shown from a thread of their own.
  - A 103 Early Hints response is read past instead of relayed as the answer, which left the
    agent waiting for a body that never came. HEAD, 204 and HTTP/1.0 are framed correctly.
  - `--upstream` is checked at start: no credentials in the URL, a valid port, and plain
    http only to this machine. Nothing a request raises goes unanswered.
  - OpenAI's failed responses, error events and policy codes are read, and a body that would
    not parse is `unknown`, never `ok`. A long event arriving in pieces is read in linear time.
- `watch`:
  - Declines from clients that name no session are not counted as one run, and one request
    seen by both the proxy and a transcript is reported once.
  - A log rewritten in place is read again, one poll reads at most 32 MB, and `--json
    --notify` notifies.
- Desktop notifications no longer load the proxy (32 ms on the path where a refusal has just
  ended a turn), and on macOS non-ASCII text arrives intact.

## 0.2.0 — 2026-12-01

First public release.

### Claude Code
- Transcript forensics: `audit`, `profile`, `scan`, `trace`, `session`, `remedy`, `report`
  and `bisect`.
  - Refusals are counted per API request (deduplicated by request id) and joined to Claude
    Code's own refusal records. The refused message is named by digest, never reproduced.
  - `profile` reports:
    - how declines cluster within a session;
    - the cascade after a first decline;
    - context-size effects, controlled for survivorship;
    - a model comparison made only before each session's first decline. Claude Code's refusal
      fallback moves a declined session onto another model, so turn-level by-model rates
      measure the fallback, not the model.
  - `report` builds a support-ticket bundle for classifier false positives: request ids,
    classifier request ids and digests.
  - `audit` checks the invariants those numbers depend on against your own transcripts, and
    exits non-zero if any fail.
- `hook claude-code` is a Stop / SessionStart hook. It warns you, never the model, when a
  session declines. That includes a decline the refusal fallback rescued, after which Claude
  Code keeps the session on the fallback model.
- `excise` writes a clean copy of a declined session for you to `/resume`.
  - It removes the decline's own debris: the declined response, the harness's notices and
    refusal record, and the results of tool calls made inside a declined response.
  - Everything else is kept unchanged.
  - The hook (`--excise`) and `watch --excise` can write the copy between turns.
  - `profile` measures what happens after a copy is resumed.

### Any agent
- `proxy` is an observe-only loopback proxy for the Anthropic, OpenAI and Gemini wire formats.
  It records each response's stop reason, never headers, bodies or text.
- `watch` is a live monitor across Claude Code, GitHub Copilot CLI, Antigravity CLI and the
  proxy's log.
- `agents` shows what each agent installed on the machine can report.

### Notes
- Python 3.10+, standard library only.
- Reports and state live in `$REFUSECTOMY_HOME`, or by default in the platform's state
  directory.
- 0.1.0 was an internal release.

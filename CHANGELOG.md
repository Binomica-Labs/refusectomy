# Changelog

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

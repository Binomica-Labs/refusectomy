"""The CLI agents refusectomy knows: where their session logs live, and what those logs can say.

  claude-code  <CLAUDE_CONFIG_DIR or ~/.claude>/projects/**/*.jsonl
               everything: each refusal with the classifier's category, the model, the
               harness's switch to a fallback model, and (by digest) the refused message
  copilot      ~/.copilot/session-state/<session>/events.jsonl
               no model stop reason is written, so refusals cannot be seen; tool failures
               and session errors only. Its model traffic goes to GitHub's backend, which
               refusectomy does not intercept
  antigravity  ~/.gemini/antigravity-cli/brain/<conversation>/.system_generated/logs/transcript_full.jsonl
               error steps only; a safety block is seen only if the agent logs it as an
               error, and only its status words (SAFETY, PROHIBITED_CONTENT, ...) are read
  proxy        signals.jsonl written by `refusectomy proxy` -- any agent pointed at it

A reader turns one log record into signals: dicts of enums and identifiers, never text.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Callable

from refusectomy.providers import GEMINI_BLOCKS, GEMINI_RECITATION

GOOGLE_STATUS = {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "PERMISSION_DENIED",
                 "UNAUTHENTICATED", "INVALID_ARGUMENT", "INTERNAL", "FAILED_PRECONDITION",
                 "NOT_FOUND", "CANCELLED", "ABORTED"}
_CODE = re.compile(r"^[A-Za-z0-9_.:-]{1,40}$")


@dataclass
class Agent:
    name: str
    pattern: str
    sees: str
    watch: str
    reader: Callable[[dict, str], list]
    refusal_aware: bool
    # Bytes a line must contain for the reader to make anything of it. The watch tests
    # this before parsing, so the bulk of a log -- tool output, file contents -- is never
    # parsed at all. None parses every line.
    needles: tuple | None = None

    def files(self) -> list[str]:
        return sorted(f for f in glob.glob(self.pattern, recursive=True) if os.path.isfile(f))


def _enum(v) -> str | None:
    """A short code-like string, or nothing: free text never becomes a signal field."""
    return v if isinstance(v, str) and _CODE.match(v) else None


def _id(v) -> str | None:
    """An id a record carries: a string, or nothing."""
    return v if isinstance(v, str) and v and len(v) <= 200 else None


def _claude(rec: dict, path: str) -> list:
    from refusectomy.claude_code import project_of
    t = rec.get("type")
    base = {"agent": "claude-code", "session": _id(rec.get("sessionId")) or "",
            "project": project_of(path), "ts": _id(rec.get("timestamp")) or ""}
    msg = rec.get("message")
    if t == "assistant" and isinstance(msg, dict) and msg.get("stop_reason") == "refusal":
        model = _id(rec.get("requestedModel")) or _id(msg.get("model")) or ""
        if model == "<synthetic>":
            return []                      # the harness's own notice, not a response
        sd = msg.get("stop_details") if isinstance(msg.get("stop_details"), dict) else {}
        return [{**base, "kind": "refusal", "category": _enum(sd.get("category")), "model": model,
                 "request_id": _id(rec.get("requestId")), "subagent": bool(rec.get("isSidechain")),
                 "mid_stream": bool(msg.get("content"))}]
    if t == "system" and str(rec.get("subtype", "")).startswith("model_refusal"):
        fb = rec.get("subtype") == "model_refusal_fallback"
        return [{**base, "kind": "refusal", "category": _enum(rec.get("apiRefusalCategory")),
                 "model": _id(rec.get("originalModel")), "request_id": _id(rec.get("requestId")),
                 "warning": True, "fallback": _id(rec.get("fallbackModel")) if fb else None}]
    return []


def _copilot(rec: dict, path: str) -> list:
    t = str(rec.get("type") or "")
    data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
    err = data.get("error")
    code = _enum(err.get("code") or err.get("type")) if isinstance(err, dict) else None
    base = {"agent": "copilot", "session": os.path.basename(os.path.dirname(path)),
            "ts": rec.get("timestamp") or "", "model": _enum(data.get("model"))}
    if t == "error" or t.endswith(".error"):
        return [{**base, "kind": "error", "reason": code or _enum(t)}]
    if t == "tool.execution_complete" and err:
        return [{**base, "kind": "tool_error", "reason": code}]
    return []


def _antigravity(rec: dict, path: str) -> list:
    if rec.get("type") != "ERROR_MESSAGE":
        return []
    text = str(rec.get("error") or "") + " " + str(rec.get("error_code") or "")
    words = set(re.findall(r"\b[A-Z][A-Z_]{3,}\b", text))
    http = re.search(r"\b([45]\d\d)\b", text)
    conv = path.split(f"{os.sep}brain{os.sep}")[-1].split(os.sep)[0]
    base = {"agent": "antigravity", "session": conv, "ts": rec.get("created_at") or ""}
    if words & GEMINI_BLOCKS:
        return [{**base, "kind": "filtered", "reason": sorted(words & GEMINI_BLOCKS)[0]}]
    if words & GEMINI_RECITATION:
        return [{**base, "kind": "recitation", "reason": sorted(words & GEMINI_RECITATION)[0]}]
    status = sorted(words & GOOGLE_STATUS)
    return [{**base, "kind": "error", "reason": status[0] if status else (http.group(1) if http else None)}]


def _proxy(rec: dict, path: str) -> list:
    if rec.get("source") != "proxy" or rec.get("kind") in (None, "ok"):
        return []
    return [{**rec, "agent": "proxy", "client": rec.get("agent")}]


def registry(home: str | None = None) -> list[Agent]:
    from refusectomy.claude_code import TRANSCRIPT_ROOT
    from refusectomy.proxy import signals_path
    h = glob.escape(home or os.path.expanduser("~"))
    return [
        Agent("claude-code", os.path.join(glob.escape(TRANSCRIPT_ROOT), "**", "*.jsonl"),
              "refusals, classifier category, model fallback, refused message (digest)",
              "watch; hook claude-code; forensics (profile, report, ...)", _claude, True,
              (b"refusal",)),                # stop_reason "refusal" and subtype model_refusal_*
        Agent("copilot", os.path.join(h, ".copilot", "session-state", "*", "events.jsonl"),
              "tool failures and session errors only -- no model stop reason is logged",
              "watch (errors only); its model traffic is not proxiable", _copilot, False,
              (b"error",)),
        Agent("antigravity", os.path.join(h, ".gemini", "antigravity-cli", "brain", "*",
                                          ".system_generated", "logs", "transcript_full.jsonl"),
              "error steps; safety blocks only when logged as errors",
              "watch (errors only); its model traffic is not proxiable", _antigravity, False,
              (b"ERROR_MESSAGE",)),
        Agent("proxy", glob.escape(signals_path()),
              "every response's stop reason, from any agent pointed at the proxy",
              "proxy, then watch", _proxy, True),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="refusectomy agents",
                                 description="Which agents are here, and what each can report.")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for ag in registry():
        files = ag.files()
        rows.append({"agent": ag.name, "detected": bool(files), "logs": len(files),
                     "refusal_aware": ag.refusal_aware, "sees": ag.sees, "watch": ag.watch,
                     "pattern": ag.pattern})
    if a.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f"{'agent':<13}{'logs':>6}  what its logs can say")
    for r in rows:
        print(f"{r['agent']:<13}{r['logs'] if r['detected'] else '-':>6}  {r['sees']}")
        print(f"{'':<21}live: {r['watch']}")
    print("\nAny agent whose API base URL you can set is fully visible through the proxy:\n"
          "  refusectomy proxy        then ANTHROPIC_BASE_URL / OPENAI_BASE_URL / a Gemini base URL\n"
          "                           -> the address it prints, and `refusectomy watch` beside it.")
    windows()
    return 0


def windows() -> None:
    """Claude Code windows open now, and those no refusectomy check is running in: a window
    open before the plugin was installed or updated runs without it until /reload-plugins
    there -- no warnings, no /excise."""
    from refusectomy import claude_code as cc
    wins = cc.open_sessions()
    if not wins:
        return
    missing = cc.unwatched_windows()
    print(f"\nClaude Code windows open now: {len(wins)}; refusectomy is checking "
          f"{len(wins) - len(missing)} of them.")
    if missing:
        print("Not checked, as they started before the plugin was installed or updated "
              "(type /reload-plugins in each):")
    for w, _path in missing:
        print(f"  {cc._short_home(w['cwd']) or '?'}  (session {w['session'][:8]})")

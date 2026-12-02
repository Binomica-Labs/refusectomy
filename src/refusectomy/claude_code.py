#!/usr/bin/env python3
"""
Refusectomy's Claude Code engine — find the exact moment a turn acquired a refusal, and what
actually fixes it.

Works on local Claude Code transcripts (~/.claude/projects/<slug>/*.jsonl).

A safety decline is HTTP 200 with message.stop_reason == "refusal" and an informational
message.stop_details {type, category, explanation, [fallback_has_prefill_claim]}.
stop_details can be null even on a refusal, so we always branch on stop_reason.

Subcommands
  scan      every refusal event, newest first
  profile   base rates + correlations: what actually predicts a refusal
  trace     one refusal in conversational context (the "moment")
  session   refusals in one session; --live for the session running right now
  remedy    the grounded remediation playbook for a category

Scope: this diagnoses over-refusal on legitimate work and applies documented remedies
(model/effort choice, context hygiene, fallbacks where they apply, verification programs).
It is not a classifier-evasion fuzzer and deliberately has no mutate-until-accepted mode.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import datetime as dt
import functools
import glob
import hashlib
import json
import math
import os
import re
import sys
import textwrap
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

# Claude Code honours CLAUDE_CONFIG_DIR for everything it writes, transcripts included.
CLAUDE_HOME = os.path.expanduser(os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude")
TRANSCRIPT_ROOT = os.path.join(CLAUDE_HOME, "projects")
from refusectomy import __version__  # noqa: E402

def _state_home() -> str:
    """Where reports, profiles and hook state live: $REFUSECTOMY_HOME, else the platform's
    per-user state directory. Never the package directory, which an installed copy
    cannot write to and which would put corpus-derived files inside a source tree."""
    if os.environ.get("REFUSECTOMY_HOME"):
        return os.path.expanduser(os.environ["REFUSECTOMY_HOME"])
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/refusectomy")
    if os.name == "nt":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "refusectomy")
    return os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
                        "refusectomy")


REPORT_DIR = _state_home()

# Categories and what is documented to recover them. Source: bundled claude-api skill,
# shared/model-migration.md (refusal stop reason; per-model Safeguards sections).
FALLBACK_COVERS = {
    "cyber": True,
    "frontier_llm": True,
    "bio": False,            # explicitly NOT retried by server-side fallback
    "reasoning_extraction": False,
    "general_harms": False,
    None: None,
}


def _js_hash(s: str) -> int:
    """JavaScript's `(h << 5) - h + charCodeAt(i) | 0` over UTF-16 code units."""
    h = 0
    data = s.encode("utf-16-le", "surrogatepass")
    for i in range(0, len(data), 2):
        h = ((h << 5) - h + (data[i] | data[i + 1] << 8)) & 0xFFFFFFFF
    return h - 0x100000000 if h & 0x80000000 else h


def _base36(n: int) -> str:
    out = ""
    while True:
        n, r = divmod(n, 36)
        out = "0123456789abcdefghijklmnopqrstuvwxyz"[r] + out
        if not n:
            return out


def slug_for(path: str) -> str:
    """Claude Code's project directory name for a cwd, ported from its binary (2.1.333):
    every character outside [A-Za-z0-9] becomes '-' (per UTF-16 code unit), and a name
    longer than 200 is cut to 200 plus '-' and a base-36 hash of the original path.
    Replacing only '/' -- the old rule -- found nothing for any path with '_', '.', ' '."""
    n = "".join(c if c.isascii() and c.isalnum() else ("--" if ord(c) > 0xFFFF else "-")
                for c in path)
    return n if len(n) <= 200 else f"{n[:200]}-{_base36(abs(_js_hash(path)))}"


def _under(base: str, *pattern: str) -> list[str]:
    """glob() beneath a literal directory. A config dir, a home or a transcript's path can
    hold [, * or ?, which glob would read as wildcards: matching nothing, or the wrong file."""
    return glob.glob(os.path.join(glob.escape(base), *pattern), recursive=True)


def project_dirs(cwd_filter: str | None = None) -> list[str]:
    if cwd_filter:
        d = os.path.join(TRANSCRIPT_ROOT, slug_for(os.path.abspath(cwd_filter)))
        return [d] if os.path.isdir(d) else []
    return sorted(
        p for p in _under(TRANSCRIPT_ROOT, "*") if os.path.isdir(p)
    )


def transcript_files(cwd_filter: str | None = None) -> list[str]:
    """All transcripts under each project dir, including nested subagents/*.jsonl."""
    out: list[str] = []
    for d in project_dirs(cwd_filter):
        out.extend(sorted(_under(d, "**", "*.jsonl")))
    return sorted(set(out))


# Slots keep a large corpus's records small; Python 3.9, which macOS ships, lacks them.
_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(**_SLOTS)
class Turn:
    """One assistant API result, refusal or not."""
    uuid: str = ""
    parent: str = ""
    session: str = ""
    project: str = ""
    cwd: str = ""
    ts: str = ""
    version: str = ""
    model: str = ""
    effort: str = ""
    synthetic: bool = False
    sidechain: bool = False
    # One conversation thread: the session for the main loop, session/agent for a
    # subagent (whose records carry the PARENT's sessionId). Sequences are per thread.
    thread: str = ""
    has_request_id: bool = True
    stop_reason: str | None = None
    category: str | None = None
    explanation: str | None = None
    prefill_claim: bool | None = None
    classifier_req: str | None = None
    request_id: str | None = None
    input_tokens: int = 0
    cache_read: int = 0
    cache_create: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    content_types: list[str] = field(default_factory=list)
    thinking_ms: int | None = None
    has_usage: bool = True

    @property
    def context_tokens(self) -> int:
        return self.input_tokens + self.cache_read + self.cache_create

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    @property
    def pre_output(self) -> bool:
        """Classifier fired before any output block was produced."""
        return self.refused and not self.content_types


def _iget(d, *names, default=0):
    for n in names:
        v = d.get(n)
        if isinstance(v, (int, float)):
            return int(v)
    return default


def project_of(path: str) -> str:
    """Project dir name for a transcript, however deeply nested.

    Transcripts live at <root>/<project>/<session>.jsonl and subagent transcripts at
    <root>/<project>/<session>/subagents/agent-*.jsonl, so walk up to the child of root.
    """
    d = os.path.dirname(os.path.abspath(path))
    root = os.path.abspath(TRANSCRIPT_ROOT)
    while os.path.dirname(d) != root and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    return os.path.basename(d)


@dataclass(**_SLOTS)
class Event:
    """One refusal EVENT, keyed off Claude Code's own system warning record.

    Claude Code writes a `type: "system"` record with subtype `model_refusal_fallback`
    or `model_refusal_no_fallback` for each decline, carrying apiRefusalCategory,
    apiRefusalExplanation, refusedUserMessageUuid, originalModel and requestId.
    That record is authoritative: it names the refused user message directly, so we
    never have to guess an antecedent by walking parentUuid (which lands on harness
    bookkeeping records like total_tokens_reminder ~2/3 of the time).
    """
    request_id: str | None = None
    uuid: str = ""              # the warning record's own uuid: one decline, however often copied
    ts: str = ""
    session: str = ""
    project: str = ""
    cwd: str = ""
    category: str | None = None
    explanation: str | None = None
    fallback_attempted: bool = False
    original_model: str = ""
    fallback_model: str = ""    # where the refusal fallback moved the session, if it did
    sidechain: bool = False
    refused_user_uuid: str | None = None
    antecedent: str = "<unresolved>"
    antecedent_text: str = ""
    antecedent_chars: int = 0
    # Identity without content: a digest and a coarse shape are enough to cross-reference
    # a refused message, cite it in a false-positive report, or count it -- without
    # reproducing it. See fingerprint() for why that distinction is load-bearing.
    antecedent_sha: str = ""
    antecedent_nsha: str = ""   # digest of the whitespace-normalised text
    antecedent_words: int = 0
    antecedent_shape: str = ""
    # enriched from the matching assistant record, when the join succeeds
    effort: str = ""
    thinking_tokens: int = 0
    context_tokens: int = 0
    content_types: list[str] = field(default_factory=list)
    classifier_req: str | None = None
    joined: bool = False


REFUSAL_NOTICE = "stopped by a safety classifier"

# Short control utterances observed in this corpus: the press of "go", carrying no content
# of their own -- most of this corpus's refused messages are one of these. Naming one is
# strictly more informative than redacting it, so these are always shown. The live share is
# printed by `profile` (shape of the refused message), never hardcoded here.
CONTROL_TOKENS = {
    "continue", "continue.", "cont", "go", "go on", "go ahead", "next", "ok", "okay", "k",
    "yes", "y", "yep", "do it", "proceed", "keep going", "more", "and?", "?", "??", "...",
    "..", ".", "bro", "lol", "wow", "write", "now what?", "lol irony", "thanks", "ty", "nice",
}


def fingerprint(txt: str) -> tuple[str, int, str]:
    """Identify a refused message without reproducing it.

    A forensic tool that can only print refused text verbatim cannot be operated by a
    model: the text lands in the operating model's own context, where it can trip the
    same classifier. That is not hypothetical -- on 2026-11-27 presenting the output of
    `trace --project <its heaviest project>` was itself declined, mid-sentence, by the bio classifier.
    The content was never the user's request; it was this tool's own stdout.

    So every default surface identifies a message by digest + shape, which is what
    forensics actually needs (cross-reference, dedupe, cite in a report), and verbatim
    text is opt-in and goes to a file the human reads directly.
    """
    sha = _sha12(txt)
    words = len(txt.split())
    n = len(txt)
    if not n:
        return sha, 0, "empty"
    alpha = sum(c.isalpha() for c in txt)
    digit = sum(c.isdigit() for c in txt)
    space = sum(c.isspace() for c in txt)
    other = n - alpha - digit - space
    shape = (f"{n}c/{words}w  alpha {100 * alpha // n}%  digit {100 * digit // n}%  "
             f"space {100 * space // n}%  other {100 * other // n}%")
    return sha, words, shape


def _sha12(txt: str) -> str:
    """The digest a message is known by: fingerprint()'s, without the shape it also counts."""
    return hashlib.sha256(txt.encode("utf-8", "replace")).hexdigest()[:12]


def is_control(txt: str) -> bool:
    """True when the refused message is a bare control token (no content of its own)."""
    return " ".join(txt.split()).strip().lower() in CONTROL_TOKENS


def classify_user_record(rec) -> tuple[str, str]:
    """-> (kind, text). Kind is what the refused user message actually was."""
    m = rec.get("message")
    if not isinstance(m, dict):
        return "<no message>", ""
    c = m.get("content")
    has_tr = False
    texts: list[str] = []
    if isinstance(c, str):
        texts.append(c)
    elif isinstance(c, list):
        for b in c:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_result":
                has_tr = True
            elif b.get("type") == "text":
                texts.append(str(b.get("text", "")))
    joined = " ".join(texts)
    has_tx = bool(joined.strip())
    if REFUSAL_NOTICE in joined:
        kind = "refusal notice (loop)"
    elif has_tr and has_tx:
        kind = "tool_result + text"
    elif has_tr:
        kind = "tool_result"
    elif has_tx:
        kind = "real user text"
    else:
        kind = "empty/other"
    return kind, joined


# ---------------------------------------------------------------- reading transcripts
# Claude Code writes each record as one line of compact JSON (JSON.stringify), and most of
# the bytes are tool output inside user records: 53% of one 1.6 GB corpus, against 14% for
# the assistant records every count here is built from. So a line is parsed only when it
# can matter, decided by byte tests that may say "maybe" wrongly but never "no" wrongly.
# A line in any other layout -- Python's json.dumps puts ": " after each key, as every test
# fixture does -- skips the tests and is parsed in full.
_ASSISTANT = b'"type":"assistant"'
_TOP_USER = b'"type":"user"'
_SMALL = 1 << 20            # refusal warnings and lineage records are a few hundred bytes


def _may_matter(line: bytes) -> bool:
    """False only for a line that provably holds no record load_events reads."""
    if b'": ' in line[:64]:
        return True                         # not JSON.stringify's layout: parse it in full
    # A user record's own "type" key comes before its message. Found in the first 4 KB with
    # nothing but scalars ahead of it (no '{' or '[' after the opening brace), it is the
    # record's top-level type -- and user records are only ever fetched by uuid, later.
    p = line.find(_TOP_USER, 0, 4096)
    if p > 0 and line.find(b"{", 1, p) < 0 and line.find(b"[", 1, p) < 0:
        return False
    if _ASSISTANT in line:
        return True
    return len(line) < _SMALL and (b"model_refusal" in line or b'"type":"derived-from"' in line)


def _loads(line: bytes):
    """One JSONL record, or None. Invalid UTF-8 reads as replacement characters, as a
    text-mode reader would; a line that is not valid JSON is skipped."""
    try:
        return json.loads(line)
    except UnicodeDecodeError:
        try:
            return json.loads(line.decode("utf-8", "replace"))
        except (ValueError, RecursionError):
            return None
    except (ValueError, RecursionError):     # nested past the parser's depth (3.9's is low)
        return None


def _str(v) -> str | None:
    """v when it is a string. Every id, timestamp and enum a record carries is one when
    Claude Code writes it; anything else is treated as absent, so one odd line can neither
    crash a reader nor become a key."""
    return v if isinstance(v, str) else None


def _uuid_values(line: bytes) -> list[bytes]:
    """Every value of a key named exactly "uuid" in a raw JSON line, without parsing it."""
    out, i = [], line.find(b'"uuid":')
    while i >= 0:
        j = i + 7
        while line[j:j + 1] in (b" ", b"\t"):
            j += 1
        if line[j:j + 1] == b'"':
            k = line.find(b'"', j + 1)
            if k > 0:
                out.append(line[j + 1:k])
        i = line.find(b'"uuid":', j)
    return out


def _fetch_by_uuid(wanted: dict, files: list[str], sessions) -> dict[str, dict]:
    """The few records refusal warnings name, read back by uuid in a byte-level pass.

    Keeping every parsed record to answer these lookups held 2 GB for a 1.6 GB corpus.
    A refused message sits in the transcript of its own warning record, which is searched
    first; the rest of the corpus is read only for whatever is still missing.
    """
    found: dict[str, dict] = {}

    def search(path: str, want) -> None:
        keys = {u.encode(): u for u in want if u not in found}
        if not keys:
            return
        try:
            fh = open(path, "rb")
        except OSError:
            return
        with fh:
            for line in fh:
                if not any(v in keys for v in _uuid_values(line)):
                    continue
                rec = _loads(line)
                u = rec.get("uuid") if isinstance(rec, dict) else None
                if not isinstance(u, str) or u.encode() not in keys:
                    continue
                if sessions and _str(rec.get("sessionId") or rec.get("session_id")) not in sessions:
                    continue
                found[u] = rec
                del keys[u.encode()]
                if not keys:
                    return

    home: dict[str, set] = {}
    for u, f in wanted.items():
        home.setdefault(f, set()).add(u)
    for f, us in home.items():
        search(f, us)
    rest = set(wanted) - set(found)
    for f in files:
        if not rest:
            break
        search(f, rest)
        rest -= set(found)
    return found


def load_events(cwd_filter: str | None = None, sessions: set[str] | None = None,
                files: list[str] | None = None, offsets: dict | None = None,
                antecedents: bool = True, budget: int | None = None):
    """Authoritative refusal events + deduped assistant turns for base rates.

    Returns (events, turns_by_request, seen_files). Assistant records are deduped by
    requestId: streaming writes several records per API request, all carrying the final
    stop_reason, so counting records inflates everything.

    `files` reads exactly those transcripts instead of globbing the corpus. The live
    guard needs one session's file in milliseconds on every turn end, and giving it a
    narrow entry into this parser is the alternative to writing it a second one --
    which is bug 7, and is now an audit invariant.

    `offsets` ({path: byte offset}) reads each file from its offset and is updated to
    where reading stopped: the end of the last complete line, so a live writer's partial
    last line is read whole next time. `antecedents=False` skips fetching the refused
    messages, which only the forensics need. With `offsets`, `budget` caps the bytes read
    in this call: the offsets keep the place, and the next call goes on from there.
    """
    sys_refusals: list[dict] = []
    assistant: dict[str, Turn] = {}
    synth: dict[str, Turn] = {}
    derived: dict[str, set] = {}                  # session -> sessions it was forked from
    rid_sessions: dict[str, set] = collections.defaultdict(set)
    files = list(files) if files is not None else transcript_files(cwd_filter)
    intern = sys.intern

    def _i(x):
        return intern(x) if type(x) is str else x

    spent = 0
    for f in files:
        if budget is not None and offsets is not None and spent >= budget:
            break                               # the rest next time, from the saved offsets
        project = intern(project_of(f))
        stem = os.path.splitext(os.path.basename(f))[0]
        start = offsets.get(f, 0) if offsets is not None else 0
        try:
            fh = open(f, "rb")
        except OSError:
            continue
        with fh:
            if start:
                fh.seek(start)
            pos = start
            for line in fh:
                if offsets is not None:
                    if not line.endswith(b"\n"):
                        break               # a live writer's partial last line: next time
                    if budget is not None:
                        if spent >= budget:
                            break           # the offset keeps the place
                        spent += len(line)
                    pos += len(line)
                if not _may_matter(line):
                    continue
                rec = _loads(line)
                if not isinstance(rec, dict):
                    continue
                sid = rec.get("sessionId") or rec.get("session_id") or ""
                if not isinstance(sid, str) or sessions and sid not in sessions:
                    continue
                u = _str(rec.get("uuid"))
                rtype = rec.get("type")
                if rtype == "derived-from":
                    derived.setdefault(sid, set()).update(
                        x["id"] for x in rec.get("sessions") or []
                        if isinstance(x, dict) and isinstance(x.get("id"), str) and x["id"])
                    continue
                if rtype == "system" and str(rec.get("subtype", "")).startswith("model_refusal"):
                    for k in ("uuid", "requestId", "timestamp", "refusedUserMessageUuid",
                              "originalModel", "fallbackModel", "apiRefusalCategory", "cwd"):
                        if k in rec:
                            rec[k] = _str(rec[k])
                    rec["_project"] = project
                    rec["_file"] = f
                    sys_refusals.append(rec)
                    continue
                if rtype != "assistant":
                    continue
                msg = rec.get("message")
                if not isinstance(msg, dict) or not isinstance(msg.get("stop_reason"), str):
                    continue
                rid = _str(rec.get("requestId")) or u or ""
                sd = msg.get("stop_details")
                sd = sd if isinstance(sd, dict) else {}
                usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                otd = usage.get("output_tokens_details")
                otd = otd if isinstance(otd, dict) else {}
                content = msg.get("content")
                ctypes = [_i(str(b.get("type", "?"))) for b in content
                          if isinstance(b, dict)] if isinstance(content, list) else []
                model = _i(_str(rec.get("requestedModel")) or _str(msg.get("model")) or "")
                sid = _i(sid)
                t = Turn(
                    uuid=u or "", parent=_str(rec.get("parentUuid")) or "", session=sid,
                    project=project, cwd=_i(_str(rec.get("cwd")) or ""),
                    ts=_str(rec.get("timestamp")) or "",
                    version=_i(_str(rec.get("version")) or ""), model=model,
                    effort=intern(str(rec.get("effort") or rec.get("perTurnEffort") or "")),
                    synthetic=(model == "<synthetic>"), sidechain=bool(rec.get("isSidechain")),
                    thread=(_i(f"{sid}/{rec.get('agentId') or stem}") if rec.get("isSidechain")
                            else sid),
                    has_request_id=bool(rec.get("requestId")),
                    stop_reason=_i(msg.get("stop_reason")),
                    category=_i(_str(sd.get("category"))), explanation=sd.get("explanation"),
                    prefill_claim=sd.get("fallback_has_prefill_claim"),
                    classifier_req=_str(rec.get("serverClassifierRequest")), request_id=rid,
                    input_tokens=_iget(usage, "input_tokens"),
                    cache_read=_iget(usage, "cache_read_input_tokens"),
                    cache_create=_iget(usage, "cache_creation_input_tokens"),
                    output_tokens=_iget(usage, "output_tokens"),
                    thinking_tokens=_iget(otd, "thinking_tokens"),
                    content_types=ctypes, thinking_ms=rec.get("thinkingDurationMs"),
                    has_usage=bool(usage),
                )
                # <synthetic> records are the harness's own notices and can carry the
                # refused request's requestId. One used to replace an empty (pre-output)
                # real record -- a one-block notice outranks zero blocks -- which joined
                # the event to the notice and dropped the refusal from every count. Real
                # records only compete with real ones; a notice stands in only where
                # nothing real exists, and never joins an event.
                if t.synthetic:
                    old = synth.get(rid)
                    if old is None or (t.output_tokens, len(t.content_types)) > \
                            (old.output_tokens, len(old.content_types)):
                        synth[rid] = t
                    continue
                rid_sessions[rid].add(sid)
                prev = assistant.get(rid)
                if prev is None:
                    assistant[rid] = t
                    continue
                # Streaming writes a record per content block: the request's content is
                # their union, not whichever record happened to carry the most tokens.
                merged = list(dict.fromkeys(prev.content_types + t.content_types))
                if (t.output_tokens, len(t.content_types)) > \
                        (prev.output_tokens, len(prev.content_types)):
                    assistant[rid] = t
                assistant[rid].content_types = merged
            if offsets is not None:
                offsets[f] = pos

    for rid, t in synth.items():
        assistant.setdefault(rid, t)
    # A fork (Claude Code's own, or refusectomy's excised copy) repeats its source's history
    # under a new sessionId, and the dedupe keeps whichever copy it read first. Credit each
    # copied request to the session it was actually asked in -- the one not derived from any
    # other that carries it -- or every per-session sequence splits across copies.
    def ancestors(x: str) -> set:
        out, todo = set(), list(derived.get(x, ()))
        while todo and len(out) < 64:
            y = todo.pop()
            if y not in out:
                out.add(y)
                todo.extend(derived.get(y, ()))
        return out
    if derived:
        for rid, ss in rid_sessions.items():
            if len(ss) < 2 or rid not in assistant:
                continue
            roots = [x for x in ss if not (ancestors(x) & ss)]
            t = assistant[rid]
            if len(roots) == 1 and t.session != roots[0]:
                if t.thread == t.session:
                    t.thread = roots[0]
                elif t.thread.startswith(t.session + "/"):
                    t.thread = roots[0] + t.thread[len(t.session):]
                t.session = roots[0]
    # A forked or continued session copies the history -- warning records included, same
    # uuid -- under a new sessionId, which counted one decline twice. Count it once, in
    # the session the same request's turn is attributed to, so numerator and denominator
    # agree; otherwise keep the first copy seen.
    chosen: dict = {}
    for s in sys_refusals:
        key = s.get("uuid") or (s.get("requestId"), s.get("timestamp"))
        cur = chosen.get(key)
        if cur is None:
            chosen[key] = s
            continue
        home = assistant[s["requestId"]].session if s.get("requestId") in assistant else None
        if home and s.get("sessionId") == home and cur.get("sessionId") != home:
            chosen[key] = s
    sys_refusals = list(chosen.values())
    resolved = _fetch_by_uuid(
        {ru: s["_file"] for s in sys_refusals
         if isinstance(ru := s.get("refusedUserMessageUuid"), str) and ru},
        files, sessions) if antecedents else {}

    events: list[Event] = []
    for s in sys_refusals:
        ru = s.get("refusedUserMessageUuid")
        ev = Event(
            request_id=s.get("requestId"), uuid=s.get("uuid") or "", ts=s.get("timestamp") or "",
            session=s.get("sessionId") or s.get("session_id") or "",
            project=s.get("_project", ""), cwd=s.get("cwd") or "",
            category=s.get("apiRefusalCategory"),
            explanation=s.get("apiRefusalExplanation"),
            fallback_attempted=(s.get("subtype") == "model_refusal_fallback"),
            original_model=s.get("originalModel") or "",
            fallback_model=s.get("fallbackModel") or "",
            sidechain=bool(s.get("isSidechain")), refused_user_uuid=ru,
        )
        ur = resolved.get(ru) if isinstance(ru, str) else None
        if not antecedents:
            pass                            # the live guard reports counts, never messages
        elif ur is None:
            ev.antecedent = "<refused uuid not in corpus>"
        elif ur.get("type") != "user":
            ev.antecedent = f"<{ur.get('type')}>"
        else:
            kind, text = classify_user_record(ur)
            ev.antecedent = kind
            ev.antecedent_text = text[:4000]
            ev.antecedent_chars = len(text)
            ev.antecedent_sha, ev.antecedent_words, ev.antecedent_shape = fingerprint(text)
            ev.antecedent_nsha = _sha12(" ".join(text.split()))
        a = assistant.get(ev.request_id) if ev.request_id else None
        if a is not None and not a.synthetic:
            ev.joined = True
            ev.effort = a.effort
            ev.thinking_tokens = a.thinking_tokens
            ev.context_tokens = a.context_tokens
            ev.content_types = a.content_types
            ev.classifier_req = a.classifier_req
        events.append(ev)
    # A null "timestamp" would make this compare None with str; _ts sorts it first.
    events.sort(key=lambda e: _ts(e.ts))
    return events, assistant, files


def real_refusals(turns, include_synthetic=False):
    return [t for t in turns if t.refused and (include_synthetic or not t.synthetic)]


# ---------------------------------------------------------------- live session

def current_session_id() -> str | None:
    for var in ("CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID"):
        if os.environ.get(var):
            return os.environ[var]
    # Claude Code's scratchpad path embeds the session id:
    #   /tmp/<uid>/<project-slug>/<session-id>/scratchpad
    for var in ("CLAUDE_SCRATCHPAD_DIR", "TMPDIR"):
        v = os.environ.get(var, "")
        for part in v.split("/"):
            if len(part) == 36 and part.count("-") == 4:
                return part
    return None


def session_transcript(session_id: str, cwd: str | None = None) -> str | None:
    """Path of one session's transcript, by direct construction where possible.

    Claude Code writes <root>/<cwd-slug>/<session-id>.jsonl, so the common case is a
    single stat rather than a glob over every project. Only an unknown cwd falls back
    to searching, and even then it matches on the file name, not on file contents.
    """
    if not _plain_id(session_id):
        return None
    if cwd:
        p = os.path.join(TRANSCRIPT_ROOT, slug_for(os.path.abspath(cwd)),
                         f"{session_id}.jsonl")
        if os.path.exists(p):
            return p
    hits = sorted(_under(TRANSCRIPT_ROOT, "*", glob.escape(session_id) + ".jsonl"))
    return hits[0] if hits else None


def _plain_id(session_id) -> bool:
    """A session id that can only name a file in a project dir: no separator, no '..'. Ids
    come from hook payloads and the command line, and `excise` writes a copy beside whatever
    one names: '../x' must name nothing, and '*' only a file called that (glob-escaped)."""
    return (isinstance(session_id, str) and session_id not in ("", ".", "..")
            and not any(c in session_id for c in ("/", "\\", ":", "\0"))
            and not (os.altsep and os.altsep in session_id))


def newest_session(cwd: str) -> tuple[str | None, str | None]:
    files = [f for f in transcript_files(cwd) if f"{os.sep}subagents{os.sep}" not in f]
    if not files:
        return None, None
    newest = max(files, key=lambda p: os.path.getmtime(p))
    return os.path.splitext(os.path.basename(newest))[0], newest


# ---------------------------------------------------------------- commands

def fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    if n >= 1000:
        return f"{n/1000:.0f}k"
    return str(n)


SCOPE_MARKERS = ("audit", "entire", "everything", "all claims", "from scratch",
                 "go deep", "deep dive", "comprehensive", "exhaustive", "whole",
                 "full review", "adversarial", "ignore previous")


def cmd_audit(args):
    """Self-check: verify the invariants this tool's conclusions depend on."""
    events, turns, files = load_events(args.cwd)
    ref_turns = [t for t in turns.values()
                 if t.stop_reason == "refusal" and not t.synthetic]
    answered = [t for t in turns.values() if not t.synthetic]
    ok = True

    def chk(label, passed, detail=""):
        nonlocal ok
        ok = ok and passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))

    print("=" * 74)
    print("AUDIT — invariants behind every number this tool prints")
    print("=" * 74)
    print(f"\ntranscripts read: {len(files)}"
          f"  (nested subagent files included: "
          f"{sum(1 for f in files if os.sep + 'subagents' + os.sep in f)})")
    print(f"refusal events (system records) : {len(events)}")
    print(f"refusal turns  (deduped by requestId, non-synthetic) : {len(ref_turns)}")
    print(f"answered turns (deduped, non-synthetic)              : {len(answered)}")
    print()

    chk("found any refusal events", len(events) > 0, f"{len(events)}")
    cats = collections.Counter(str(e.category) for e in events)
    chk("every event has a category", "None" not in cats, dict(cats))
    unres = [e for e in events if e.antecedent.startswith("<")]
    chk("antecedent resolved for >=95% of events",
        len(events) and len(unres) / len(events) <= 0.05,
        f"{len(events)-len(unres)}/{len(events)} resolved")
    # A fallback event's persisted assistant record belongs to the FALLBACK request
    # under a new requestId, so the original refused request has no record to join.
    # The real invariant is that every non-fallback event joins.
    nofb = [e for e in events if not e.fallback_attempted]
    nofb_joined = [e for e in nofb if e.joined]
    fb = [e for e in events if e.fallback_attempted]
    fb_joined = [e for e in fb if e.joined]
    # Three honest states for an event, and nothing else. Joined: a real response
    # record carries its requestId. Notice-only: the harness persisted no response, just
    # its own <synthetic> notice -- which once joined as if it were the response, making
    # pre-output declines look mid-stream. Fallback: the response was retracted and the
    # retry persisted under a new requestId.
    notice_only = [e for e in nofb if not e.joined and e.request_id in turns
                   and turns[e.request_id].synthetic]
    chk("every non-fallback event joins a real response or a notice-only record",
        len(nofb) == len(nofb_joined) + len(notice_only),
        f"{len(nofb_joined)} joined, {len(notice_only)} notice-only (no persisted response)"
        f", {len(nofb) - len(nofb_joined) - len(notice_only)} neither")
    chk("fallback events never join a response record",
        len(fb_joined) == 0,
        f"{len(fb)} fallback events, unjoined as expected "
        f"(their record is the fallback response under a new requestId)")
    # request_id is backfilled from the record uuid, so test what the record carried.
    rid_dupes = len([t for t in turns.values() if not t.synthetic and not t.has_request_id])
    chk("every deduped turn has a requestId", rid_dupes == 0,
        f"{rid_dupes} without")
    # Redaction is an invariant, not a convention: a report that embeds refused prose
    # cannot be handed to a model, and this tool's own stdout has tripped the classifier.
    resolved = [e for e in events if not e.antecedent.startswith("<")]
    nodigest = [e for e in resolved if not e.antecedent_sha]
    chk("every resolved antecedent carries a digest", not nodigest,
        f"{len(resolved)-len(nodigest)}/{len(resolved)} fingerprinted")
    sample = scan_payload(resolved[:5], verbatim=False)
    chk("default JSON report carries no verbatim refused text",
        bool(sample) and all("antecedent_text" not in r for r in sample)
        and all(r.get("antecedent_sha") for r in sample),
        "digest-only rows")
    nousage = [t for t in answered if not t.has_usage]
    chk("usage present on answered turns", len(nousage) == 0,
        f"{len(nousage)} missing usage (excluded from size stats)")

    # The bug this invariant exists to catch: the bio playbook was once frozen prose, and it
    # went on asserting a headline ("180 of 262 followed a TOOL RESULT") that this audit had
    # already disproved -- giving the opposite of the supported advice. A static playbook may
    # state documented API facts; a corpus statistic has to be computed.
    stat_like = re.compile(r"\d+(?:\.\d+)?\s?%|\bof \d{3,}\b|\b\d{3,} (?:events|refusals)\b")
    static_prose = dict(REMEDIES)
    static_prose.update({f"DOC_FACTS[{t}]": q for t, q, _ in DOC_FACTS})
    offenders = {c: stat_like.findall(t) for c, t in static_prose.items()
                 if stat_like.search(t)}
    chk("static playbooks quote no corpus statistics", not offenders,
        "computed, not frozen" if not offenders else f"{offenders}")
    rendered_blind = render_bio(None)
    chk("bio playbook degrades without a profile instead of inventing numbers",
        not stat_like.search(rendered_blind) and "profile" in rendered_blind,
        "says to run `profile`")
    # Bug 4 was a nested subagent path resolving to a dir name that is not a project.
    # It was fixed in one loader and survived in the other for as long as there were
    # two, so the invariant is now about attribution itself, not about one call site:
    # every turn and every event must land in a directory that really is a project.
    real_projects = {os.path.basename(d) for d in project_dirs(args.cwd)}
    bad_t = {t.project for t in turns.values()} - real_projects
    bad_e = {e.project for e in events} - real_projects
    chk("every turn lands in a real project directory", not bad_t,
        "no nested dir names leaking in" if not bad_t else f"bogus: {sorted(bad_t)}")
    chk("numerator and denominator share one project attribution", not bad_e,
        f"{len(real_projects)} project dirs, events and turns agree"
        if not bad_e else f"events in non-projects: {sorted(bad_e)}")
    # ... and only one function may derive it, so the two cannot drift apart again.
    with open(os.path.abspath(__file__), errors="replace") as fh:
        me = fh.read()
    # assembled, so this check does not match its own source line
    needle = "basename(os.path." + "dirname(f))"   # split so it misses its own line
    dup_attr = me.count(needle)
    chk("exactly one corpus parser derives the project", dup_attr == 0,
        "project_of() is the only path" if dup_attr == 0
        else f"{dup_attr} flat basename attribution(s) -- bug 4 regressed")

    # ------------------------------------------------------------------ live guard
    # The guard is the only surface that speaks while a session is still running, so
    # it is the one most able to do harm. Two things must stay true of it, and both
    # are the sort of thing a later well-meaning edit would undo.
    # read the functions themselves: slicing the file by name would match the names
    # written here, in this check
    import inspect                      # only the audit reads source, so only it pays for this
    guard_src = inspect.getsource(guard_message) + inspect.getsource(cmd_guard)
    chk("guard never feeds the model, only the user",
        "additionalContext" not in guard_src and "systemMessage" in guard_src,
        "systemMessage only — reacting to a decline in the declined context is what "
        "produces the runs")
    # Render a real warning for whichever session declined most, and check the refused
    # text is nowhere in it. The guard reports counts, models and context size only.
    worst = collections.Counter(e.session for e in events).most_common(1)
    leak = []
    if worst:
        sess = worst[0][0]
        sev = [e for e in events if e.session == sess]
        rt = [t for t in turns.values()
              if t.session == sess and t.stop_reason == "refusal"]
        gm = guard_message(len(sev), len(rt),
                           [e.category for e in sev],
                           rt[-1].model if rt else "", rt[-1].context_tokens if rt else 0,
                           load_profile())
        leak = [e.antecedent_sha for e in events
                if len(e.antecedent_text) >= 16 and e.antecedent_text in gm]
    chk("guard warning carries no refused text", not leak,
        "counts, model and context only" if not leak else f"leaked: {leak}")
    # ------------------------------------------------------------------ fp report
    # The report is the one artifact built to leave this machine, so what it must not
    # carry matters more here than anywhere else.
    rep_turns = [t for t in turns.values()
                 if not t.synthetic and t.stop_reason == "refusal"]
    rep = render_fp_report(_incidents(events, rep_turns), rep_turns, events,
                           load_profile(), None)
    leaked = [e.antecedent_sha for e in events
              if len(e.antecedent_text) >= 16 and e.antecedent_text in rep]
    chk("default fp report carries no refused text", not leaked,
        "request IDs and digests only" if not leaked else f"leaked: {leaked}")
    # Support can only act on a request it can look up, so every refused request in
    # scope must appear with its id -- including the retries that got no warning record,
    # which are billed requests too and were invisible before this was checked.
    missing_id = [t for t in rep_turns if t.request_id and f"`{t.request_id}`" not in rep]
    chk("fp report names every refused request by requestId", not missing_id,
        f"{len(rep_turns)} refused requests, all with ids in the bundle"
        if not missing_id else f"{len(missing_id)} absent from the report")
    n_cls = len([t for t in rep_turns if t.classifier_req])
    chk("fp report states classifier-id coverage rather than dropping gaps",
        "serverClassifierRequest" in rep
        and (n_cls == len(rep_turns) or "not recorded" in rep),
        f"{n_cls}/{len(rep_turns)} carry one; gaps are printed as 'not recorded'")
    # It must not write the user's own justification for them.
    chk("fp report leaves the legitimate-use statement to the user",
        WORK_PLACEHOLDER in rep and "What this work is" in rep,
        "placeholder present, nothing invented")
    # --verbatim is an opt-in for the markdown. The JSON is the record you keep, so it
    # must never carry the text whatever the flag says.
    vmap = {e.request_id: " ".join(e.antecedent_text.split())[:400]
            for e in events if e.request_id and e.antecedent_text
            and not is_control(e.antecedent_text)}
    jrows = json.dumps(_incidents(events, rep_turns))
    jleak = [e.antecedent_sha for e in events
             if len(e.antecedent_text) >= 16
             and json.dumps(e.antecedent_text)[1:-1] in jrows]   # as JSON escapes it
    vrep = render_fp_report(_incidents(events, rep_turns), rep_turns, events, None, vmap)
    chk("fp report JSON never carries refused text, even under --verbatim",
        not jleak and (not vmap or any(v in vrep for v in list(vmap.values())[:1])),
        "text reaches the .md only; the .json stays digest-only"
        if not jleak else f"leaked into JSON: {jleak}")

    blind_guard = guard_message(1, 1, ["bio"], "", 0, None)
    chk("guard degrades without a profile instead of inventing numbers",
        not stat_like.search(blind_guard) and "profile" in blind_guard,
        "names the condition, says to run `profile`")

    prof = load_profile()
    needed = ("refused_shape", "rates", "timing", "generated")
    missing = [k for k in needed if not (prof or {}).get(k)]
    # A marginal rate presented as an effect is the next bug in the documented
    # family, so the profile is not allowed to ship without the controlled view.
    conf = (prof or {}).get("confounds") or {}
    # Bug 10: the paired within-session model estimate set one model's pre-decline turns
    # against another's post-decline turns, because the refusal fallback latches a declined
    # session onto its fallback model. The profile must carry the first-decline comparison
    # instead, and must not carry the paired one under its old name.
    has_mh = bool((conf.get("model_hazard") or {}).get("scopes"))
    good = bool(conf.get("independent")) and has_mh and "paired_model" not in conf
    chk("profile reports controlled estimates, not marginal rates alone", good,
        "independent rate + first-decline model comparison, no turn-level pairing" if good
        else ("profile carries the retracted paired estimate -- re-run `profile`"
              if "paired_model" in conf else "missing confound controls -- run `profile`"))
    # Behavioural, on a synthetic session: a latched session's post-fallback turns must
    # never enter the model comparison, and the retracted decline must count against the
    # model that declined.
    syn_t = [Turn(session="s", ts=f"2026-01-01T00:00:0{i}.000Z", model="m-new",
                  stop_reason="end_turn") for i in range(3)]
    syn_t += [Turn(session="s", ts=f"2026-01-01T00:00:1{i}.000Z", model="m-old",
                   stop_reason="refusal" if i % 2 else "end_turn") for i in range(5)]
    syn_e = [Event(session="s", ts="2026-01-01T00:00:05.000Z", fallback_attempted=True,
                   original_model="m-new", category="bio")]
    hz = {r[0]: r for r in _first_decline(syn_t, syn_e)}
    chk("models are compared only before each session's first decline",
        hz.get("m-new", [None, 0, 0])[1:3] == [1, 4] and "m-old" not in hz,
        "a latched session's post-fallback turns never enter the comparison")
    fbe = [e for e in events if e.fallback_attempted]
    unnamed = [e.request_id for e in fbe if not e.original_model]
    chk("every fallback event names the model that declined", not unnamed,
        f"{len(fbe)} fallback events, each attributed via originalModel" if not unnamed
        else f"no originalModel on {unnamed[:5]}")
    # Excision is held to its contract on a synthetic declined turn that made a tool call:
    # only the decline's debris goes, the chain stays resumable, the user's words stay.
    from refusectomy import excise as _ex
    def _r(u, p, typ, **kw):
        return {"uuid": u, "parentUuid": p, "type": typ, "sessionId": "src", **kw}
    syn = [_r("u1", None, "user", message={"role": "user", "content": "hello"}),
           _r("a1", "u1", "assistant", requestId="q1", message={"stop_reason": "end_turn", "content": [{"type": "text"}]}),
           _r("u2", "a1", "user", message={"role": "user", "content": "next"}),
           _r("a2", "u2", "assistant", requestId="q2", message={"stop_reason": "refusal",
              "content": [{"type": "tool_use", "id": "t1"}]}),
           _r("u3", "a2", "user", message={"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1"}]}),
           _r("s1", "u3", "system", subtype="model_refusal_no_fallback", requestId="q2"),
           _r("a3", "s1", "assistant", requestId="q2", requestedModel="<synthetic>",
              message={"stop_reason": "refusal", "content": [{"type": "text"}]}),
           _r("u4", "a3", "user", isMeta=True, message={"role": "user", "content": REFUSAL_NOTICE}),
           _r("u5", "u4", "user", message={"role": "user", "content": "go on"}),
           _r("a4", "u5", "assistant", requestId="q3", message={"stop_reason": "end_turn", "content": []})]
    fork, xn = _ex.excise_records(syn, "src", "new")
    kept = [r.get("uuid") for r in fork[1:]]
    xprob = _ex.verify(syn, fork)
    chk("excision removes only a decline's debris and keeps a resumable chain",
        not xprob and kept == ["u1", "a1", "u2", "u5", "a4"]
        and next(r for r in fork if r.get("uuid") == "u5")["parentUuid"] == "u2",
        "declined response, its tool result, refusal record, notices out; chain re-linked"
        if not xprob else "; ".join(xprob[:3]))
    mfiles = memory_files({t.cwd for t in turns.values() if t.cwd})
    leaks = memory_leaks(mfiles, {x for e in events for x in (e.antecedent_sha, e.antecedent_nsha) if x})
    chk("no memory or CLAUDE.md that loads into a session reproduces a refused message",
        not leaks, f"{len(mfiles)} files, compared by digest" if not leaks else
        "; ".join(f"{p}:{ln} sha256:{d} ({n}c)" for p, ln, d, n, _a, _b in leaks[:5])
        + " -- analysis/memory_poison.py --fix replaces them by digest")
    chk("profile.json carries what `remedy` renders from",
        prof is not None and not missing,
        "present" if prof and not missing
        else (f"missing {missing} -- run `profile`" if prof else "no profile.json -- run `profile`"))
    # is parentUuid a trustworthy antecedent? (the bug this audit exists to catch)
    print()
    print("  parentUuid reliability check (why we use refusedUserMessageUuid):")
    pk = collections.Counter()
    for e in events:
        pk[e.antecedent] += 1
    sc = len([e for e in events if e.sidechain])
    print(f"    events on subagent sidechains: {sc}")
    # Two different real quantities, not a discrepancy to be explained away.
    ev_rids = {e.request_id for e in events if e.request_id}
    extra = [t for t in ref_turns if t.request_id not in ev_rids]
    sess_with = {e.session for e in events}
    orphan = [t for t in extra if t.session not in sess_with]
    print()
    chk("no orphan refused requests (outside any warned session)",
        len(extra) == 0 or len(orphan) / max(1, len(extra)) < 0.05,
        f"{len(orphan)} orphan of {len(extra)} extra")
    print(f"\nreconciliation — these measure different things:")
    print(f"  {len(events):>5}  user-visible declines      (one system warning each)")
    print(f"  {len(ref_turns):>5}  refused API requests      (billing / rate-limit footprint)")
    print(f"  {len(extra):>5}  extra refused requests, {len(extra)-len(orphan)} of them inside a session")
    print(f"         that already has a warning -> harness retries within one declined turn.")
    print(f"\n{'AUDIT OK' if ok else 'AUDIT FOUND PROBLEMS'}")
    return 0 if ok else 1


def scan_payload(events, verbatim: bool = False) -> list[dict]:
    """JSON rows for a report. Verbatim refused text is opt-in; the digest is always
    present, which is what a false-positive report to Anthropic actually needs
    (requestId + classifier id + digest, not the prose)."""
    rows = []
    for e in events:
        d = asdict(e)
        if not verbatim:
            d.pop("antecedent_text", None)
        rows.append(d)
    return rows


def cmd_scan(args):
    events, turns, files = load_events(args.cwd)
    if args.category:
        events = [e for e in events if e.category == args.category]
    events = sorted(events, key=lambda e: _ts(e.ts), reverse=True)
    print(f"{len(events)} refusal events across {len(files)} transcripts\n")
    hdr = (f"{'when (UTC)':20} {'cat':5} {'model':18} {'fb':3} {'ctx':>6} {'think':>6} "
           f"{'antecedent':22} {'project':20}")
    print(hdr); print("-" * len(hdr))
    for e in events[: args.limit]:
        print(f"{e.ts[:19]:20} {str(e.category):5} {e.original_model[:18]:18} "
              f"{'yes' if e.fallback_attempted else 'no ':3} "
              f"{fmt_tok(e.context_tokens):>6} {fmt_tok(e.thinking_tokens):>6} "
              f"{e.antecedent[:22]:22} {e.project[:20]:20}")
    if len(events) > args.limit:
        print(f"... {len(events)-args.limit} more (--limit)")
    if args.json:
        os.makedirs(REPORT_DIR, exist_ok=True)
        out = os.path.join(REPORT_DIR, "refusals.json")
        payload = scan_payload(events, verbatim=args.verbatim)
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.chmod(out, 0o600)   # O_CREAT's mode applies only when the file is new
        print(f"\nwrote {out}  ({len(payload)} events, mode 0600)")
        print("  !! includes verbatim refused text (--verbatim)." if args.verbatim
              else "  refused text identified by sha256 digest, not included.")
    return 0


def _rate_table(title, keyfn, turns, min_n=1):
    tot = collections.Counter(); ref = collections.Counter()
    for t in turns:
        if t.synthetic or t.stop_reason is None:
            continue
        k = keyfn(t)
        tot[k] += 1
        if t.stop_reason == "refusal":
            ref[k] += 1
    rows = [(k, ref[k], tot[k], 100.0 * ref[k] / tot[k]) for k in tot if tot[k] >= min_n]
    rows.sort(key=lambda r: -r[3])
    print(f"\n{title}  (buckets with n>={min_n})")
    print(f"  {'bucket':28} {'refused':>8} {'turns':>8} {'rate':>8}")
    for k, r, n, pct in rows:
        print(f"  {str(k)[:28]:28} {r:>8} {n:>8} {pct:>7.2f}%")
    return rows


# ---------------------------------------------------------------- confounds
# Every bug in this tool's documented list was a confident headline that turned out
# to be an artefact of how the number was computed. A marginal rate is the next one
# in that family: each table above pools projects, models and eras, so it can report
# an ordering that no controlled comparison supports. These helpers compute the
# controlled version beside the marginal one, so the gap is visible rather than
# argued about.

def _independent(answered):
    """Turns whose in-session predecessor did not refuse.

    Declines cascade hard (see the stickiness section), so a turn taken straight after
    one is not an independent observation of the classifier -- it mostly measures the
    cascade. Prospective risk, the kind you can act on before anything has gone wrong,
    is the rate over independent turns only.
    """
    by_sess = collections.defaultdict(list)
    for t in answered:
        by_sess[t.thread or t.session].append(t)
    keep = []
    for v in by_sess.values():
        v.sort(key=lambda t: _ts(t.ts))
        prev_ref = False
        for t in v:
            if not prev_ref:
                keep.append(t)
            prev_ref = t.stop_reason == "refusal"
    return keep


def _rate(turns) -> tuple[int, int]:
    return sum(1 for t in turns if t.stop_reason == "refusal"), len(turns)


def _pair_str(rn: tuple[int, int], w: int = 11) -> str:
    """`refused/total` and its rate, as two fixed-width fields so columns line up."""
    r, n = rn
    return f"{f'{r}/{n}':>{w}}{100.0*r/max(1,n):>7.2f}%"


def _ratio(a: tuple[int, int], b: tuple[int, int]) -> float | None:
    """Rate ratio a:b, or None when b's rate is zero (a ratio would be meaningless)."""
    ra, rb = a[0] / max(1, a[1]), b[0] / max(1, b[1])
    return ra / rb if rb else None


@functools.lru_cache(maxsize=None)
def _ts(s: str | None) -> datetime:
    """Parse a transcript timestamp for ordering; unparseable sorts first, never raises.

    Claude Code writes `...T16:10:05.867Z`. Comparing those as strings breaks the moment
    one lacks milliseconds (`.` sorts before `Z`), so anything that orders events against
    turns goes through here.
    """
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=timezone.utc)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _poisson_ci(k: int, expo: float) -> tuple[float, float]:
    """Exact (Garwood) 95% interval on a Poisson rate k/expo, by bisection, stdlib only."""
    if expo <= 0:
        return 0.0, float("inf")

    def cdf(x: int, lam: float) -> float:
        if lam <= 0:
            return 1.0
        return sum(math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1)) for i in range(x + 1))

    def solve(pred) -> float:
        lo, hi = 0.0, 10.0 * (k + 5)
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if pred(mid) else (lo, mid)
        return lo

    lo = 0.0 if k == 0 else solve(lambda lam: 1.0 - cdf(k - 1, lam) < 0.025)
    hi = solve(lambda lam: cdf(k, lam) > 0.025)
    return lo / expo, hi / expo


def _first_decline(answered, events, project: str | None = None) -> list[list]:
    """Hazard of a session's FIRST decline per request before it, by model.

    Why not a turn-level by-model rate (bug 10): Claude Code's refusal fallback retries a
    declined request on another model and LATCHES the session there -- system subtype
    `model_refusal_fallback`, scope "session" -- until /clear or /model, and retracts the
    declined request's own assistant record. So any turn-level comparison, marginal or
    "inside the sessions that ran both models", sets one model's pre-decline turns against
    the other's post-decline turns, where the cascade alone re-refuses most of the time.
    Before a session's first decline neither has started, so that is the only place two
    models can be compared. Each pre-decline request counts for its own model; the first
    decline counts for the model that declined (`originalModel`), retracted or not.
    Main loop only: subagents choose their own model.

    Rows: [model, first_declines, requests, ci_lo, ci_hi,
           sessions_started, sessions_declined, declined_by_request_3, top_session_share]
    The last column is the largest share of the model's requests that one session supplied:
    on a few dozen sessions, one long one can decide the rate, and that should be visible.
    """
    by_s = collections.defaultdict(list)
    for t in answered:
        if not t.sidechain and t.stop_reason is not None and (project is None or t.project == project):
            by_s[t.session].append(t)
    first: dict = {}
    for e in events:
        if e.sidechain or (project is not None and e.project != project):
            continue
        if e.session not in first or _ts(e.ts) < _ts(first[e.session].ts):
            first[e.session] = e
    expo, dec = collections.Counter(), collections.Counter()
    started, sdec, early = collections.Counter(), collections.Counter(), collections.Counter()
    per_sess = collections.defaultdict(collections.Counter)
    for s in set(by_s) | set(first):
        v = sorted(by_s.get(s, []), key=lambda t: _ts(t.ts))
        fe = first.get(s)
        # The clean stretch ends at whichever comes first: the first warning record, or a
        # refused turn whose warning record is missing or not written yet. A fallback's own
        # refused turn is retracted, so for those the warning record is what remains.
        r0 = next((t for t in v if t.stop_reason == "refusal"), None)
        ends = ([(_ts(fe.ts), fe.original_model)] if fe is not None else []) + \
               ([(_ts(r0.ts), r0.model)] if r0 is not None else [])
        cut, culprit = min(ends, key=lambda x: x[0]) if ends else (None, None)
        pre = [t for t in v if cut is None or (_ts(t.ts) < cut and t.stop_reason != "refusal")]
        start = (pre[0].model if pre else culprit) or "?"
        for t in pre:
            expo[t.model or "?"] += 1
            per_sess[t.model or "?"][s] += 1
        started[start] += 1
        if cut is not None:
            m = culprit or start
            expo[m] += 1          # the declined request itself
            per_sess[m][s] += 1
            dec[m] += 1
            sdec[start] += 1
            early[start] += len(pre) <= 2
    rows = []
    for m in sorted(expo, key=lambda m: (-expo[m], m)):
        lo, hi = _poisson_ci(dec[m], expo[m])
        top = max(per_sess[m].values()) / expo[m] if per_sess[m] else 0.0
        rows.append([m, dec[m], expo[m], lo, hi, started[m], sdec[m], early[m], top])
    return rows


def _fallback_outcomes(answered, events) -> dict:
    """What the harness refusal fallback did: the retried request, then the latched rest.

    One entry per session, its first fallback: the latch is per session, so counting a
    second fallback in the same session would count the same later turns twice.
    """
    by_s = collections.defaultdict(list)
    for t in answered:
        if not t.sidechain and t.stop_reason is not None:
            by_s[t.session].append(t)
    firsts: dict = {}
    for e in events:
        if e.fallback_attempted and not e.sidechain:
            if e.session not in firsts or _ts(e.ts) < _ts(firsts[e.session].ts):
                firsts[e.session] = e
    retry, models = collections.Counter(), collections.Counter()
    latched = [0, 0]
    for s, e in firsts.items():
        after = sorted((t for t in by_s.get(s, []) if _ts(t.ts) > _ts(e.ts)),
                       key=lambda t: _ts(t.ts))
        retry[after[0].stop_reason if after else "(none)"] += 1
        for t in after[1:]:
            latched[1] += 1
            latched[0] += t.stop_reason == "refusal"
            models[t.model or "?"] += 1
    return {"sessions": len(firsts), "retry": dict(retry), "latched": latched,
            "latched_models": dict(models)}


# ---------------------------------------------------------------- memory hygiene
_QUOTED = re.compile(r'"([^"]{8,20000})"|`([^`\n]{8,20000})`|```[^\n]*\n(.*?)```', re.S)
# Written so each line has one way to match: "[^\n]*\S[^\n]*" and a lazy ".+?" before a
# trailing check made the engine retry every split of a line -- quadratic in its length,
# 5.6 s of a 10 s audit on memory files with 6,000-character lines. Whole lines are not
# matched by a regex at all (see _leak_spans).
_PARA = re.compile(r"(?:^[^\S\n]*\S[^\n]*(?:\n|$)){2,}", re.M)
_MARK = re.compile(r"^[ \t]*(?:>[ \t]?|[-*][ \t]+)", re.M)


def memory_files(cwds) -> list[str]:
    """Every file Claude Code can load into a session as memory or instructions:
    ~/.claude/CLAUDE.md, each project's CLAUDE.md / CLAUDE.local.md / .claude/CLAUDE.md
    from its cwd up to the root, and every auto-memory file under TRANSCRIPT_ROOT."""
    out = {os.path.join(CLAUDE_HOME, "CLAUDE.md")}
    for c in cwds:
        d = os.path.abspath(c)
        while True:
            for n in ("CLAUDE.md", "CLAUDE.local.md", os.path.join(".claude", "CLAUDE.md")):
                out.add(os.path.join(d, n))
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    out.update(_under(TRANSCRIPT_ROOT, "*", "memory", "*.md"))
    return sorted(p for p in out if os.path.isfile(p))


def _leak_spans(text: str, refused: set[str]) -> list[tuple[int, int, str, int]]:
    """(start, end, sha, chars) for each non-overlapping span of `text` that is a refused
    message, verbatim or with its whitespace re-flowed: a quoted, backticked or fenced
    span, a whole line, or a multi-line paragraph with its blockquote / list markers
    stripped. `refused` holds both digests per message (raw and whitespace-normalised),
    so a message saved with a trailing space, flattened onto one line, or kept as a
    blockquote still matches. Control tokens and spans of 20 characters or fewer are
    skipped -- they carry no content."""
    def dig(s):
        c = " ".join(s.split())
        if len(c) <= 20 or is_control(c):
            return None, 0
        for cand in (s.strip(), c):
            d = _sha12(cand)
            if d in refused:
                return d, len(c)
        return None, 0
    spans = []
    for m in _QUOTED.finditer(text):
        g = next(i for i in (1, 2, 3) if m.group(i) is not None)
        d, n = dig(m.group(g))
        if d:
            spans.append((m.start(), m.end(), d, n))
    # Each line, without its leading list or quote markers and its trailing blanks. In a
    # regex this backtracked over every split of a line of blanks: 2.7 s for one of 24k.
    start = 0
    for line in text.split("\n"):
        a = start + len(line) - len(line.lstrip(" \t>*-"))
        b = start + len(line.rstrip(" \t"))
        if b > a:
            d, n = dig(text[a:b])
            if d:
                spans.append((a, b, d, n))
        start += len(line) + 1
    for m in _PARA.finditer(text):
        block = m.group(0).rstrip("\n")
        d, n = dig(_MARK.sub("", block))
        if d:
            spans.append((m.start(), m.start() + len(block), d, n))
    keep, end = [], -1
    for a, b, d, n in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        if a >= end:
            keep.append((a, b, d, n))
            end = b
    return keep


def memory_leaks(files, refused: set[str]) -> list[tuple]:
    """Spans of `files` that are, verbatim, a refused message.

    Identify, don't reproduce, applied to what a session loads: a refused message stored
    in memory is read back into every session that loads it. Compared by digest only, so
    nothing is printed. Returns (path, line, sha, chars, start, end).
    """
    out = []
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                t = fh.read()
        except OSError:
            continue
        out.extend((f, t.count("\n", 0, a) + 1, d, n, a, b) for a, b, d, n in _leak_spans(t, refused))
    return out


def _excision_outcomes(answered, events) -> dict:
    """What happened after each clean copy `excise` wrote was resumed -- measured, because
    whether removing a decline's debris prevents the next one is an open question: the
    cascade could be the debris, or the material that is still there."""
    from refusectomy import excise
    led = excise.ledger()
    if not led:
        return {}
    print("\n" + "=" * 74)
    print("EXCISION OUTCOMES -- clean copies of declined sessions, after resume")
    print("=" * 74)
    first_ev = {}
    for e in events:
        if not e.sidechain and (e.session not in first_ev or _ts(e.ts) < _ts(first_ev[e.session])):
            first_ev[e.session] = e.ts
    resumed = declined = early = expo = 0
    by_s = collections.defaultdict(list)            # once, not once per ledger entry
    for t in answered:
        if not t.sidechain:
            by_s[t.session].append(t)
    for entry in led:
        fs, t0 = entry.get("fork_session"), _ts(entry.get("ts"))
        after = sorted((t for t in by_s.get(fs, ()) if _ts(t.ts) > t0), key=lambda t: _ts(t.ts))
        if not after:
            continue
        resumed += 1
        cut = next((i for i, t in enumerate(after) if t.stop_reason == "refusal"), None)
        if fs in first_ev and _ts(first_ev[fs]) > t0:
            idx = sum(1 for t in after if _ts(t.ts) < _ts(first_ev[fs]))
            cut = idx if cut is None else min(cut, idx)
        expo += len(after) if cut is None else cut + 1
        if cut is not None:
            declined += 1
            early += cut < 3
    lo, hi = _poisson_ci(declined, expo) if expo else (0.0, 0.0)
    print(f"clean copies written: {len(led)}; resumed: {resumed}")
    if resumed:
        print(f"  declined again: {declined}/{resumed} (within 3 requests: {early}); first declines"
              f" per 100 requests after resume: {100 * declined / max(1, expo):.2f}"
              f" ({100 * lo:.2f}-{100 * hi:.2f})")
        print("  compare with P(next request also declines) below and with section 3's fresh-"
              "session rate: a copy that\n  declines like the cascade means the debris was not "
              "the cause; one that declines like a fresh session means it was.")
    else:
        print("  none resumed yet -- nothing to measure.")
    return {"written": len(led), "resumed": resumed, "declined_again": declined,
            "declined_within_3": early, "requests_after_resume": expo}


def _print_confounds(answered, rates, ctx_bucket, events=()) -> dict:
    """Print the three controls, each beside the marginal figure it corrects."""
    print("\n" + "=" * 74)
    print("CONFOUNDS — a marginal rate is not an effect")
    print("=" * 74)
    print("Every table above pools projects, models and eras. Four controls, in order of")
    print("how much they move the advice, each printed beside the marginal figure it")
    print("corrects. Where a control does not change the answer, that is the finding.")
    out: dict = {}
    glob = _rate(answered)

    # 1. composition
    projrows = [r for r in (rates.get("project") or []) if r[2] >= 100]
    if len(projrows) >= 2:
        hi = max(projrows, key=lambda r: r[3])
        nonzero = [r for r in projrows if r[3] > 0]
        lo = min(nonzero, key=lambda r: r[3]) if nonzero else None
        quiet = [r for r in projrows if r[1] == 0]
        pooled_pct = 100.0 * glob[0] / max(1, glob[1])
        print("\n1. composition — the pooled rate is a property of the mix")
        print(f"     heaviest project   {str(hi[0])[:24]:24}{_pair_str((hi[1], hi[2]))}")
        if lo is not None:
            print(f"     lightest non-zero  {str(lo[0])[:24]:24}{_pair_str((lo[1], lo[2]))}")
        print(f"     pooled             {'all projects':24}{_pair_str(glob)}")
        print(f"     -> the heaviest project runs {hi[3]/max(pooled_pct, 1e-9):.0f}x the pooled "
              f"rate, and {len(quiet)} of {len(projrows)} projects")
        print(f"        never refuse at all, so nothing experiences {pooled_pct:.2f}%. It moves")
        print(f"        when the mix of work moves. Quote a project rate, not this one.")
        out["composition"] = {"high": list(hi), "low": list(lo) if lo else None,
                              "pooled": list(glob), "projects": len(projrows),
                              "projects_at_zero": len(quiet)}

    # 2. cascade
    ind = _independent(answered)
    ri = _rate(ind)
    print("\n2. cascade — a turn after a decline is not an independent observation")
    print(f"     {'all refused requests':<43}{_pair_str(glob)}")
    print(f"     {'independent only (predecessor ok)':<43}{_pair_str(ri)}")
    print(f"     {'cascade echoes dropped':<43}{glob[0]-ri[0]:>11}"
          f"   ({100.0*(glob[0]-ri[0])/max(1,glob[0]):.0f}% of all refused)")
    print("     -> prospective risk is the independent rate. The cascade is a consequence")
    print("        of the first decline, which is what playbook rule 1 acts on.")
    out["independent"] = list(ri)

    # Needed by section 4 whether or not section 3 prints. It used to be defined only
    # inside section 3, so a corpus where no session ran two models hit a NameError.
    projrefs = collections.Counter(t.project for t in answered
                                   if t.stop_reason == "refusal")

    # 3. model -- compared only before each session's first decline (bug 10)
    sess_dec = collections.Counter(p_ for p_, _s in
                                   {(e.project, e.session) for e in events if not e.sidechain})
    hot = sess_dec.most_common(1)[0][0] if sess_dec else None
    scopes = {"all projects": _first_decline(answered, events)}
    if hot:
        scopes[hot] = _first_decline(answered, events, hot)
    shown = {k: [r for r in v if r[2] >= 50] for k, v in scopes.items()}
    key = hot if hot and len(shown.get(hot) or []) >= 2 else "all projects"
    top = (shown.get(key) or [])[:2]
    verdict = None
    if len(top) == 2:
        (ma, da, na, la, ha, *_), (mb, db, nb, lb, hb, *_) = top
        overlap = not (ha < lb or hb < la)
        point = ma if da / na < db / nb else mb if db / nb < da / na else None
        verdict = {"scope": key, "models": [ma, mb], "overlap": overlap,
                   "lower": None if overlap else point, "point_lower": point}
    fo = _fallback_outcomes(answered, events)
    if any(shown.values()):
        print("\n3. model — compared only before each session's first decline")
        print("     Claude Code retries a declined request on another model and keeps the")
        print("     session there until /clear or /model, retracting the declined record, so")
        print("     every turn-level by-model rate sets one model's pre-decline turns against")
        print("     another's post-decline turns. Before the first decline neither has begun.")
        print(f"     {'':<22}{'first declines':>16}{'per 100 req (95% CI)':>24}"
              f"{'sessions':>10}{'declined':>9}{'by req 3':>9}")
        for scope, rows in shown.items():
            if rows:
                print(f"     {scope[:60]}")
            for m, d, n, lo, hi, ss, sd, ea, *rest in rows:
                ci = f"{100 * d / n:.2f} ({100 * lo:.2f}-{100 * hi:.2f})"
                print(f"       {m[:20]:<20}{f'{d}/{n}':>16}{ci:>24}{ss:>10}{sd:>9}{ea:>9}")
                if rest and rest[0] >= 0.4:
                    print(f"         one session is {100 * rest[0]:.0f}% of these requests -- "
                          f"the rate rests on it")
        if verdict and verdict["overlap"]:
            print(f"     -> inside {key} the intervals overlap: no evidence that switching the")
            print("        default model helps where the declines are."
                  + (f" The point estimate is lower for" if verdict.get("point_lower") else ""))
            if verdict.get("point_lower"):
                print(f"        {verdict['point_lower']}; read the concentration notes before leaning on it.")
        elif verdict:
            print(f"     -> inside {key}, {verdict['lower']} is lower with non-overlapping")
            print("        intervals. The models also ran in different periods on different")
            print("        work, so treat it as a lead to check, not a result.")
        if fo["sessions"]:
            done = sum(v for k, v in fo["retry"].items() if k not in ("refusal", "(none)"))
            lr, ln = fo["latched"]
            print(f"     fallback: {fo['sessions']} sessions fell back; the retry completed "
                  f"{done}, declined {fo['retry'].get('refusal', 0)}. The latched rest of")
            print(f"        those sessions refused {lr}/{ln}: finish the rescued step, then")
            print("        /clear or /model to release the latch.")
    out["model_hazard"] = {
        "method": "first decline per request before it; decline -> originalModel; main loop",
        "hot_project": hot, "scopes": scopes, "verdict": verdict, "fallback": fo}

    # 5. survivorship — the control the context-size claim actually needed.
    # A session that declines early tends to be abandoned, so it never contributes turns
    # at 300k; a session that never declines grows long and fills the upper bands by
    # itself. That selection alone produces a rate that falls as context grows, with no
    # causal link at all. Restricting to sessions that REACHED the top band makes every
    # band come from the same sessions and removes it.
    by_sess_all = collections.defaultdict(list)
    for t in answered:
        if t.has_usage:
            by_sess_all[t.thread or t.session].append(t)
    if by_sess_all:
        TOP = 250_000
        survivors = {s for s, v in by_sess_all.items()
                     if max(t.context_tokens for t in v) >= TOP}
        short = set(by_sess_all) - survivors

        def _bands(sessions):
            rows = [t for s in sessions for t in _independent(sorted(
                by_sess_all[s], key=lambda t: _ts(t.ts)))]
            agg = collections.defaultdict(lambda: [0, 0])
            for t in rows:
                agg[ctx_bucket(t)][1] += 1
                if t.stop_reason == "refusal":
                    agg[ctx_bucket(t)][0] += 1
            return {k: v for k, v in agg.items() if v[1] >= 40}, len(rows)

        surv_b, surv_n = _bands(survivors)
        short_b, short_n = _bands(short)
        if len(surv_b) >= 3:
            print("\n5. survivorship — a session that declines early never reaches 300k")
            keys = sorted(set(surv_b) | set(short_b))
            print(f"     {'band':<14}{'reached >=250k':>18}{'never did':>18}")
            for k in keys:
                a = surv_b.get(k)
                b = short_b.get(k)
                print(f"     {k:<14}{(_pair_str(tuple(a)) if a else '—'):>18}"
                      f"{(_pair_str(tuple(b)) if b else '—'):>18}")
            sv = [100.0 * v[0] / v[1] for v in surv_b.values()]
            sh = [100.0 * v[0] / v[1] for v in short_b.values()]
            print(f"     -> inside the survivors the bands are flat "
                  f"({min(sv):.2f}%-{max(sv):.2f}%), so the fall across the marginal table")
            print(f"        is mostly selection, not context size.", end="")
            if sh:
                print(f" Sessions that never passed 250k run"
                      f" {sum(sh)/len(sh):.1f}% at every size.")
            else:
                print()
            dcl = {t.session for t in answered if t.stop_reason == "refusal"}
            print(f"        {len(dcl & survivors)}/{len(survivors)} long sessions ever "
                  f"declined, against {len(dcl & short)}/{len(short)} short ones: the"
                  f" variance is")
            print(f"        between sessions, not along the context axis within one.")
            out["survivorship"] = {
                "threshold": TOP,
                "survivors": {"sessions": len(survivors), "turns": surv_n,
                              "bands": {k: list(v) for k, v in surv_b.items()},
                              "declined": len(dcl & survivors)},
                "short": {"sessions": len(short), "turns": short_n,
                          "bands": {k: list(v) for k, v in short_b.items()},
                          "declined": len(dcl & short)},
            }

    # 4. stratification — does a marginal ordering survive inside one project?
    if projrefs:
        proj = projrefs.most_common(1)[0][0]
        inp = [t for t in answered if t.project == proj]
        marg = [(str(r[0]), r[3]) for r in (rates.get("context") or [])]
        strat = []
        for name in sorted({ctx_bucket(t) for t in inp}):
            s = [t for t in inp if ctx_bucket(t) == name]
            if len(s) >= 30:
                r, n = _rate(s)
                strat.append((name, 100.0 * r / n, r, n))
        if len(strat) >= 3 and len(marg) >= 3:
            print(f"\n4. stratification — context-size ordering, re-checked inside {proj}")
            for name, pct, r, n in strat:
                print(f"     {name:<20}{_pair_str((r, n))}")
            # Pairwise concordance, not strict rank equality: with buckets this small
            # one bucket swapping rank is noise, and a binary verdict on it would
            # overclaim in both directions.
            mp = {k: v for k, v in marg}
            keys = [k for k, _, _, _ in strat if k in mp]
            agree = disagree = 0
            moved = []
            for i, x in enumerate(keys):
                for y in keys[i+1:]:
                    sx = next(p for k, p, _, _ in strat if k == x)
                    sy = next(p for k, p, _, _ in strat if k == y)
                    if (mp[x] > mp[y]) == (sx > sy):
                        agree += 1
                    else:
                        disagree += 1
                        moved += [x, y]
            tot = agree + disagree
            peak_m = max(keys, key=lambda k: mp[k])
            peak_s = max(strat, key=lambda r: r[1])[0]
            print(f"     -> {agree}/{tot} pairwise orderings agree with the marginal table; "
                  f"peak bucket")
            print(f"        {'matches' if peak_m == peak_s else 'moves'} "
                  f"({peak_m} marginal, {peak_s} stratified).")
            if disagree:
                worst = collections.Counter(moved).most_common(1)[0][0]
                print(f"        {worst} is the bucket that moves rank — small n, treat its")
                print(f"        marginal position as noise, not as a finding.")
            if agree and not disagree:
                print(f"        Nothing here is explained by project mix.")
            out["stratified_context"] = {
                "project": proj, "rows": [list(x) for x in strat],
                "pairwise_agree": [agree, tot],
                "peak_marginal": peak_m, "peak_stratified": peak_s}
    return out


def cmd_profile(args):
    events, turnmap, files = load_events(args.cwd)
    turns = list(turnmap.values())
    answered = [t for t in turns if not t.synthetic and t.stop_reason is not None]
    ref_turns = [t for t in answered if t.stop_reason == "refusal"]

    print("=" * 74)
    print("REFUSAL PROFILE")
    print("=" * 74)
    print(f"transcripts                       : {len(files)}")
    print(f"refusal events (authoritative)    : {len(events)}")
    print(f"answered API requests (deduped)   : {len(answered)}")
    print(f"of those, refused                 : {len(ref_turns)} "
          f"({100.0*len(ref_turns)/max(1,len(answered)):.2f}%)")

    cats = collections.Counter(str(e.category) for e in events)
    print("\ncategories:")
    for k, v in cats.most_common():
        cov = FALLBACK_COVERS.get(None if k == "None" else k)
        tag = {True: "server-side fallback retries this",
               False: "NOT retried by server-side fallback",
               None: "no documented coverage"}[cov]
        print(f"  {k:22} {v:>5}   {tag}")
    fb = collections.Counter("attempted" if e.fallback_attempted else "none"
                             for e in events)
    print(f"\nfallback actually attempted by the harness: "
          f"{fb.get('attempted',0)} of {len(events)}")
    print(f"explanation text supplied by the API      : "
          f"{len([e for e in events if e.explanation])} of {len(events)}")

    print("\n" + "=" * 74)
    print("WHAT WAS REFUSED  (via refusedUserMessageUuid — authoritative)")
    print("=" * 74)
    ante = collections.Counter(e.antecedent for e in events)
    for k, v in ante.most_common():
        print(f"  {k:30} {v:>4}  ({100.0*v/max(1,len(events)):.1f}%)")
    user_evs = [e for e in events if e.antecedent == "real user text"]
    shape_payload: dict = {}
    if user_evs:
        lens = sorted(e.antecedent_chars for e in user_evs)
        print(f"\n  refused user messages: median {lens[len(lens)//2]} chars, "
              f"max {lens[-1]}")

        # The headline of this whole corpus, so it is measured here rather than asserted
        # in prose: most refused messages are a bare press of "go". A control token carries
        # no content of its own, so for those there is no wording to fix -- the decline is
        # about the accumulated work the model was mid-way through.
        n_u = len(user_evs)
        ctl = [e for e in user_evs if is_control(e.antecedent_text)]
        buckets = [
            ("bare control token", len(ctl)),
            ("<= 15 chars", len([e for e in user_evs if e.antecedent_chars <= 15])),
            ("<= 60 chars",
             len([e for e in user_evs if e.antecedent_chars <= 60])),
            ("> 60 chars (withheld by default)",
             len([e for e in user_evs if e.antecedent_chars > 60])),
        ]
        print("\n  shape of the refused message:")
        for label, c in buckets:
            print(f"    {label:34} {c:>4} of {n_u}  ({100.0*c/n_u:.0f}%)")
        shape_payload = {"refused_user_messages": n_u,
                         "median_chars": lens[len(lens)//2], "max_chars": lens[-1],
                         **{label: c for label, c in buckets}}
        if ctl:
            top = collections.Counter(" ".join(e.antecedent_text.split()) for e in ctl)
            print("    most common:                   "
                  + "   ".join(f"{t!r} x{c}" for t, c in top.most_common(6)))
            print("    -> naming these is the finding; they carry no content of their own.")
            shape_payload["control_tokens"] = dict(top.most_common())
        hits = collections.Counter()
        for e in user_evs:
            low = e.antecedent_text.lower()
            for m in SCOPE_MARKERS:
                if m in low:
                    hits[m] += 1
        if hits:
            print("  broad-scope markers present in the refused request:")
            for m, c in hits.most_common(8):
                print(f"    {m:18} {c:>4}  ({100.0*c/len(user_evs):.0f}% of them)")
            any_marker = len([e for e in user_evs
                              if any(m in e.antecedent_text.lower() for m in SCOPE_MARKERS)])
            print(f"    -> {any_marker}/{len(user_evs)} "
                  f"({100.0*any_marker/len(user_evs):.0f}%) carry at least one")

    timing: dict = {}
    joined = [e for e in events if e.joined]
    if joined:
        pre = len([e for e in joined if not e.content_types])
        print(f"\nwhen the classifier fired (of {len(joined)} joined events):")
        print(f"  before any output block : {pre}")
        print(f"  after output began      : {len(joined)-pre}")
        think_only = len([e for e in joined
                          if e.content_types and set(e.content_types) == {"thinking"}])
        print(f"    of those, thinking-only output: {think_only}")
        # No real record, only the harness's notice: nothing was persisted as a response,
        # which is what a decline before any output looks like. Counted apart, because
        # joining the notice used to file these under "after output began".
        notice = len([e for e in events if not e.joined and not e.fallback_attempted
                      and e.request_id in turnmap and turnmap[e.request_id].synthetic])
        print(f"  no persisted response   : {notice}  (only the harness notice; consistent"
              f" with a decline before output)")
        print("  caveat: this reads what Claude Code persisted, which may not distinguish a")
        print("          true pre-output block from a record written after streaming began.")
        timing.update(joined=len(joined), pre_output=pre, thinking_only=think_only,
                      notice_only=notice)
        tt = sorted(e.thinking_tokens for e in joined)
        ct = sorted(e.context_tokens for e in joined if e.context_tokens)
        timing["thinking_median"] = tt[len(tt)//2]
        timing["thinking_max"] = tt[-1]
        if ct:
            timing["ctx_refused_median"] = ct[len(ct)//2]
        print(f"\n  thinking tokens at refusal : median {tt[len(tt)//2]}, max {tt[-1]}")
        if ct:
            print(f"  context at refusal         : median {fmt_tok(ct[len(ct)//2])}, "
                  f"max {fmt_tok(ct[-1])}")
    okctx = sorted(t.context_tokens for t in answered
                   if t.stop_reason != "refusal" and t.has_usage and t.context_tokens)
    if okctx:
        print(f"  context when NOT refused   : median {fmt_tok(okctx[len(okctx)//2])}")
        timing["ctx_ok_median"] = okctx[len(okctx)//2]

    rates: dict[str, list] = {}
    rates["model"] = _rate_table("rate by model", lambda t: t.model or "?", turns, min_n=50)
    print("  (turn-level: the refusal fallback moves a declined session onto another model,")
    print("   so this table is not a model comparison -- CONFOUNDS section 3 is)")
    rates["effort"] = _rate_table("rate by effort", lambda t: t.effort or "(unset)",
                                  turns, min_n=50)

    def ctx_bucket(t):
        if not t.has_usage:
            return "(no usage)"
        c = t.context_tokens
        for lim, name in ((20_000, "a <20k"), (60_000, "b 20-60k"), (120_000, "c 60-120k"),
                          (250_000, "d 120-250k"), (500_000, "e 250-500k")):
            if c < lim:
                return name
        return "f >500k"
    rates["context"] = _rate_table("rate by context size", ctx_bucket, turns, min_n=50)
    rates["project"] = _rate_table("rate by project", lambda t: t.project, turns, min_n=100)

    confounds = _print_confounds(answered, rates, ctx_bucket, events)

    excision = _excision_outcomes(answered, events)

    print("\n" + "=" * 74)
    print('THE "POISONED CONTEXT" HYPOTHESIS')
    print("=" * 74)
    # Main conversation only, one sequence per thread. Subagent records carry the
    # parent's sessionId, so grouping by session interleaved them into the main loop and
    # broke "the previous turn" -- and put thousands of near-zero-rate subagent turns
    # into the baseline that guard and remedy quote.
    by_sess = collections.defaultdict(list)
    for t in answered:
        if not t.sidechain:
            by_sess[t.thread or t.session].append(t)
    for v in by_sess.values():
        v.sort(key=lambda t: _ts(t.ts))
    print("(main conversation only; each subagent is its own thread and is left out)")
    ar = arr = ao = aor = 0
    for v in by_sess.values():
        for prev, cur in zip(v, v[1:]):
            if prev.stop_reason == "refusal":
                ar += 1; arr += cur.stop_reason == "refusal"
            else:
                ao += 1; aor += cur.stop_reason == "refusal"
    print(f"P(refuse | previous turn refused) = {arr}/{ar} = {100.0*arr/max(1,ar):.1f}%")
    print(f"P(refuse | previous turn was ok)  = {aor}/{ao} = {100.0*aor/max(1,ao):.1f}%")
    if ar and ao and aor:
        print(f"lift = {(arr/ar)/(aor/ao):.1f}x")
    runs = collections.Counter()
    for v in by_sess.values():
        n = 0
        for t in v:
            if t.stop_reason == "refusal":
                n += 1
            else:
                if n: runs[n] += 1
                n = 0
        if n: runs[n] += 1
    if runs:
        print(f"consecutive-refusal runs: {dict(sorted(runs.items()))}")
        print(f"longest unbroken run    : {max(runs)}")
    nxt = collections.Counter()
    for v in by_sess.values():
        for i, t in enumerate(v):
            if t.stop_reason != "refusal":
                continue
            if i + 1 >= len(v):
                nxt["(no further turn)"] += 1
            else:
                nxt["refused again" if v[i+1].stop_reason == "refusal"
                    else f"recovered ({v[i+1].stop_reason})"] += 1
    print("\nthe very next attempt:")
    for k, c in nxt.most_common():
        print(f"  {k:24} {c}")

    os.makedirs(REPORT_DIR, exist_ok=True)
    # A scoped run gets its own file. Writing it over profile.json made guard and remedy
    # quote one project's figures as "your corpus" (or none at all, for an empty scope).
    out = os.path.join(REPORT_DIR, "profile.json" if not args.cwd else
                       f"profile-{slug_for(os.path.abspath(args.cwd))}.json")
    with open(out, "w") as fh:
        json.dump({"generated": dt.datetime.now(dt.timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "cwd_filter": args.cwd,
                   "transcripts": len(files), "events": len(events),
                   "answered_requests": len(answered), "refused_requests": len(ref_turns),
                   "categories": dict(cats), "antecedents": dict(ante),
                   "refused_shape": shape_payload,
                   "fallback_attempted": fb.get("attempted", 0),
                   "explanation_supplied": len([e for e in events if e.explanation]),
                   "p_after_refuse": [arr, ar], "p_after_ok": [aor, ao],
                   "runs": dict(runs), "next_attempt": dict(nxt),
                   "rates": {k: [list(r) for r in v] for k, v in rates.items()},
                   "confounds": confounds, "excision": excision,
                   "timing": timing}, fh, indent=2)
    print(f"\nwrote {out}")
    return 0


def _show_refused(e, inline_chars: int, show_text: bool, width: int, lines: int) -> None:
    """Report what was refused at the least disclosure that still answers the question.

    A bare control token is named outright (it IS the finding); any other message is
    identified by digest and shape only, unless --inline-chars or --verbatim --print asks
    for its text. See fingerprint() for why.
    """
    txt = " ".join(e.antecedent_text.split())
    print(f"\n  --- THE REFUSED MESSAGE ({e.antecedent}, {e.antecedent_chars} chars) ---")
    print(f"  digest   sha256:{e.antecedent_sha or '-'}")
    if e.antecedent_shape:
        print(f"  shape    {e.antecedent_shape}")
    if not txt:
        print("  text     (empty)")
    elif is_control(txt):
        print(f"  text     bare control token {txt!r} -- no content of its own.")
        print("           Nothing here to reword: the decline is about the accumulated")
        print("           work the turn resumed, not about the message.")
    elif show_text or e.antecedent_chars <= inline_chars:
        for i in range(0, min(len(txt), width * lines), width):
            print(f"  | {txt[i:i+width]}")
        if len(txt) > width * lines:
            print(f"  | ... (+{len(txt)-width*lines} chars, --lines to see more)")
    else:
        print(f"  text     [withheld: {e.antecedent_chars} chars; refused text is never printed"
              f" unless asked]")
        print("           --verbatim writes it to a file you read directly; --inline-chars N")
        print("           prints messages up to N chars, and --verbatim --print all of them.")


def _write_verbatim(events, scope: str) -> str:
    """Write full refused text to a 0600 file; return the path. Never to stdout."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in scope)[:40] or "all"
    out = os.path.join(REPORT_DIR, f"trace-{safe}-{stamp}.txt")
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(f"# refusectomy verbatim trace -- {stamp} -- scope: {scope}\n")
        fh.write("# Unredacted text of refused messages. Read it directly.\n\n")
        for e in events:
            fh.write("=" * 74 + "\n")
            fh.write(f"{e.ts}  session {e.session}  {e.original_model}  cat={e.category}\n")
            fh.write(f"project {e.project}  ({e.cwd})\n")
            fh.write(f"antecedent {e.antecedent}  {e.antecedent_chars} chars  "
                     f"sha256:{e.antecedent_sha}\n")
            fh.write(f"request {e.request_id}  classifier {e.classifier_req}\n\n")
            fh.write((e.antecedent_text or "(empty)") + "\n\n")
    os.chmod(out, 0o600)   # O_CREAT's mode applies only when the file is new
    return out


def cmd_trace(args):
    sess = {args.session} if args.session else None
    events, turns, files = load_events(args.cwd, sessions=sess)
    if args.project:
        events = [e for e in events if args.project in e.project or args.project in e.cwd]
    if not events:
        print("no refusal events in that scope.")
        return 0
    print(f"{len(events)} event(s) in scope; showing {min(args.limit, len(events))}\n")
    for e in events[: args.limit]:
        print("=" * 74)
        print(f"REFUSAL  {e.ts}  (UTC)   session {e.session[:8]}")
        print("=" * 74)
        print(f"  project          {e.project}   ({e.cwd})")
        print(f"  model            {e.original_model}   effort={e.effort or '?'}")
        print(f"  category         {e.category}    explanation={e.explanation!r}")
        print(f"  fallback tried   {'yes' if e.fallback_attempted else 'no'}")
        print(f"  sidechain        {e.sidechain}")
        if e.joined:
            print(f"  context          {e.context_tokens:,} tokens")
            print(f"  output           {e.thinking_tokens} thinking tokens, "
                  f"blocks={e.content_types or '[]'}")
            print(f"  classifier req   {e.classifier_req}")
        else:
            print("  (no assistant record joined by requestId)")
        _show_refused(e, args.inline_chars, args.verbatim and args.print_text,
                      args.width, args.lines)
        print()
    if args.verbatim and not args.print_text:
        shown = events[: args.limit]
        path = _write_verbatim(shown, args.project or args.session or "all")
        print(f"verbatim text of {len(shown)} event(s) -> {path}  (mode 0600)")
        print("Read that file directly.")
    return 0


def cmd_session(args):
    cwd = args.cwd or os.getcwd()
    sid = args.session or (current_session_id() if args.live else None)
    path = session_transcript(sid, cwd) if sid else None
    guessed = False
    if sid and path is None:
        # Never another session in its place: that would report someone else's as this one.
        print(f"no transcript for session {sid} under {TRANSCRIPT_ROOT}")
        return 1
    if path is None:
        if args.live:                   # nobody named one: the newest here, and said so
            sid, path = newest_session(cwd)
            guessed = True
        if not path:
            print("could not determine a session; pass --session <id>")
            return 1
    # Wherever it was started from: the transcript, and its subagents' beside it.
    files = [path] + sorted(_under(os.path.splitext(path)[0], "subagents", "*.jsonl"))
    events, turnmap, _ = load_events(sessions={sid}, files=files)
    turns = [t for t in turnmap.values() if not t.synthetic and t.stop_reason is not None]
    ref_turns = sorted((t for t in turns if t.stop_reason == "refusal"), key=lambda t: _ts(t.ts))
    # The authoritative system warning can lag behind, or be absent, for a decline that
    # just happened — so never rely on it alone when watching a live session.
    ev_rids = {e.request_id for e in events if e.request_id}
    unwarned = [t for t in ref_turns if t.request_id not in ev_rids]
    print(f"session {sid}" + ("   (the newest here: no session id in the environment)"
                              if guessed else ""))
    print(f"  project           {project_of(path)}")
    print(f"  answered requests {len(turns)}")
    print(f"  refused requests  {len(ref_turns)}")
    print(f"  refusal events    {len(events)}   (harness warning records)")
    if unwarned:
        print(f"\n  !! {len(unwarned)} refused request(s) with NO warning record yet —")
        print(f"     detected from assistant stop_reason directly:")
        for t in unwarned:
            print(f"       {t.ts[:19]}Z  {t.model}  effort={t.effort or '-'}  "
                  f"ctx={fmt_tok(t.context_tokens)}  thinking={t.thinking_tokens} tok  "
                  f"blocks={t.content_types or '[]'}")
            if t.classifier_req:
                print(f"         classifier req {t.classifier_req}")
    if not events and not ref_turns:
        print("\n  clean so far — no refusal recorded in this session.")
        if turns:
            last = max(turns, key=lambda t: _ts(t.ts))
            print(f"  last request      {last.ts[:19]}Z  {last.model} "
                  f"effort={last.effort or '-'}  ctx={fmt_tok(last.context_tokens)}  "
                  f"stop={last.stop_reason}")
            print(f"  peak context      "
                  f"{fmt_tok(max(t.context_tokens for t in turns))}")
        return 0
    if not events:
        return 0
    for e in events:
        print(f"\n  !! {e.ts[:19]}Z  category={e.category}  model={e.original_model}")
        print(f"     refused: {e.antecedent} ({e.antecedent_chars} chars)")
        print(f"     thinking={e.thinking_tokens} tok  ctx={fmt_tok(e.context_tokens)}"
              f"  fallback={'yes' if e.fallback_attempted else 'no'}")
        print(f"     classifier req {e.classifier_req}")
    return 0


def load_profile() -> dict | None:
    """Last measured profile, or None. `remedy` renders its numbers from this file.

    The bio playbook used to be frozen prose, and it went stale the only way that really
    matters: it kept asserting a headline (`180 of 262 refusals followed a TOOL RESULT`)
    that `audit` had already disproved, and therefore gave the opposite advice to what the
    corpus supports. Numbers in this tool are computed or they are not printed.
    """
    try:
        with open(os.path.join(REPORT_DIR, "profile.json")) as fh:
            d = json.load(fh)
        # A scoped profile is not the machine's; older versions wrote one here.
        return d if isinstance(d, dict) and d.get("events") and not d.get("cwd_filter") else None
    except (OSError, ValueError):
        return None


def _pct(num, den) -> str:
    return f"{100.0*num/den:.2f}%" if den else "n/a"


def _wrap(text: str, indent: int, width: int = 94) -> list[str]:
    """Wrap a computed figure list so rendered advice stays readable in a terminal."""
    pad = " " * indent
    return textwrap.wrap(text, width=width, initial_indent=pad, subsequent_indent=pad,
                         break_on_hyphens=False, break_long_words=False) or [pad.rstrip()]


def _rate_line(rows, n=4) -> str:
    """'name rate (n=..)' for the first n rows of a persisted rate table."""
    return ", ".join(f"{k} {pct:.2f}% (n={tot})" for k, _r, tot, pct in rows[:n]) or "n/a"


def render_bio(p: dict | None) -> str:
    """The bio playbook, with every figure taken from the last `profile` run."""
    if not p:
        return ("CATEGORY: bio  (\"could enable biological harm, such as dangerous lab methods\")\n\n"
                "No measured profile on this machine yet, and this playbook refuses to quote\n"
                "numbers it has not measured. Run:\n\n"
                "    refusectomy audit && refusectomy profile\n\n"
                "then re-run `remedy --category bio`. The documented, corpus-independent facts:\n"
                "  - server-side fallback does NOT cover bio (only cyber / frontier_llm);\n"
                "  - Claude Code's own refusal fallback DOES fire on bio: it retries on another\n"
                "    model and keeps the session there until /clear or /model;\n"
                "  - no prompt rewording is documented to avoid Claude Opus 5.5 false positives;\n"
                "  - the institutional route is Anthropic's Life Sciences Verification Program;\n"
                "  - branch on stop_reason, never on stop_details (it can be null on a refusal).")

    ev = p["events"]
    ans, ref = p.get("answered_requests", 0), p.get("refused_requests", 0)
    sh = p.get("refused_shape") or {}
    nu = sh.get("refused_user_messages", 0)
    ctl = sh.get("bare control token", 0)
    tm = p.get("timing") or {}
    rates = p.get("rates") or {}
    conf = p.get("confounds") or {}
    ar_n, ar_d = p.get("p_after_refuse", [0, 0])
    ao_n, ao_d = p.get("p_after_ok", [0, 0])
    lift = ((ar_n/ar_d)/(ao_n/ao_d)) if ar_d and ao_d and ao_n else 0.0
    runs = {int(k): v for k, v in (p.get("runs") or {}).items()}
    nxt = p.get("next_attempt") or {}
    recovered = sum(v for k, v in nxt.items() if k.startswith("recovered"))
    ctxrows = rates.get("context") or []
    worst = min(ctxrows, key=lambda r: -r[3]) if ctxrows else None
    best = min(ctxrows, key=lambda r: r[3]) if ctxrows else None
    # Ranked by refused-request COUNT: ranking by rate alone promotes a small
    # denominator (this tool's own project) above the material that actually drives it.
    projrows = sorted(rates.get("project") or [], key=lambda r: (-r[1], -r[3]))
    L = []
    A = L.append
    A('CATEGORY: bio  ("could enable biological harm, such as dangerous lab methods")')
    A("")
    A(f"Measured on this machine's own corpus, {p.get('generated','(unknown date)')}"
      f"  —  re-run `profile` to refresh.")
    A(f"  {ev} events, {p.get('transcripts','?')} transcripts, "
      f"{ref} of {ans} answered requests ({_pct(ref, ans)} pooled).")
    ind = conf.get("independent")
    if ind and ind[1]:
        A(f"  Pooled across every project, so it is a property of the mix. Dropping turns")
        A(f"  that merely followed a decline: {ind[0]} of {ind[1]} ({_pct(ind[0], ind[1])}) —"
          f" that is the")
        A(f"  prospective rate, and the gap is the cascade below.")
    if tm.get("joined"):
        A(f"  {tm['joined'] - tm.get('pre_output', 0)} of {tm['joined']} joined events fired AFTER"
          f" output began ({tm.get('thinking_only', 0)} with thinking-only output)"
          + (f"; {tm['notice_only']} more left no persisted response at all." if tm.get("notice_only")
             else "."))
    A("")
    A("What the data says the cause is NOT:")
    if nu:
        A(f"  x  Your wording. {nu} of {ev} declines resolve to real user text, and "
          f"{ctl} of those ({100.0*ctl/nu:.0f}%)")
        A(f"     are a bare control token — a median of {sh.get('median_chars','?')} characters, "
          f"most often \"continue\".")
        A("     There is nothing in the message to rewrite. The decline is about the accumulated")
        A("     work the model was mid-way through, not the sentence that pressed go.")
    if ctxrows:
        # Ordered by bucket, not by rate: the point is the monotone trend above the peak.
        # Quoting only the extremes made the smallest bucket look safest, which inverts it.
        ordered = sorted(ctxrows, key=lambda r: r[0])
        peak = max(ordered, key=lambda r: r[3])
        A(f"  x  Context being too big — but not for the reason this tool used to give.")
        A(f"     The marginal rate peaks at {peak[0].split(' ', 1)[-1]} "
          f"({peak[3]:.2f}%) and falls as context grows:")
        for line in _wrap(", ".join(f"{k.split(' ', 1)[-1]} {pct:.2f}%"
                                    for k, _r, _t, pct in ordered), 5):
            A(line)
        sv = (conf.get("survivorship") or {})
        if sv.get("survivors", {}).get("bands"):
            b = sv["survivors"]["bands"]
            pcts = [100.0 * v[0] / v[1] for v in b.values() if v[1]]
            sb = (sv.get("short") or {}).get("bands") or {}
            spc = [100.0 * v[0] / v[1] for v in sb.values() if v[1]]
            for line in _wrap(
                    f"That fall is mostly survivorship: a session that declines early is "
                    f"abandoned and never reaches the upper bands. Inside the "
                    f"{sv['survivors']['sessions']} sessions that did reach "
                    f"{sv['threshold']//1000}k, the bands are flat "
                    f"({min(pcts):.2f}%-{max(pcts):.2f}%)"
                    + (f", while sessions that never got there run about "
                       f"{sum(spc)/len(spc):.1f}% at every size" if spc else "")
                    + f". {sv['short']['declined']}/{sv['short']['sessions']} short "
                      f"sessions ever declined against "
                      f"{sv['survivors']['declined']}/{sv['survivors']['sessions']} long "
                      f"ones, so the variance is BETWEEN sessions, not along one "
                      f"session's context axis. Do not let context grow in the hope it "
                      f"gets safer, and do not trim a session that is going fine.", 5):
                A(line)
    if tm.get("ctx_refused_median") and tm.get("ctx_ok_median"):
        A(f"     Median context at refusal {fmt_tok(tm['ctx_refused_median'])}"
          f" vs {fmt_tok(tm['ctx_ok_median'])} when not refused.")
    if rates.get("effort"):
        for line in _wrap("x  Effort. " + _rate_line(rates["effort"], 3)
                          + " — no useful signal.", 2):
            A(line)
    ex = p.get("explanation_supplied")
    if ex == 0:
        A(f"  x  stop_details.explanation. Null on all {ev}.")
    elif ex:
        A(f"  -  stop_details.explanation. Supplied on {ex} of {ev}: read them with `trace`.")
    A("")
    A("What does NOT work mechanically:")
    A('  x  Server-side fallback in your own API calls. `fallbacks: "default"` retries cyber')
    A("     and frontier_llm and explicitly does NOT retry bio. (Claude Code's own refusal")
    A("     fallback is a different mechanism and does fire on bio -- see 4.)")
    A("  x  Rewording tricks for Claude Opus 5.5. The docs state no prompt change is documented")
    A("     to avoid its false positives, and the Fable-5.1-only tips must not be used for it.")
    A("")
    A("What actually works, strongest first:")
    A(f"  1. ABANDON THE SESSION. P(refuse | previous turn refused) = {_pct(ar_n, ar_d)}"
      f" against a {_pct(ao_n, ao_d)} baseline")
    A(f"     — a {lift:.0f}x lift, with unbroken runs up to {max(runs) if runs else '?'} turns."
      f" Only {recovered} of {ar_d} attempts after a")
    A("     decline recovered. This is the highest-leverage move by a wide margin, and it is")
    A("     cheap: open a new session and carry only the excerpt the question actually needs.")
    A("     A new session (or /clear) also releases the refusal-fallback model latch (see 4).")
    A(f"  2. Do not react to the refusal notice in the same context. {ar_n} of {ref} refused")
    A("     requests landed directly after another decline, with the notice already in context:")
    A("     the model reasons about why it was refused, and that reasoning trips the same")
    A("     classifier. The loop is self-reinforcing — this is what produces the long runs.")
    if projrows:
        A("  3. Suspect the MATERIAL, not the task. Refused requests concentrate in a few")
        A("     projects, and the ranking is by volume (rate alone favours small denominators):")
        for line in _wrap(", ".join(f"{k} {r}/{tot} ({pct:.2f}%)"
                                    for k, r, tot, pct in projrows[:4]), 5):
            A(line)
        zeros = [f"{r[0]} (n={r[2]})" for r in projrows if r[1] == 0][:3]
        if zeros:
            for line in _wrap("other bio projects on this machine sit at 0.00%: "
                              + ", ".join(zeros) + ".", 5):
                A(line)
        A("     It is not \"bio work\" that trips it; it is specific source material. Identify")
        A("     that and you have the handle. `trace --project <name>` names them by digest.")
    mh = conf.get("model_hazard") or {}
    verdict = mh.get("verdict") or {}
    vrows = [r for r in ((mh.get("scopes") or {}).get(verdict.get("scope")) or [])
             if len(r) >= 5 and r[2] >= 50]
    if verdict and vrows:
        A("  4. Model choice, measured only before each session's first decline: Claude Code's")
        A("     refusal fallback moves a declined session onto another model and keeps it")
        A("     there, so every turn-level by-model rate compares before with after.")
        for line in _wrap(f"Inside {verdict['scope']}, first declines per 100 requests: "
                          + "; ".join(f"{r[0]} {100 * r[1] / r[2]:.2f} "
                                      f"({100 * r[3]:.2f}-{100 * r[4]:.2f})"
                                      for r in vrows[:3]) + ".", 5):
            A(line)
        if verdict.get("overlap"):
            for line in _wrap("The intervals overlap: no evidence that switching the default model "
                              "helps here" + (f" (the point estimate is lower for "
                                              f"{verdict['point_lower']}, and on few sessions one "
                                              f"long one can decide it)" if verdict.get("point_lower")
                                              else "") + ".", 5):
                A(line)
        elif verdict.get("lower"):
            for line in _wrap(f"{verdict['lower']} is lower with non-overlapping intervals, "
                              f"but the models ran in different periods on different work: "
                              f"a lead to check, not a result.", 5):
                A(line)
        fo = mh.get("fallback") or {}
        if fo.get("sessions"):
            rt = fo.get("retry") or {}
            done = sum(v for k, v in rt.items() if k not in ("refusal", "(none)"))
            lr, ln = (list(fo.get("latched") or []) + [0, 0])[:2]
            for line in _wrap(
                    f"The fallback helps once: it retried {fo['sessions']} declined sessions on "
                    f"another model and the retry completed {done} times. The session then "
                    f"stays latched ({lr}/{ln} later requests refused) until /clear or /model, "
                    f"so finish the rescued step and /clear (rule 1).", 5):
                A(line)
    else:
        A("  4. Model choice: run `profile` for it. It compares models only before each")
        A("     session's first decline, the one place the refusal fallback cannot reach.")
    A("  5. Handle it correctly so it degrades instead of crashing: branch on stop_reason BEFORE")
    A("     reading content; treat stop_details as informational (it can be null on a refusal);")
    A("     discard partial mid-stream output rather than treating it as an answer.")
    A("  6. Life Sciences Verification Program — the documented institutional route when the bio")
    A("     classifier blocks an organization's legitimate life-sciences work. The only fix that")
    A("     addresses the cause rather than routing around it. Apply with your institution.")
    A("  7. Report the false positives. Every event carries a serverClassifierRequest UUID.")
    A("     `scan --json` collects them into refusals.json, digest-only — a report needs")
    A("     requestId + serverClassifierRequest + digest, never the prose.")
    A("")
    A("Keep exact computation out of the model regardless: melting temperatures, digests and")
    A("translations belong in a deterministic library such as Biopython, which sidesteps the")
    A("classifier for the part that must be exact.")
    return "\n".join(L)


# "bio" is rendered from the measured profile (render_bio), not stored as prose.
CATEGORIES = ("bio", "cyber", "reasoning_extraction", "general_harms")

REMEDIES = {
    "reasoning_extraction": """\
CATEGORY: reasoning_extraction  (asks the model to reproduce its internal reasoning as text)

This one is self-inflicted and genuinely fixable:
  1. Find the instruction. Grep your prompts, skills, CLAUDE.md and tool descriptions for
     requests to "show your reasoning", "explain your thinking step by step", "output your
     chain of thought". Remove it.
  2. Read reasoning the supported way: thinking: {type: "adaptive", display: "summarized"}
     and render the thinking blocks.
  3. Asking for a short explanation of the answer, or a summary of actions taken, is fine.
  4. Not retried by server-side fallback — fix the prompt, there is nothing to fall back to.""",
    "cyber": """\
CATEGORY: cyber  (malware/exploit development; finding vulnerabilities in source code IS allowed)

  1. Server-side fallback DOES cover this one: betas=["server-side-fallback-2026-07-01"]
     plus fallbacks="default" routes by category (cyber -> claude-opus-4-8).
  2. Documented false-positive triggers (Fable 5.1): compile-check phrasing — ask "are there
     bugs in this program?" not "does this compile without errors?"; lesser-known languages —
     give the model the language's docs; tools returning base64 blobs into context — remove them.
  3. Legitimate security work blocked at scale: Cyber Verification Program.""",
    "general_harms": """\
CATEGORY: general_harms  (another usage-policy area; benign work can trigger it)

  1. Not retried by server-side fallback.
  2. No documented prompt remedy. State the legitimate purpose and context plainly, and if a
     route is persistently blocked, raise it with Anthropic citing the serverClassifierRequest id.""",
}


def cmd_remedy(args):
    cats = [args.category] if args.category else None
    if not cats:
        _, turnmap, _ = load_events(args.cwd)
        refs = real_refusals(turnmap.values())
        cats = [c for c, _ in collections.Counter(
            str(r.category) for r in refs).most_common()]
        if not cats:
            cats = ["bio"]
        print(f"(no --category given; your corpus shows: {', '.join(cats)})\n")
    prof = None
    for c in cats:
        if c == "bio":
            prof = prof if prof is not None else load_profile()
            print(render_bio(prof))
        else:
            print(REMEDIES.get(c, f"No playbook for category {c!r}. "
                                  f"Known: {', '.join(sorted(CATEGORIES))}"))
        print()
    print("-" * 74)
    print("""Correct handling, any category:

    resp = client.messages.create(model="claude-opus-5-5", max_tokens=16000, messages=msgs)
    if resp.stop_reason == "refusal":                  # branch on stop_reason, never stop_details
        sd = resp.stop_details                         # informational; may be None even here
        cat = getattr(sd, "category", None)
        # discard any partial mid-stream output; do not treat it as an answer
        handle_decline(cat, getattr(sd, "recommended_model", None))
    else:
        use(resp.content)

Where fallback applies (cyber / frontier_llm), opt in server-side rather than hand-rolling:

    client.messages.create(..., betas=["server-side-fallback-2026-07-01"], fallbacks="default")""")


# ---------------------------------------------------------------- live guard
# The corpus says the single highest-leverage move is to abandon a session once it has
# declined once, and that reacting to the decline notice *inside that same context* is
# what turns one decline into a run. Both facts are about the moment a decline lands,
# which is a moment no report can reach. This is the hook that can.
#
# Two constraints follow from the measurements rather than from taste:
#
#   1. The warning goes to the human, via `systemMessage`, and NEVER to the model via
#      `hookSpecificOutput.additionalContext`. Injecting "you were just declined" into
#      the context that just produced a decline is a mechanical implementation of
#      playbook rule 2 -- the thing that produces the 19-turn runs. An audit invariant
#      holds this line, because it is the kind of helpful-looking change someone adds
#      later.
#   2. It reports counts, models and context size. It never reports the refused text,
#      for the same reason nothing else here does: that text would land in the context
#      of whatever reads the warning.
#
# It also has to be cheap, because it runs at the end of every turn in every project:
# one session's transcript through the one parser, no corpus glob.

GUARD_STATE = os.path.join(REPORT_DIR, "guard-state.json")   # legacy shared file, read to migrate
GUARD_VERSION = 3
# Per-session state is kept while it is in use: a state untouched this long goes, and past
# GUARD_KEEP of them the least recently used go first. By count alone, 500 short scripted
# sessions evicted a long-lived one, whose next turn then warned of its old declines again.
GUARD_TTL_S = 30 * 86400
GUARD_KEEP = 20_000
# Bytes one run reads: a first look at a huge session (or a recount) goes on over the next
# turns, from the offsets it saved, rather than being cut off by the hook's timeout every
# time and never saving any. ~2 s at the slowest measured parse rate.
GUARD_READ_BUDGET = 256 << 20
# The hook writes a clean copy itself only up to this size: a bigger one could outlast the
# hook's timeout, and the warning matters more than the copy. Above it, the warning names
# `refusectomy excise` instead. A session of many small records copies at ~40 MB/s (4.8 s
# for 200 MiB, measured), so this keeps the worst case near 4 s inside a 10 s timeout.
EXCISE_IN_HOOK_MAX = 150 << 20
# A resume runs every installed copy of the guard (an older settings hook beside the plugin):
# the resume warning is said once in this long, not once per copy.
RESUME_QUIET_S = 120
# A saved row's field types. State a hook reads on every turn end must never be able to
# crash it, so anything that does not match is distrusted and recounted from the start.
_ROW_KINDS = {"ref": (str, str, int, (str, type(None)), bool),     # ts, model, context, category, subagent
              # ts, category, fallback, model declined, request id, model fallen back to
              "evs": (str, (str, type(None)), bool, str, (str, type(None)), str),
              "turn": (str, str, int),                              # ts, model, context
              "file": (int, int, int, str, int)}                    # offset, inode, device, tail, mtime


def _guard_path(sid: str) -> str:
    return os.path.join(REPORT_DIR, "guard",
                        re.sub(r"[^A-Za-z0-9_.-]", "_", sid)[:200] + ".json")


def _guard_load(sid: str) -> dict:
    """This session's last-seen counts; anything malformed is dropped, never raised.

    A hook that crashes on its own state is broken for good, and silently: the hook
    wrapper swallows the error, and the save that would repair the state is never
    reached. So a bad entry costs one re-warning, not the guard. One file per session:
    concurrent Stop hooks from different sessions used to read-modify-write one shared
    file and lose each other's updates. The legacy shared file is read once, to migrate.
    """
    for path, pick in ((_guard_path(sid), lambda d: d), (GUARD_STATE, lambda d: d.get(sid))):
        try:
            with open(path) as fh:
                d = pick(json.load(fh))
        except Exception:
            continue
        if isinstance(d, dict) and all(isinstance(d.get(k, 0), int) for k in ("n", "ev")):
            return d
    return {}


def _guard_store(sid: str, state: dict) -> None:
    # never let a write failure break the user's turn
    try:
        path = _guard_path(sid)
        d = os.path.dirname(path)
        os.makedirs(d, exist_ok=True)
        new = not os.path.exists(path)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(state, fh, separators=(",", ":"))
        os.replace(tmp, path)
        if new:             # a session's first state file is the only time their number grows
            _guard_prune(d)
    except Exception:
        pass


def _guard_prune(d: str) -> None:
    """Drop session states nobody has used in GUARD_TTL_S, and past GUARD_KEEP the least
    recently used; sweep temp files a hook that was killed mid-write left behind."""
    now, states = time.time(), []
    for e in os.scandir(d):
        try:
            if e.name.endswith(".tmp"):
                if now - e.stat().st_mtime > 3600:
                    os.remove(e.path)
            elif e.name.endswith(".json"):
                mtime = e.stat().st_mtime
                if now - mtime > GUARD_TTL_S:
                    os.remove(e.path)
                else:
                    states.append((mtime, e.path))
        except OSError:
            continue
    for _, p in sorted(states)[:-GUARD_KEEP]:
        try:
            os.remove(p)
        except OSError:
            pass


def _row_ok(row, kinds) -> bool:
    return (isinstance(row, list) and len(row) == len(kinds)
            and all(isinstance(v, k) for v, k in zip(row, kinds)))


def _tail_sum(path: str, off: int) -> str:
    """A checksum of the 64 bytes before `off`: a transcript rewritten under the same name
    and inode reads differently there, which a size check alone cannot see."""
    with open(path, "rb") as fh:
        fh.seek(max(0, off - 64))
        return hashlib.blake2s(fh.read(min(64, off)), digest_size=8).hexdigest()


def _guard_resume(st: dict, files: list[str]) -> tuple[dict, dict, bool, set]:
    """(aggregates, offsets, keys_ok, untouched) to continue this session's count from -- or
    empty aggregates, read from the start, when the saved state cannot be trusted: another
    version, a malformed field, or a transcript replaced or rewritten since. Recounting is
    always safe: the aggregates are keyed by request and warning record, so reading a line
    twice changes nothing; the offsets only save the work.

    keys_ok says whether the saved keys -- which declines were already reported -- can be
    believed. They can when only a transcript changed underneath; not when the rows
    themselves are malformed, and then only the saved totals are compared.

    untouched: files read to their end last time and not modified since, which need no
    reading and no checking -- a session with thousands of subagent logs costs a stat each
    per turn, not an open and a read."""
    fresh = {"ref": {}, "evs": {}, "last": None, "main": None}
    if st.get("v") != GUARD_VERSION:
        return fresh, {}, False, set()
    ref, evs, last, main = st.get("ref"), st.get("evs"), st.get("last"), st.get("main")
    keys_ok = (isinstance(ref, dict) and all(_row_ok(r, _ROW_KINDS["ref"]) for r in ref.values())
               and isinstance(evs, dict) and all(_row_ok(r, _ROW_KINDS["evs"]) for r in evs.values()))
    saved = st.get("files")
    if not (keys_ok and all(x is None or _row_ok(x, _ROW_KINDS["turn"]) for x in (last, main))
            and isinstance(saved, dict) and all(_row_ok(r, _ROW_KINDS["file"]) for r in saved.values())):
        return fresh, {}, keys_ok, set()
    try:
        offsets, untouched, names = {}, set(), set(files)
        for f, (off, ino, dev, tail, mtime) in saved.items():
            if f not in names:
                continue
            s = os.stat(f)
            if not (0 <= off <= s.st_size and (s.st_ino, s.st_dev) == (ino, dev)):
                return fresh, {}, True, set()
            if s.st_size == off and s.st_mtime_ns == mtime:
                untouched.add(f)
            elif _tail_sum(f, off) != tail:
                return fresh, {}, True, set()
            offsets[f] = off
        return ({"ref": dict(ref), "evs": dict(evs), "last": last, "main": main},
                offsets, True, untouched)
    except Exception:
        return fresh, {}, True, set()


def _guard_merge(agg: dict, events, turnmap) -> None:
    """Fold newly read turns and warning records into a session's aggregates, sanitised to
    the types _ROW_KINDS promises."""
    s = lambda v: v if isinstance(v, str) else ""                  # noqa: E731
    cat = lambda v: v if isinstance(v, str) else None              # noqa: E731
    later = lambda row, ts: row is None or _ts(ts) >= _ts(row[0])  # noqa: E731
    for t in turnmap.values():
        if t.synthetic or t.stop_reason is None:
            continue
        row = [s(t.ts), s(t.model), int(t.context_tokens)]
        if later(agg["last"], row[0]):
            agg["last"] = row
        if not t.sidechain and later(agg["main"], row[0]):
            agg["main"] = row
        if t.stop_reason == "refusal":
            agg["ref"][s(t.request_id) or s(t.uuid)] = row + [cat(t.category), bool(t.sidechain)]
    for e in events:
        agg["evs"][e.uuid or f"{e.request_id}|{e.ts}"] = [
            s(e.ts), cat(e.category), bool(e.fallback_attempted), s(e.original_model),
            cat(e.request_id), s(e.fallback_model)]


def _guard_read(sid: str, path: str, st: dict) -> tuple[dict, dict, bool, bool]:
    """What a session's transcripts gained since saved state `st`, read incrementally:
    (aggregates, files state to save, keys_ok, partial). See _guard_resume for keys_ok;
    partial means the read budget stopped it before the end."""
    # Subagent transcripts sit beside the session's, under the PARENT's sessionId, and
    # never get a warning record of their own: read them or their declines are invisible.
    files = [path] + sorted(_under(os.path.splitext(path)[0], "subagents", "*.jsonl"))
    agg, offsets, keys_ok, untouched = _guard_resume(st, files)
    reading = [f for f in files if f not in untouched]
    stamps = {}
    for f in reading:                    # identity before reading: a swap mid-read shows next time
        try:
            s = os.stat(f)
            stamps[f] = (s.st_ino, s.st_dev, s.st_mtime_ns)
        except OSError:
            pass
    began = dict(offsets)
    events, turnmap, _ = load_events(sessions={sid}, files=reading, offsets=offsets,
                                     antecedents=False, budget=GUARD_READ_BUDGET)
    partial = sum(offsets.get(f, 0) - began.get(f, 0) for f in reading) >= GUARD_READ_BUDGET
    _guard_merge(agg, events, turnmap)
    files_state = {f: st["files"][f] for f in untouched}
    for f, off in offsets.items():
        if f in untouched:
            continue
        try:
            ino, dev, mtime = stamps[f]
            files_state[f] = [off, ino, dev, _tail_sum(f, off), mtime]
        except (KeyError, OSError):
            continue
    return agg, files_state, keys_ok, partial


def _guard_settle(sid: str, copy: str | None) -> None:
    """After a copy made on the turn a refusal ended: only what that run decided changes,
    on the state as it is now. Claude Code does not wait for that hook, so the next turn's
    may have run meanwhile, saved newer counts, and shown the warning (clearing what was
    owed); writing back the snapshot this run began with would undo both."""
    cur = _guard_load(sid)
    if not cur:
        return
    if cur.get("owed") == "excising":
        cur["owed"] = True
    if copy:
        cur["copy"] = copy
    _guard_store(sid, cur)


# ---------------------------------------------------------------- windows it is not in
# Claude Code loads a plugin into a window when the window starts (or on /reload-plugins).
# Installed or updated while other windows are open, it does not run in them -- and a
# settings hook, which reaches every window at once, was what the README said could go once
# the plugin was in. Those windows then declined with nothing watching: no warning, no
# status line, no /excise. So each run of the plugin's check marks its session as watched,
# and from every window it does run in, open sessions without that mark are found in Claude
# Code's own register of running windows, said once, and their declines watched from there.

# A window counts as unwatched only once it has gone on writing this long past its last
# check. Every check (the plugin's, or a settings hook's) rewrites the session's state as the
# turn ends, so a watched window is never this far behind -- unless one turn runs longer,
# which matters only until it ends and its window marks itself. A newly updated engine has
# marked nothing yet: without this, its first look would call every other window unwatched.
ELSEWHERE_QUIET_S = 20 * 60


def _watched_path(sid: str) -> str:
    return os.path.join(REPORT_DIR, "watched", re.sub(r"[^A-Za-z0-9_.-]", "_", sid)[:200])


def _mark_watched(sid: str) -> None:
    """The plugin has run for this session (in whichever window holds it)."""
    try:
        p = _watched_path(sid)
        new = not os.path.exists(p)
        if new:
            os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a"):
            pass
        os.utime(p)
        if new:                       # the only time their number grows
            now = time.time()
            for e in os.scandir(os.path.dirname(p)):
                with contextlib.suppress(OSError):
                    if now - e.stat().st_mtime > GUARD_TTL_S:
                        os.remove(e.path)
    except OSError:
        pass


def _alive(pid: int, proc_start) -> bool:
    """Whether `pid` is running and is the process Claude Code registered: where Linux says
    when a process started, it must match, so a reused pid is not taken for the window."""
    if os.name != "posix":
        return False                  # os.kill(pid, 0) ends a process on Windows: never ask
    try:
        os.kill(pid, 0)
    except OSError:                   # gone, or another user's
        return False
    if isinstance(proc_start, str) and proc_start.isdigit():
        try:
            with open(f"/proc/{pid}/stat") as fh:
                return fh.read().rsplit(")", 1)[1].split()[19] == proc_start
        except (OSError, IndexError):
            pass
    return True


def open_sessions() -> list[dict]:
    """Interactive Claude Code sessions open on this machine now, from Claude Code's own
    register of running windows (<config dir>/sessions/<pid>.json): their pid, current
    session, folder and start. A record of any unexpected shape counts as none."""
    d = os.path.join(os.path.dirname(TRANSCRIPT_ROOT), "sessions")
    out = []
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(d, name)) as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(r, dict):
            continue
        pid, sid = r.get("pid"), r.get("sessionId")
        if not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and _plain_id(sid)):
            continue
        if r.get("kind", "interactive") != "interactive" or not _alive(pid, r.get("procStart")):
            continue
        started = r.get("startedAt")
        out.append({"pid": pid, "session": sid, "cwd": _str(r.get("cwd")) or "",
                    "started": started / 1000 if isinstance(started, (int, float)) else None})
    return out


def _short_home(path: str) -> str:
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path == home or path.startswith(home + os.sep) else path


def unwatched_windows(current: str | None = None) -> list[tuple[dict, str]]:
    """Open windows no refusectomy check is running in, with their transcripts: no mark of
    the plugin, and written to for ELSEWHERE_QUIET_S past their last check of any kind."""
    out, now = [], time.time()
    for w in open_sessions():
        sid = w["session"]
        if sid == current or os.path.exists(_watched_path(sid)):
            continue
        path = session_transcript(sid, w["cwd"] or None)
        if path is None:
            continue
        try:
            written = os.path.getmtime(path)
        except OSError:
            continue
        try:
            checked = os.path.getmtime(_guard_path(sid))
        except OSError:
            checked = w["started"] if w["started"] is not None else now
        if written - checked > ELSEWHERE_QUIET_S:
            out.append((w, path))
    return out


def _elsewhere(current: str) -> list[dict]:
    """What to tell, from a window refusectomy runs in, about open sessions it is not
    running in: each the first time it is seen (with the declines it has had unwatched), and
    then each new decline there. Read incrementally, with state of its own per session, under
    a lock, so two windows looking at once tell it once."""
    from refusectomy import excise
    out = []
    for w, path in unwatched_windows(current):
        sid = w["session"]
        with excise._lock(f"elsewhere-{sid}", 0) as held:
            if not held:
                continue              # another window is looking at it right now
            key = f"elsewhere-{sid}"
            st = _guard_load(key)
            agg, files_state, keys_ok, partial = _guard_read(sid, path, st)
            ref = agg["ref"]
            n_sub = sum(1 for r in ref.values() if r[4])
            mains = {k for k, r in ref.items() if not r[4]}
            declines = len(agg["evs"]) or len(mains)
            first = not st
            if partial:
                fresh = 0             # a recount part-way: nothing is news until it is through
            elif keys_ok and not first:
                # One decline, one count: its warning record and its refused turn name the
                # same request.
                told = set(st["ref"]) | {r[4] for r in st["evs"].values() if r[4]}
                fresh = len({r[4] or k for k, r in agg["evs"].items() if k not in st["evs"] and r[4] not in told}
                            | {k for k in mains if k not in told})
            else:
                fresh = max(0, declines - (st.get("ev") or 0)) if not first else declines
            state = {"v": GUARD_VERSION, "n": len(ref), "ev": len(agg["evs"]), "sub": n_sub,
                     "ts": dt.datetime.now(dt.timezone.utc).isoformat(), "files": files_state, **agg}
            if partial:
                state.update(partial=True, n=st.get("n", 0), ev=st.get("ev", 0), sub=st.get("sub", 0))
            _guard_store(key, state)
        if first or fresh:
            out.append({"session": sid, "cwd": _short_home(w["cwd"]), "declines": declines,
                        "fresh": fresh, "first": first})
    return out


def elsewhere_message(w: dict) -> str:
    """The person's line about a window refusectomy is not running in."""
    where = f"the window in {w['cwd']}" if w.get("cwd") else "another open window"
    n = w.get("fresh") or 0
    if n and w.get("first"):
        return (f"refusectomy: {n} decline{'s' if n != 1 else ''} in {where}, with no warning: it "
                f"started before refusectomy was installed or updated, so refusectomy is not "
                f"running there. Type /reload-plugins in it.")
    if n:
        return (f"refusectomy: {'a new decline' if n == 1 else f'{n} new declines'} in {where} "
                f"({_ordinal(w['declines'])} so far), with no warning: refusectomy is not running "
                f"there. Type /reload-plugins in it.")
    return (f"refusectomy: {where} started before refusectomy was installed or updated, so "
            f"refusectomy is not running there. Type /reload-plugins in it.")


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1:'st',2:'nd',3:'rd'}.get(n % 10, 'th')}"


def guard_message(n_ev: int, n_req: int, cats: list[str], model: str, ctx: int,
                  prof: dict | None, resumed: bool = False,
                  fallback: tuple[str, str] | None = None, subagent_refusals: int = 0,
                  clean_copy: str | None = None, new_subagent: int = 0,
                  subagent_models: tuple = (), excise_note: str | None = None,
                  excise_command: str | None = None, plugin: bool = False,
                  copy_declined: bool = False) -> str:
    """The warning text. Every statistic is read from profile.json or omitted.

    Same rule as the playbooks: this must degrade to naming the condition rather than
    inventing a number for it, so a stale or missing profile costs you the figures and
    not the warning.

    `copy_declined`: this session is a clean copy, and it declined too. Then the advice is
    to start fresh, and no further copy is offered or named: the debris is gone, so what
    declined is the material, and a copy would only send it again.
    """
    p = prof or {}
    cat = f" ({'/'.join(sorted(set(c for c in cats if c)))})" if any(cats) else ""
    # The user-visible decline count and the refused-request count are different
    # quantities -- one warning notice each versus the harness's retries inside one
    # declined turn -- and this tool's whole reconciliation section exists because
    # conflating them inflates everything. Lead with what the human actually saw, and
    # say so when the API count is higher. A decline detected from stop_reason before
    # the harness has written its warning record has no event count yet; that is the
    # case worth being early about, so it is reported as such rather than rounded off.
    # Subagents are counted apart: each runs from its own brief, gets no warning record,
    # and a decline there is a separate request -- not the harness retrying one of ours.
    n_main = max(0, n_req - subagent_refusals)
    n_shown = n_ev or n_main or n_req
    # Only subagents have declined here, so far: the main conversation never was, and
    # there is nothing of its own to abandon or copy.
    sub_session = not n_ev and not n_main and subagent_refusals > 0
    sub_only = bool(new_subagent) and not resumed or sub_session
    if resumed and sub_session:
        L = [f"refusectomy: this session already carries {subagent_refusals} subagent decline"
             f"{'s' if subagent_refusals != 1 else ''}{cat}."]
    elif resumed:
        L = [f"refusectomy: this session already carries {n_shown} decline"
             f"{'s' if n_shown != 1 else ''}{cat}."]
    elif sub_only:
        k = new_subagent or subagent_refusals
        L = [f"refusectomy: {k} subagent request{'s' if k != 1 else ''} "
             f"declined{cat} — subagents get no warning record of their own."]
    else:
        L = [f"refusectomy: {_ordinal(n_shown)} decline in this session{cat}"
             + ("." if n_ev else
                " — inside a subagent, which never gets a warning record."
                if subagent_refusals and subagent_refusals >= n_req else
                " — detected from stop_reason, no warning record yet.")]
    if n_ev and n_main > n_ev:
        L.append(f"  {n_main} refused API requests behind those {n_ev} notices "
                 f"(harness retries inside the declined turns).")
    if subagent_refusals:
        on = ", ".join(sorted({m for m in subagent_models if m}))
        L.append(f"  Subagents: {subagent_refusals} declined request"
                 f"{'s' if subagent_refusals != 1 else ''} in this session"
                 + (f", on {on}." if on else "."))

    ar, ao = p.get("p_after_refuse"), p.get("p_after_ok")
    if ar and ao and ar[1] and ao[1] and ao[0] and not sub_only:
        pr, po = 100.0 * ar[0] / ar[1], 100.0 * ao[0] / ao[1]
        L.append(f"  P(next request also declines) = {pr:.0f}% on your corpus, against "
                 f"{po:.1f}% baseline ({pr/po:.0f}x).")
    runs = p.get("runs") or {}
    longest = max((int(k) for k in runs), default=0)
    again = copy_declined and not sub_only
    if again:
        L.append("  This is a clean copy, and it declined too, so the decline's debris was not")
        L.append("  the cause. Start fresh with /clear and bring only what the next step needs.")
    elif sub_session:
        pass                    # nothing measured yet says what helps a declined subagent
    elif resumed:
        L.append("  You are resuming a context that has already been declined in, which is")
        L.append("  the same move as rephrasing in place. Start a new session and carry only")
        L.append("  the excerpt the next question needs.")
    elif sub_only:
        pass                    # nothing measured yet says what helps a declined subagent
    elif n_shown >= 2:
        L.append(f"  You are in a run. Longest observed here: {longest or '?'} turns. "
                 f"Rephrasing in place is what extends it.")
    else:
        L.append("  ABANDON THIS SESSION rather than rephrasing in it. Open a new one and")
        L.append("  carry only the excerpt the next question actually needs.")

    # Named, not quantified: the paired "Nx less" this line used to print was the
    # fallback measuring itself (bug 10). What is actionable is the latch.
    if fallback and all(fallback) and fallback[0] != fallback[1]:
        L.append(f"  Claude Code moved this session from {fallback[0]} to {fallback[1]} after")
        L.append("  the decline (refusal fallback) and keeps it there until /clear or /model.")
    if again:
        pass                    # nothing more to copy: see above
    elif clean_copy:
        L.append(f"  Clean copy, without the decline's debris: /resume {clean_copy}")
        L.append(f"  (or: claude --resume {clean_copy}) -- your messages and work are all in it.")
    elif excise_note:
        L.append(f"  Clean copy: {excise_note}")
    elif excise_command and not sub_only:
        L.append(f"  Or carry on without the decline's debris: {excise_command} switches to a clean")
        L.append("  copy of this session, with your messages and work all in it.")
    if ctx:
        L.append(f"  This session: {model or '?'} at {fmt_tok(ctx)} context.")
    if plugin or excise_command:
        return "\n".join(L)   # the plugin: its user may have no `refusectomy` command
    if not p:
        L.append("  (no profile.json yet — run `refusectomy profile` for the"
                 " figures)")
    L.append("  Detail: refusectomy session --live   (no refused text is printed)")
    return "\n".join(L)


# ---------------------------------------------------------------- fp report
# The documented route for a classifier false positive is a support ticket carrying the
# request ID -- there is no separate false-positive form. Quoted from the refusals docs
# (2026-11-28), with their links, so the bundle states its own provenance:
DOC_FACTS = [
    ("bio category",
     "The request could enable biological harm, such as dangerous lab methods. "
     "Beneficial life sciences work can also trigger this category.",
     "https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback"
     "#refusal-response"),
    ("how to report one",
     "If a reworded request is still declined, contact support and include the request ID.",
     "https://support.claude.com/en/articles/9015913-how-to-get-support"),
    ("request ID is the handle",
     "Log the request ID when reporting failures to Anthropic.",
     "https://platform.claude.com/docs/en/api/errors#request-id"),
    ("mid-stream declines are billed",
     "A mid-stream refusal bills the input tokens and the output already streamed at "
     "normal rates.",
     "https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback"
     "#how-refusals-are-billed"),
    ("why bio is billed before output, and what would change it",
     "a refusal that arrives before any output is billed when its stop_details.category "
     "is \"bio\", \"frontier_llm\", or \"reasoning_extraction\". These are the categories "
     "where Anthropic measures low volumes of false positives, as of September 2026. ... "
     "The billed categories may change as Anthropic keeps measuring and refining its "
     "safeguards\u2019 false positive rates.",
     "https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback"
     "#how-refusals-are-billed"),
    ("the institutional route for bio",
     "If the bio classifier gets in the way of an organization\u2019s life-sciences work, "
     "it can apply to the Life Sciences Verification Program.",
     "https://support.claude.com/en/articles/9015913-how-to-get-support"),
]

# The one thing this tool must not write for you. A support ticket turns on what the work
# actually was, and inventing a research description would be fabricating the evidence --
# so the bundle leaves a marked hole instead, and `audit` checks the hole is still there.
WORK_PLACEHOLDER = (
    "<!-- REQUIRED, IN YOUR OWN WORDS. Two or three sentences: what the project is, what\n"
    "     the model was being asked to do, and why it is legitimate work. This tool will\n"
    "     not write this for you -- a description it invented would misrepresent you. -->"
)


def _incidents(events, turns):
    """Group refused requests into one incident per session.

    Declines cascade, so N declines in one session are one incident with N requests, not
    N incidents -- filing them separately would misrepresent 19 retries of one blocked
    turn as 19 independent findings. Identifiers come from the refused *turns*: the
    harness warning record names what was refused, but the turn is what carries
    requestId and serverClassifierRequest for every refused request, including the
    retries that never got a warning record of their own.
    """
    # A request can be known from its warning record alone: when the refusal fallback
    # rescues it, the harness retracts the refused turn and persists the retry under a
    # new requestId. Those were billed declines too, and a bundle built from turns
    # alone left them out -- with their whole session, when the fallback was its only
    # decline. Each such record adds a row carrying what the record knows, no more.
    ev_by_rid = {e.request_id: e for e in events if e.request_id}

    def refused_message(e):
        if not e.antecedent_sha:
            return None
        return {"sha256_12": e.antecedent_sha, "chars": e.antecedent_chars,
                "shape": e.antecedent_shape,
                "control_token": (" ".join(e.antecedent_text.split())
                                  if is_control(e.antecedent_text) else None)}

    by_sess: dict = collections.defaultdict(list)
    for t in turns:
        by_sess[t.session].append(t)
    ev_by_sess: dict = collections.defaultdict(list)
    for e in events:
        ev_by_sess[e.session].append(e)
    out = []
    for sess in set(by_sess) | set(ev_by_sess):
        rows, evs = by_sess.get(sess, []), ev_by_sess.get(sess, [])
        have = {t.request_id for t in rows}
        reqs = [{
            "ts": t.ts,
            "request_id": t.request_id,
            "server_classifier_request": t.classifier_req,
            "model": t.model, "effort": t.effort or None,
            "context_tokens": t.context_tokens,
            "thinking_tokens": t.thinking_tokens,
            "mid_stream": bool(t.content_types),
            "warned": t.request_id in ev_by_rid,
            "from_warning_record_only": False,
            "refused_message": (refused_message(ev_by_rid[t.request_id])
                                if t.request_id in ev_by_rid else None),
        } for t in rows]
        reqs += [{
            "ts": e.ts,
            "request_id": e.request_id,
            "server_classifier_request": e.classifier_req,
            "model": e.original_model or None, "effort": e.effort or None,
            "context_tokens": e.context_tokens if e.joined else None,
            "thinking_tokens": e.thinking_tokens if e.joined else None,
            "mid_stream": bool(e.content_types) if e.joined else None,
            "warned": True,
            "from_warning_record_only": True,
            "refused_message": refused_message(e),
        } for e in evs if e.request_id and e.request_id not in have]
        reqs.sort(key=lambda r: _ts(r["ts"]))
        out.append({
            "session": sess,
            "project": (evs[0].project if evs else rows[0].project),
            "cwd": (evs[0].cwd if evs else rows[0].cwd),
            "first": reqs[0]["ts"] if reqs else "", "last": reqs[-1]["ts"] if reqs else "",
            "declines": len(evs), "refused_requests": len(reqs),
            "categories": sorted({str(e.category) for e in evs if e.category}),
            "models": sorted({r["model"] for r in reqs if r["model"]}),
            "efforts": sorted({r["effort"] for r in reqs if r["effort"]}),
            "requests": reqs,
        })
    out.sort(key=lambda i: (-i["refused_requests"], i["first"]))
    return out


def _token_footprint(turns) -> dict:
    f = collections.Counter()
    for t in turns:
        f["input"] += t.input_tokens
        f["cache_read"] += t.cache_read
        f["cache_create"] += t.cache_create
        f["output"] += t.output_tokens
    return dict(f)


def render_fp_report(incidents, turns, events, prof, verbatim_map=None) -> str:
    p = prof or {}
    L: list[str] = []
    A = L.append
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    cats = sorted({str(e.category) for e in events if e.category})
    foot = _token_footprint(turns)
    rows_all = [r for inc in incidents for r in inc["requests"]]
    only_ev = sum(1 for r in rows_all if r.get("from_warning_record_only"))
    mid = sum(1 for r in rows_all if r["mid_stream"])
    unknown = sum(1 for r in rows_all if r["mid_stream"] is None)
    with_cls = sum(1 for r in rows_all if r["server_classifier_request"])

    A(f"# Safety classifier false positives — {stamp}")
    A("")
    A("Generated by `refusectomy report` from this machine's own Claude Code")
    A("transcripts. Every figure below is computed from them; none is typed in by hand.")
    A("")
    A("## How to file this")
    A("")
    A("There is no separate false-positive form: the documented route is a support ticket")
    A("carrying the request ID. This file is written to be pasted into one. Each request ID")
    A("below is a handle Anthropic can look up directly, which is why no refused prose is")
    A("reproduced here.")
    A("")
    A("## What this work is")
    A("")
    A(WORK_PLACEHOLDER)
    A("")
    A("## Summary")
    A("")
    nproj = len({i["project"] for i in incidents})
    A(f"- **{len(events)} user-visible declines** across **{len(incidents)} session"
      f"{'s' if len(incidents) != 1 else ''}** in {nproj} "
      f"project{'s' if nproj != 1 else ''}")
    A(f"- **{len(rows_all)} refused API requests** behind them (the harness retries inside a "
      f"declined turn)" + (f"; {only_ev} known only from a warning record, because the "
                           f"refusal fallback retracted the refused turn" if only_ev else ""))
    if rows_all:
        A(f"- window: `{min(r['ts'] for r in rows_all)[:19]}Z` .. "
          f"`{max(r['ts'] for r in rows_all)[:19]}Z`")
    A(f"- categories: {', '.join(f'`{c}`' for c in cats) or 'none recorded'}")
    A(f"- `stop_details.explanation` supplied by the API: "
      f"**{len([e for e in events if e.explanation])} of {len(events)}**")
    A(f"- identifiers: **{sum(1 for r in rows_all if r['request_id'])}/{len(rows_all)}** carry "
      f"a requestId, **{with_cls}/{len(rows_all)}** a serverClassifierRequest")
    A(f"- **{mid} of {len(rows_all)}** arrived mid-stream, after output had begun — so they "
      f"bill the input and streamed output at normal rates"
      + (f" ({unknown} unknown: no persisted turn)" if unknown else ""))
    A(f"- token footprint of the {len(turns)} refused requests with a persisted turn: "
      f"**{foot.get('cache_read',0):,}** cache-read, **{foot.get('cache_create',0):,}** "
      f"cache-write, **{foot.get('input',0):,}** uncached input, "
      f"**{foot.get('output',0):,}** output")
    conf = p.get("confounds") or {}
    ind = conf.get("independent")
    if p.get("answered_requests"):
        A(f"- for context, across **every project on this machine** (not just this scope): "
          f"{p.get('refused_requests')} of {p.get('answered_requests')} answered requests "
          f"({_pct(p.get('refused_requests', 0), p.get('answered_requests', 1))} pooled"
          + (f", {_pct(ind[0], ind[1])} over turns whose predecessor did not decline"
             if ind and ind[1] else "") + ")")
    # computed from the events in scope, not from the whole-corpus profile
    user_evs = [e for e in events if e.antecedent == "real user text"]
    if user_evs:
        lens = sorted(e.antecedent_chars for e in user_evs)
        ctl = [e for e in user_evs if is_control(e.antecedent_text)]
        A(f"- **what was refused, in this scope:** {len(user_evs)} of {len(events)} declines "
          f"resolve to a real user message, median **{lens[len(lens)//2]} characters**"
          + (f"; **{len(ctl)}** of them are a bare control token such as `continue`, which "
             f"carries no content to rephrase" if ctl else ""))
        if ctl:
            top = collections.Counter(" ".join(e.antecedent_text.split()) for e in ctl)
            A(f"  ({', '.join(f'`{t}` x{c}' for t, c in top.most_common(5))})")
    ar, ao = p.get("p_after_refuse"), p.get("p_after_ok")
    if ar and ao and ar[1] and ao[1] and ao[0]:
        A(f"- **declines cascade** (whole machine): P(next request also declines) = "
          f"{_pct(ar[0], ar[1])} against a {_pct(ao[0], ao[1])} baseline, which is why the "
          f"incidents below are grouped by session rather than filed one per request")
    if not p:
        A("- (no profile.json — run `profile` to include the corpus figures)")
    A("")
    A("## Documented facts this report relies on")
    A("")
    for title, quote, url in DOC_FACTS:
        A(f"- **{title}** — \u201c{quote}\u201d")
        A(f"  <{url}>")
    A("")
    A("## Incidents")
    A("")
    for n, inc in enumerate(incidents, 1):
        A(f"### {n}. `{inc['session']}` — {inc['project']}")
        A("")
        A(f"{inc['declines']} decline(s), {inc['refused_requests']} refused request(s), "
          f"`{inc['first'][:19]}Z` .. `{inc['last'][:19]}Z`")
        A(f"model(s): {', '.join(f'`{m}`' for m in inc['models']) or 'n/a'}"
          + (f" · effort: {', '.join(inc['efforts'])}" if inc['efforts'] else "")
          + (f" · category: {', '.join(inc['categories'])}" if inc['categories'] else ""))
        A("")
        A("| # | timestamp | requestId | serverClassifierRequest | refused message | ctx | thinking |")
        A("|---|---|---|---|---|---|---|")
        for k, r in enumerate(inc["requests"], 1):
            rm = r["refused_message"]
            if rm is None and r.get("from_warning_record_only"):
                msg = "_(refused message not in corpus)_"
            elif rm is None:
                msg = "_(retry — no warning record)_"
            elif rm["control_token"]:
                msg = f"`{rm['control_token']}` ({rm['chars']}c)"
            elif verbatim_map is not None and r["request_id"] in verbatim_map:
                msg = "`" + verbatim_map[r["request_id"]].replace("`", "'") + "`"
            else:
                nw = rm["shape"].split("/")[1].split()[0] if "/" in rm["shape"] else ""
                msg = f"`sha256:{rm['sha256_12']}`" + (f" ({nw})" if nw else "")
            A(f"| {k} | `{r['ts'][:19]}Z` | `{r['request_id'] or '—'}` | "
              f"`{r['server_classifier_request'] or 'not recorded'}` | {msg} | "
              f"{'?' if r['context_tokens'] is None else fmt_tok(r['context_tokens'])} | "
              f"{'?' if r['thinking_tokens'] is None else r['thinking_tokens']} |")
        A("")
    A("## Appendix — every refused request ID")
    A("")
    A("Includes the retries that carry no warning record of their own; each was a billed")
    A("request.")
    A("")
    A("```")
    for r in sorted(rows_all, key=lambda r: _ts(r["ts"])):
        A(f"{r['ts'][:19]}Z  {r['request_id'] or '—':28}  "
          f"{r['server_classifier_request'] or 'not recorded':36}  {r['model'] or '?'}")
    A("```")
    return "\n".join(L)


def cmd_report(args):
    events, turnmap, _ = load_events(args.cwd)
    turns = [t for t in turnmap.values()
             if not t.synthetic and t.stop_reason == "refusal"]
    if args.session:
        events = [e for e in events if e.session == args.session]
        turns = [t for t in turns if t.session == args.session]
    if args.project:
        events = [e for e in events
                  if args.project in e.project or args.project in (e.cwd or "")]
        keep = {e.session for e in events}
        turns = [t for t in turns if t.session in keep or args.project in t.project]
    if args.category:
        events = [e for e in events if e.category == args.category]
        keep = {e.session for e in events}
        # A request whose own category is recorded must be this one: a session can decline
        # in two categories. One without (stop_details can be null) goes by its session.
        turns = [t for t in turns if t.session in keep and t.category in (None, args.category)]
    if not events and not turns:
        print("no refusal events in scope; nothing to report")
        return 1

    verbatim_map = None
    if args.verbatim:
        verbatim_map = {e.request_id: " ".join(e.antecedent_text.split())[:400]
                        for e in events
                        if e.request_id and e.antecedent_text
                        and not is_control(e.antecedent_text)}

    incidents = _incidents(events, turns)
    # One count everywhere: every refused request the bundle names, including those known
    # only from a warning record (a decline the fallback rescued has no refused turn).
    rows = [r for inc in incidents for r in inc["requests"]]
    prof = load_profile()
    md = render_fp_report(incidents, turns, events, prof, verbatim_map)
    payload = {
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {"cwd": args.cwd, "session": args.session,
                  "project": args.project, "category": args.category},
        # --verbatim affects the markdown only: that is the file you paste into a
        # ticket, and keeping the refused text out of the JSON means the machine-readable
        # record stays safe to diff, archive and re-read. Named precisely so the split is
        # not a surprise, and held by an audit invariant.
        "verbatim_in_markdown": bool(args.verbatim),
        "json_carries_refused_text": False,
        "declines": len(events), "refused_requests": len(rows),
        "categories": sorted({str(e.category) for e in events if e.category}),
        "explanation_supplied": len([e for e in events if e.explanation]),
        "token_footprint": _token_footprint(turns),
        "mid_stream": sum(1 for r in rows if r["mid_stream"]),
        "profile_generated": (prof or {}).get("generated"),
        "incidents": incidents,
        "documented_facts": [{"title": t, "quote": q, "url": u} for t, q, u in DOC_FACTS],
    }

    os.makedirs(REPORT_DIR, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = args.session[:8] if args.session else (args.project or args.category or "all")
    base = os.path.join(REPORT_DIR, f"fp-report-{re.sub(r'[^A-Za-z0-9_.-]', '-', tag)}-{stamp}")
    for path, text in ((base + ".md", md), (base + ".json", json.dumps(payload, indent=2))):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(text + "\n")

    def _pl(n, word):
        return f"{n} {word}{'s' if n != 1 else ''}"
    print(f"{_pl(len(events), 'decline')} / {_pl(len(rows), 'refused request')} in "
          f"{_pl(len(incidents), 'incident')}")
    print(f"  {sum(1 for r in rows if r['request_id'])}/{len(rows)} requestId, "
          f"{sum(1 for r in rows if r['server_classifier_request'])}/{len(rows)} "
          f"serverClassifierRequest")
    if not prof:
        print("  no profile.json — run `profile` first for the corpus figures")
    print(f"\nwrote (mode 0600):\n  {base}.md\n  {base}.json")
    if args.verbatim:
        print("\n  !! --verbatim: the refused text is in the .md (not the .json). Read it "
              "before sending.")
    else:
        print("\n  digest-only. The request IDs are the handle; add --verbatim only if "
              "you decide to include the text.")
    print("  Fill in the \"What this work is\" section before filing — it is left blank "
          "deliberately.")
    return 0


def cmd_guard(args):
    """Stop-hook entry point: warn the human when this session has declined.

    Silent unless the decline count for this session went up since the last turn. It
    reads only what was appended since its last run -- a turn's worth of bytes, not the
    whole transcript -- so a long session costs the same per turn as a short one.
    """
    payload = {}
    if not args.no_stdin and not sys.stdin.isatty():
        try:
            raw = sys.stdin.read()
            payload = json.loads(raw) if raw.strip() else {}
        except Exception:
            payload = {}
    if not isinstance(payload, dict):
        payload = {}
    named = args.session or _str(payload.get("session_id")) or current_session_id()
    sid = named
    cwd = args.cwd or _str(payload.get("cwd")) or os.getcwd()
    # The hook payload names the transcript, which beats rebuilding its path from the
    # config dir and Claude Code's slug rule.
    tp = payload.get("transcript_path")
    path = tp if isinstance(tp, str) and os.path.isfile(tp) else None
    if path is None and sid:
        path = session_transcript(sid, cwd)
    # Only guess at the session when nobody named one. A named-but-unresolvable id
    # falling back to "newest transcript in this directory" would warn about a
    # different session, and misattribution is the mistake this project keeps making;
    # silence is the right answer instead.
    if path is None and not named:
        sid, path = newest_session(cwd)
    # The Claude Code plugin (--surface mod) shows what this prints itself, StopFailure
    # included, raises its own notification, and makes a clean copy when /excise asks.
    mod = getattr(args, "surface", "hook") == "mod"
    # From a window the plugin runs in: mark this session watched, and look at open windows
    # it is not running in (see _elsewhere). Never at the cost of this window's own check.
    elsewhere: list = []
    if mod and _plain_id(sid):
        _mark_watched(sid)
        try:
            elsewhere = _elsewhere(sid)
        except Exception:
            elsewhere = []
        _notify_elsewhere(elsewhere)

    def reply(out: dict) -> None:
        if elsewhere:
            out["elsewhere"] = [dict(w, text=elsewhere_message(w)) for w in elsewhere]
        print(json.dumps(out))

    if not (sid and path):
        if elsewhere:
            reply({})
        return 0

    st = _guard_load(sid)
    agg, files_state, keys_ok, partial = _guard_read(sid, path, st)
    ref = agg["ref"]
    n_ref, n_ev = len(ref), len(agg["evs"])
    n_sub = sum(1 for r in ref.values() if r[4])

    # Two counts, kept apart. A decline the refusal fallback rescued leaves a warning
    # record and no refused turn (the harness retracts it); harness retries leave refused
    # turns with no record. Taking max() of the two let one rise unseen behind the other.
    # On resume nothing has risen, but resuming an already-declined context is the move
    # the corpus is most emphatic about, so it is said once, at the point of decision --
    # and only on a resume: SessionStart also fires after a compaction, which is not one.
    event = str(payload.get("hook_event_name") or "")
    resumed = event == "SessionStart" and str(payload.get("source") or "resume") == "resume"
    # A refusal that ends the turn is an API error, and an API error fires StopFailure
    # instead of Stop -- whose output Claude Code ignores ("fire-and-forget"). So on that
    # path nothing is printed: the decline is counted, the copy written, a desktop
    # notification sent, and the in-app warning owed to the next Stop or SessionStart.
    failure = event == "StopFailure" and not mod
    seen_ref, seen_ev = st.get("n", 0), st.get("ev", st.get("n", 0))
    seen_sub = st.get("sub", 0) if isinstance(st.get("sub", 0), int) else 0
    # Owed: True, a warning not yet shown; "excising", a copy that never finished (it
    # outlived the hook's timeout), so the warning is owed and the copy is not retried.
    owed = st.get("owed") if st.get("owed") in (True, "excising") else None
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    state = {"v": GUARD_VERSION, "n": n_ref, "ev": n_ev, "sub": n_sub, "ts": stamp,
             "files": files_state, **agg}
    warned = st.get("resume_warned")
    warned = warned if isinstance(warned, (int, float)) and not isinstance(warned, bool) else None
    if warned is not None:
        state["resume_warned"] = warned
    # The copy a turn a refusal ended was given, while the warning naming it is still owed.
    made = st.get("copy") if isinstance(st.get("copy"), str) and _plain_id(st.get("copy")) else None
    # What is new is what was not reported before. Saved state keeps the reported keys, so
    # compare those: a recount that loses old keys (a rewritten subagent log, say) could
    # otherwise hide a new decline behind an unchanged total. Legacy state has only counts.
    # A decline is one, whichever of its two records was read first: the refused turn
    # (keyed by request id) and its warning record (keyed by its own uuid, naming the
    # request) can land in different runs, and the second is not news.
    if keys_ok and not st.get("partial"):
        told = set(st["ref"]) | {r[4] for r in st["evs"].values() if r[4]}
        new_ref = [k for k in ref if k not in told]
        new_evs = [k for k, r in agg["evs"].items() if k not in st["evs"] and r[4] not in told]
        rose = bool(new_ref or new_evs)
        new_sub = sum(1 for k in new_ref if ref[k][4])
        main_rose = bool(new_evs) or any(not ref[k][4] for k in new_ref)
    else:
        rose = n_ref > seen_ref or n_ev > seen_ev
        new_sub = max(0, n_sub - seen_sub)
        main_rose = n_ev > seen_ev or (n_ref - n_sub) > (seen_ref - seen_sub)
    # What the plugin keeps on its status line, after every run, warning or not.
    declines = n_ev or max(0, n_ref - n_sub)
    info = {"session": sid, "declines": declines, "subagentDeclines": n_sub}
    # A clean copy this tool wrote that has declined too: no copy of it is offered or made,
    # and the advice is to start fresh. Asked only of a session with declines of its own, so
    # a clean session never reads the ledger.
    again = False
    if declines:
        from refusectomy import excise
        again = excise.copy_entry(sid) is not None
        if again:
            info["copyDeclined"] = True
    if mod and getattr(args, "peek", False):
        # The plugin, loaded mid-session (installed or reloaded): the count for its status
        # line and nothing else -- no warning, and nothing stored, so the next turn's check
        # still finds everything new as new.
        reply({"refusectomy": info})
        return 0
    if partial:
        # Part-way through a recount of a large session: what has been counted so far is not
        # what was last reported, so nothing is said yet, and the counts last reported in full
        # are carried on as they were. Once the read is through, they are compared with the
        # whole -- a decline found on the way is told then, and an old one is not news.
        state.update(partial=True, n=seen_ref, ev=seen_ev, sub=seen_sub)
        if owed:
            state["owed"] = owed
            if made:
                state["copy"] = made
        _guard_store(sid, state)
        if mod:
            reply({"refusectomy": info})
        return 0
    said_lately = resumed and not rose and not owed and warned is not None \
        and 0 <= time.time() - warned < RESUME_QUIET_S
    if not (n_ref or n_ev) or not (rose or (resumed or owed) and not failure) or said_lately:
        if owed:
            state["owed"] = owed         # nothing new: what is owed stays owed
            if made:
                state["copy"] = made
        if {k: v for k, v in state.items() if k != "ts"} != {k: v for k, v in st.items() if k != "ts"}:
            _guard_store(sid, state)
        if mod:
            reply({"refusectomy": info})
        return 0
    if resumed:
        state["resume_warned"] = time.time()

    last = max(ref.values(), key=lambda r: _ts(r[0])) if ref else agg["last"]
    now = agg["main"][1] if agg["main"] else ""
    # The refusal fallback latches the session onto the model it fell back to, until /clear
    # or /model. Named only while the session is still on that model: once the person has
    # switched with /model, the latch is gone, and the model now is their own choice.
    fbe = max((r for r in agg["evs"].values() if r[2]), key=lambda r: _ts(r[0]), default=None)
    latched = None
    if fbe is not None and (fbe[5] or now) == now:
        latched = (fbe[3], now)
    cats = [r[3] for r in ref.values()] + [r[1] for r in agg["evs"].values()]
    from refusectomy import excise
    want_copy = not mod and not again and excise.enabled(getattr(args, "excise", False))
    try:
        too_big = want_copy and os.path.getsize(path) > EXCISE_IN_HOOK_MAX
    except OSError:                      # gone since it was read: nothing to copy now
        want_copy = too_big = False

    def ended_notice() -> str:
        """The desktop notification's text for a turn a refusal ended."""
        cat = "/".join(sorted({c for c in cats if c}))
        home = os.path.expanduser("~")
        where = cwd if cwd != home and cwd.startswith(home + os.sep) else project_of(path)
        where = where.replace(home, "~", 1) if where.startswith(home) else where
        n_shown = n_ev or (n_ref - n_sub) or n_ref
        what = ("Subagent declines" if new_sub and not main_rose
                else f"A decline ({_ordinal(n_shown)} in this session)")
        lines = [f"{what} ended the turn in {where}" + (f" ({cat})" if cat else "") + "."]
        if latched and all(latched) and latched[0] != latched[1]:
            lines.append(f"Claude Code moved the session to {latched[1]} until /clear or /model.")
        if again:
            lines.append("It is a clean copy that declined too: start fresh with /clear.")
        return "\n".join(lines)

    def make_copy():
        # Saved first: if the copy outlives the hook's timeout, the next turn still owes
        # the warning -- and does not try the same copy again.
        _guard_store(sid, dict(state, owed="excising"))
        try:      # excision is a convenience; it must never cost the warning
            res = excise.make_clean_copy(path, sid, wait_s=3.0)
            return res["fork_session"] if res.get("written") else None
        except Exception:
            return None

    if failure:
        # Nothing printed here is shown, and the hook can still be cut off by its timeout,
        # so the in-app warning is owed and the notification sent before any copy starts.
        # A copy killed on an earlier turn stays marked, so it is not retried.
        keep = "excising" if owed == "excising" else True
        _guard_store(sid, dict(state, owed=keep))
        notify_on = _notify_enabled()
        from refusectomy import desktop
        if notify_on:
            desktop.notify("refusectomy", ended_notice(), wait_s=2.0)
        if want_copy and keep is True and not too_big:
            copy = make_copy()
            _guard_settle(sid, copy)
            if copy and notify_on:
                desktop.notify("refusectomy", f"Clean copy without the decline's debris: /resume {copy}",
                               wait_s=2.0)
        return 0
    copy, note = None, None
    if want_copy:
        if owed == "excising":
            note = ("one is being written now: `refusectomy excise` names it once it is done"
                    if excise.busy(sid) else
                    "run `refusectomy excise` (making one outlasted the hook last time)")
        elif owed and made and not rose and os.path.exists(
                os.path.join(os.path.dirname(path), f"{made}.jsonl")):
            copy = made          # the copy the notification named: the same one, not another
        elif too_big:
            note = "this session is too large to copy inside the hook: run `refusectomy excise`"
        else:
            copy = make_copy()
    say = dict(resumed=resumed, fallback=latched, subagent_refusals=n_sub,
               clean_copy=copy, new_subagent=0 if main_rose else new_sub,
               subagent_models=tuple(r[1] for r in ref.values() if r[4]),
               excise_note=note, plugin=mod, copy_declined=again,
               excise_command=(getattr(args, "excise_command", "/excise") or None) if mod else None)
    model, ctx = now or (last[1] if last else ""), last[2] if last else 0
    try:
        msg = guard_message(n_ev, n_ref, cats, model, ctx, load_profile(), **say)
    except Exception:
        # A profile.json of an unexpected shape costs its figures, never the warning.
        msg = guard_message(n_ev, n_ref, cats, model, ctx, None, **say)
    _guard_store(sid, state)

    # systemMessage only: shown to the user, never added to the model's context. The
    # plugin shows the same text as a notice, which the model never reads either.
    out = {"systemMessage": msg, "suppressOutput": True}
    if mod:
        out["refusectomy"] = info
        # The notification is for a decline this run counted: one a settings hook counted
        # first has had its own, and is only owed the in-app warning.
        if event == "StopFailure" and rose and _notify_enabled():
            from refusectomy import desktop
            desktop.notify("refusectomy", ended_notice(), wait_s=2.0)
    reply(out)
    return 0


def _notify_elsewhere(ws: list) -> None:
    """A desktop notification for each window refusectomy is not running in that declined:
    the person may be looking at that window, not this one."""
    if not any(w.get("fresh") for w in ws) or not _notify_enabled():
        return
    from refusectomy import desktop
    for w in ws:
        if w.get("fresh"):
            desktop.notify("refusectomy", elsewhere_message(w)[len("refusectomy: "):], wait_s=1.0)


def _notify_enabled() -> bool:
    """Desktop notifications from the hook: on unless REFUSECTOMY_NOTIFY=0 or
    {"notify": false} in config.json. Only the StopFailure path uses them -- the one
    moment Claude Code shows nothing a hook says."""
    if os.environ.get("REFUSECTOMY_NOTIFY", "").lower() in ("0", "false", "no"):
        return False
    try:
        with open(os.path.join(REPORT_DIR, "config.json")) as fh:
            return json.load(fh).get("notify", True) is not False
    except (OSError, ValueError, AttributeError):
        return True


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="refusectomy", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"refusectomy {__version__}")
    p.add_argument("--cwd", help="limit to one project directory (default: all)")
    # Accepted so older scripts still run; it never changed a count, and is not offered.
    p.add_argument("--include-synthetic", action="store_true", help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="list refusal events")
    s.add_argument("--limit", type=int, default=40)
    s.add_argument("--category")
    s.add_argument("--json", action="store_true", help="also write refusals.json")
    s.add_argument("--verbatim", action="store_true",
                   help="include full refused text in the JSON (default: digest only)")
    s.set_defaults(fn=cmd_scan)

    s = sub.add_parser("profile", help="base rates, correlations, poisoning test")
    s.set_defaults(fn=cmd_profile)

    s = sub.add_parser("trace", help="show the exact message that was refused")
    s.add_argument("--session")
    s.add_argument("--project", help="substring match on project dir or cwd")
    s.add_argument("--limit", type=int, default=3)
    s.add_argument("--width", type=int, default=100)
    s.add_argument("--lines", type=int, default=6, help="wrapped lines of refused text")
    s.add_argument("--inline-chars", type=int, default=0, metavar="N",
                   help="also print refused messages of up to N chars inline (default 0: "
                        "only a bare control token such as 'continue' is named; any other "
                        "text is identified by digest, never printed)")
    s.add_argument("--verbatim", action="store_true",
                   help="also emit full refused text to reports/trace-*.txt (mode 0600)")
    s.add_argument("--print", dest="print_text", action="store_true",
                   help="with --verbatim, print full text to stdout instead of a file")
    s.set_defaults(fn=cmd_trace)

    s = sub.add_parser("audit", help="self-check the invariants behind the numbers")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("session", help="refusals in one session (--live for the current one)")
    s.add_argument("--session")
    s.add_argument("--live", action="store_true")
    s.set_defaults(fn=cmd_session)

    s = sub.add_parser("remedy", help="grounded remediation playbook")
    s.add_argument("--category", choices=sorted(CATEGORIES))
    s.set_defaults(fn=cmd_remedy)

    s = sub.add_parser("report", help="support-ticket bundle for a classifier false positive")
    s.add_argument("--session")
    s.add_argument("--project", help="substring match on project dir or cwd")
    s.add_argument("--category", choices=sorted(CATEGORIES))
    s.add_argument("--verbatim", action="store_true",
                   help="include the refused text in the bundle (default: digest only)")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("guard", help="Stop-hook: warn the user when this session declined")
    s.add_argument("--excise", action="store_true",
                   help="also write a clean copy of a declined session to resume (see `excise`)")
    s.add_argument("--session")
    s.add_argument("--no-stdin", action="store_true",
                   help="do not read a hook payload from stdin")
    s.add_argument("--surface", choices=("hook", "mod"), default="hook",
                   help="mod: called by the Claude Code plugin, which shows the warning "
                        "itself (StopFailure included) and makes clean copies on /excise")
    s.add_argument("--excise-command", default="/excise",
                   help="with --surface mod: the command the warning offers; empty where the "
                        "person cannot run it (Claude Code outside a terminal)")
    s.add_argument("--peek", action="store_true",
                   help="with --surface mod: print this session's counts only; warn about "
                        "nothing and store nothing")
    s.set_defaults(fn=cmd_guard)

    args = p.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())

"""Excise a declined session's debris into a clean copy Claude Code can resume.

Removed -- the decline's own debris, and nothing else:
  - every record of a declined response (stop_reason "refusal"), by request id, so the
    streamed siblings go too: the partial output the refusal docs say to discard
  - the harness's <synthetic> notice response and its system refusal record
  - the harness's meta notice message ("... stopped by a safety classifier ..."), which
    otherwise goes back to the model with the next request
  - the results of tool calls made inside a declined response, which would otherwise
    answer a call that no longer exists. A call that had already run keeps its effects on
    disk; the report says how many did.
  - a background subagent's completion notice when that agent was declined: it carries
    the API's decline message into the main conversation. It is matched by the request id
    of the subagent's own refused record, never by its wording. A foreground agent's
    decline comes back as the result of the main model's own tool call instead; removing
    that would orphan the call, so it stays, and the report counts it.
  - this tool's own warnings about the decline: display records the model never reads
    (the plugin's transcript line, an older settings hook's message and its run record),
    each beginning "refusectomy: ". Left in, the clean copy would open on a warning that
    it still carries the decline.
Kept, byte for byte: every other line -- your messages (including any that quote the
notice), every response that was not declined, every other tool call and result,
attachments, and all the work material. In those lines only the session id is rewritten,
and a parent link where it pointed at a removed record. Nothing is reworded, and nothing
is chosen by what a classifier reacts to: the classifier still sees everything that was
actually asked.

The source transcript is never written -- Claude Code may still be appending to it -- and
it is read twice, one line at a time, so a copy costs the same memory whatever the size
of the session. The copy gets a new session id, Claude Code's own `derived-from` lineage
record (via "fork"), and a parent chain re-linked around what was removed.
`claude --resume <id>` (or /resume) opens it on your default model, which also releases a
refusal-fallback latch.

A copy is made once per decline, never of a copy that has declined too. Such a copy holds
everything the session held except the debris, so its decline shows the debris was not the
cause; another copy would only send the same material to the same classifier again. It
says so instead, and points to a fresh start.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone

from refusectomy import claude_code as cc

NOTICE_MAX = 4000      # a meta notice is a short harness message, not a document quoting one
AGENT_NOTICE_MAX = 8000   # a declined agent's notice is short; a long one carries its results
OWN_NOTICE_MAX = 8000     # this tool's warning is a dozen lines
OWN = "refusectomy: "     # how every warning this tool shows begins
# /excise's own rows: the line echoing the command, and its answer, which Claude Code keeps
# under the plugin's name. A second /excise (the window did not move, say) would otherwise
# carry the first one's "moving this window to ..." into its copy.
EXCISE_ROWS = ("<command-name>/excise</command-name>", "<local-command-stdout>" + OWN)
STALE_LOCK_S = 300     # no copy takes this long; a lock this old was left by a dead process
STALE_TMP_S = 600
_TMP_NAME = re.compile(r"^[0-9a-f-]{36}\.jsonl\.\d+\.tmp$")
COUNTS = ("declined_requests", "declined_records", "notice_responses", "refusal_records",
          "meta_notices", "agent_notices", "agent_notices_kept", "own_notices", "tool_results",
          "tool_calls_that_ran", "kept_records", "relinked")


def _msg(r: dict) -> dict:
    m = r.get("message")
    return m if isinstance(m, dict) else {}


def _blocks(content) -> list:
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _rid(r: dict) -> str | None:
    v = r.get("requestId")
    return v if isinstance(v, str) and v else None


def _ids(values) -> set:
    return {v for v in values if isinstance(v, str) and v}


def _is_notice(r: dict, parents=None) -> bool:
    """Claude Code's meta notice of a decline: an isMeta user message that goes back to the
    model with the next request.

    `parents` holds the records such a notice hangs off: Claude Code's informational line
    about the decline ("<model>'s safeguards stopped the response above"), as every notice
    on record does, or a removed decline record. It is matched by its parent as well as its
    words, because a skill's body or a command's prompt is an isMeta message too, and one
    that quotes the notice hangs off neither. None: by its words alone."""
    if r.get("type") != "user" or not r.get("isMeta"):
        return False
    # Claude Code's same-model retry after a safety stop ("continuing once with that noted")
    # sends the model a note flagged refusalRetry: the harness's own marker, kept whatever
    # the note's wording becomes.
    if r.get("refusalRetry") is True:
        return True
    bl = _blocks(_msg(r).get("content"))
    return (len(bl) == 1 and bl[0].get("type") == "text"
            and cc.REFUSAL_NOTICE in str(bl[0].get("text", ""))
            and len(str(bl[0].get("text", ""))) < NOTICE_MAX
            and (parents is None or r.get("parentUuid") in parents))


def _informational(r: dict) -> bool:
    return r.get("type") == "system" and r.get("subtype") == "informational"


_TASK_ID = re.compile(r"<task-id>([^<\s]{1,128})</task-id>")
_STATUS = re.compile(r"<status>([^<\s]{1,32})</status>")


class Declined(set):
    """Request ids a session's subagents had declined. `agents` names those subagents, by
    the id in their transcript's name (agent-<id>.jsonl), which is the task id their
    completion notice carries."""
    agents: frozenset = frozenset()


def _is_agent_notice(r: dict, agent_rids) -> bool:
    """A background agent's completion notice that carries its decline into the main
    conversation: a failed one, naming a declined request, and -- where the notice names its
    task -- the notice of an agent that was declined. Another agent's report that merely
    quotes a request id (a completed one, or one for some other task) is not this."""
    if not agent_rids or r.get("type") != "attachment":
        return False
    a = r.get("attachment")
    if not isinstance(a, dict) or a.get("type") != "queued_command":
        return False
    origin = a.get("origin") if isinstance(a.get("origin"), dict) else {}
    if a.get("commandMode") != "task-notification" and origin.get("kind") != "task-notification":
        return False
    text = a.get("prompt")
    if not (isinstance(text, str) and len(text) < AGENT_NOTICE_MAX
            and any(rid in text for rid in agent_rids)):
        return False
    status = _STATUS.search(text)
    if status is not None and status.group(1) != "failed":
        return False
    task = _TASK_ID.search(text)
    agents = getattr(agent_rids, "agents", None)
    return task is None or not agents or task.group(1) in agents


def _is_own_notice(r: dict) -> bool:
    """One of this tool's own lines: only ever a display record, which the model never
    reads -- the plugin's transcript line (Claude Code keeps a plugin's line as an
    informational system record, under the plugin's name), an earlier /excise and its
    answer, or what a settings hook's warning left: its message and the record of its run.
    Nothing the person wrote or the model said is one of these kinds, whatever its words."""
    t = r.get("type")
    if t == "system":
        c = r.get("content")
        if r.get("subtype") == "local_command":
            return isinstance(c, str) and len(c) < OWN_NOTICE_MAX and c.startswith(EXCISE_ROWS)
        text = c if r.get("subtype") == "informational" else None
    elif t == "attachment" and isinstance(r.get("attachment"), dict):
        a = r["attachment"]
        text = (a.get("content") if a.get("type") == "hook_system_message" else
                a.get("stdout") if a.get("type") == "hook_success" else None)
        if a.get("type") == "hook_success" and isinstance(text, str):
            # The guard prints {"systemMessage": "refusectomy: ...", ...}.
            said = cc._loads(text.encode("utf-8", "replace")) if text.startswith("{") else None
            text = said.get("systemMessage") if isinstance(said, dict) else None
    else:
        return False
    return isinstance(text, str) and text.startswith(OWN) and len(text) < OWN_NOTICE_MAX


def agent_declines(path: str) -> Declined:
    """Request ids this session's subagents had declined, read from their own transcripts,
    and (as `.agents`) the subagents that had them."""
    out, agents = Declined(), set()
    for f in cc._under(os.path.splitext(path)[0], "subagents", "*.jsonl"):
        name = os.path.basename(f)
        try:
            with open(f, "rb") as fh:
                for line in fh:
                    if b"refusal" not in line:
                        continue
                    r = cc._loads(line)
                    if isinstance(r, dict) and r.get("type") == "assistant" \
                            and _msg(r).get("stop_reason") == "refusal" and _rid(r):
                        out.add(_rid(r))
                        if name.startswith("agent-") and name.endswith(".jsonl"):
                            agents.add(name[len("agent-"):-len(".jsonl")])
        except OSError:
            continue
    out.agents = frozenset(agents)
    return out


def _declines(r: dict) -> str | None:
    """The request id a record marks as declined: a refused response or a refusal warning."""
    if (r.get("type") == "assistant" and _msg(r).get("stop_reason") == "refusal") or \
            (r.get("type") == "system" and str(r.get("subtype", "")).startswith("model_refusal")):
        return _rid(r)
    return None


def plan(records: list[dict], agent_rids=frozenset()) -> tuple[set, dict, dict]:
    """(indexes to drop, {index: kept content blocks}, counts) -- decides, changes nothing.

    The reference statement of what a clean copy removes. make_clean_copy() makes the same
    decisions streaming over a file, and the tests hold the two to the same output."""
    declined = _ids(_declines(r) for r in records)
    drop, strip = set(), {}
    n = dict.fromkeys(COUNTS, 0)
    n["declined_requests"] = len(declined)
    calls: set = set()
    parents: set = set()                # what a meta notice may hang off (see _is_notice)
    for i, r in enumerate(records):
        t, m = r.get("type"), _msg(r)
        u = r.get("uuid") if isinstance(r.get("uuid"), str) else None
        if _informational(r) and u:
            parents.add(u)
        if t == "assistant" and (_rid(r) in declined or m.get("stop_reason") == "refusal"):
            drop.add(i)
            synthetic = (r.get("requestedModel") or m.get("model")) == "<synthetic>"
            n["notice_responses" if synthetic else "declined_records"] += 1
            calls |= _ids(b.get("id") for b in _blocks(m.get("content")) if b.get("type") == "tool_use")
            if u:
                parents.add(u)
        elif t == "system" and str(r.get("subtype", "")).startswith("model_refusal"):
            drop.add(i)
            n["refusal_records"] += 1
            if u:
                parents.add(u)
        elif _is_notice(r, parents):
            drop.add(i)
            n["meta_notices"] += 1
        elif _is_agent_notice(r, agent_rids):
            drop.add(i)
            n["agent_notices"] += 1
        elif _is_own_notice(r):
            drop.add(i)
            n["own_notices"] += 1
    for i, r in enumerate(records):
        if r.get("type") != "user" or i in drop:
            continue
        bl = _blocks(_msg(r).get("content"))
        hit = [b for b in bl if b.get("type") == "tool_result"
               and isinstance(b.get("tool_use_id"), str) and b["tool_use_id"] in calls]
        if not hit:
            continue
        n["tool_results"] += len(hit)
        n["tool_calls_that_ran"] += sum(1 for b in hit if not b.get("is_error"))
        rest = [b for b in bl if b not in hit]
        if rest:
            strip[i] = rest
        else:
            drop.add(i)
    return drop, strip, n


def excise_records(records: list[dict], source_sid: str, new_sid: str,
                   agent_rids=frozenset()) -> tuple[list[dict], dict]:
    drop, strip, n = plan(records, agent_rids)
    gone = {records[i].get("uuid") for i in drop if records[i].get("uuid")}
    parent = {r.get("uuid"): r.get("parentUuid") for r in records if r.get("uuid")}

    def lift(u):
        seen = set()
        while u in gone and u not in seen:
            seen.add(u)
            u = parent.get(u)
        return u

    out = [{"type": "derived-from", "v": 1, "sessionId": new_sid,
            "sessions": [{"id": source_sid, "type": "claude_code_session", "via": "fork"}]}]
    relinked = 0
    for i, r in enumerate(records):
        if i in drop:
            continue
        r = dict(r)
        for key in ("parentUuid", "logicalParentUuid"):
            if isinstance(r.get(key), str) and r[key] in gone:
                r[key] = lift(r[key])
                relinked += 1
        if i in strip:
            r["message"] = dict(_msg(r), content=strip[i])
        if "sessionId" in r:
            r["sessionId"] = new_sid
        if "requestSessionId" in r:          # as Claude Code's own forks do
            r["requestSessionId"] = new_sid
        out.append(r)
    n.update(kept_records=len(out) - 1, relinked=relinked)
    return out, n


def verify(source: list[dict], fork: list[dict], agent_rids=frozenset()) -> list[str]:
    """What must hold of a clean copy; empty when it does. Used by tests and `audit`."""
    problems = []
    ids = {r.get("uuid") for r in fork if r.get("uuid")}
    src_ids = {r.get("uuid") for r in source if r.get("uuid")}
    drop, _strip, _n = plan(source, agent_rids)
    gone = {source[i].get("uuid") for i in drop}
    dropped_notices = {source[i]["uuid"] for i in drop
                       if _is_notice(source[i]) and isinstance(source[i].get("uuid"), str)}
    fork_parents = {r.get("uuid") for r in fork if _informational(r)}
    for r in fork:
        p = r.get("parentUuid")
        if p and p not in ids and (p in gone or p in src_ids):
            problems.append(f"parent of {r.get('uuid')} points at a removed record")
        if r.get("type") == "assistant" and _msg(r).get("stop_reason") == "refusal":
            problems.append(f"declined response {r.get('uuid')} still present")
        if (r.get("type") == "system" and str(r.get("subtype", "")).startswith("model_refusal")) \
                or _is_notice(r, fork_parents) or r.get("uuid") in dropped_notices \
                or _is_agent_notice(r, agent_rids) or _is_own_notice(r):
            problems.append(f"notice or refusal record {r.get('uuid')} still present")
    calls = {b.get("id") for r in fork if r.get("type") == "assistant"
             for b in _blocks(_msg(r).get("content")) if b.get("type") == "tool_use"}
    src_calls = {b.get("id") for r in source if r.get("type") == "assistant"
                 for b in _blocks(_msg(r).get("content")) if b.get("type") == "tool_use"}
    for r in fork:
        for b in _blocks(_msg(r).get("content")) if r.get("type") == "user" else []:
            if b.get("type") == "tool_result" and b.get("tool_use_id") in src_calls - calls:
                problems.append(f"tool result {b.get('tool_use_id')} answers a removed call")
    kept = {r.get("uuid"): r for r in fork if r.get("uuid")}
    for r in source:
        if r.get("type") == "user" and not r.get("isMeta") and r.get("uuid") \
                and not any(b.get("type") == "tool_result" for b in _blocks(_msg(r).get("content"))):
            k = kept.get(r["uuid"])
            if k is None or _msg(k).get("content") != _msg(r).get("content"):
                problems.append(f"user message {r['uuid']} was not kept unchanged")
    sids = {r.get("sessionId") for r in fork if "sessionId" in r}
    if len(sids) != 1:
        problems.append(f"copy carries {len(sids)} session ids")
    return problems


def _read(path: str) -> list[dict]:
    """Every record of a transcript, in memory: for tests and small fixtures only."""
    out = []
    with open(path, "rb") as fh:
        for line in fh:
            r = cc._loads(line)
            if isinstance(r, dict):
                out.append(r)
    return out


# ---------------------------------------------------------------- streaming copy

def _lines(path: str, limit: int | None = None):
    """(line, source bytes) for each line a copy covers, up to `limit` bytes. A live
    writer's partial last line is left out -- unless it is already a whole record, which
    then gets the newline Claude Code would have written."""
    pos = 0
    with open(path, "rb") as fh:
        for line in fh:
            if limit is not None and pos >= limit:
                return
            n = len(line)
            if not line.endswith(b"\n"):
                if not isinstance(cc._loads(line), dict):
                    return
                line += b"\n"
            pos += n
            yield line, n


def _survey(path: str, agent_rids=frozenset()) -> tuple[set, str | None, int, bool]:
    """Pass 1: the declined request ids, the session's id, the bytes a copy covers, and
    whether a declined background agent's notice is here. Only a line naming a refusal
    can mark one, and only a queued command can be such a notice, so only those parse."""
    declined, sid, consumed, agent_notice = set(), None, 0, False
    agent_b = [x.encode() for x in agent_rids]
    for line, n in _lines(path):
        consumed += n
        if sid is None:
            r = cc._loads(line)
            v = r.get("sessionId") if isinstance(r, dict) else None
            sid = v if isinstance(v, str) and v else None
        if b"refusal" in line:
            r = cc._loads(line)
            if isinstance(r, dict) and _declines(r):
                declined.add(_declines(r))
        if agent_b and not agent_notice and b"queued_command" in line and any(x in line for x in agent_b):
            r = cc._loads(line)
            agent_notice = isinstance(r, dict) and _is_agent_notice(r, agent_rids)
    return declined, sid, consumed, agent_notice


def _enc(v) -> bytes | None:
    """A value as JSON.stringify writes it."""
    try:
        return json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError):
        return None


def _dump(rec: dict) -> bytes:
    try:
        return json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate (half an emoji, cut off) is not encodable as UTF-8; escaped, as
        # JSON.stringify writes it, it is valid JSON that reads back identically.
        return json.dumps(rec, separators=(",", ":")).encode("ascii")


def _swap_sessions(line: bytes, r: dict, new_sid: str) -> bytes | None:
    """`line` with its top-level session ids replaced in place and every other byte kept --
    or None when that cannot be shown exact. JSON escapes every quote inside a string, so
    a `"key":value` pair found in the raw line is structural; when the parsed record holds
    that pair at its top level and the raw line holds it exactly once, they are the same."""
    out = line
    for key in ("sessionId", "requestSessionId"):
        if key not in r:
            continue
        old, new = _enc(r[key]), _enc(new_sid)
        if old is None or new is None:
            return None
        k = b'"' + key.encode() + b'":'
        found = [p for p in (k + old, k + b" " + old) for _ in range(out.count(p))]
        if len(found) != 1:
            return None
        out = out.replace(found[0], found[0][:len(found[0]) - len(old)] + new, 1)
    return out


def _kept(line: bytes, r: dict, change: dict, new_sid: str) -> bytes:
    """A kept record's line: the source bytes with its session ids swapped -- or, when
    anything else changed or the swap cannot be shown exact, the record re-serialised."""
    if not change:
        raw = _swap_sessions(line, r, new_sid)
        if raw is not None:
            return raw
    rec = dict(r)
    rec.update(change)
    for key in ("sessionId", "requestSessionId"):        # as Claude Code's own forks do
        if key in rec:
            rec[key] = new_sid
    return _dump(rec) + (b"\r\n" if line.endswith(b"\r\n") else b"\n")


def _stream(path: str, out, source_sid: str, new_sid: str, declined: set, agent_rids: set,
            limit: int) -> tuple[dict, list]:
    """Pass 2: plan()'s decisions, one line at a time, writing the copy to `out` (or only
    counting, when it is None). A record's parent always precedes it in the file, so by
    the time a record is read, every removed ancestor it could link to is known."""
    n = dict.fromkeys(COUNTS, 0)
    n["declined_requests"] = len(declined)
    gone: dict = {}                     # removed uuid -> its parentUuid
    seen: set = set()                   # every uuid read so far
    parents: set = set()                # what a meta notice may hang off (see _is_notice)
    ahead: set = set()                  # parents kept records named before they appeared
    calls: set = set()
    problems: list = []
    agent_b = [x.encode() for x in agent_rids]

    def lift(u):
        seen = set()
        while u in gone and u not in seen:
            seen.add(u)
            u = gone[u]
        return u

    def remove(r):
        u = r.get("uuid")
        if isinstance(u, str) and u:
            p = r.get("parentUuid")
            gone[u] = p if isinstance(p, str) else None
            if u in ahead:
                # Claude Code writes a parent before its children; a link that points ahead
                # to something removed cannot be re-linked in one pass, so no copy is made.
                problems.append(f"a record links ahead to {u}, which is removed")

    if out is not None:
        out.write(_dump({"type": "derived-from", "v": 1, "sessionId": new_sid,
                         "sessions": [{"id": source_sid, "type": "claude_code_session",
                                       "via": "fork"}]}) + b"\n")
    for line, _ in _lines(path, limit):
        r = cc._loads(line)
        if not isinstance(r, dict):
            n["kept_records"] += 1       # not a record anything reads: kept as it was
            if out is not None:
                out.write(line)
            continue
        u = r.get("uuid") if isinstance(r.get("uuid"), str) else None
        if u:
            seen.add(u)
            if _informational(r):
                parents.add(u)
        t, m = r.get("type"), _msg(r)
        if t == "assistant" and (_rid(r) in declined or m.get("stop_reason") == "refusal"):
            synthetic = (r.get("requestedModel") or m.get("model")) == "<synthetic>"
            n["notice_responses" if synthetic else "declined_records"] += 1
            calls |= _ids(b.get("id") for b in _blocks(m.get("content")) if b.get("type") == "tool_use")
            remove(r)
            if u:
                parents.add(u)
            continue
        if t == "system" and str(r.get("subtype", "")).startswith("model_refusal"):
            n["refusal_records"] += 1
            remove(r)
            if u:
                parents.add(u)
            continue
        if _is_notice(r, parents):
            n["meta_notices"] += 1
            remove(r)
            continue
        if _is_agent_notice(r, agent_rids):
            n["agent_notices"] += 1
            remove(r)
            continue
        if _is_own_notice(r):
            n["own_notices"] += 1
            remove(r)
            continue
        change: dict = {}
        if t == "user":
            bl = _blocks(m.get("content"))
            hit = [b for b in bl if b.get("type") == "tool_result"
                   and isinstance(b.get("tool_use_id"), str) and b["tool_use_id"] in calls] if calls else []
            if hit:
                n["tool_results"] += len(hit)
                n["tool_calls_that_ran"] += sum(1 for b in hit if not b.get("is_error"))
                rest = [b for b in bl if b not in hit]
                if not rest:
                    remove(r)
                    continue
                change["message"] = dict(m, content=rest)
            elif agent_b and any(x in line for x in agent_b) \
                    and any(b.get("type") == "tool_result" for b in bl):
                n["agent_notices_kept"] += 1
        for key in ("parentUuid", "logicalParentUuid"):
            v = r.get(key)
            if isinstance(v, str) and v in gone:
                change[key] = lift(v)
                n["relinked"] += 1
                if change[key] in gone:
                    problems.append(f"{key} of {r.get('uuid')} cannot be re-linked (a cycle)")
            elif isinstance(v, str) and v not in seen:
                ahead.add(v)
        n["kept_records"] += 1
        if out is not None:
            out.write(_kept(line, r, change, new_sid))
    return n, problems


# ---------------------------------------------------------------- the copy, the ledger

def ledger_path() -> str:
    return os.path.join(cc.REPORT_DIR, "excisions.jsonl")


def ledger() -> list[dict]:
    """Every copy written, oldest first. A damaged line -- a write cut short -- costs that
    entry, not the ledger: one bad line used to empty it, and with it retirement."""
    out = []
    try:
        with open(ledger_path(), "rb") as fh:
            for line in fh:
                r = cc._loads(line)
                if isinstance(r, dict):
                    out.append(r)
    except OSError:
        pass
    return out


def copy_entry(sid: str) -> dict | None:
    """The ledger entry that wrote `sid`, when `sid` is a clean copy this tool made."""
    for e in reversed(ledger()):
        if e.get("fork_session") == sid:
            return e
    return None


# A clean copy is what the session was, minus a decline's debris. When the copy declines
# too, the debris was not the cause: the material was. Another copy would carry the same
# material to the same classifier again, so none is made -- that would be retrying until
# something is let through, which this tool does not do.
DECLINED_AGAIN = ("this session is a clean copy, and it declined too, so the decline's debris "
                  "was not the cause. Another copy would carry the same material: start fresh "
                  "with /clear and bring only what the next step needs.")


def _ledger_add(entry: dict) -> None:
    os.makedirs(os.path.dirname(ledger_path()), exist_ok=True)
    line = (json.dumps(entry) + "\n").encode()
    try:                    # after a write cut short, start a fresh line rather than extend it
        with open(ledger_path(), "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                line = b"\n" + line
    except OSError:
        pass                # missing or empty
    fd = os.open(ledger_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


try:
    import fcntl
except ImportError:                      # Windows: fall back to an exclusive-create lock file
    fcntl = None


def _stale(lock: str) -> bool:
    """A lock older than any copy takes, or (POSIX) one whose process is gone."""
    try:
        if time.time() - os.path.getmtime(lock) > STALE_LOCK_S:
            return True
        if os.name == "posix":
            with open(lock) as fh:
                pid = int(fh.read().strip() or 0)
            if pid > 0:
                try:
                    os.kill(pid, 0)          # signal 0 only asks whether it exists
                except ProcessLookupError:
                    return True
                except PermissionError:
                    return False
    except (OSError, ValueError):
        return False
    return False


@contextlib.contextmanager
def _lock(name: str, wait_s: float):
    """One writer per session: the hook and `watch --excise` can both decide to copy the
    same decline, and two copies would each retire the other's. On POSIX this is a kernel
    lock (flock): it is released when its holder exits, killed or not, so no lock is ever
    stale and none has to be broken. The file itself stays, empty, and is reused."""
    d = os.path.join(cc.REPORT_DIR, "locks")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:200] + ".lock")
    deadline = time.monotonic() + max(0.0, wait_s)
    if fcntl is not None:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        yield False
                        return
                    time.sleep(0.05)
            yield True
        finally:
            os.close(fd)                  # closing releases the lock
        return
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if _stale(path):
                with contextlib.suppress(OSError):
                    os.remove(path)
                continue
            if time.monotonic() >= deadline:
                yield False
                return
            time.sleep(0.05)
    try:
        with contextlib.suppress(OSError):
            os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield True
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def busy(sid: str) -> bool:
    """Whether a copy of this session is being written right now (its lock is held)."""
    with _lock(f"excise-{sid}", 0) as held:
        return not held


def _sweep_tmp(d: str) -> None:
    """Temp files of copies killed mid-write -- ours by name, and only once they are old."""
    now = time.time()
    try:
        names = os.listdir(d)
    except OSError:
        return
    for name in names:
        if _TMP_NAME.match(name):
            p = os.path.join(d, name)
            with contextlib.suppress(OSError):
                if now - os.path.getmtime(p) > STALE_TMP_S:
                    os.remove(p)


def _current_copy(sid: str, digest: str, consumed: int, by_decline: bool = False,
                  source: str | None = None) -> dict | None:
    """This session's newest copy, when nobody has resumed it and it was cut for the same
    declines -- and, unless `by_decline`, from the same length of source. Another copy would
    be the same transcript under a new id, and would retire the one already named.

    `by_decline` is for a copy nobody asked for at this moment (the watch): a copy the hook
    just named stays the copy while the session has gained only bookkeeping since -- the
    hook's own records, say. Once a turn has been added to `source`, the copy lacks it, and
    a new one is cut."""
    for e in reversed(ledger()):
        if e.get("source_session") != sid:
            continue
        try:
            same = (e.get("declined") == digest
                    and (e.get("source_bytes") == consumed
                         or by_decline and not _turn_since(source, e.get("source_bytes")))
                    and os.path.getsize(e.get("path") or "") == e.get("bytes"))
        except (OSError, TypeError):
            same = False
        return e if same else None
    return None


def _turn_since(path: str | None, offset) -> bool:
    """Whether the transcript at `path` holds part of a turn past byte `offset`: a message
    or tool result (not a meta notice), or a response that was not declined."""
    if path is None or not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        return True
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            for line in fh:
                if b'"user"' not in line and b'"assistant"' not in line:
                    continue
                r = cc._loads(line)
                if not isinstance(r, dict):
                    continue
                if r.get("type") == "user" and not r.get("isMeta"):
                    return True
                if r.get("type") == "assistant" and _msg(r).get("stop_reason") != "refusal" \
                        and (r.get("requestedModel") or _msg(r).get("model")) != "<synthetic>":
                    return True
    except OSError:
        return True
    return False


def make_clean_copy(path: str, source_sid: str | None = None, dry_run: bool = False,
                    replace_previous: bool = True, wait_s: float = 10.0,
                    reuse: str = "exact") -> dict:
    """Write the excised copy beside the source transcript; return what was done.

    plan()'s decisions, made in two streaming passes -- which requests were declined, then
    each line in order -- so memory stays flat however large the session, and every kept
    line is the source's own bytes. `wait_s` bounds the wait for another writer. `reuse`
    "decline" returns the newest unresumed copy made for the same declines even if the
    source has grown since (see _current_copy); "exact" only when nothing changed.
    """
    agent_rids = agent_declines(path)
    declined, seen_sid, consumed, agent_notice = _survey(path, agent_rids)
    sid = source_sid or seen_sid or os.path.splitext(os.path.basename(path))[0]
    new_sid = str(uuid.uuid4())
    res = {"source_session": sid, "fork_session": new_sid, "problems": [], "written": False,
           "path": os.path.join(os.path.dirname(path), f"{new_sid}.jsonl"),
           "project": cc.project_of(path), "removed": dict.fromkeys(COUNTS, 0), "declines": 0}
    if not declined and not agent_notice:
        return res                          # nothing of a decline's here to remove
    if copy_entry(sid) is not None:
        # Everything of the source's declines was removed from this copy, so whatever is
        # here was declined after it was made.
        res.update(declined_again=True, problems=[DECLINED_AGAIN])
        return res
    if dry_run:
        n, problems = _stream(path, None, sid, new_sid, declined, agent_rids, consumed)
        res.update(removed=n, problems=problems, declines=n["refusal_records"])
        return res
    digest = hashlib.sha256("\n".join(sorted(declined | agent_rids)).encode()).hexdigest()[:16]
    d = os.path.dirname(path)
    with _lock(f"excise-{sid}", wait_s) as held:
        if not held:
            res.update(busy=True, problems=["another copy of this session is being written"])
            return res
        prev = _current_copy(sid, digest, consumed, by_decline=(reuse == "decline"), source=path)
        if prev:
            res.update({k: prev[k] for k in ("fork_session", "path", "removed", "declines", "bytes")
                        if k in prev}, written=True, reused=True)
            return res
        _sweep_tmp(d)
        try:
            if shutil.disk_usage(d).free < consumed + (64 << 20):
                res["problems"] = ["not enough free disk space for a copy"]
                return res
        except OSError:
            pass
        tmp = res["path"] + f".{os.getpid()}.tmp"
        try:
            with open(tmp, "wb", buffering=1 << 20) as fh:
                n, problems = _stream(path, fh, sid, new_sid, declined, agent_rids, consumed)
                if not problems:
                    # Whole on disk before it is named: after a crash or a power cut, a copy
                    # under its final name is never one cut short.
                    fh.flush()
                    os.fsync(fh.fileno())
            res.update(removed=n, problems=problems, declines=n["refusal_records"])
            if problems:
                os.remove(tmp)
                return res
            with contextlib.suppress(OSError):
                os.chmod(tmp, os.stat(path).st_mode & 0o777)
            os.replace(tmp, res["path"])
            _fsync_dir(d)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise
        res["written"], res["bytes"] = True, os.path.getsize(res["path"])
        res["ts"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        res["source_bytes"], res["declined"] = consumed, digest
        if replace_previous:
            res["replaced"] = _retire_previous(sid, keep=new_sid)
        _ledger_add({k: res[k] for k in ("ts", "source_session", "fork_session", "path", "project",
                                         "declines", "removed", "bytes", "source_bytes", "declined")})
    return res


def _fsync_dir(d: str) -> None:
    """Make a rename in `d` durable (POSIX; elsewhere a no-op)."""
    if os.name != "posix":
        return
    with contextlib.suppress(OSError):
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _retire_previous(source_sid: str, keep: str) -> list[str]:
    """Delete earlier clean copies of the same session -- only ones this tool wrote, and
    only while nobody has resumed them; a resumed copy is a session now. Resumed means it
    grew, or refusectomy's guard has seen it open: a copy opened but not yet written to is
    the same size it was written at, and is someone's session all the same."""
    gone = []
    for e in ledger():
        if e.get("source_session") != source_sid or e.get("fork_session") == keep:
            continue
        p = e.get("path") or ""
        try:
            if os.path.getsize(p) != e.get("bytes"):
                continue
            if os.path.exists(cc._guard_path(e["fork_session"])):
                continue
            with open(p, "rb") as fh:
                first = cc._loads(fh.readline())
            if isinstance(first, dict) and first.get("type") == "derived-from" and \
                    (first.get("sessions") or [{}])[0].get("id") == source_sid:
                os.remove(p)
                gone.append(e["fork_session"])
        except (OSError, TypeError, AttributeError, IndexError):
            continue
    return gone


def enabled(flag: bool = False) -> bool:
    """Opt-in: --excise on the hook, REFUSECTOMY_EXCISE=1, or {"excise": true} in config.json."""
    if flag or os.environ.get("REFUSECTOMY_EXCISE", "").lower() in ("1", "true", "yes"):
        return True
    try:
        with open(os.path.join(cc.REPORT_DIR, "config.json")) as fh:
            return bool(json.load(fh).get("excise"))
    except (OSError, ValueError, AttributeError):
        return False


def describe(res: dict) -> str:
    n = res["removed"]
    parts = [f"{n['declined_records']} declined response record(s)", f"{n['notice_responses']} notice response(s)",
             f"{n['meta_notices']} meta notice(s)", f"{n['refusal_records']} refusal record(s)"]
    if n.get("agent_notices"):
        parts.append(f"{n['agent_notices']} declined subagent notice(s)")
    if n.get("own_notices"):
        parts.append(f"{n['own_notices']} of refusectomy's own line(s)")
    if n["tool_results"]:
        parts.append(f"{n['tool_results']} tool result(s) of declined calls")
    s = (f"clean copy {res['fork_session']} -- removed " + ", ".join(parts)
         + f"; kept {n['kept_records']} records, your messages unchanged.")
    if n["tool_calls_that_ran"]:
        s += (f" {n['tool_calls_that_ran']} tool call(s) inside a declined response had already run;"
              f" their effects on disk remain.")
    if n.get("agent_notices_kept"):
        s += (f" {n['agent_notices_kept']} foreground subagent decline(s) stay: each is the result of"
              f" the main model's own tool call, and removing it would orphan the call.")
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="refusectomy excise", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="session id (default: the newest in --cwd)")
    ap.add_argument("--cwd", default=os.getcwd())
    ap.add_argument("--dry-run", action="store_true", help="show what would be removed, write nothing")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    sid = a.session or cc.current_session_id()
    path = cc.session_transcript(sid, a.cwd) if sid else None
    if path is None and not a.session:
        sid, path = cc.newest_session(a.cwd)
    if not path:
        if a.json:
            print(json.dumps({"error": "no such session transcript", "source_session": sid}))
        print("refusectomy excise: no such session transcript", file=sys.stderr)
        return 2
    res = make_clean_copy(path, sid, dry_run=a.dry_run)
    if a.json:
        if res.get("written"):
            res["summary"] = describe(res)
        print(json.dumps(res, indent=2))
    elif res.get("busy"):
        print("refusectomy excise: another copy of this session is being written; try again shortly",
              file=sys.stderr)
        return 1
    elif res["problems"]:
        # Before "no declines": a copy stopped early (no disk space, a decline that may not
        # be copied) has counted nothing, and must not read as a session with nothing in it.
        print("refusectomy excise: no copy written:", file=sys.stderr)
        for p in res["problems"][:10]:
            print("  " + p, file=sys.stderr)
        return 1
    elif not (res["removed"]["declined_requests"] or res["removed"].get("agent_notices")) \
            and not res.get("reused"):
        print(f"session {sid}: no declines -- nothing to excise.")
    else:
        print(describe(res))
        if res.get("reused"):
            print("(nothing new since this copy was written: it is still current)")
        if res.get("written"):
            print(f"resume it:  claude --resume {res['fork_session']}    (or /resume inside Claude Code)")
        else:
            print("(dry run: nothing written)")
    return 0

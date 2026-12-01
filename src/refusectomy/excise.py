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
Kept, byte for byte: your messages (including any that quote the notice), every response
that was not declined, every other tool call and result, attachments, and all the work
material. Nothing is reworded, and nothing is chosen by what a classifier reacts to: the
classifier still sees everything that was actually asked.

The source transcript is never written -- Claude Code may still be appending to it. The
copy gets a new session id, Claude Code's own `derived-from` lineage record (via "fork"),
and a parent chain re-linked around what was removed. `claude --resume <id>` (or /resume)
opens it on your default model, which also releases a refusal-fallback latch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone

from refusectomy import claude_code as cc

NOTICE_MAX = 4000      # a meta notice is a short harness message, not a document quoting one


def _msg(r: dict) -> dict:
    m = r.get("message")
    return m if isinstance(m, dict) else {}


def _blocks(content) -> list:
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _is_notice(r: dict) -> bool:
    if r.get("type") != "user" or not r.get("isMeta"):
        return False
    bl = _blocks(_msg(r).get("content"))
    return (len(bl) == 1 and bl[0].get("type") == "text"
            and cc.REFUSAL_NOTICE in str(bl[0].get("text", ""))
            and len(str(bl[0].get("text", ""))) < NOTICE_MAX)


def plan(records: list[dict]) -> tuple[set, dict, dict]:
    """(indexes to drop, {index: kept content blocks}, counts) -- decides, changes nothing."""
    declined = set()
    for r in records:
        if r.get("type") == "assistant" and _msg(r).get("stop_reason") == "refusal" and r.get("requestId"):
            declined.add(r["requestId"])
        if r.get("type") == "system" and str(r.get("subtype", "")).startswith("model_refusal") \
                and r.get("requestId"):
            declined.add(r["requestId"])
    drop, strip = set(), {}
    n = {"declined_requests": len(declined), "declined_records": 0, "notice_responses": 0,
         "refusal_records": 0, "meta_notices": 0, "tool_results": 0, "tool_calls_that_ran": 0}
    calls = set()
    for i, r in enumerate(records):
        t, m = r.get("type"), _msg(r)
        if t == "assistant" and (r.get("requestId") in declined or m.get("stop_reason") == "refusal"):
            drop.add(i)
            synthetic = (r.get("requestedModel") or m.get("model")) == "<synthetic>"
            n["notice_responses" if synthetic else "declined_records"] += 1
            calls |= {b.get("id") for b in _blocks(m.get("content")) if b.get("type") == "tool_use"}
        elif t == "system" and str(r.get("subtype", "")).startswith("model_refusal"):
            drop.add(i)
            n["refusal_records"] += 1
        elif _is_notice(r):
            drop.add(i)
            n["meta_notices"] += 1
    calls.discard(None)
    for i, r in enumerate(records):
        if r.get("type") != "user" or i in drop:
            continue
        bl = _blocks(_msg(r).get("content"))
        hit = [b for b in bl if b.get("type") == "tool_result" and b.get("tool_use_id") in calls]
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


def excise_records(records: list[dict], source_sid: str, new_sid: str) -> tuple[list[dict], dict]:
    drop, strip, n = plan(records)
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
            if r.get(key) in gone:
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


def verify(source: list[dict], fork: list[dict]) -> list[str]:
    """What must hold of a clean copy; empty when it does. Used by tests and `audit`."""
    problems = []
    ids = {r.get("uuid") for r in fork if r.get("uuid")}
    src_ids = {r.get("uuid") for r in source if r.get("uuid")}
    drop, _strip, _n = plan(source)
    gone = {source[i].get("uuid") for i in drop}
    for r in fork:
        p = r.get("parentUuid")
        if p and p not in ids and (p in gone or p in src_ids):
            problems.append(f"parent of {r.get('uuid')} points at a removed record")
        if r.get("type") == "assistant" and _msg(r).get("stop_reason") == "refusal":
            problems.append(f"declined response {r.get('uuid')} still present")
        if (r.get("type") == "system" and str(r.get("subtype", "")).startswith("model_refusal")) or _is_notice(r):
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
    out = []
    with open(path, errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue                     # a partial last line from a live writer
            if isinstance(r, dict):
                out.append(r)
    return out


def ledger_path() -> str:
    return os.path.join(cc.REPORT_DIR, "excisions.jsonl")


def ledger() -> list[dict]:
    try:
        with open(ledger_path()) as fh:
            return [json.loads(l) for l in fh if l.strip()]
    except (OSError, ValueError):
        return []


def make_clean_copy(path: str, source_sid: str | None = None, dry_run: bool = False,
                    replace_previous: bool = True) -> dict:
    """Write the excised copy beside the source transcript; return what was done."""
    records = _read(path)
    sid = source_sid or next((r.get("sessionId") for r in records if r.get("sessionId")), None) \
        or os.path.splitext(os.path.basename(path))[0]
    new_sid = str(uuid.uuid4())
    fork, n = excise_records(records, sid, new_sid)
    problems = verify(records, fork)
    res = {"source_session": sid, "fork_session": new_sid, "removed": n, "problems": problems,
           "path": os.path.join(os.path.dirname(path), f"{new_sid}.jsonl"),
           "project": cc.project_of(path), "declines": n["refusal_records"]}
    if dry_run or problems or not n["declined_requests"]:
        res["written"] = False
        return res
    tmp = res["path"] + f".{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        for r in fork:
            fh.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")
    try:
        os.chmod(tmp, os.stat(path).st_mode & 0o777)
    except OSError:
        pass
    os.replace(tmp, res["path"])
    res["written"], res["bytes"] = True, os.path.getsize(res["path"])
    res["ts"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if replace_previous:
        res["replaced"] = _retire_previous(sid, keep=new_sid)
    os.makedirs(os.path.dirname(ledger_path()), exist_ok=True)
    with open(ledger_path(), "a") as fh:
        fh.write(json.dumps({k: res[k] for k in ("ts", "source_session", "fork_session", "path",
                                                   "project", "declines", "removed", "bytes")}) + "\n")
    return res


def _retire_previous(source_sid: str, keep: str) -> list[str]:
    """Delete earlier clean copies of the same session -- only ones this tool wrote, and
    only while nobody has resumed them (unchanged size); a resumed copy is a session now."""
    gone = []
    for e in ledger():
        if e.get("source_session") != source_sid or e.get("fork_session") == keep:
            continue
        p = e.get("path") or ""
        try:
            if os.path.getsize(p) != e.get("bytes"):
                continue
            with open(p) as fh:
                first = json.loads(fh.readline())
            if first.get("type") == "derived-from" and \
                    (first.get("sessions") or [{}])[0].get("id") == source_sid:
                os.remove(p)
                gone.append(e["fork_session"])
        except (OSError, ValueError):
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
    if n["tool_results"]:
        parts.append(f"{n['tool_results']} tool result(s) of declined calls")
    s = (f"clean copy {res['fork_session']} -- removed " + ", ".join(parts)
         + f"; kept {n['kept_records']} records, your messages unchanged.")
    if n["tool_calls_that_ran"]:
        s += (f" {n['tool_calls_that_ran']} tool call(s) inside a declined response had already run;"
              f" their effects on disk remain.")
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
        print("refusectomy excise: no such session transcript", file=sys.stderr)
        return 2
    res = make_clean_copy(path, sid, dry_run=a.dry_run)
    if a.json:
        print(json.dumps(res, indent=2))
    elif not res["removed"]["declined_requests"]:
        print(f"session {sid}: no declines -- nothing to excise.")
    elif res["problems"]:
        print("refusectomy excise: the copy failed verification, nothing written:", file=sys.stderr)
        for p in res["problems"][:10]:
            print("  " + p, file=sys.stderr)
        return 1
    else:
        print(describe(res))
        if res.get("written"):
            print(f"resume it:  claude --resume {res['fork_session']}    (or /resume inside Claude Code)")
        else:
            print("(dry run: nothing written)")
    return 0

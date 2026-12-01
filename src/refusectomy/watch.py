"""Live monitor: tail every supported agent's session logs, and the proxy's signal log, and
report each refusal as it is written. Read-only.

It prints identifiers and enums -- agent, project, session, model, category -- never the
text of anything, and the advice the corpus supports: on a first decline, abandon the
session rather than rephrasing in it; when Claude Code's refusal fallback moves a session
onto another model, say so and how to release it. Rates are quoted only when `refusectomy
profile` has measured them on this machine.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone

from refusectomy.agents import Agent, registry

DECLINE = {"refusal", "filtered", "recitation"}


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _when(ts: str) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class Tail:
    """New complete lines of a growing file. A partial last line waits for its newline."""

    def __init__(self, path: str, from_end: bool):
        self.path, self.rem = path, b""
        try:
            self.pos = os.path.getsize(path) if from_end else 0
        except OSError:
            self.pos = 0

    def lines(self) -> list[bytes]:
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return []
        if size < self.pos:                       # truncated or replaced
            self.pos, self.rem = 0, b""
        if size == self.pos:
            return []
        with open(self.path, "rb") as fh:
            fh.seek(self.pos)
            data = fh.read(size - self.pos)
        self.pos += len(data)
        parts = (self.rem + data).split(b"\n")
        self.rem = parts.pop()
        return [p for p in parts if p.strip()]


class Watcher:
    def __init__(self, agents: list[Agent], since_minutes: float = 0, out=print,
                 as_json: bool = False, notify: bool = False, show_tools: bool = False,
                 profile: dict | None = None, excise: bool = False, quiet_s: float = 3.0):
        self.agents, self.out, self.as_json = agents, out, as_json
        self.notify, self.show_tools, self.profile = notify, show_tools, profile or {}
        self.cutoff = time.time() - 60 * since_minutes
        self.since = since_minutes
        self.tails: dict[str, tuple[Agent, Tail]] = {}
        self.seen: set = set()
        self.declines: Counter = Counter()
        self._first_scan = True
        self.excise, self.quiet_s = excise, quiet_s
        self.pending: dict[str, str] = {}         # transcript path -> session, awaiting quiet

    def discover(self) -> None:
        for ag in self.agents:
            for f in ag.files():
                if f in self.tails:
                    continue
                try:
                    recent = os.path.getmtime(f) >= self.cutoff
                except OSError:
                    continue
                # At start-up an existing log is read from its end, unless --since asks
                # for its recent past; a log that appears later is a new session, read whole.
                from_end = self._first_scan and not (self.since and recent)
                self.tails[f] = (ag, Tail(f, from_end))
        self._first_scan = False

    def poll(self) -> int:
        found = []
        for path, (ag, tail) in list(self.tails.items()):
            for raw in tail.lines():
                try:
                    rec = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                try:
                    found.extend((sig, path) for sig in ag.reader(rec, path))
                except Exception:
                    continue                      # one odd record never stops the watch
        # In time order across every log, so a recap reads as one timeline (stable within
        # a log, which keeps a refused turn ahead of its warning record).
        epoch = datetime.min.replace(tzinfo=timezone.utc)
        found.sort(key=lambda sp: _when(sp[0].get("ts", "")) or epoch)
        shown = sum(self.handle(sig, path) for sig, path in found)
        self._excise_pending()
        return shown

    def _excise_pending(self) -> None:
        """Write a clean copy once a declined session's log has been quiet for a moment, so
        the copy never cuts into a turn the harness is still writing."""
        for path, sid in list(self.pending.items()):
            try:
                if time.time() - os.path.getmtime(path) < self.quiet_s:
                    continue
                from refusectomy import excise
                res = excise.make_clean_copy(path, sid)
            except Exception:
                res = None
            del self.pending[path]
            if res and res.get("written") and not self.as_json:
                self.out(f"{'':10}-> clean copy without the decline's debris: /resume {res['fork_session']}")
            elif res and res.get("written"):
                self.out(json.dumps({"kind": "clean_copy", "session": sid, "fork_session": res["fork_session"]}))

    def handle(self, sig: dict, path: str | None = None) -> int:
        if sig.get("kind") == "tool_error" and not self.show_tools:
            return 0
        # The cutoff only trims a --since replay. Lines read past a log's starting offset
        # are new by construction -- and a record can be stamped before it is written
        # (a request that began before the watch did), so filtering live lines by their
        # timestamp would drop exactly those.
        when = _when(sig.get("ts", ""))
        if self.since and when and when.timestamp() < self.cutoff:
            return 0
        sess = (sig.get("agent"), sig.get("session"))
        key = (sess, sig.get("request_id")) if sig.get("request_id") else None
        if key and key in self.seen:
            # The warning record for a refusal already reported: only a fallback is news.
            if sig.get("fallback") and (key, "fallback") not in self.seen:
                self.seen.add((key, "fallback"))
                self._emit(sig, [self._latch(sig)])
                return 1
            return 0
        if key:
            self.seen.add(key)
            if sig.get("fallback"):
                self.seen.add((key, "fallback"))
        advice = []
        if sig.get("kind") in DECLINE:
            self.declines[sess] += 1
            advice = self._advice(sig, self.declines[sess])
            if self.excise and path and sig.get("agent") == "claude-code" \
                    and f"{os.sep}subagents{os.sep}" not in path:
                self.pending[path] = sig.get("session")
        self._emit(sig, advice)
        return 1

    def _latch(self, sig: dict) -> str:
        return (f"-> Claude Code moved this session from {sig.get('model') or '?'} to "
                f"{sig['fallback']} (refusal fallback); it stays there until /clear or /model")

    def _advice(self, sig: dict, n: int) -> list[str]:
        out = [self._latch(sig)] if sig.get("fallback") else []
        ar, ao = self.profile.get("p_after_refuse"), self.profile.get("p_after_ok")
        odds = ""
        if ar and ao and ar[1] and ao[1]:
            odds = f" On this machine the next request declines {100 * ar[0] / ar[1]:.0f}% of the time."
        if n == 1:
            out.append(f"{_ordinal(n)} decline in this session. Abandon it rather than rephrasing:"
                       f" start fresh with only what the next step needs.{odds}")
        else:
            out.append(f"{_ordinal(n)} decline in this session -- a run. Rephrasing in place is"
                       f" what extends it.{odds}")
        return out

    def _emit(self, sig: dict, advice: list[str]) -> None:
        if self.as_json:
            self.out(json.dumps(sig))
            return
        when = _when(sig.get("ts", ""))
        clock = when.astimezone().strftime("%H:%M:%S") if when else "--:--:--"
        where = sig.get("project") or (f"via {sig['client']}" if sig.get("client") else "")
        bits = [clock, f"{sig.get('agent', '?'):<11}", where, str(sig.get("session") or "")[:8],
                str(sig.get("kind", "?")).upper(), sig.get("category") or sig.get("reason") or "",
                sig.get("model") or ""]
        if sig.get("subagent"):
            bits.append("(subagent)")
        if sig.get("request_id"):
            bits.append(str(sig["request_id"]))
        self.out("  ".join(b for b in bits if b))
        for a in advice:
            self.out(f"{'':10}{a}")
        if self.notify and sig.get("kind") in DECLINE:
            from refusectomy.proxy import notify
            notify("refusectomy", f"{sig.get('agent')}: {sig.get('kind')} "
                                  f"{sig.get('category') or sig.get('reason') or ''}".strip())


def main(argv: list[str] | None = None) -> int:
    names = [a.name for a in registry()]
    ap = argparse.ArgumentParser(prog="refusectomy watch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", default=",".join(names), help=f"comma list of {', '.join(names)}")
    ap.add_argument("--since", type=float, default=0, metavar="MINUTES",
                    help="also report what was written in the last MINUTES")
    ap.add_argument("--interval", type=float, default=1.0, metavar="SECONDS")
    ap.add_argument("--once", action="store_true", help="one pass, then exit (with --since: a recap)")
    ap.add_argument("--json", action="store_true", help="one JSON signal per line, no advice")
    ap.add_argument("--notify", action="store_true", help="desktop notification per decline")
    ap.add_argument("--tools", action="store_true", help="also show agents' tool failures")
    ap.add_argument("--excise", action="store_true",
                    help="write a clean copy of each declined Claude Code session (see `refusectomy excise`)")
    a = ap.parse_args(argv)
    wanted = {x.strip() for x in a.agents.split(",") if x.strip()}
    unknown = wanted - set(names)
    if unknown:
        print(f"refusectomy watch: unknown agent(s) {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    agents = [ag for ag in registry() if ag.name in wanted]
    from refusectomy.claude_code import load_profile
    w = Watcher(agents, a.since, as_json=a.json, notify=a.notify, show_tools=a.tools,
                profile=load_profile(), out=lambda s: print(s, flush=True), excise=a.excise,
                quiet_s=0 if a.once else 3.0)
    w.discover()
    if not a.once and not a.json:
        live = [f"{ag.name} ({len([p for p in w.tails if w.tails[p][0] is ag])})" for ag in agents]
        print(f"refusectomy watch: {', '.join(live)} -- Ctrl-C to stop", file=sys.stderr)
    try:
        n = 0
        while True:
            w.poll()
            if a.once:
                return 0
            time.sleep(a.interval)
            n += 1
            if n % 5 == 0:
                w.discover()
    except KeyboardInterrupt:
        return 0

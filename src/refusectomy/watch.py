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
import hashlib
import itertools
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone

from refusectomy.agents import Agent, registry

DECLINE = {"refusal", "filtered", "recitation"}


def _field(v) -> str:
    """A signal's field for display: a short string, or nothing."""
    return v if isinstance(v, str) and len(v) <= 200 else ""


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _when(ts: str) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class Tail:
    """New complete lines of a growing file, read in bounded chunks. A partial last line
    waits for its newline. With `needles`, only lines containing one are returned -- the
    rest are skipped without being copied, let alone parsed -- and a line longer than
    MAX_LINE is dropped rather than buffered whole. One call reads at most BUDGET bytes and
    the next goes on from there, so memory stays bounded however large the file, or the
    burst written to it."""
    CHUNK = 1 << 20
    MAX_LINE = 64 << 20
    BUDGET = 32 << 20

    def __init__(self, path: str, from_end: bool, needles: tuple | None = None):
        self.path, self.needles = path, needles
        self.rem, self.skipping = bytearray(), False
        self.pos, self.ident, self.mtime, self.due = 0, None, 0.0, 0.0
        self.mtime_ns, self.tail = 0, b""
        try:
            st = os.stat(path)
            self.pos = st.st_size if from_end else 0
            self.ident, self.mtime, self.mtime_ns = (st.st_ino, st.st_dev), st.st_mtime, st.st_mtime_ns
            self.tail = self._sum(self.pos)
        except OSError:
            pass

    def _sum(self, off: int) -> bytes:
        """A checksum of the 64 bytes before `off`: what a rewrite in place changes."""
        try:
            with open(self.path, "rb") as fh:
                fh.seek(max(0, off - 64))
                return hashlib.blake2s(fh.read(min(64, off)), digest_size=8).digest()
        except OSError:
            return b""

    def lines(self) -> list[bytes]:
        try:
            st = os.stat(self.path)
        except OSError:
            return []
        self.mtime = st.st_mtime
        ident = (st.st_ino, st.st_dev)
        reset = st.st_size < self.pos or (self.ident is not None and ident != self.ident)
        if not reset and self.pos and st.st_mtime_ns != self.mtime_ns:
            # Rewritten in place under the same name and inode, as long or longer than before:
            # what was read past has changed, so it is all read again.
            reset = self._sum(self.pos) != self.tail
        if reset:
            self.pos, self.rem, self.skipping = 0, bytearray(), False    # truncated or replaced
        self.ident, self.mtime_ns = ident, st.st_mtime_ns
        if st.st_size == self.pos:
            return []
        out: list[bytes] = []
        try:
            fh = open(self.path, "rb")
        except OSError:
            return []
        with fh:
            fh.seek(self.pos)
            left = min(st.st_size - self.pos, self.BUDGET)
            while left > 0:
                data = fh.read(min(self.CHUNK, left))
                if not data:
                    break
                left -= len(data)
                self.pos += len(data)
                self._take(data, out)
        if self.pos < st.st_size:
            self.mtime_ns = -1               # more to read: the next call must not skip it
        self.tail = self._sum(self.pos)
        return out

    def _take(self, data: bytes, out: list) -> None:
        if self.skipping:                         # the rest of an oversized line
            nl = data.find(b"\n")
            if nl < 0:
                return
            data, self.skipping = data[nl + 1:], False
        rem = self.rem
        rem += data
        i = 0
        while True:
            nl = rem.find(b"\n", i)
            if nl < 0:
                break
            if nl > i and (self.needles is None or any(rem.find(n, i, nl) >= 0 for n in self.needles)):
                line = bytes(rem[i:nl])
                if line.strip():
                    out.append(line)
            i = nl + 1
        del rem[:i]
        if len(rem) > self.MAX_LINE:
            rem.clear()
            self.skipping = True


class Watcher:
    HOT_S = 3600.0            # a log written within the hour is checked every poll
    SEEN_MAX = 100_000        # remembered signal keys; the oldest half goes past this

    def __init__(self, agents: list[Agent], since_minutes: float = 0, out=print,
                 as_json: bool = False, notify: bool = False, show_tools: bool = False,
                 profile: dict | None = None, excise: bool = False, quiet_s: float = 3.0,
                 cold_s: float = 5.0):
        self.agents, self.out, self.as_json = agents, out, as_json
        self.notify, self.show_tools, self.profile = notify, show_tools, profile or {}
        self.cutoff = time.time() - 60 * since_minutes
        self.since = since_minutes
        self.tails: dict[str, tuple[Agent, Tail]] = {}
        self.seen: dict = {}                      # an insertion-ordered set, bounded
        self.declines: Counter = Counter()
        self._first_scan = True
        self.excise, self.quiet_s, self.cold_s = excise, quiet_s, cold_s
        self.pending: dict[str, str] = {}         # transcript path -> session, awaiting quiet

    def discover(self) -> None:
        present = set()
        for ag in self.agents:
            for f in ag.files():
                present.add(f)
                if f in self.tails:
                    continue
                try:
                    recent = os.path.getmtime(f) >= self.cutoff
                except OSError:
                    continue
                # At start-up an existing log is read from its end, unless --since asks
                # for its recent past; a log that appears later is a new session, read whole.
                from_end = self._first_scan and not (self.since and recent)
                self.tails[f] = (ag, Tail(f, from_end, ag.needles))
        for f in [f for f in self.tails if f not in present]:
            del self.tails[f]                     # deleted: a retired copy, a removed session
        self._first_scan = False

    def _remember(self, key) -> None:
        self.seen[key] = None
        if len(self.seen) > self.SEEN_MAX:
            for k in list(itertools.islice(self.seen, self.SEEN_MAX // 2)):
                del self.seen[k]

    def poll(self) -> int:
        found = []
        now = time.time()
        for path, (ag, tail) in list(self.tails.items()):
            # A log nobody has written to for an hour is checked every cold_s, not every
            # poll: thousands of old sessions then cost a stat each every few seconds.
            if tail.due > now:
                continue
            raws = tail.lines()
            busy = raws or tail.mtime_ns == -1 or now - tail.mtime < self.HOT_S
            tail.due = 0.0 if busy else now + self.cold_s
            for raw in raws:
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
        shown = 0
        for sig, path in found:
            try:
                shown += self.handle(sig, path)
            except Exception:
                continue                          # one odd signal never stops the watch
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
                res = excise.make_clean_copy(path, sid, wait_s=0, reuse="decline")
            except Exception:
                res = None
            if res and res.get("busy"):
                continue                          # the hook is writing one: look again next poll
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
        session = sig.get("session") if isinstance(sig.get("session"), str) else None
        sess = (sig.get("agent"), session)
        # Keyed by request, not by session: a fork -- Claude Code's own, or a clean copy --
        # repeats its source's history under a new session id, and those are old declines.
        # Nor by agent: Claude Code's transcript and the proxy it talks through see the same
        # request, under the same id.
        rid = sig.get("request_id")
        key = rid if isinstance(rid, str) and rid else None
        if key and key in self.seen:
            # The warning record for a refusal already reported: only a fallback is news.
            if sig.get("fallback") and (key, "fallback") not in self.seen:
                self._remember((key, "fallback"))
                self._emit(sig, [self._latch(sig)])
                return 1
            return 0
        if key:
            self._remember(key)
            if sig.get("fallback"):
                self._remember((key, "fallback"))
        advice = []
        if sig.get("kind") in DECLINE and not session:
            # No session to count in: a proxied client that names none. Run advice across
            # unrelated clients would be wrong.
            advice = [self._latch(sig)] if sig.get("fallback") else []
        elif sig.get("kind") in DECLINE:
            self.declines[sess] += 1
            advice = self._advice(sig, self.declines[sess])
            if self.excise and path and sig.get("agent") == "claude-code" \
                    and f"{os.sep}subagents{os.sep}" not in path:
                self.pending[path] = session
        self._emit(sig, advice)
        return 1

    def _latch(self, sig: dict) -> str:
        return (f"-> Claude Code moved this session from {_field(sig.get('model')) or '?'} to "
                f"{_field(sig.get('fallback')) or '?'} (refusal fallback); it stays there until "
                f"/clear or /model")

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
        if self.notify and sig.get("kind") in DECLINE:
            from refusectomy import desktop
            desktop.notify("refusectomy", f"{_field(sig.get('agent'))}: {_field(sig.get('kind'))} "
                                          f"{_field(sig.get('category') or sig.get('reason'))}".strip())
        if self.as_json:
            self.out(json.dumps(sig))
            return
        when = _when(sig.get("ts", ""))
        clock = when.astimezone().strftime("%H:%M:%S") if when else "--:--:--"
        client = _field(sig.get("client"))
        where = _field(sig.get("project")) or (f"via {client}" if client else "")
        bits = [clock, f"{_field(sig.get('agent')) or '?':<11}", where, _field(sig.get("session"))[:8],
                _field(sig.get("kind")).upper() or "?",
                _field(sig.get("category")) or _field(sig.get("reason")), _field(sig.get("model"))]
        if sig.get("subagent"):
            bits.append("(subagent)")
        bits.append(_field(sig.get("request_id")))
        self.out("  ".join(b for b in bits if b))
        for a in advice:
            self.out(f"{'':10}{a}")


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

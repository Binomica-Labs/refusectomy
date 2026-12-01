"""Is anything in memory poisoned? Two measurements and a surgical fix. Counts and digests only.

EXPLORATORY. The verbatim scan is the same code `audit` runs as an invariant
(`refusectomy.claude_code.memory_files` / `_leak_spans`); this script adds the opening-window
case-control and `--fix`.

1. OPENING WINDOW (--project, default: the project with the most declining sessions).
   What memory was in context during a fresh session's first --window requests, in
   sessions that declined inside that window vs those that did not. Claude Code attaches
   only MEMORY.md -- the index -- at session start (an `instructions` attachment whose
   `files` is [MEMORY.md]); a topic file enters context only when the model reads it, so
   reads are counted per file. Prints file names and counts, never contents.
2. VERBATIM SCAN. Every file that can load into a session as memory or instructions,
   compared span by span (quoted, backticked, whole line) against the corpus's
   refused-message digests. --fix replaces each hit in place with `sha256:<digest>` (<n>c).
   The text never reaches stdout, so whoever runs this -- human or model -- removes the
   line without reading it (identify, don't reproduce).

What it cannot see: material that trips the classifier without ever having been a refused
message. That is the larger class, and only the case-control in (1) speaks to it.

Usage:  python3 analysis/memory_poison.py [--project SLUG] [--window N] [--fix]
"""
import sys, os, argparse, collections, json, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import refusectomy.claude_code as rd

HOME = os.path.expanduser("~")


def opening_window(project: str, window: int) -> None:
    memdir = re.escape(f"/{os.path.basename(rd.TRANSCRIPT_ROOT)}/{project}/memory/")
    rows = []
    for f in rd.transcript_files(None):
        if rd.project_of(f) != project or "/subagents/" in f:
            continue
        reqs, declined, index, reads = set(), False, False, set()
        try:
            fh = open(f, errors="replace")
        except OSError:
            continue
        with fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if not isinstance(r, dict) or r.get("isSidechain"):
                    continue
                if r.get("type") == "system" and str(r.get("subtype", "")).startswith("model_refusal"):
                    # A fallback-rescued decline's own turn is retracted, so its request
                    # is counted from the warning record -- otherwise it would land one
                    # request later than an ordinary decline at the same point.
                    if r.get("requestId"):
                        reqs.add(r["requestId"])
                    declined = len(reqs) <= window
                    break
                if r.get("type") == "assistant" and r.get("requestId"):
                    reqs.add(r["requestId"])
                    if len(reqs) > window:
                        break
                    content = (r.get("message") or {}).get("content") if isinstance(r.get("message"), dict) else None
                    for b in content if isinstance(content, list) else []:
                        if isinstance(b, dict) and b.get("type") == "tool_use":
                            reads |= set(re.findall(memdir + r"([A-Za-z0-9_.-]+\.md)", json.dumps(b.get("input"))))
                a = r.get("attachment")
                if r.get("type") == "attachment" and isinstance(a, dict) and a.get("type") == "instructions":
                    index |= any(isinstance(x, dict) and str(x.get("path") or x.get("filePath") or "").endswith("MEMORY.md")
                                 for x in a.get("files") or [])
        if reqs or declined:
            rows.append((declined, index, reads))
    early, rest = [r for r in rows if r[0]], [r for r in rows if not r[0]]
    print(f"1. OPENING WINDOW  {project}: {len(rows)} sessions, {len(early)} declined within "
          f"{window} requests, {len(rest)} did not")
    if not rows:
        return
    print(f"   {'MEMORY.md index attached':<46}{sum(r[1] for r in early):>4}/{len(early):<4}"
          f"{sum(r[1] for r in rest):>6}/{len(rest)}")
    ce = collections.Counter(p for r in early for p in r[2])
    cr = collections.Counter(p for r in rest for p in r[2])
    for p in sorted(set(ce) | set(cr), key=lambda p: (-(ce[p] + cr[p]), p)):
        print(f"   read {p[:41]:<41}{ce[p]:>4}/{len(early):<4}{cr[p]:>6}/{len(rest)}")
    print(f"   {'(no memory in context at all)':<46}{sum(1 for r in early if not r[1] and not r[2]):>4}/"
          f"{len(early):<4}{sum(1 for r in rest if not r[1] and not r[2]):>6}/{len(rest)}")


def verbatim_scan(events, turnmap, fix: bool) -> None:
    refused = {x for e in events for x in (e.antecedent_sha, e.antecedent_nsha) if x}
    files = rd.memory_files({t.cwd for t in turnmap.values() if t.cwd})
    print(f"\n2. VERBATIM SCAN  {len(files)} files that load into sessions, against "
          f"{len(refused)} refused-message digests")
    total = 0
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                t = fh.read()
        except (OSError, UnicodeDecodeError):
            print(f"   {f.replace(HOME, '~')}: unreadable as UTF-8, skipped")
            continue
        spans = rd._leak_spans(t, refused)
        for a, b, d, n in spans:
            print(f"   {f.replace(HOME, '~')}:{t.count(chr(10), 0, a) + 1}  sha256:{d}  {n}c"
                  + ("  -> replaced" if fix else ""))
        if fix and spans:
            for a, b, d, n in reversed(spans):
                t = t[:a] + f"`sha256:{d}` ({n}c)" + t[b:]
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(t)
        total += len(spans)
    print(f"   verbatim refused messages found: {total}"
          + ("  (re-run with --fix to replace them by digest)" if total and not fix else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--fix", action="store_true", help="replace verbatim refused text with its digest, in place")
    a = ap.parse_args()
    events, turnmap, _ = rd.load_events(None)
    sess_dec = collections.Counter(p for p, _ in {(e.project, e.session) for e in events if not e.sidechain})
    project = a.project or (sess_dec.most_common(1)[0][0] if sess_dec else None)
    if project:
        opening_window(project, a.window)
    else:
        print("1. OPENING WINDOW  no declining project in the corpus")
    verbatim_scan(events, turnmap, a.fix)


if __name__ == "__main__":
    main()

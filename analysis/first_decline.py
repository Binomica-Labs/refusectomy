"""Which model declines less? The first-decline comparison, per project and across a date.

EXPLORATORY wrapper. The measurement itself is `refusectomy.claude_code._first_decline` -- the
same function `profile` prints in CONFOUNDS section 3 and `audit` checks on a synthetic
session -- so there is one definition of it. This adds what `profile` does not: a table
for any project, a split at a moment in time (a change of default model, say), and a
listing of the sessions after it.

Why first declines: Claude Code's refusal fallback retries a
declined request on another model and keeps the session there until /clear or /model,
retracting the declined record, so every turn-level by-model rate compares one model's
pre-decline turns with another's post-decline turns. Before a session's first decline
neither has begun. Still era-confounded: models that ran in different weeks ran on
different work, so overlapping intervals mean "no evidence of a difference", not "equal".

Usage:  python3 analysis/first_decline.py [--project SLUG] [--since ISO8601]
"""
import sys, os, argparse, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import refusectomy.claude_code as rd


def table(rows, title, min_n):
    print(f"\n== {title}")
    print(f"   {'model':<20}{'first declines':>16}{'per 100 req (95% CI)':>24}"
          f"{'sessions':>10}{'declined':>9}{'by req 3':>9}{'top sess':>9}")
    shown = 0
    # The ninth column is how much of a model's requests one session supplies: a rate that
    # is mostly one session is that session's rate, whatever its interval says.
    for m, d, n, lo, hi, ss, sd, ea, top in rows:
        if n < min_n:
            continue
        shown += 1
        ci = f"{100 * d / n:.2f} ({100 * lo:.2f}-{100 * hi:.2f})"
        print(f"   {m[:20]:<20}{f'{d}/{n}':>16}{ci:>24}{ss:>10}{sd:>9}{ea:>9}{100 * top:>8.0f}%")
    if not shown:
        print(f"   (no model with {min_n}+ requests)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", help="project slug, e.g. -home-you-proj (default: most declining sessions)")
    ap.add_argument("--since", help="also tabulate sessions started at/after this ISO time")
    a = ap.parse_args()
    events, turnmap, _ = rd.load_events(None)
    answered = [t for t in turnmap.values() if not t.synthetic and t.stop_reason is not None]
    if not answered and not events:
        print("no transcripts with answered requests under", rd.TRANSCRIPT_ROOT)
        return
    sess_dec = collections.Counter(p for p, _ in {(e.project, e.session) for e in events if not e.sidechain})
    project = a.project or (sess_dec.most_common(1)[0][0] if sess_dec else None)
    table(rd._first_decline(answered, events), "all projects, main loop", 50)
    if project:
        table(rd._first_decline(answered, events, project), project, 50)
    fo = rd._fallback_outcomes(answered, events)
    print(f"\n== refusal fallback: {fo['sessions']} sessions fell back; the retry: {fo['retry']};"
          f" latched rest {fo['latched'][0]}/{fo['latched'][1]} refused, on {fo['latched_models']}")

    if not a.since:
        return
    since = rd._ts(a.since)
    start: dict = {}
    for x in [t for t in answered if not t.sidechain] + [e for e in events if not e.sidechain]:
        start[x.session] = min(start.get(x.session, rd._ts(x.ts)), rd._ts(x.ts))
    late = {s for s, t0 in start.items() if t0 >= since}
    la = [t for t in answered if t.session in late]
    le = [e for e in events if e.session in late]
    table(rd._first_decline(la, le), f"sessions started since {a.since}", 1)
    print(f"\n== sessions started since {a.since}")
    for s in sorted(late, key=lambda s: start[s]):
        v = sorted((t for t in la if t.session == s and not t.sidechain), key=lambda t: rd._ts(t.ts))
        ev = sorted((e for e in le if e.session == s and not e.sidechain), key=lambda e: rd._ts(e.ts))
        proj = v[0].project if v else ev[0].project
        first = ev[0] if ev else None
        pre = [t for t in v if t.stop_reason != "refusal" and (first is None or rd._ts(t.ts) < rd._ts(first.ts))]
        what = ("no decline yet" if first is None else
                f"first decline at request {len(pre) + 1} on {first.original_model or '?'}"
                + (" -> fell back, latched" if first.fallback_attempted else ""))
        print(f"   {start[s]:%Y-%m-%d %H:%M}  {proj[:28]:<28} {s[:8]}  {len(pre):>4} clean requests; {what}")


if __name__ == "__main__":
    main()

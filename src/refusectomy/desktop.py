"""Desktop notifications: best effort, standard library only, never raises.

Apart from the proxy, so the hook -- which notifies only when a refusal has just ended a
turn, the moment it can least afford to be slow -- does not load an HTTP server and TLS to
send one line.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

# osascript hands the text to the script as arguments, so nothing in it is ever parsed as
# AppleScript: quoting it into the script instead (json.dumps, once) turned "é" into a
# literal "é", which AppleScript does not read as an escape.
_APPLESCRIPT = ("on run argv",
                "display notification (item 1 of argv) with title (item 2 of argv)",
                "end run")


def notify(title: str, line: str, wait_s: float = 0) -> None:
    """Show `line` under `title`. `wait_s` waits that long for it to be handed over: a
    hook's process may be cleaned up the moment the hook exits."""
    try:
        if shutil.which("notify-send"):
            argv = ["notify-send", title, line]
        elif sys.platform == "darwin" and shutil.which("osascript"):
            argv = ["osascript", *(a for s in _APPLESCRIPT for a in ("-e", s)), line, title]
        else:
            return
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        if wait_s:
            p.wait(timeout=wait_s)
    except Exception:
        pass

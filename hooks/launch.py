"""Run the refusectomy engine this plugin carries: standard library only, nothing to install.

The plugin's hooks module runs `python3 -I hooks/launch.py <command> ...`. State goes where
the command-line tool keeps it ($REFUSECTOMY_HOME, else the platform's state folder), so the
two share one record. A git checkout that keeps its state in ./reports (as older checkouts
did, and a hook installed from one still does) keeps using it. An installed copy of such a
checkout is not one: Claude Code copies a plugin's folder, ignored files and all, so the
./reports in a copy is a snapshot of the checkout's, already out of date.
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "src"))
reports = os.path.join(root, "reports")
if not os.environ.get("REFUSECTOMY_HOME") and os.path.isdir(reports) \
        and os.path.exists(os.path.join(root, ".git")):
    os.environ["REFUSECTOMY_HOME"] = reports

from refusectomy.cli import main  # noqa: E402

sys.exit(main())

"""Run the refusectomy engine this plugin carries: standard library only, nothing to install.

The plugin's hooks module runs `python3 -I hooks/launch.py <command> ...`. State goes where
the command-line tool keeps it -- $REFUSECTOMY_HOME, else the platform's state folder -- so
the plugin, the command line and any settings hook share one record: a decline is told once,
and one ledger of clean copies serves them all. Nothing is inferred from the folder the
plugin runs from. A `reports/` folder beside it once was taken for the state, which split
that record in two, and an installed copy of a checkout carried a stale snapshot of it.
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "src"))

from refusectomy.cli import main  # noqa: E402

sys.exit(main())

"""Run the refusectomy engine this plugin carries: standard library only, nothing to install.

The plugin's hooks module runs `python3 -I hooks/launch.py <command> ...`. If this folder is
a checkout that still keeps its state in ./reports (where older checkouts kept it, and where a
hook installed from one still writes), that state is used, so the plugin and such a hook keep
one record between them instead of warning twice.
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "src"))
reports = os.path.join(root, "reports")
if not os.environ.get("REFUSECTOMY_HOME") and os.path.isdir(reports):
    os.environ["REFUSECTOMY_HOME"] = reports

from refusectomy.cli import main  # noqa: E402

sys.exit(main())

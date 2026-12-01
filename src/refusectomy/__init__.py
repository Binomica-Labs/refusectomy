"""Refusectomy: find, explain and live-monitor model refusals in CLI coding agents.

Claude Code transcripts get the full forensics (`refusectomy.claude_code`); any agent whose
API base URL you can point at localhost is monitored live through `refusectomy proxy`; and
`refusectomy watch` tails the session logs of the agents it knows. Refused text is identified
by digest, never reproduced.
"""
__version__ = "0.2.0"

"""Adds a reminder only; deliberately does not inspect or persist transcripts."""
import json
import sys

try:
    json.load(sys.stdin)
except Exception:
    pass

print(json.dumps({
    "hookSpecificOutput": {
        "hookEventName": "SessionStart",
        "additionalContext": (
            "Codex AutoHarness is available for explicit, evidence-led skill improvement. "
            "Do not store session transcripts automatically. Stage candidate instructions, "
            "compare them on fixed cases, and promote only through the local evaluation gate."
        )
    }
}))

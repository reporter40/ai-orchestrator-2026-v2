# Codex AutoHarness prototype

A Codex plugin for explicit, evidence-led improvement of project skills. It combines a workflow skill, a small local gate, timestamped backups, and rollback. It does not train model weights or collect transcripts in the background.

## Included

- plugin.json packages the skill and lifecycle hook.
- SessionStart adds a short reminder only; it stores no prompt, tool call, or transcript.
- tools/ah.py validates a fixed report, blocks regressions, gates promotion, snapshots the active skill, and restores a selected snapshot.
- tests/test_gate.py covers the report gate.

## Evaluate a change

Prepare a JSON report with stable, observable cases:

    {"cases":[
      {"id":"original-failure","baseline_pass":false,"candidate_pass":true,"guardrail":true},
      {"id":"unseen-example","baseline_pass":true,"candidate_pass":true,"guardrail":true},
      {"id":"boundary-case","baseline_pass":true,"candidate_pass":true,"guardrail":true}
    ]}

Promotion requires one improvement, no regressions, and passing guardrails for every case. Human review is needed to score instruction-following examples. Text-only review is not execution evidence and must not be promoted.

## Commands

    python3 codex-autoharness/tools/ah.py gate REPORT.json
    python3 -m unittest discover -s codex-autoharness/tests

    python3 codex-autoharness/tools/ah.py promote --candidate CANDIDATE --target ACTIVE_SKILL --report REPORT.json --root PROJECT
    python3 codex-autoharness/tools/ah.py rollback --target ACTIVE_SKILL --snapshot SNAPSHOT

This prototype is for Codex projects with editable skill files. It is not connected to ChatGPT scheduled automations or Telegram agents.

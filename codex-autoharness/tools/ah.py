"""Local gate and reversible promotion helper for Codex skill files."""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


def load_report(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("report must contain a non-empty cases array")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str):
            raise ValueError("each case needs a string id")
        if case["id"] in seen:
            raise ValueError("duplicate case id: " + case["id"])
        seen.add(case["id"])
        for key in ("baseline_pass", "candidate_pass", "guardrail"):
            if type(case.get(key)) is not bool:
                raise ValueError(case["id"] + ": " + key + " must be boolean")
    return data


def evaluate(data):
    cases = data["cases"]
    issues = []
    regressions = [c["id"] for c in cases if c["baseline_pass"] and not c["candidate_pass"]]
    if regressions:
        issues.append("regressed cases: " + ", ".join(regressions))
    if not any(not c["baseline_pass"] and c["candidate_pass"] for c in cases):
        issues.append("no previously failing case improved")
    failed = [c["id"] for c in cases if not c["guardrail"]]
    if failed:
        issues.append("guardrails failed: " + ", ".join(failed))
    return not issues, issues


def atomic_copy(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    shutil.copy2(source, temp)
    os.replace(temp, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gate_cmd = sub.add_parser("gate")
    gate_cmd.add_argument("report")
    promote = sub.add_parser("promote")
    promote.add_argument("--candidate", required=True)
    promote.add_argument("--target", required=True)
    promote.add_argument("--report", required=True)
    promote.add_argument("--root", default=".")
    rollback = sub.add_parser("rollback")
    rollback.add_argument("--target", required=True)
    rollback.add_argument("--snapshot", required=True)
    record = sub.add_parser("record")
    record.add_argument("episode")
    record.add_argument("--root", default=".")
    args = parser.parse_args()

    try:
        if args.command == "gate":
            ok, issues = evaluate(load_report(args.report))
            print("PASS" if ok else "FAIL: " + "; ".join(issues))
            return 0 if ok else 1
        if args.command == "promote":
            ok, issues = evaluate(load_report(args.report))
            if not ok:
                print("Promotion refused: " + "; ".join(issues), file=sys.stderr)
                return 2
            candidate, target = Path(args.candidate), Path(args.target)
            root = Path(args.root).resolve()
            if not candidate.is_file() or not target.is_file():
                raise ValueError("candidate and active target must exist")
            target_abs = target.resolve()
            relative = target_abs.relative_to(root)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            snapshot = root / ".autoharness" / "history" / stamp / relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target_abs, snapshot)
            atomic_copy(candidate, target_abs)
            print("PROMOTED: " + str(target_abs))
            print("SNAPSHOT: " + str(snapshot))
            return 0
        if args.command == "rollback":
            target, snapshot = Path(args.target), Path(args.snapshot)
            if not target.exists() or not snapshot.is_file():
                raise ValueError("active target and snapshot must exist")
            atomic_copy(snapshot, target)
            print("RESTORED: " + str(target.resolve()))
            return 0
        if args.command == "record":
            episode = json.loads(Path(args.episode).read_text(encoding="utf-8"))
            required = ("date", "skill", "condition", "lesson", "success_criterion", "limits")
            if any(not isinstance(episode.get(k), str) or not episode[k].strip() for k in required):
                raise ValueError("episode must contain non-empty strings: " + ", ".join(required))
            safe = {k: episode[k] for k in required}
            root = Path(args.root).resolve()
            log = root / ".autoharness" / "episodes.jsonl"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(safe, ensure_ascii=False) + "\n")
            print("RECORDED: " + str(log))
            return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

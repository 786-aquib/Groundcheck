import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .checker import Checker
from .display import show_case
from .model import MiniLM


def main():
    parser = argparse.ArgumentParser(
        description="Check answer claims against a short English policy."
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--answer", type=Path)
    parser.add_argument(
        "--require", action="append", default=[], help="Required fact (repeatable)"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        if args.demo:
            if args.reference or args.answer or args.require:
                parser.error("--demo takes no input files or required facts")
            cases = json.loads(
                (Path(__file__).resolve().parents[1] / "examples/cases.json").read_text(
                    encoding="utf8"
                )
            )
        elif args.reference and args.answer:
            cases = [
                {
                    "name": "Answer",
                    "reference": args.reference.read_text(encoding="utf8"),
                    "answer": args.answer.read_text(encoding="utf8"),
                    "required": args.require,
                }
            ]
        else:
            parser.error("use --demo or both --reference and --answer")
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    try:
        checker = Checker(MiniLM())
    except Exception as exc:  # noqa: BLE001 - CLI boundary for native runtime errors
        parser.exit(1, f"Cannot load MiniLM. First use requires a download. {exc}\n")
    reports = {}
    passed = 0
    if args.demo and not args.json:
        print(
            "Groundcheck compares each sample LLM response with the original document."
        )
        print("PASS means the checker found the expected verdicts and omissions.")
    for index, case in enumerate(cases, 1):
        report = checker.check(
            case["reference"], case["answer"], tuple(case.get("required", []))
        )
        reports[case["name"]] = asdict(report)
        if not args.json and show_case(case, report, index, len(cases)):
            passed += 1
    if args.demo and not args.json:
        print(f"\n{passed}/{len(cases)} examples matched expectations.")
        if passed != len(cases):
            raise SystemExit(1)
    if args.json:
        print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()

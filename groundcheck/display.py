"""Human-readable reports for examples and user-provided files."""

from textwrap import indent

from .checker import Report, Verdict


def show_case(case: dict, report: Report, index: int, total: int) -> bool | None:
    demo = "expected" in case
    print("\n" + "-" * 60)
    if demo:
        print(f"Example {index}/{total}  |  {case['topic']}")
    print("\nOriginal document")
    print(indent(case["reference"], "  "))
    if case.get("question"):
        print("\nCustomer question")
        print(indent(case["question"], "  "))
    print("\nLLM response")
    print(indent(case["answer"], "  "))

    print("\nClaim checks")
    for number, item in enumerate(report.findings, 1):
        print(f'  {number}. "{item.claim}"')
        print(f"     {item.verdict} — {item.reason}")
        label = "Related text" if item.verdict == Verdict.UNSUPPORTED else "Document"
        for passage in item.evidence:
            print(f'     {label} — "{passage}"')
    if not report.findings:
        print("  No claims found")

    if case.get("required"):
        print("\nRequired facts")
        for fact in case["required"]:
            status = "MISSING" if fact in report.missing else "COVERED"
            print(f"  {status} — {fact}")

    if not demo:
        return None
    expected = case["expected"]
    missing = case.get("missing", [])
    actual = [item.verdict.value for item in report.findings]
    passed = actual == expected and report.missing == missing
    print("\nExpected verdicts in order — " + ", ".join(expected))
    if case.get("required") or missing:
        print("Expected omissions — " + (" ".join(missing) or "None"))
    print("Checker test — " + ("PASS" if passed else "FAIL"))
    return passed

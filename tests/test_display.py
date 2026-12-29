from groundcheck.checker import Finding, Report, Verdict
from groundcheck.display import show_case


def test_demo_explains_failure(capsys):
    case = {
        "topic": "Returns",
        "reference": "No returns.",
        "answer": "Returns accepted.",
        "expected": ["CONTRADICTED"],
    }
    report = Report([Finding(case["answer"], Verdict.SUPPORTED, "Example error")], [])
    assert show_case(case, report, 1, 1) is False
    out = capsys.readouterr().out
    assert (
        out.index(case["reference"])
        < out.index(case["answer"])
        < out.index("Claim checks")
    )
    assert "CONTRADICTED" in out and "Checker test — FAIL" in out


def test_omissions_affect_demo_result(capsys):
    case = {
        "topic": "Returns",
        "reference": "Keep receipts.",
        "required": ["Keep receipts."],
        "answer": "",
        "expected": [],
        "missing": ["Keep receipts."],
    }
    assert show_case(case, Report([], []), 1, 1) is False
    assert show_case(case, Report([], case["missing"]), 1, 1) is True
    assert "MISSING — Keep receipts." in capsys.readouterr().out

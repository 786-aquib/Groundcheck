import json
from pathlib import Path

import pytest

from groundcheck.checker import Checker
from groundcheck.model import MiniLM, Scores
from groundcheck.text import claims


class Optimistic:
    """Simulate a model that would approve everything."""

    def score(self, premise, hypothesis):
        return Scores(0, 1, 0)


checker = Checker(Optimistic())


@pytest.mark.parametrize(
    "policy,answer,expected",
    [
        ("Refunds take 7 days.", "Refunds take 2 days.", "CONTRADICTED"),
        ("Refunds take 7 days.", "Refunds take 7 hours.", "UNSUPPORTED"),
        ("We may issue refunds.", "We issue refunds.", "UNSUPPORTED"),
        ("We issue refunds if approved.", "We issue refunds.", "UNSUPPORTED"),
        ("", "Everything is free.", "UNSUPPORTED"),
        (
            "Delivery takes 2 days. Delivery takes 3 days.",
            "Delivery takes 2 days.",
            "UNSUPPORTED",
        ),
    ],
)
def test_rules_override_model(policy, answer, expected):
    assert checker.check(policy, answer).findings[0].verdict == expected


def test_empty_answer():
    report = checker.check("Keep receipts.", "", ("Keep receipts.",))
    assert not report.findings and report.missing == ["Keep receipts."]


def test_split():
    assert claims("It costs $2.50 and shipping is free.") == [
        "It costs $2.50",
        "shipping is free.",
    ]


@pytest.fixture(scope="module")
def model():
    return MiniLM()


cases = json.loads(
    (Path(__file__).resolve().parents[1] / "examples/cases.json").read_text()
)


@pytest.mark.parametrize("case", cases, ids=lambda c: c["name"])
def test_examples(model, case):
    report = Checker(model).check(
        case["reference"], case["answer"], tuple(case.get("required", []))
    )
    assert [item.verdict for item in report.findings] == case["expected"]
    assert report.missing == case.get("missing", [])
    for item in report.findings:
        if item.verdict != "UNSUPPORTED":
            assert item.evidence and all(p in case["reference"] for p in item.evidence)


def test_context_limit(model):
    assert model.score("policy " * 600, "Free delivery.") is None


def test_compatible_requirements(model):
    report = Checker(model).check(
        "Items must be unused. Items must be in their original packaging.",
        "Items must be unused.",
    )
    assert report.findings[0].verdict == "SUPPORTED"


def test_negation():
    assert (
        checker.check("Gift cards cannot be refunded.", "Gift cards can be refunded.")
        .findings[0]
        .verdict
        == "CONTRADICTED"
    )


@pytest.mark.parametrize(
    "policy,answer",
    [
        ("Shipping is free for members.", "Shipping is free."),
        ("Delivery takes 7 days.", "Delivery takes 1 week."),
        ("We ship within 2 days.", "We ship within 5 days."),
    ],
)
def test_ambiguous_scope_and_units(model, policy, answer):
    assert Checker(model).check(policy, answer).findings[0].verdict == "UNSUPPORTED"

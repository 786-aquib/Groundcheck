from dataclasses import dataclass
from enum import StrEnum

from .model import Inference
from .text import (
    claims,
    comparable,
    normalized,
    opposite_polarity,
    passages,
    quantities,
    quantity_conflict,
    stronger,
    terms,
)


class Verdict(StrEnum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class Finding:
    claim: str
    verdict: Verdict
    reason: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class Report:
    findings: list[Finding]
    missing: list[str]


class Checker:
    def __init__(self, model: Inference):
        self.model = model

    def _pair(self, claim: str, passage: str) -> Finding:
        def result(label, reason):
            return Finding(claim, label, reason, (passage,))

        if normalized(claim) == normalized(passage):
            return result(Verdict.SUPPORTED, "Exact match")
        if opposite_polarity(claim, passage):
            return result(
                Verdict.CONTRADICTED, "Explicit negation reverses the statement"
            )
        expected, actual = quantities(passage), quantities(claim)
        mismatch = bool(actual and actual != expected)
        if mismatch:
            if quantity_conflict(claim, passage):
                return result(
                    Verdict.CONTRADICTED,
                    f"Same wording, different quantity ({expected[0]} vs {actual[0]})",
                )
            return result(Verdict.UNSUPPORTED, "Quantity or unit not verified")
        scores = self.model.score(passage, claim)
        if scores is None:
            return result(Verdict.UNSUPPORTED, "Pair exceeds model context")
        if scores.contradiction >= 0.90 and comparable(claim, passage):
            return result(Verdict.CONTRADICTED, "Model detects a conflict")
        if stronger(claim, passage):
            return result(Verdict.UNSUPPORTED, "Possible missing qualifier")
        if scores.entailment >= 0.90:
            return result(Verdict.SUPPORTED, "Model infers the claim from this passage")
        return result(Verdict.UNSUPPORTED, "Insufficient evidence")

    def _judge(self, claim: str, sources: list[str]) -> Finding:
        # Inspect every passage so a near duplicate cannot hide conflicting evidence.
        ranked = sorted(
            sources, key=lambda s: len(terms(s) & terms(claim)), reverse=True
        )
        results = [self._pair(claim, s) for s in ranked]
        decisive = {
            r.verdict: r for r in reversed(results) if r.verdict != Verdict.UNSUPPORTED
        }
        if len(decisive) > 1:
            return Finding(
                claim,
                Verdict.UNSUPPORTED,
                "Conflicting evidence",
                tuple(r.evidence[0] for r in decisive.values()),
            )
        if decisive:
            return next(iter(decisive.values()))
        if results and terms(claim) & terms(ranked[0]):
            return results[0]
        return Finding(claim, Verdict.UNSUPPORTED, "No relevant evidence found")

    def check(
        self, reference: str, answer: str, required: tuple[str, ...] = ()
    ) -> Report:
        sources = passages(reference)
        findings = [self._judge(c, sources) for c in claims(answer)]
        verified = [r.claim for r in findings if r.verdict == Verdict.SUPPORTED]
        missing = [
            fact
            for fact in required
            if self._judge(fact, verified).verdict != Verdict.SUPPORTED
        ]
        return Report(findings, missing)

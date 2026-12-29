"""Small English policy heuristics, deliberately limited to explicit clauses."""

import re


def passages(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


def claims(text: str) -> list[str]:
    boundary = r",?\s+(?:and|but)\s+(?=(?:[\w'-]+\s+){1,4}(?:is|are|must|can|will|may|has|have|takes?|costs?)\b)"
    return [
        part
        for sentence in passages(text)
        for part in re.split(boundary, sentence, flags=re.IGNORECASE)
    ]


def normalized(text):
    return " ".join(text.lower().split()).rstrip(".!?;")


def terms(text):
    stop = {
        "a",
        "an",
        "the",
        "to",
        "in",
        "of",
        "on",
        "and",
        "or",
        "for",
        "is",
        "are",
        "can",
        "must",
        "may",
        "will",
        "be",
        "not",
        "no",
        "within",
        "you",
        "your",
        "we",
        "it",
    }
    return {
        w.removesuffix("s") for w in re.findall("[a-z]+", text.lower()) if w not in stop
    }


QUANTITY = re.compile(
    r"[$€£]?\d+(?:[.,]\d+)*(?:[-–]\d+)?(?:%|\s+(?:business )?(?:hour|day|week|month|year)s?\b)?"
)


def quantities(text):
    return QUANTITY.findall(normalized(text))


def same_frame(left, right):
    return QUANTITY.sub("#", normalized(left)) == QUANTITY.sub("#", normalized(right))


def stronger(claim, evidence):
    def contains(pattern, text):
        return bool(re.search(r"\b(" + pattern + r")\b", text, re.IGNORECASE))

    return (
        contains("may|might|sometimes|typically|usually", evidence)
        and not contains("may|might|sometimes|typically|usually", claim)
    ) or (
        contains("if|unless|provided that|only when|for|with|on orders", evidence)
        and not contains("if|unless|provided that|only when|for|with|on orders", claim)
    )


def comparable(left: str, right: str) -> bool:
    # A shared subject alone is weak evidence of a contradiction.
    a, b = terms(left), terms(right)
    return bool(a and b) and len(a & b) / max(len(a), len(b)) >= 0.6


def opposite_polarity(left: str, right: str) -> bool:
    def simplify(text):
        text = normalized(text).replace("cannot", "can not")
        return re.sub(r"\bnot +", "", text)

    return normalized(left) != normalized(right) and simplify(left) == simplify(right)


def quantity_conflict(claim: str, passage: str) -> bool:
    """Only compare explicit, like-for-like integer values in the same wording."""
    left, right = quantities(claim), quantities(passage)
    if len(left) != 1 or len(right) != 1 or not same_frame(claim, passage):
        return False
    if re.search(
        r"\b(within|under|over|up to|at least|at most|before|after|more than|less than)\b",
        normalized(passage),
    ):
        return False
    a, *unit_a = left[0].split()
    b, *unit_b = right[0].split()
    return a.isdigit() and b.isdigit() and int(a) != int(b) and unit_a == unit_b

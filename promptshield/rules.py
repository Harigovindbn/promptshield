"""Rule-based detectors: regular expressions plus checksum validation.

Each detector returns Span objects. A pattern match alone is not enough for
numbers: card numbers must pass the Luhn check, Emirates IDs must start with
784 and pass Luhn, Aadhaar numbers must pass the Verhoeff check, MyKad numbers
must contain a real date and a valid state code. This is what keeps order
numbers, invoice numbers and tracking codes from being redacted by mistake.

Only the Python standard library is used, so the same file runs in the
FastAPI gateway and in the browser demo (Pyodide).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date

ENTITY_TYPES = ("PERSON", "EMAIL", "PHONE", "CARD", "NATIONAL_ID", "API_KEY")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    type: str
    source: str  # "rule:<name>" or "ner"

    def text(self, s: str) -> str:
        return s[self.start:self.end]


# ---------------------------------------------------------------- checksums

def luhn_ok(digits: str) -> bool:
    """Luhn (mod 10) check used by payment cards and Emirates IDs."""
    if not digits.isdigit() or len(digits) < 2:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_ok(digits: str) -> bool:
    """Verhoeff check used by India's Aadhaar number."""
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


# Malaysian state / country-of-birth codes that appear in MyKad numbers.
_MYKAD_PB = {f"{n:02d}" for n in range(1, 17)} | {f"{n:02d}" for n in range(21, 60)} \
    | {f"{n:02d}" for n in range(60, 69)} | {"71", "72", "74", "75", "76", "77", "78", "79",
                                            "82", "83", "84", "85", "86", "87", "88", "89",
                                            "90", "91", "92", "93", "98", "99"}


def mykad_ok(yymmdd: str, pb: str) -> bool:
    if pb not in _MYKAD_PB:
        return False
    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:])
    for century in (1900, 2000):
        try:
            date(century + yy, mm, dd)
            return True
        except ValueError:
            continue
    return False


def ssn_ok(area: str, group: str, serial: str) -> bool:
    return not (area in ("000", "666") or area.startswith("9") or group == "00" or serial == "0000")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


# ---------------------------------------------------------------- patterns

# Boundaries: a match must not be glued to other letters/digits.
_NB = r"(?<![\w.+-])"   # not preceded by a word char or email-ish char
_NA = r"(?![\w])"

EMAIL_RE = re.compile(
    r"(?<![\w.+'-])[A-Za-z0-9][A-Za-z0-9._%+'-]{0,63}@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}(?![\w-])"
)

# Card-like: 13-19 digits, optionally grouped by single spaces or dashes.
CARD_RE = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")

EID_RE = re.compile(r"(?<![\w-])784[- ]?\d{4}[- ]?\d{7}[- ]?\d(?![\w-])")
MYKAD_RE = re.compile(r"(?<![\w-])(\d{6})-?(\d{2})-?(\d{4})(?![\w-])")
# not glued to a longer run of digit groups (a 16-digit card written 4-4-4-4)
AADHAAR_RE = re.compile(r"(?<![\w-])(?<!\d )[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![\w-])(?! \d)")
SSN_RE = re.compile(r"(?<![\w-])(\d{3})-(\d{2})-(\d{4})(?![\w-])")

# Phones: must start with + (international) or 0 (national trunk prefix) or "(0".
PHONE_RE = re.compile(
    r"(?<![\w+])(?:\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?|\(0\d{1,3}\)[ .-]?|0)\d{1,4}(?:[ .-]?\d{2,5}){1,4}(?![\w])"
)

NON_PHONE_CONTEXT = re.compile(r"\b(tracking|order|invoice|ref(erence)?|po|awb|serial|sku|batch)\s*(no\.?|number|#|id)?\s*[:#]?\s*$")

API_KEY_PATTERNS = [
    ("openai", re.compile(r"(?<![\w-])sk-(?:proj-|ant-(?:api\d{2}-)?)?[A-Za-z0-9_-]{20,}(?![\w-])")),
    ("aws_access_key", re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")),
    ("github", re.compile(r"(?<![\w])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})(?![\w])")),
    ("slack", re.compile(r"(?<![\w-])xox[baprs]-[A-Za-z0-9-]{10,}(?![\w-])")),
    ("google", re.compile(r"(?<![\w-])AIza[0-9A-Za-z_-]{35}(?![\w-])")),
    ("gitlab", re.compile(r"(?<![\w-])glpat-[A-Za-z0-9_-]{20,}(?![\w-])")),
    ("stripe", re.compile(r"(?<![\w-])(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}(?![\w-])")),
    ("jwt", re.compile(r"(?<![\w-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![\w-])")),
]
# Generic secret after a telling keyword: api_key=..., "token": "...", password: ...
SECRET_KV_RE = re.compile(
    r"(?i)\b(?:api[_ -]?key|secret(?:[_ -]?key)?|access[_ -]?token|auth[_ -]?token|token|password|passwd|bearer)"
    r"\b[\"']?\s*(?:[:=]|is|=>)?\s*[\"']?([A-Za-z0-9_\-./+=]{12,})"
)


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def find_emails(text: str):
    for m in EMAIL_RE.finditer(text):
        yield Span(m.start(), m.end(), "EMAIL", "rule:email")


def find_national_ids(text: str):
    for m in EID_RE.finditer(text):
        d = _digits(m.group())
        if len(d) == 15 and luhn_ok(d):
            yield Span(m.start(), m.end(), "NATIONAL_ID", "rule:emirates_id")
    for m in MYKAD_RE.finditer(text):
        raw = m.group()
        # an undashed 12-digit run is too ambiguous unless the dashes are there
        if "-" not in raw:
            continue
        if mykad_ok(m.group(1), m.group(2)):
            yield Span(m.start(), m.end(), "NATIONAL_ID", "rule:mykad")
    for m in AADHAAR_RE.finditer(text):
        d = _digits(m.group())
        if len(d) == 12 and verhoeff_ok(d):
            yield Span(m.start(), m.end(), "NATIONAL_ID", "rule:aadhaar")
    for m in SSN_RE.finditer(text):
        if ssn_ok(*m.groups()):
            yield Span(m.start(), m.end(), "NATIONAL_ID", "rule:ssn")


def find_cards(text: str):
    for m in CARD_RE.finditer(text):
        raw = m.group()
        # mixed separators ("4111 1111-1111") are not how cards are written
        if " " in raw and "-" in raw:
            continue
        d = _digits(raw)
        if 13 <= len(d) <= 19 and luhn_ok(d) and d[0] in "23456":
            yield Span(m.start(), m.end(), "CARD", "rule:card_luhn")


def find_phones(text: str):
    for m in PHONE_RE.finditer(text):
        raw = m.group().rstrip(" .-")
        d = _digits(raw)
        if not 9 <= len(d) <= 15:
            continue
        # looks like a date or a time range, e.g. 01-02-2024 or 0930-1130
        if re.fullmatch(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}", raw):
            continue
        # an undecorated digit run (no +, no separators) is only a phone at 9-11 digits
        if raw.isdigit() and len(raw) > 11:
            continue
        # preceded by a word that says it is some other kind of number
        before = text[max(0, m.start() - 24):m.start()].lower()
        if NON_PHONE_CONTEXT.search(before):
            continue
        yield Span(m.start(), m.start() + len(raw), "PHONE", "rule:phone")


def find_api_keys(text: str):
    for name, rx in API_KEY_PATTERNS:
        for m in rx.finditer(text):
            yield Span(m.start(), m.end(), "API_KEY", f"rule:{name}")
    for m in SECRET_KV_RE.finditer(text):
        val = m.group(1).rstrip(".,;")
        # must look random: letters and digits mixed, and high entropy
        if (re.search(r"\d", val) and re.search(r"[A-Za-z]", val)
                and shannon_entropy(val) >= 3.0):
            s = m.start(1)
            yield Span(s, s + len(val), "API_KEY", "rule:secret_kv")


RULE_FINDERS = (find_api_keys, find_emails, find_national_ids, find_cards, find_phones)

# When two rule matches overlap, the more specific type wins.
TYPE_PRIORITY = {"API_KEY": 0, "EMAIL": 1, "NATIONAL_ID": 2, "CARD": 3, "PHONE": 4, "PERSON": 5}


def find_rule_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    for finder in RULE_FINDERS:
        spans.extend(finder(text))
    return spans


def resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Keep a non-overlapping set: higher-priority type first, then longer span."""
    ordered = sorted(spans, key=lambda s: (TYPE_PRIORITY[s.type], -(s.end - s.start), s.start))
    kept: list[Span] = []
    for sp in ordered:
        if all(sp.end <= k.start or sp.start >= k.end for k in kept):
            kept.append(sp)
    return sorted(kept, key=lambda s: s.start)

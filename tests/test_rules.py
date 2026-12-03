import pytest

from promptshield.rules import (find_rule_spans, luhn_ok, mykad_ok, resolve_overlaps, shannon_entropy,
                                verhoeff_ok)


def types(text):
    return [(s.type, text[s.start:s.end]) for s in resolve_overlaps(find_rule_spans(text))]


def test_luhn():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")
    assert luhn_ok("378282246310005")      # Amex test number


def test_verhoeff_and_mykad():
    assert verhoeff_ok("2363")              # textbook example 236 + check digit 3
    assert not verhoeff_ok("2364")
    assert mykad_ok("900215", "14")
    assert not mykad_ok("901315", "14")     # month 13
    assert not mykad_ok("900215", "00")     # invalid state code


@pytest.mark.parametrize("text,expected", [
    ("card 4111 1111 1111 1111 please", ("CARD", "4111 1111 1111 1111")),
    ("card 4111-1111-1111-1111.", ("CARD", "4111-1111-1111-1111")),
    ("amex 378282246310005", ("CARD", "378282246310005")),
    ("EID 784-1990-1234567-1", None),       # checked below with a valid one
    ("mail me: a.b+tag@mail.example.ae", ("EMAIL", "a.b+tag@mail.example.ae")),
    ("call +971 50 123 4567 now", ("PHONE", "+971 50 123 4567")),
    ("call 050-123-4567", ("PHONE", "050-123-4567")),
    ("call +60 12-345 6789", ("PHONE", "+60 12-345 6789")),
    ("call +1 (415) 555-0132", ("PHONE", "+1 (415) 555-0132")),
    ("IC 900215-14-5678", ("NATIONAL_ID", "900215-14-5678")),
    ("SSN 123-45-6789", ("NATIONAL_ID", "123-45-6789")),
])
def test_detects(text, expected):
    if expected:
        assert expected in types(text)


def test_emirates_id_checksum():
    from synth import luhn_complete
    eid = luhn_complete("78419901234567")
    formatted = f"{eid[:3]}-{eid[3:7]}-{eid[7:14]}-{eid[14]}"
    assert types(f"ID {formatted}") == [("NATIONAL_ID", formatted)]
    bad = formatted[:-1] + str((int(formatted[-1]) + 1) % 10)
    assert ("NATIONAL_ID", bad) not in types(f"ID {bad}")


@pytest.mark.parametrize("text", [
    "order 4111 1111 1111 1112 shipped",       # fails Luhn
    "commit 9f2c4e1b7a0d3c5e8f1a2b4c6d8e0f1a2b3c4d5e",
    "request 3f2b8c1a-9d4e-4f6a-8b2c-1d3e5f7a9b0c",
    "tracking 012345678901",
    "invoice INV-2026-00412 for AED 12,500.00",
    "meeting on 12/03/2026 at 10:00",
    "version v2.14.3",
])
def test_ignores_lookalikes(text):
    assert types(text) == []


@pytest.mark.parametrize("key", [
    "sk-proj-" + "Ab3" * 16,
    "AKIA" + "ABCD1234EFGH5678",
    "ghp_" + "a1B2" * 9,
    "xoxb-12345678901-123456789012-" + "aB3" * 8,
    "AIza" + "Sy" + "aB3_-" * 6 + "abc",
    "sk_live_" + "aB3" * 8,
])
def test_api_keys(key):
    assert types(f"key is {key} ok") == [("API_KEY", key)]


def test_generic_secret_after_keyword():
    assert types("password: Xk29vLq0Pz8wRt") == [("API_KEY", "Xk29vLq0Pz8wRt")]
    assert types("the token is tomorrow") == []
    assert shannon_entropy("aaaa") == 0


def test_overlap_priority():
    # an email that contains digits must stay one EMAIL, not become a phone
    assert types("write to 0501234567@sms.example.com") == [("EMAIL", "0501234567@sms.example.com")]

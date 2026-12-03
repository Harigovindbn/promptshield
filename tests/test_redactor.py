import pytest

from promptshield import Redactor
from promptshield.redactor import Session

R = Redactor()


def test_mask_and_restore_roundtrip():
    text = "Email Sara Khan at sara.khan@example.com or call +971 50 123 4567."
    res = R.redact(text)
    assert "Sara" not in res.text and "sara.khan" not in res.text and "123 4567" not in res.text
    assert "<PERSON_1>" in res.text and "<EMAIL_1>" in res.text and "<PHONE_1>" in res.text
    assert res.restore(res.text) == text
    assert res.restore("Done: wrote to <PERSON_1> at <EMAIL_1>.") == \
        "Done: wrote to Sara Khan at sara.khan@example.com."


def test_same_value_same_placeholder_across_messages():
    s = Session()
    a = R.redact("Ask Omar Haddad about it.", s)
    b = R.redact("Omar Haddad said yes; also ask Lina Petrova.", s)
    assert "<PERSON_1>" in a.text and b.text.startswith("<PERSON_1> said yes")
    assert "<PERSON_2>" in b.text


def test_unknown_placeholder_left_alone():
    res = R.redact("Hello")
    assert res.restore("see <PERSON_9>") == "see <PERSON_9>"


def test_block_policy():
    res = R.redact("debug: OPENAI_API_KEY=sk-proj-" + "Ab3" * 16)
    assert res.blocked and res.blocked_types == ["API_KEY"]


def test_allow_policy_keeps_value():
    r = Redactor({"EMAIL": "allow"})
    res = r.redact("write to ops@example.com")
    assert res.text == "write to ops@example.com"
    assert res.findings[0].action == "allow"


def test_bad_policy():
    with pytest.raises(ValueError):
        Redactor({"PERSON": "shred"})
    with pytest.raises(ValueError):
        Redactor({"SALARY": "mask"})


def test_fingerprint_is_stable_and_not_the_value():
    f1 = R.fingerprint("sara@example.com")
    assert f1 == R.fingerprint("sara@example.com") and len(f1) == 12
    assert "sara" not in f1


def test_name_tagger_context():
    res = R.redact("Please reply to Dr. Aisha Al Mansoori about the Dubai office.")
    persons = [res.findings[i] for i in range(len(res.findings)) if res.findings[i].type == "PERSON"]
    assert len(persons) == 1
    assert "Dubai" in res.text and "Aisha" not in res.text

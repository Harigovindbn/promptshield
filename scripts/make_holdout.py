"""Held-out test set, written AFTER the rules and the name model were frozen
(see eval/FROZEN.json for the file hashes at freeze time).

It is deliberately different from the dev set:
  * a brand-new pool of names (none appear in training or dev),
  * 30 new templates in styles the system never saw: chat-style lower case,
    multi-line emails with signatures, JSON, CSV, code, markdown tables,
    possessives ("Reem's"), names after "cc:" and at the start of lines,
  * new number formats: 00971 / +971-4 phones, Discover and 2-series
    Mastercard numbers, card numbers without spaces inside text,
  * new kinds of secrets (Anthropic, GitLab, Stripe test, JWT, password=),
  * new look-alikes (ISO timestamps, ISBNs, coordinates, IBAN-free bank refs).

    python scripts/make_holdout.py   -> data/holdout.jsonl
"""
from __future__ import annotations

import json
import random
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from synth import Gen, fill, luhn_complete  # noqa: E402

FIRST = """Zayed Moza Obaid Reem Hamad Alya Majid Shaikha Jassim Maitha Aditya Pooja Sanjay Neha Rohan
Divya Harish Swathi Azlan Nadia Haziq Aisyah Firdaus Izzati Xiaoming Jia Hao Yan Benjamin Charlotte
Patrick Isabella George Amelia Chinedu Amara Kofi Zainab Mateo Valentina Andrei Natalia Dmitri Yara
Omran Salma Ghaith Lina Anwar Rukhsana""".split()
LAST = """Al Ketbi|Al Falasi|Al Suwaidi|Al Dhaheri|Bukhari|Qureshi|Siddiqui|Krishnan|Subramanian|Bhat
|Joshi|Mehta|Rao|Chua|Goh|Teo|Hamzah|Yusof|Razak|Mokhtar|Okafor|Mensah|Adeyemi|Hughes|Clarke|Walsh
|Murphy|Novak|Ivanova|Moreno|Castillo|Haddadin|Khoury|Saab""".replace("\n", "").split("|")
LAST = [x.strip() for x in LAST if x.strip()]

TEMPLATES = [
    "hey can u check why {PERSON}'s refund hasnt gone thru? her number is {PHONE}",
    "Subject: Overdue balance\n\nDear {PERSON},\n\nPlease settle {NEG_AMOUNT} by {NEG_DATE}.\n\nRegards,\n{PERSON2}\n{PHONE}",
    "Turn this JSON into a sentence: {{\"customer\": \"{PERSON}\", \"email\": \"{EMAIL}\", \"card\": \"{CARD}\"}}",
    "Clean this CSV:\nname,phone,id\n{PERSON},{PHONE},{NATIONAL_ID}\n{PERSON2},{PHONE2},{NATIONAL_ID2}",
    "| Name | Email |\n|---|---|\n| {PERSON} | {EMAIL} |\n| {PERSON2} | {EMAIL2} |\nTurn this table into a mailing list.",
    "cc: {PERSON}, {PERSON2}\nCan you rewrite the note below so it sounds less harsh?",
    "{PERSON} asked whether we can push the {PRODUCT} go-live to {NEG_DATE}. Draft a yes-but answer.",
    "Why does this fail?\n```python\nclient = anthropic.Anthropic(api_key=\"{API_KEY}\")\n```",
    "Payment of {NEG_AMOUNT} from card {CARD} was declined at {NEG_TIMESTAMP}. Explain the possible reasons.",
    "Write a short bio for {PERSON}, a data analyst based in {CITY} who previously worked at {ORG}.",
    "I spoke to {PERSON} today, she said to email {EMAIL} for the {ORG} partnership.",
    "Book a table for 4 under the name {PERSON}, contact {PHONE}.",
    "Our .env has STRIPE_KEY={API_KEY}. Is it safe to commit this file?",
    "Summarise the patient's request: {PERSON}, ID {NATIONAL_ID}, wants an appointment after {NEG_DATE}.",
    "Can {PERSON} and {PERSON2} share one login for {PRODUCT}? Answer for our IT policy FAQ.",
    "please translate 'welcome {PERSON}' into french and arabic",
    "Compare ISBN {NEG_ISBN} with the edition {PERSON} recommended.",
    "Location {NEG_COORD} — {PERSON} says the delivery pin is wrong. Write a message to the courier.",
    "The JWT {API_KEY} expired. How do I refresh it in Node?",
    "From: {PERSON} <{EMAIL}>\nTo: support\nMy card {CARD} was charged twice. Please help.",
    "Prepare interview questions for {PERSON}, applying for the QA role. CV ref {NEG_INVOICE}.",
    "Tell {PERSON} that build {NEG_VERSION} passed and the hash is {NEG_SHA}.",
    "Who should own this ticket: {PERSON} (backend) or {PERSON2} (data)? Ticket {NEG_UUID}.",
    "Reminder for {PERSON}: renew Emirates ID {NATIONAL_ID} before {NEG_DATE}.",
    "Rewrite: thanks to {PERSON} for fixing the {ORG} login bug so quickly!!",
    "The GitLab token {API_KEY} is in our CI logs. Write the incident summary.",
    "Format as a contact card: {PERSON}, {PHONE}, {EMAIL}, {CITY}",
    "My Aadhaar is {NATIONAL_ID} and PAN is pending; what documents does {ORG} need?",
    "Hi team, {PERSON} is out today. Calls to {PHONE} go to {PERSON2}.",
    "password={API_KEY} is printed in the logs of {PRODUCT}; how do we mask it?",
]


class HoldoutGen(Gen):
    """Adds formats that did not exist when the rules were written."""

    def phone(self):
        r = self.r
        d = lambda n: "".join(r.choice(string.digits) for _ in range(n))
        if r.random() < 0.5:
            return super().phone()
        fmt = r.randrange(5)
        if fmt == 0:
            return f"00971 {r.choice('2346789')} {d(3)} {d(4)}"
        if fmt == 1:
            return f"+971-{r.choice('24')}-{d(3)}-{d(4)}"
        if fmt == 2:
            return f"+9715{r.choice('0256')}{d(7)}"
        if fmt == 3:
            return f"+60 3-{d(4)} {d(4)}"
        return f"+65 {r.choice('689')}{d(3)} {d(4)}"

    def card(self):
        r = self.r
        if r.random() < 0.5:
            return super().card()
        if r.random() < 0.5:
            body = luhn_complete("6011" + "".join(r.choice(string.digits) for _ in range(11)))
        else:
            body = luhn_complete("22" + str(r.randint(21, 99)) + "".join(r.choice(string.digits) for _ in range(11)))
        return body if r.random() < 0.5 else " ".join(body[i:i + 4] for i in range(0, 16, 4))

    def api_key(self):
        r = self.r
        s = lambda n, a=string.ascii_letters + string.digits: "".join(r.choice(a) for _ in range(n))
        kind = r.randrange(6)
        if kind == 0:
            return "sk-ant-api03-" + s(80, string.ascii_letters + string.digits + "_-")
        if kind == 1:
            return "glpat-" + s(20)
        if kind == 2:
            return "sk_test_" + s(32)
        if kind == 3:
            return "eyJ" + s(30) + ".eyJ" + s(40) + "." + s(43, string.ascii_letters + string.digits + "_-")
        if kind == 4:
            return s(4) + "#" + s(6) + "!" + s(4)   # a typed password with symbols
        return super().api_key()

    def neg(self, kind):
        r = self.r
        d = lambda n: "".join(r.choice(string.digits) for _ in range(n))
        if kind == "NEG_TIMESTAMP":
            return f"2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}T{r.randint(0, 23):02d}:{r.randint(0, 59):02d}:00Z"
        if kind == "NEG_ISBN":
            return f"978-{d(1)}-{d(3)}-{d(5)}-{d(1)}"
        if kind == "NEG_COORD":
            return f"{r.uniform(1, 26):.5f}, {r.uniform(54, 104):.5f}"
        return super().neg(kind)


def main():
    rng = random.Random(9090)
    gen = HoldoutGen(rng, FIRST, LAST)
    rows = []
    for i in range(240):
        t = TEMPLATES[i % len(TEMPLATES)]
        row = fill(t.replace("{{", "\x00").replace("}}", "\x01"), gen)
        row["text"] = row["text"].replace("\x00", "{").replace("\x01", "}")
        row["id"] = f"holdout-{i:04d}"
        rows.append(row)
    out = ROOT / "data" / "holdout.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"holdout: {len(rows)} prompts, {sum(len(r['entities']) for r in rows)} labelled entities")


if __name__ == "__main__":
    main()

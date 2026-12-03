"""Building blocks for synthetic, labelled prompts.

Every value here is fake: names are drawn from lists, numbers are random with
valid (or deliberately invalid) checksums, keys are random strings in the
right format. A prompt is built from a template such as

    "Write a polite reminder to {PERSON} ({EMAIL}) about invoice {NEG_INVOICE}."

Slots in UPPER_CASE that are entity types become labelled spans; slots that
start with NEG_ are look-alikes that must NOT be redacted (they are in the
text but not in the labels).
"""
from __future__ import annotations

import random
import re
import string

from promptshield.rules import luhn_ok, verhoeff_ok

SLOT_RE = re.compile(r"\{([A-Z_0-9]+)\}")


def luhn_complete(prefix_digits: str) -> str:
    for c in "0123456789":
        if luhn_ok(prefix_digits + c):
            return prefix_digits + c
    raise AssertionError


def verhoeff_complete(prefix: str) -> str:
    for c in "0123456789":
        if verhoeff_ok(prefix + c):
            return prefix + c
    raise AssertionError


class Gen:
    def __init__(self, rng: random.Random, first_names, last_names):
        self.r = rng
        self.first = first_names
        self.last = last_names
        self._last_person = None

    # ------------------------------------------------------------ people
    def person(self):
        r = self.r
        f, l = r.choice(self.first), r.choice(self.last)
        style = r.random()
        if style < 0.45:
            name = f"{f} {l}"
        elif style < 0.65:
            name = f
        elif style < 0.75:
            name = f"{f} {r.choice(self.first)} {l}"
        elif style < 0.80:
            name = l if r.random() < 0.5 else f"{f} {l}"
        elif style < 0.87:   # patronymic forms used in Malaysia and the Gulf
            name = f"{f} {r.choice(['bin', 'binti', 'bint'])} {r.choice(self.first)}"
        else:
            name = f"{f} {l}"
        self._last_person = (f, l)
        return name

    def email(self):
        r = self.r
        f, l = self._last_person if (self._last_person and r.random() < 0.6) else (r.choice(self.first), r.choice(self.last))
        f, l = f.lower().replace(" ", ""), l.lower().replace(" ", "").replace("-", "")
        user = r.choice([f"{f}.{l}", f"{f[0]}{l}", f"{f}{r.randint(1, 99)}", f"{f}_{l}", f"{l}.{f[0]}"])
        dom = r.choice(["gmail.com", "outlook.com", "yahoo.com", "company.ae", "emiratesmail.ae", "acme-corp.com",
                        "uni.edu.my", "hotmail.com", "mail.example.org", "finance.gulfholdings.com"])
        return f"{user}@{dom}"

    def phone(self):
        r = self.r
        d = lambda n: "".join(r.choice(string.digits) for _ in range(n))
        fmt = r.randrange(9)
        if fmt == 0:
            return f"+971 5{r.choice('024568')} {d(3)} {d(4)}"
        if fmt == 1:
            return f"05{r.choice('024568')}-{d(3)}-{d(4)}"
        if fmt == 2:
            return f"05{r.choice('024568')}{d(7)}"
        if fmt == 3:
            return f"+60 1{r.choice('0123456789')}-{d(3)} {d(4)}"
        if fmt == 4:
            return f"01{r.choice('2345679')}-{d(7)}"
        if fmt == 5:
            return f"+44 20 {d(4)} {d(4)}"
        if fmt == 6:
            return f"+1 ({r.randint(201, 989)}) {d(3)}-{d(4)}"
        if fmt == 7:
            return f"+91 9{d(4)} {d(5)}"
        return f"(04) {d(3)} {d(4)}"

    # ------------------------------------------------------------ numbers
    def card(self):
        r = self.r
        kind = r.random()
        if kind < 0.45:
            body = luhn_complete("4" + "".join(r.choice(string.digits) for _ in range(14)))
        elif kind < 0.8:
            body = luhn_complete(str(r.randint(51, 55)) + "".join(r.choice(string.digits) for _ in range(13)))
        else:
            body = luhn_complete(r.choice(["34", "37"]) + "".join(r.choice(string.digits) for _ in range(12)))
        sep = r.choice([" ", "-", ""])
        if len(body) == 15:
            return sep.join([body[:4], body[4:10], body[10:]]) if sep else body
        return sep.join(body[i:i + 4] for i in range(0, 16, 4)) if sep else body

    def national_id(self):
        r = self.r
        kind = r.random()
        d = lambda n: "".join(r.choice(string.digits) for _ in range(n))
        if kind < 0.4:   # Emirates ID
            body = luhn_complete("784" + str(r.randint(1960, 2005)) + d(7))
            return f"{body[:3]}-{body[3:7]}-{body[7:14]}-{body[14]}" if r.random() < 0.8 else body
        if kind < 0.7:   # MyKad
            yy, mm, dd = r.randint(60, 99), r.randint(1, 12), r.randint(1, 28)
            pb = r.choice(["01", "02", "05", "07", "08", "10", "14", "12", "13"])
            return f"{yy:02d}{mm:02d}{dd:02d}-{pb}-{d(4)}"
        if kind < 0.85:  # Aadhaar
            body = verhoeff_complete(str(r.randint(2, 9)) + d(10))
            return f"{body[:4]} {body[4:8]} {body[8:]}"
        area = r.randint(1, 665)
        return f"{area:03d}-{r.randint(1, 99):02d}-{r.randint(1, 9999):04d}"

    def api_key(self):
        r = self.r
        s = lambda n, alphabet=string.ascii_letters + string.digits: "".join(r.choice(alphabet) for _ in range(n))
        kind = r.randrange(7)
        if kind == 0:
            return "sk-proj-" + s(48)
        if kind == 1:
            return "sk-" + s(48)
        if kind == 2:
            return "AKIA" + s(16, string.ascii_uppercase + string.digits)
        if kind == 3:
            return "ghp_" + s(36)
        if kind == 4:
            return "xoxb-" + s(11, string.digits) + "-" + s(12, string.digits) + "-" + s(24)
        if kind == 5:
            return "AIza" + s(35, string.ascii_letters + string.digits + "-_")
        return "sk_live_" + s(24)

    # ------------------------------------------------------------ look-alikes
    def neg(self, kind: str):
        r = self.r
        d = lambda n: "".join(r.choice(string.digits) for _ in range(n))
        if kind == "NEG_INVOICE":
            return r.choice([f"INV-{r.randint(2023, 2026)}-{d(5)}", f"PO{d(7)}", f"#{d(6)}"])
        if kind == "NEG_ORDER":      # 16 digits that fail Luhn
            while True:
                x = "4" + d(15)
                if not luhn_ok(x):
                    return " ".join(x[i:i + 4] for i in range(0, 16, 4)) if r.random() < 0.5 else x
        if kind == "NEG_AMOUNT":
            return r.choice([f"AED {r.randint(1, 99)},{d(3)}.{d(2)}", f"RM {r.randint(100, 9999)}",
                             f"USD {r.randint(1, 999)},{d(3)}", f"{r.randint(1, 99)}.{d(1)}%"])
        if kind == "NEG_DATE":
            return r.choice([f"{r.randint(1, 28):02d}/{r.randint(1, 12):02d}/2026", f"2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}",
                             f"{r.randint(1, 28)} {r.choice(['March', 'April', 'June', 'October'])} 2026"])
        if kind == "NEG_SHA":
            return "".join(r.choice("0123456789abcdef") for _ in range(40))
        if kind == "NEG_UUID":
            h = lambda n: "".join(r.choice("0123456789abcdef") for _ in range(n))
            return f"{h(8)}-{h(4)}-{h(4)}-{h(4)}-{h(12)}"
        if kind == "NEG_TRACKING":
            return r.choice([f"1Z{d(16)}", f"TRK{d(10)}", f"{d(12)}"])
        if kind == "NEG_VERSION":
            return r.choice([f"v{r.randint(1, 5)}.{r.randint(0, 20)}.{r.randint(0, 9)}", f"Python 3.{r.randint(8, 13)}", f"build {d(4)}"])
        raise KeyError(kind)


def fill(template: str, gen: Gen, extra: dict | None = None) -> dict:
    """Fill a template; return {"text", "entities": [{start, end, type}]}."""
    extra = extra or {}
    out, ents, pos = [], [], 0
    gen._last_person = None
    length = 0
    for m in SLOT_RE.finditer(template):
        lit = template[pos:m.start()]
        out.append(lit)
        length += len(lit)
        slot = m.group(1)
        base = re.sub(r"\d+$", "", slot)
        if slot in extra:
            val = extra[slot]
            etype = None
        elif base in ("PERSON", "EMAIL", "PHONE", "CARD", "NATIONAL_ID", "API_KEY"):
            val = {"PERSON": gen.person, "EMAIL": gen.email, "PHONE": gen.phone, "CARD": gen.card,
                   "NATIONAL_ID": gen.national_id, "API_KEY": gen.api_key}[base]()
            etype = base
        elif base.startswith("NEG_"):
            val = gen.neg(base)
            etype = None
        elif base.startswith("ORG") or base.startswith("CITY") or base.startswith("PRODUCT"):
            val = extra.get(base) or gen.r.choice(CAPITALISED_NON_NAMES[base.rstrip("0123456789")])
            etype = None
        else:
            raise KeyError(slot)
        if etype:
            ents.append({"start": length, "end": length + len(val), "type": etype})
        out.append(val)
        length += len(val)
        pos = m.end()
    out.append(template[pos:])
    return {"text": "".join(out), "entities": ents}


CAPITALISED_NON_NAMES = {
    "ORG": ["Emirates NBD", "Etisalat", "Maybank", "Petronas", "Dubai Holding", "Microsoft", "Google Cloud",
            "Careem", "Noon", "Talabat", "ADNOC", "Majid Al Futtaim", "Grab", "AirAsia", "Deloitte",
            "Salesforce", "Oracle", "Amazon Web Services", "Jira", "Zendesk"],
    "CITY": ["Dubai", "Abu Dhabi", "Sharjah", "Kuala Lumpur", "Penang", "London", "Riyadh", "Doha",
             "Muscat", "Singapore", "Bangalore", "Kochi", "Al Ain", "Johor Bahru"],
    "PRODUCT": ["Excel", "Power BI", "Tableau", "Salesforce CRM", "SAP S/4HANA", "Windows 11", "iPhone 15",
                "Galaxy S24", "Azure DevOps", "Kubernetes", "PostgreSQL", "Snowflake"],
}

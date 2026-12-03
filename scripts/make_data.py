"""Generate the training set (for the name tagger) and the development set.

    python scripts/make_data.py          -> data/train.jsonl, data/dev.jsonl

The dev set uses a DIFFERENT pool of names from the training set (no name
appears in both) and 12 templates the tagger never saw in training, so dev
scores are not just memorisation. The held-out set is made by a separate
script, written after the rules and the model were frozen.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from synth import Gen, fill  # noqa: E402

FIRST = """Ahmed Fatima Mohammed Aisha Omar Mariam Khalid Noura Rashid Hessa Yousef Layla Saeed Amna Hamdan
Sultan Shamma Abdullah Latifa Faisal Priya Rahul Ananya Arjun Deepa Vikram Sneha Karthik Lakshmi Ravi
Wei Mei Jun Hui Ling Chen Siti Nurul Aziz Farah Hafiz Aminah Ismail Zulkifli Sarah John Emily Michael Olivia
David Hannah James Grace Daniel Sophie Thomas Chloe Lucas Elena Marco Ana Carlos Sofia Ivan Olga Kemal Elif
Tariq Huda Bilal Rania Nikhil Meera Joseph Anjali Suresh Kavya""".split()
LAST = """Al Mansoori|Al Hashimi|Al Nuaimi|Al Mazrouei|Al Shamsi|Khan|Rahman|Haddad|Nasser|Saleh|Nair|Menon|Pillai
|Sharma|Iyer|Reddy|Gupta|Tan|Lim|Wong|Lee|Ng|Abdullah|Ismail|Ibrahim|Hassan|Smith|Johnson|Brown|Taylor
|Wilson|Martin|Garcia|Rossi|Silva|Petrov|Yilmaz|Kaya|O'Connor|Fernandes|D'Souza|Kumar|Varghese|Thomas
|Chandran|Bakr|Yusuf|Osman|Farouk""".replace("\n", "").split("|")
LAST = [x.strip() for x in LAST if x.strip()]

TEMPLATES = [
    # --- seen in training (first 40) ---
    "Write a polite payment reminder to {PERSON} ({EMAIL}) about invoice {NEG_INVOICE} for {NEG_AMOUNT}.",
    "Summarise this complaint from {PERSON}: the card {CARD} was charged twice on {NEG_DATE}. Call back on {PHONE}.",
    "Translate to Arabic: Dear {PERSON}, your Emirates ID {NATIONAL_ID} has been verified.",
    "Our {ORG} integration fails with key {API_KEY}. Can you see why the request returns 401?",
    "Draft an onboarding email for {PERSON}, who joins the {CITY} office on {NEG_DATE}. Manager: {PERSON2}.",
    "Customer {PERSON} (IC {NATIONAL_ID}, phone {PHONE}) wants to close the account. Write the closure letter.",
    "Classify the sentiment of this review by {PERSON}: \"Delivery to {CITY} took two weeks, tracking {NEG_TRACKING}.\"",
    "Rewrite more formally: hi {PERSON}, pls send the {PRODUCT} report to {EMAIL} by {NEG_DATE}",
    "Debug this config: OPENAI_API_KEY={API_KEY} and model gpt-4o, commit {NEG_SHA}.",
    "Extract the action items. Meeting with {PERSON} and {PERSON2} from {ORG} about the {CITY} rollout.",
    "Is order {NEG_ORDER} the same as payment card {CARD}? The customer {PERSON} is confused.",
    "Write a LinkedIn recommendation for {PERSON}, who led our {PRODUCT} migration in {NEG_DATE}.",
    "{PERSON} called from {PHONE} asking about refund {NEG_INVOICE}. Draft a WhatsApp reply.",
    "Explain this error to a beginner. Request id {NEG_UUID}, user {EMAIL}, version {NEG_VERSION}.",
    "Check the KYC form: name {PERSON}, ID {NATIONAL_ID}, mobile {PHONE}, email {EMAIL}.",
    "Make a table of attendees: {PERSON}, {PERSON2}, {PERSON3}. Venue: {ORG} tower, {CITY}.",
    "Refund {NEG_AMOUNT} to the card ending in {CARD}. Customer: {PERSON}.",
    "My manager {PERSON} wants the Q3 numbers. Write a short Slack message.",
    "Generate SQL to find orders above {NEG_AMOUNT} placed after {NEG_DATE} in {CITY}.",
    "Here is a stack trace from {PRODUCT} {NEG_VERSION}; token {API_KEY} was rejected. What changed?",
    "Please proofread: \"Thank you {PERSON} for meeting us in {CITY}. We look forward to working with {ORG}.\"",
    "Summarise the call: {PERSON} from {ORG} asked us to call {PHONE} after {NEG_DATE}.",
    "Mr. {PERSON} disputes transaction {NEG_INVOICE} on card {CARD}. Draft our response.",
    "Create a birthday message for {PERSON} from the {CITY} team.",
    "Compare {PRODUCT} and {PRODUCT2} for a team of 20 analysts in {CITY}.",
    "Draft a visa letter for Dr. {PERSON}, passport holder, national ID {NATIONAL_ID}, travelling to {CITY}.",
    "Our AWS key {API_KEY} may have leaked in build {NEG_VERSION}. What should we rotate first?",
    "Ask {PERSON} at {EMAIL} whether tracking {NEG_TRACKING} has been delivered.",
    "Hi, this is {PERSON} from {ORG}. Can you help me write a cover letter?",
    "Reply to {PERSON}: the {PRODUCT} licence renewal is approved.",
    "Note for {PERSON2}: {PERSON} will cover the {CITY} desk next week.",
    "Send the minutes to {PERSON} and {PERSON2}. Subject: {ORG} quarterly review.",
    "Thanks {PERSON}! Please list three risks of moving to {PRODUCT}.",
    "Customer name: {PERSON}. Order {NEG_INVOICE}. Write an apology for the late delivery to {CITY}.",
    "Explain to {PERSON} why order {NEG_TRACKING} is stuck in customs in {CITY}.",
    "Update the CRM note: spoke with {PERSON} on {PHONE}, follow up with {PERSON2}.",
    "Fix the grammar: me and {PERSON} went to {ORG} for the interview",
    "Client {PERSON} from {CITY} asked for a quote. Reference {NEG_INVOICE}.",
    "Report: {PERSON} approved {NEG_AMOUNT} for the {PRODUCT} upgrade.",
    # --- dev-only templates (never seen by the tagger in training) ---
    "Reply to the ticket from {PERSON} ({PHONE}); they paid {NEG_AMOUNT} with {CARD} but got no receipt.",
    "Write a performance review summary for {PERSON}, reporting to {PERSON2} in {CITY}.",
    "Can you clean up this CSV row? {PERSON},{EMAIL},{PHONE},{CITY}",
    "Hello, I am {PERSON} and my ID number is {NATIONAL_ID}. Please fill in the form for me.",
    "The {ORG} webhook secret is {API_KEY}; write a Python function that verifies the signature.",
    "Forward the contract to {PERSON} and copy {EMAIL}. Reference {NEG_INVOICE}.",
    "Summarise in 3 bullets the escalation by {PERSON} regarding the {PRODUCT} outage on {NEG_DATE}.",
    "Please verify payment from {PERSON}: card {CARD}, amount {NEG_AMOUNT}, ref {NEG_UUID}.",
    "Thank {PERSON} and {PERSON2} for presenting at the {ORG} summit in {CITY}.",
    "Draft an SMS to {PHONE}: your appointment with Dr. {PERSON} is confirmed for {NEG_DATE}.",
    "Translate into Malay: {PERSON}, your MyKad {NATIONAL_ID} renewal is due.",
    "Find the bug: client = Client(api_key=\"{API_KEY}\") fails on {PRODUCT} {NEG_VERSION}.",
]
N_TRAIN_TEMPLATES = 40


def build(n: int, templates: list[str], first: list[str], last: list[str], seed: int, prefix: str):
    rng = random.Random(seed)
    gen = Gen(rng, first, last)
    rows = []
    for i in range(n):
        t = rng.choice(templates)
        row = fill(t, gen)
        row["id"] = f"{prefix}-{i:04d}"
        row["template"] = templates.index(t) if templates is TEMPLATES else None
        rows.append(row)
    return rows


def main():
    rng = random.Random(2026)
    first, last = FIRST[:], LAST[:]
    rng.shuffle(first)
    rng.shuffle(last)
    # Disjoint name pools: 70% of names for training, 30% only in dev.
    cf, cl = int(len(first) * 0.7), int(len(last) * 0.7)
    train = build(1500, TEMPLATES[:N_TRAIN_TEMPLATES], first[:cf], last[:cl], seed=1, prefix="train")
    dev = build(300, TEMPLATES, first[cf:], last[cl:], seed=2, prefix="dev")
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    for name, rows in (("train", train), ("dev", dev)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_ent = sum(len(r["entities"]) for r in rows)
        print(f"{name}: {len(rows)} prompts, {n_ent} labelled entities")


if __name__ == "__main__":
    main()

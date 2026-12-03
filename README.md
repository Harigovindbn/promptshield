# PromptShield

**A gateway that removes names, emails, phone numbers, card numbers, national IDs and API keys from LLM prompts before they leave your company, and puts them back in the answer.**

[![CI](https://github.com/Harigovindbn/promptshield/actions/workflows/ci.yml/badge.svg)](https://github.com/Harigovindbn/promptshield/actions/workflows/ci.yml)

**Live demo (runs entirely in your browser, nothing is uploaded):** https://harigovindbn.github.io/promptshield/

![PromptShield demo: a prompt with a name, email, phone and card number is sent to the LLM with placeholders, and the reply is restored](docs/screenshot.png)

## The problem

Teams want to use ChatGPT-style models for everyday work: drafting customer replies, summarising tickets, debugging code. But those prompts are full of customer names, phone numbers, card numbers and secrets, and sending them to an external API can break privacy law and company policy.

- In Cisco's 2024 Data Privacy Benchmark, **27%** of organisations said they had banned generative AI apps for the time being, **63%** had put limits on what data can be entered, and **48%** admitted entering non-public company information into GenAI tools [1].
- Cyberhaven reports that **39.7%** of AI interactions it observed involved sensitive data (prompt text, copy-paste and file uploads) [2].

Enterprise data-loss-prevention suites can do this, but they are expensive and heavy. A small team needs something it can read, run and test in an afternoon.

## What it does

1. **Detects six kinds of sensitive data** in every message:
   - **Rules with checksums** for numbers: card numbers must pass the Luhn check, Emirates IDs must start with 784 and pass Luhn, Aadhaar numbers must pass the Verhoeff check, Malaysian MyKad numbers must contain a real date and state code, US SSNs must avoid the invalid ranges. This is what stops invoice numbers, order numbers, tracking codes and git hashes from being redacted.
   - **Patterns** for emails, phone numbers (UAE, Malaysia, India, UK, US formats), and API keys (OpenAI, Anthropic, AWS, GitHub, GitLab, Slack, Google, Stripe, JWTs, and `password=`/`token:` style secrets with a randomness check).
   - **A small local name model** for people's names: an averaged-perceptron tagger (pure Python, 1,713 learned features, 70 KB JSON) trained on synthetic prompts. No GPU, no download, no data leaves the machine.
2. **Applies a policy per type:** `mask` (replace with a placeholder), `block` (refuse to send the prompt at all) or `allow`. The default masks everything and blocks API keys.
3. **Uses reversible placeholders:** `Fatima Al Hashimi` becomes `<PERSON_1>` everywhere in the conversation. When the model replies "I have drafted a note to <PERSON_1>", the gateway puts the real name back before your app sees it. The mapping lives only in memory for that request.
4. **Writes an audit log** (JSON Lines) of what was found and what was done: type, position, action, detector and a keyed fingerprint (HMAC-SHA256). **It never stores the value itself**, and a test checks that.
5. **Speaks the OpenAI API:** point your app's base URL at PromptShield instead of the provider. It works with any OpenAI-compatible endpoint (OpenAI, Azure OpenAI, vLLM, Ollama's OpenAI mode).

## How to use it

```bash
git clone https://github.com/Harigovindbn/promptshield && cd promptshield
pip install -e ".[gateway]"          # core has no dependencies; the gateway needs FastAPI

# Try one prompt
python -m promptshield redact "Email Sara Khan at sara.khan@example.com"
# -> Email <PERSON_1> at <EMAIL_1>

# Run the gateway with a built-in fake LLM (no API key needed)
python -m promptshield serve --mock --port 8080

# Or in front of a real provider
python -m promptshield serve --upstream https://api.openai.com --policy policy.example.json --port 8080
```

Then call it exactly like the OpenAI API:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -H "authorization: Bearer $OPENAI_API_KEY" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Write a thank-you note to Omar Al Shamsi (omar.shamsi@company.ae) for the 050-123-4567 callback."}]}'
```

The upstream model receives `Write a thank-you note to <PERSON_1> (<EMAIL_1>) for the <PHONE_1> callback.`; your app receives the reply with the real values restored, plus headers `x-promptshield-redactions: 3` and `x-promptshield-overhead-ms`. A prompt containing a blocked type gets HTTP 422 and is never forwarded.

In Python apps you only change the base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1")
```

| Setting | How | Default |
| --- | --- | --- |
| Upstream | `--upstream` or `PROMPTSHIELD_UPSTREAM` | `https://api.openai.com` |
| Policy | `--policy file.json` or `PROMPTSHIELD_POLICY` | mask all, block `API_KEY` |
| Audit log | `--audit-log` or `PROMPTSHIELD_AUDIT_LOG` | `promptshield-audit.jsonl` |
| Fingerprint key | `PROMPTSHIELD_FINGERPRINT_KEY` | a demo key: **set your own** |

Other endpoints: `POST /v1/redact` (redact text, no upstream call, for testing a policy) and `GET /health`.

## How accurate is it?

All data is synthetic (no real personal data was used). Each prompt is built from a template with labelled slots, so the correct answer is known exactly. Look-alikes that must **not** be redacted are mixed in: invoice and order numbers, 16-digit numbers that fail the card checksum, git hashes, UUIDs, tracking numbers, dates, amounts, ISBNs, timestamps, coordinates.

- **Training set** (1,500 prompts): used only to train the name model.
- **Dev set** (300 prompts, 486 entities): what I developed against. It uses names the model never saw in training and 12 templates it never saw.
- **Held-out set** (240 prompts, 448 entities): written **after** the rules and the model were frozen (file hashes in [`eval/FROZEN.json`](eval/FROZEN.json)), with a new pool of names, 30 new templates in new styles (lower-case chat, emails with signatures, JSON, CSV, markdown tables, code) and new number and key formats. **Run once**; the result is in [`eval/holdout_first_run.json`](eval/holdout_first_run.json) and nothing was tuned afterwards.

A detection counts as correct only if the type and the exact start and end match. **Leak rate** is the share of real entities whose text is still readable after redaction; it is the number a security reviewer cares about (a name redacted as `Reem's` instead of `Reem` is a boundary error, not a leak).

**Overall**

| Set | Prompts | Entities | Precision | Recall | F1 | Leak rate | Added latency (median / p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 300 | 486 | 0.998 | 0.998 | 0.998 | 0.2% (1) | 0.40 ms / 0.79 ms |
| **Held-out (first run)** | 240 | 448 | **0.924** | **0.917** | **0.920** | **4.9% (22)** | **0.63 ms / 1.13 ms** |

**Held-out, per type**

| Type | Support | Precision | Recall | F1 | Leaked |
| --- | ---: | ---: | ---: | ---: | ---: |
| PERSON | 240 | 0.864 | 0.896 | 0.879 | 10 |
| EMAIL | 48 | 1.000 | 1.000 | 1.000 | 0 |
| PHONE | 56 | 1.000 | 0.929 | 0.963 | 4 |
| CARD | 24 | 1.000 | 1.000 | 1.000 | 0 |
| NATIONAL_ID | 40 | 1.000 | 1.000 | 1.000 | 0 |
| API_KEY | 40 | 1.000 | 0.800 | 0.889 | 8 |

Restoring placeholders gave back the exact original prompt in 240/240 held-out prompts. Latency is redaction plus restoration in Python on one CPU core (best of 3 runs per prompt), not counting the network call to the model.

**Known misses on the held-out set (honest list)**

- **Passwords with symbols leaked (8 of 40 secrets).** Values like `xo4H#BILPqw!duWz` contain `#` and `!`, which the generic-secret rule does not accept, and they have no known prefix. Card numbers, IDs and emails, which are checksum- or pattern-based, did not leak at all.
- **Phones written with the `00971` international prefix leaked (4).** The phone rule expects `+971` or a leading `0`; `00971 8 911 1320` was read as ending too early.
- **Names leaked in unfamiliar positions (10 of 240).** A first name alone at the end of a sentence (`go to Patrick.`), inside JSON (`"customer": "Obaid"`), in a markdown table cell, or at the very start of a prompt (`Firdaus asked…`).
- **Boundary errors (15, not leaks):** the possessive was included (`Hamad's`) or a sentence-initial verb was glued on (`Tell George Teo`). The text is still hidden, but the exact-match score counts these as both a miss and a false redaction.
- **Over-redaction (34 false positives, mostly the above):** also `Name` (a table header), `Aadhaar`, and the city names `Muscat` and `Al Ain` in a CSV row. Over-redaction does not leak data but can make the model's answer worse.

The gap between dev (0.998) and held-out (0.920) is the main finding: rules and a small model tuned on one style of text do noticeably worse on new styles. That is why the held-out set exists.

Reproduce every number:

```bash
python scripts/make_data.py && python scripts/make_holdout.py     # rebuilds the datasets byte for byte
python -m promptshield eval data/dev.jsonl
python -m promptshield eval data/holdout.jsonl
python -m pytest -q                                              # includes checks that the stored numbers reproduce
```

## Limitations

- Synthetic data only. Real prompts are messier (typos, mixed languages, Arabic script, long documents). Treat the scores as a lower bound on how much work is left, not as a guarantee.
- Names written in lower case (`pls email ahmed`) or in Arabic or other scripts are not detected. The name model only knows Latin-script names.
- Only six entity types. Addresses, IBANs, passport numbers, dates of birth, medical terms and company secrets in free text are **not** covered.
- `stream=true` is not supported yet, and only `chat/completions` text content is redacted (not files, images or tool-call arguments).
- If the model rewrites a placeholder (`<Person 1>` instead of `<PERSON_1>`) it will not be restored.
- Redaction cannot be perfect. It reduces risk; it does not replace a data-processing agreement with the provider.

## Project layout

```
promptshield/
  rules.py          regex + checksum detectors (Luhn, Verhoeff, MyKad dates), overlap resolution
  ner.py            averaged-perceptron name tagger: features, training, inference
  model/person_tagger.json   trained weights (70 KB)
  redactor.py       policy, placeholders, restore, fingerprints
  audit.py          JSON Lines audit log (no raw values)
  gateway.py        FastAPI gateway + mock LLM
  evaluate.py       precision / recall / leak rate / latency
  __main__.py       CLI: redact, eval, train, serve
scripts/
  synth.py          fake-value generators (valid and invalid checksums), template filling
  make_data.py      training + dev sets
  make_holdout.py   held-out set (written after freezing)
  analyse_holdout.py  splits held-out errors into real leaks vs boundary errors
data/               generated by the scripts above (not committed, see below)
eval/               FROZEN.json, data_sha256.json, dev_results.json, holdout_first_run.json, holdout_analysis.json
tests/              47 pytest tests: rules, redactor, gateway, reproducibility of every number
index.html, web/    browser demo: runs the same Python files under Pyodide
```

**Why the datasets are not in the repository.** The synthetic prompts contain fake API keys in real formats (that is the point: the detector has to find them). GitHub's push protection rightly blocks files that look like they hold a Slack token, so the `.jsonl` files are generated instead of committed. The scripts are seeded and deterministic; `eval/data_sha256.json` stores the SHA-256 of each file, and a test regenerates the data and checks the hashes, so the files you build are exactly the ones that were scored. The tests build the data automatically on first run.

## How this was built

I designed and directed this project and built it with Claude (Anthropic's AI assistant) as a coding partner. Every number above comes from the code and data in this repository and can be reproduced with the tests.

Harigovind B Nair · [LinkedIn](https://www.linkedin.com/in/harigovind-balan-nair-7b99b0373)

## Sources

1. Cisco, "More than 1 in 4 Organizations Banned Use of GenAI Over Privacy and Data Security Risks – New Cisco Study" (2024 Data Privacy Benchmark Study), January 2024. https://newsroom.cisco.com/c/r/newsroom/en/us/a/y2024/m01/organizations-ban-use-of-generative-ai-over-data-privacy-security-cisco-study.html
2. Cyberhaven, blog post on sensitive data in AI tools. https://cyberhaven.com/blog/4-2-of-workers-have-pasted-company-data-into-chatgpt

## License

MIT

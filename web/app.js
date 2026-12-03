// PromptShield browser demo: loads the real Python package into Pyodide and calls it.
const SAMPLES = [
  "Draft a polite reply to Fatima Al Hashimi (fatima.hashimi@company.ae, +971 50 123 4567). " +
  "She was charged twice on card 4111 1111 1111 1111 for order INV-2026-00412 and wants a refund of AED 1,250.00.",
  "Check this KYC form for missing fields:\nName: Rohan Mehta\nEmirates ID: 784-1988-1234567-0\n" +
  "Mobile: 050-987-6543\nEmail: rohan.mehta@gmail.com\nManager: Dr. Aisha Rahman",
  "Why does this return 401?\n\nclient = OpenAI(api_key=\"sk-proj-Xk29vLq0Pz8wRtYb7Nc3Md5Fh1Jg6Ks4Lp2Qw9Er\")\n" +
  "resp = client.chat.completions.create(model=\"gpt-4o\", messages=msgs)  # commit 9f2c4e1b7a0d",
];
const TYPES = ["PERSON", "EMAIL", "PHONE", "CARD", "NATIONAL_ID", "API_KEY"];
const LABELS = {PERSON: "Names", EMAIL: "Emails", PHONE: "Phone numbers", CARD: "Card numbers",
                NATIONAL_ID: "National IDs", API_KEY: "API keys & secrets"};
const DEFAULTS = {PERSON: "mask", EMAIL: "mask", PHONE: "mask", CARD: "mask", NATIONAL_ID: "mask", API_KEY: "block"};
const FILES = ["promptshield/__init__.py", "promptshield/rules.py", "promptshield/ner.py",
               "promptshield/redactor.py", "promptshield/model/person_tagger.json"];

const $ = (id) => document.getElementById(id);
let py = null;

function buildPolicy() {
  const box = $("policy");
  for (const t of TYPES) {
    const row = document.createElement("label");
    row.className = "prow";
    row.innerHTML = `<span>${LABELS[t]}</span>`;
    const sel = document.createElement("select");
    sel.id = "pol-" + t;
    sel.setAttribute("aria-label", LABELS[t] + " policy");
    for (const a of ["mask", "block", "allow"]) {
      const o = document.createElement("option");
      o.value = a; o.textContent = a; if (a === DEFAULTS[t]) o.selected = true;
      sel.appendChild(o);
    }
    row.appendChild(sel);
    box.appendChild(row);
  }
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
}
function highlight(s) {
  return escapeHtml(s).replace(/&lt;(PERSON|EMAIL|PHONE|CARD|NATIONAL_ID|API_KEY)_(\d+)&gt;/g,
    (m, t) => `<mark class="ph ph-${t.toLowerCase()}">${m}</mark>`);
}

async function boot() {
  try {
    py = await loadPyodide({indexURL: "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/"});
    py.FS.mkdirTree("/home/pyodide/promptshield/model");
    for (const f of FILES) {
      const r = await fetch(f);
      if (!r.ok) throw new Error("could not load " + f);
      py.FS.writeFile("/home/pyodide/" + f, await r.text());
    }
    await py.runPythonAsync(`
import sys, json, time
sys.path.insert(0, "/home/pyodide")
from promptshield.redactor import Redactor
from promptshield.ner import PersonTagger
_tagger = PersonTagger.load()
def run(text, policy_json):
    r = Redactor(json.loads(policy_json), tagger=_tagger)
    t0 = time.perf_counter()
    res = r.redact(text)
    reply = "Summary of your request: " + res.text
    restored = res.restore(reply)
    ms = (time.perf_counter() - t0) * 1000
    return json.dumps({"redacted": res.text, "blocked": res.blocked, "blocked_types": res.blocked_types,
        "restored": restored, "ms": ms,
        "findings": [{"type": f.type, "placeholder": f.placeholder, "action": f.action,
                      "source": f.source, "fp": f.fingerprint} for f in res.findings]})
`);
    $("run").disabled = false;
    $("run").textContent = "Redact prompt";
    $("status").textContent = "Engine ready. Everything runs locally in this tab.";
    go();
  } catch (e) {
    $("status").textContent = "Could not start the Python engine in this browser: " + e.message;
    $("run").textContent = "Engine unavailable";
  }
}

function go() {
  if (!py) return;
  const policy = {};
  for (const t of TYPES) policy[t] = $("pol-" + t).value;
  const out = JSON.parse(py.globals.get("run")($("prompt").value, JSON.stringify(policy)));
  const v = $("verdict");
  v.classList.remove("hidden", "ok", "bad");
  if (out.blocked) {
    v.textContent = "Blocked: " + out.blocked_types.join(", ");
    v.classList.add("bad");
    $("redacted").innerHTML = '<span class="blocked">Not sent. The policy blocks prompts containing ' +
      escapeHtml(out.blocked_types.join(", ")) + ".</span>\n\n" + highlight(out.redacted);
    $("restored").textContent = "— (nothing was sent, so there is no reply)";
  } else {
    const n = out.findings.filter((f) => f.action !== "allow").length;
    v.textContent = n ? `Sent with ${n} redaction${n > 1 ? "s" : ""}` : "Sent: nothing to redact";
    v.classList.add("ok");
    $("redacted").innerHTML = highlight(out.redacted);
    $("restored").textContent = out.restored;
  }
  const tb = $("findings").querySelector("tbody");
  tb.innerHTML = out.findings.length ? out.findings.map((f) =>
    `<tr><td>${f.type}</td><td>${f.placeholder ? escapeHtml(f.placeholder) : "—"}</td>` +
    `<td><span class="act act-${f.action}">${f.action}</span></td><td>${f.source}</td><td><code>${f.fp}</code></td></tr>`).join("")
    : '<tr><td colspan="5" class="muted">Nothing detected.</td></tr>';
  $("latency").textContent = `Redact + restore took ${out.ms.toFixed(2)} ms in this browser.`;
}

async function loadScores() {
  const box = $("scores");
  try {
    const [dev, ho, an] = await Promise.all(["eval/dev_results.json", "eval/holdout_first_run.json",
      "eval/holdout_analysis.json"].map((u) => fetch(u).then((r) => r.json())));
    const pct = (x) => (x * 100).toFixed(1) + "%";
    const stat = (label, val, sub) => `<div class="stat"><div class="v">${val}</div><div class="l">${label}</div><div class="s">${sub}</div></div>`;
    box.innerHTML =
      stat("Held-out recall", pct(ho.overall.recall), `${ho.overall.tp} of ${ho.entities} entities, exact span`) +
      stat("Held-out precision", pct(ho.overall.precision), `${ho.overall.fp} false redactions`) +
      stat("Held-out leak rate", pct(ho.leak_rate), `${ho.leaked_entities} entities left readable`) +
      stat("Added latency", ho.latency_ms.median.toFixed(2) + " ms", `median per prompt, p95 ${ho.latency_ms.p95.toFixed(2)} ms`) +
      `<p class="muted small full">Dev set (used while building): precision ${pct(dev.overall.precision)}, recall ${pct(dev.overall.recall)}, leak rate ${pct(dev.leak_rate)}. ` +
      `Held-out leaks by type: ${Object.entries(an.leaks_by_type).filter(([, n]) => n).map(([t, n]) => `${t} ${n}`).join(", ")}. See the README for the known misses.</p>`;
  } catch (e) {
    box.innerHTML = '<p class="muted">Scores could not be loaded.</p>';
  }
}

buildPolicy();
$("prompt").value = SAMPLES[0];
document.querySelectorAll("[data-sample]").forEach((b) => b.addEventListener("click", () => {
  $("prompt").value = SAMPLES[+b.dataset.sample]; go();
}));
$("run").addEventListener("click", go);
document.querySelectorAll(".policy select").forEach((s) => s.addEventListener("change", go));
loadScores();
boot();

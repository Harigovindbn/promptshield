"""A small, local person-name tagger (named-entity recognition for PERSON).

The model is an averaged perceptron: for every word it looks at simple
features (the word itself, its capitalisation, its ending, the words around
it, the tag given to the previous word) and adds up learned weights to decide
between three tags:

    B-PER  first word of a person's name
    I-PER  a following word of the same name
    O      not part of a name

It is trained on synthetic prompts (scripts/make_data.py) and saved as a JSON
file of weights (~1 MB), so it needs no GPU, no internet and no third-party
libraries. That also lets the browser demo run it under Pyodide.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .rules import Span

TAGS = ("O", "B-PER", "I-PER")
TOKEN_RE = re.compile(r"[A-Za-zÀ-ɏ]+(?:['’-][A-Za-zÀ-ɏ]+)*|\d+|\S")
MODEL_PATH = Path(__file__).with_name("model") / "person_tagger.json"

TITLES = {"mr", "mrs", "ms", "miss", "dr", "prof", "sir", "madam", "eng", "sheikh", "sheikha"}
# Lower-case name particles that sit inside names: "Abdullah bin Ahmad", "Ludwig van Beethoven".
PARTICLES = {"bin", "binti", "bint", "al", "el", "van", "von", "de", "da", "di", "del", "la", "le", "ibn", "a/l", "a/p"}


# Frequent English words that start sentences or appear capitalised in prompts
# but are not names. A one-word PERSON prediction on one of these is dropped.
COMMON_WORDS = set("""
a about above according account action add after again against all also am an and any are as ask at
attach be because been before being below best between both but by call can cancel cc check classify
clean client code compare confirm contact could create customer dear debug delivery describe did do
does draft during each email error explain extract fill find fix for forward from generate get give
good hello help her here hey hi him his how i if in invoice is it its just kind let list make manager
me meeting message my need new no not note now of on once only or order other our out over payment
please proofread provide re reference refund regards reply report request review rewrite run say
see send should show sign so some subject summarise summarize team thank thanks that the their them
then there these they this those ticket to today translate update urgent us use user verify was we
what when where which who why will with would write yes you your
arabic english malay hindi tamil urdu french spanish german chinese mandarin japanese
python java javascript excel sql
authorization bearer content type header body json api key token password secret http https
monday tuesday wednesday thursday friday saturday sunday january february march april may june
july august september october november december
""".split())


def tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def _shape(w: str) -> str:
    s = re.sub(r"[A-Z]", "X", w)
    s = re.sub(r"[a-z]", "x", s)
    s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def features(words: list[str], i: int, prev_tag: str, prev2_tag: str) -> list[str]:
    w = words[i]
    lw = w.lower()
    prev = words[i - 1] if i > 0 else "<S>"
    prev2 = words[i - 2] if i > 1 else "<S>"
    nxt = words[i + 1] if i + 1 < len(words) else "</S>"
    nxt2 = words[i + 2] if i + 2 < len(words) else "</S>"
    sent_start = i == 0 or prev in {".", "!", "?", "\n", ":", '"'}
    f = [
        "bias",
        "w=" + lw,
        "suf3=" + lw[-3:],
        "suf2=" + lw[-2:],
        "pre3=" + lw[:3],
        "shape=" + _shape(w),
        "title=" + str(w[:1].isupper() and w[1:].islower()),
        "upper=" + str(w.isupper() and len(w) > 1),
        "len=" + str(min(len(w), 10)),
        "sent_start=" + str(sent_start),
        "p1=" + prev.lower(),
        "p2=" + prev2.lower(),
        "n1=" + nxt.lower(),
        "n2=" + nxt2.lower(),
        "p1title=" + str(prev[:1].isupper()),
        "n1title=" + str(nxt[:1].isupper()),
        "p1istitle=" + str(prev.lower().rstrip(".") in TITLES),
        "particle=" + str(lw in PARTICLES),
        "t-1=" + prev_tag,
        "t-2,t-1=" + prev2_tag + "," + prev_tag,
        "t-1,w=" + prev_tag + "," + lw,
        "t-1,title=" + prev_tag + "," + str(w[:1].isupper()),
        "p1,w=" + prev.lower() + "," + lw,
        "w,n1=" + lw + "," + nxt.lower(),
    ]
    return f


_WORD_FEATS = ("w=", "suf3=", "suf2=", "pre3=", "t-1,w=", "p1,w=", "w,n1=")


class PersonTagger:
    def __init__(self, weights: dict[str, dict[str, float]] | None = None):
        self.weights = weights or {}

    # ------------------------------------------------------------ inference
    def _score(self, feats: list[str]) -> dict[str, float]:
        scores = dict.fromkeys(TAGS, 0.0)
        for f in feats:
            wts = self.weights.get(f)
            if wts:
                for tag, v in wts.items():
                    scores[tag] += v
        return scores

    def _legal(self, tag: str, prev_tag: str) -> bool:
        return not (tag == "I-PER" and prev_tag == "O")

    def predict_tags(self, words: list[str]) -> list[str]:
        tags: list[str] = []
        p1, p2 = "<S>", "<S>"
        for i in range(len(words)):
            sc = self._score(features(words, i, p1, p2))
            best = max((t for t in TAGS if self._legal(t, p1)), key=lambda t: sc[t])
            if not re.match(r"[A-Za-zÀ-ɏ]", words[i]):
                best = "O"
            tags.append(best)
            p2, p1 = p1, best
        return tags

    def find_spans(self, text: str) -> list[Span]:
        toks = tokenize(text)
        words = [t[0] for t in toks]
        tags = self.predict_tags(words)
        spans, cur = [], None
        for (w, s, e), tag in zip(toks, tags):
            if tag == "B-PER":
                if cur:
                    spans.append(cur)
                cur = [s, e]
            elif tag == "I-PER" and cur:
                cur[1] = e
            else:
                if cur:
                    spans.append(cur)
                cur = None
        if cur:
            spans.append(cur)
        out = []
        for s, e in spans:
            # trim common words off either edge ("Email Sara Khan" -> "Sara Khan")
            parts = [(m.start() + s, m.end() + s) for m in re.finditer(r"\S+", text[s:e])]
            while parts and text[parts[0][0]:parts[0][1]].lower() in COMMON_WORDS:
                parts.pop(0)
            while parts and text[parts[-1][0]:parts[-1][1]].lower() in COMMON_WORDS:
                parts.pop()
            if parts:
                out.append(Span(parts[0][0], parts[-1][1], "PERSON", "ner"))
        return out

    # ------------------------------------------------------------ training
    @classmethod
    def train(cls, examples: list[tuple[list[str], list[str]]], epochs: int = 8, seed: int = 7,
              word_dropout: float = 0.35):
        """Averaged perceptron training (Collins 2002), greedy left-to-right."""
        w: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        totals: dict[tuple[str, str], float] = defaultdict(float)
        stamps: dict[tuple[str, str], int] = defaultdict(int)
        step = 0
        model = cls()
        model.weights = w
        rng = random.Random(seed)
        data = list(examples)

        def update(feat: str, tag: str, delta: float):
            key = (feat, tag)
            totals[key] += (step - stamps[key]) * w[feat][tag]
            stamps[key] = step
            w[feat][tag] += delta

        for _ in range(epochs):
            rng.shuffle(data)
            for words, gold in data:
                p1, p2 = "<S>", "<S>"
                for i in range(len(words)):
                    step += 1
                    feats = features(words, i, p1, p2)
                    # Word dropout: for name tokens, sometimes hide the word itself so the
                    # model has to learn from context and shape instead of memorising names.
                    if gold[i] != "O" and rng.random() < word_dropout:
                        feats = [f for f in feats if not f.startswith(_WORD_FEATS)]
                    sc = model._score(feats)
                    guess = max(TAGS, key=lambda t: sc[t])
                    if guess != gold[i]:
                        for f in feats:
                            update(f, gold[i], 1.0)
                            update(f, guess, -1.0)
                    p2, p1 = p1, gold[i]   # teacher forcing on the previous tag
        avg: dict[str, dict[str, float]] = {}
        for feat, tw in w.items():
            for tag, val in tw.items():
                key = (feat, tag)
                total = totals[key] + (step - stamps[key]) * val
                a = round(total / step, 3)
                if a:
                    avg.setdefault(feat, {})[tag] = a
        return cls(avg)

    def save(self, path: Path = MODEL_PATH):
        path.write_text(json.dumps(self.weights, separators=(",", ":"), sort_keys=True))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "PersonTagger":
        return cls(json.loads(Path(path).read_text()))


def spans_to_bio(text: str, person_spans: list[tuple[int, int]]) -> tuple[list[str], list[str]]:
    toks = tokenize(text)
    words, tags = [], []
    for w, s, e in toks:
        tag = "O"
        for ps, pe in person_spans:
            if s >= ps and e <= pe:
                tag = "B-PER" if s == ps else "I-PER"
                break
        words.append(w)
        tags.append(tag)
    return words, tags

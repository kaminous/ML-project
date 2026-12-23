"""Light-weight text helpers shared by all agents and metrics (no heavy dependencies)."""
import re

STOPWORDS = set("""a an the of in on at to for and or but is are was were be been being by with as from that this
these those it its has have had will would can could should may might said says say also not no nor so than then
there their they them he she his her we our you your i about into over after before during between against more
most other some such only own same too very just""".split())
STARTERS = STOPWORDS | {"however", "meanwhile", "according", "earlier", "later", "several", "many", "while",
                        "although", "since", "when", "if", "officials", "police"}
HONORIFICS = {"mr", "mrs", "ms", "dr", "shri", "smt", "prof", "sri", "shrimati"}
_CONNECT = {"of", "the", "de", "for"}
_NUM_WORD = {"thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "million": 1e6, "crore": 1e7,
             "crores": 1e7, "billion": 1e9}
_NUM_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(thousand|lakhs?|million|crores?|billion|%|per\s?cent))?", re.I)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text):
    return [t for t in tokens(text) if t not in STOPWORDS]


def get_numbers(text):
    """Numbers as floats; 'lakh'/'crore'/'million' etc. are expanded so '2 lakh' == '200,000'."""
    out = set()
    for m in _NUM_RE.finditer(text):
        v = float(m.group(1).replace(",", ""))
        suf = (m.group(2) or "").lower()
        if suf in _NUM_WORD:
            v *= _NUM_WORD[suf]
        out.add(round(v, 4))
    return out


def extract_entities(text):
    """Heuristic named-entity spans (runs of capitalised tokens). Works offline; spaCy not required."""
    toks = re.findall(r"[A-Za-z][A-Za-z\-’']*|\d[\d,\.]*|[^\sA-Za-z\d]", text)
    ents, cur, start = [], [], 0

    def flush():
        nonlocal cur
        while cur and start == 0 and cur[0].lower() in STARTERS:
            cur = cur[1:]
        if cur:
            ents.append(" ".join(cur))
        cur = []

    for i, t in enumerate(toks):
        if t[0].isalpha() and t[0].isupper():
            if not cur:
                start = i
            cur.append(t)
        elif (t.lower() in _CONNECT and cur and i + 1 < len(toks)
              and toks[i + 1][0].isalpha() and toks[i + 1][0].isupper()):
            cur.append(t)
        else:
            flush()
    flush()
    return ents


def normalize_entity(e):
    e = e.lower().replace("’s", "").replace("'s", "")
    toks = [t for t in re.findall(r"[a-z0-9]+", e)]
    while toks and toks[0] in HONORIFICS:
        toks = toks[1:]
    return " ".join(toks)


def norm_for_match(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

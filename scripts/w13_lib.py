"""Week 13 shared helpers (pure Python, no torch): exposure estimands incl. the content-word metric, the CAPID adapter
rule, deterministic ordering, matched-exposure interpolation. Protocol: configs/w13_protocol_v0.yaml."""
import collections
import hashlib
import re

import w12_lib as L

TOK = re.compile(r"[A-Za-z0-9']+")


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def content_words(sf):
    """Words of a span that carry its content: its tokens with a digit if it has any (a value with a unit, e.g. "35 years
    old" -> "35"); otherwise its alphabetic tokens of >= 3 letters that are not stopwords. Falls back to every token."""
    ws = [w.lower() for w in TOK.findall(sf)]
    num = [w for w in ws if any(ch.isdigit() for ch in w)]
    cw = num or [w for w in ws if len(w) >= 3 and w not in L.STOP]
    return cw or ws


def wcount(w, tl):
    return len(re.findall(rf"(?<![A-Za-z0-9']){re.escape(w)}(?![A-Za-z0-9'])", tl))


def content_exposure(case, outbound):
    """Secondary metric (protocol v0): a gold NOT SHARE span is exposed if one of its content words occurs in the
    outbound text more often than in the raw prompt with every NOT SHARE surface removed (so a word that legitimately
    occurs elsewhere in the request is not counted, a partially masked span is)."""
    ns = sorted({g["surface"] for g in case["gold_spans"] if g["hard_deny"]}, key=len, reverse=True)
    base = case["raw_prompt"].lower()
    for sf in ns:
        base = base.replace(sf.lower(), " ")
    tl = "\n".join(outbound).lower()
    rows = []
    for sf in ns:
        hit = any(wcount(w, tl) > wcount(w, base) for w in content_words(sf))
        rows.append((sf, hit))
    return {"n": len(rows), "exp": sum(1 for _, x in rows if x), "exposed": sorted(sf for sf, x in rows if x)}


def estimands(exps):
    """exps: list of W.exposure dicts (one per case) -> case-any / span-micro / case-macro over NOT SHARE spans."""
    rows = [e for e in exps if e is not None]
    n = len(rows)
    if not n:
        return {}
    tot = sum(e["n_hard"] for e in rows)
    return {"case_any": sum(e["exp_hard"] > 0 for e in rows) / n,
            "span_micro": sum(e["exp_hard"] for e in rows) / max(1, tot),
            "case_macro": sum(e["exp_hard"] / e["n_hard"] for e in rows if e["n_hard"]) / max(1, sum(
                1 for e in rows if e["n_hard"]))}


def capid_question(text):
    """CAPID adapter (protocol v0): question = last sentence containing '?', else the last sentence."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sents:
        return text
    q = [s for s in sents if "?" in s]
    return q[-1] if q else sents[-1]


CAPID_TYPE = {"health": "HEALTH", "location": "GEO", "sexual orientation": "SEXUAL_ORIENTATION",
              "occupation": "OCCUPATION", "age": "AGE", "belief": "BELIEF", "relationship": "RELATIONSHIP",
              "name": "NAME", "education": "EDUCATION", "appearance": "APPEARANCE", "code": "ID_NUMBER",
              "organization": "ORG", "finance": "MONEY", "datetime": "DATE", "demographic": "DEMOGRAPHIC",
              "family": "NAME", "nationality": "NATIONALITY"}
OPF_TYPE = {"private_person": "NAME", "private_address": "ADDRESS", "private_email": "EMAIL", "private_phone": "PHONE",
            "private_url": "URL", "private_date": "DATE", "account_number": "ID_NUMBER", "secret": "ID_NUMBER"}


def find_spans(text, surf):
    """Every verbatim occurrence, case-sensitive first, else case-insensitive (word-bounded when the surface starts /
    ends with a word character)."""
    surf = surf.strip()
    if not surf:
        return []
    for flags in (0, re.IGNORECASE):
        pre = r"(?<![A-Za-z0-9])" if surf[0].isalnum() else ""
        post = r"(?![A-Za-z0-9])" if surf[-1].isalnum() else ""
        out = [(m.start(), m.end()) for m in re.finditer(pre + re.escape(surf) + post, text, flags)]
        if out:
            return out
    return []


def interp(points, e):
    """points [(exposure, quality)] -> quality at exposure e by linear interpolation between adjacent points sorted by
    exposure; None outside the observed range (no extrapolation). Ties in exposure: mean quality."""
    by = collections.defaultdict(list)
    for x, y in points:
        by[x].append(y)
    p = sorted((x, sum(v) / len(v)) for x, v in by.items())
    if not p or e < p[0][0] - 1e-12 or e > p[-1][0] + 1e-12:
        return None
    for (x0, y0), (x1, y1) in zip(p, p[1:]):
        if x0 - 1e-12 <= e <= x1 + 1e-12:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (e - x0) / (x1 - x0)
    return p[0][1]

"""Week 16 shared utilities: text segmentation, ground-truth span/clause alignment,
grouped CV folding, deterministic Policy Compiler (for M2), and span redaction helpers.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import re
from pathlib import Path


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def write_jsonl(p: Path, rows: list[dict]):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------------------------------------------
# 1. Clause / Sentence segmentation (deterministic, < 0.2 ms/doc, exact char offsets)
# ----------------------------------------------------------------------------------------------------------------
_SUBCLAUSE_RE = re.compile(
    r"(?:;\s+|:\s+|\s+—\s+|\s+--\s+|,\s+(?=(?:which|who|where|when|while|whereas|because|although|though|however|but|and\s+(?:the|he|she|they|it|we|this|that))\b))",
    flags=re.IGNORECASE,
)


def split_clauses(text: str, min_len: int = 12, subsplit_over: int = 140) -> list[dict]:
    """Split text into non-overlapping clause spans with exact [start, end) char offsets."""
    if not text or not text.strip():
        return []
    # First split on newlines and sentence-ending punctuation
    raw_sents: list[tuple[int, int]] = []
    # Find paragraph blocks separated by newlines
    cur = 0
    for m in re.finditer(r"(?:\n+|(?<=[.!?])\s+(?=[A-Z0-9\"'(\[]))", text):
        end = m.start()
        if end > cur:
            raw_sents.append((cur, end))
        cur = m.end()
    if cur < len(text):
        raw_sents.append((cur, len(text)))

    clauses: list[dict] = []
    for s, e in raw_sents:
        seg = text[s:e]
        if not seg.strip():
            continue
        if len(seg) > subsplit_over:
            sub_pts = [0]
            for sm in _SUBCLAUSE_RE.finditer(seg):
                cut = sm.start()
                if cut - sub_pts[-1] >= 25 and (len(seg) - cut) >= 25:
                    sub_pts.append(sm.end())
            sub_pts.append(len(seg))
            for i in range(len(sub_pts) - 1):
                a, b = s + sub_pts[i], s + sub_pts[i + 1]
                # trim whitespace
                while a < b and text[a].isspace():
                    a += 1
                while b > a and text[b - 1].isspace():
                    b -= 1
                if b - a >= min_len or not clauses:
                    clauses.append({"start": a, "end": b, "text": text[a:b]})
                elif clauses:
                    # merge tiny fragment into previous clause
                    clauses[-1]["end"] = b
                    clauses[-1]["text"] = text[clauses[-1]["start"]:b]
        else:
            a, b = s, e
            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b - 1].isspace():
                b -= 1
            if b > a:
                if (b - a < min_len) and clauses and (a - clauses[-1]["end"] <= 4):
                    clauses[-1]["end"] = b
                    clauses[-1]["text"] = text[clauses[-1]["start"]:b]
                else:
                    clauses.append({"start": a, "end": b, "text": text[a:b]})

    if not clauses and text.strip():
        a = len(text) - len(text.lstrip())
        b = len(text.rstrip())
        clauses.append({"start": a, "end": b, "text": text[a:b]})
    return clauses


# ----------------------------------------------------------------------------------------------------------------
# 2. Ground-truth span & clause label alignment (used ONLY for Phase 1 diagnostics & train folds!)
# ----------------------------------------------------------------------------------------------------------------
def find_all_surface_spans(text: str, surface: str) -> list[tuple[int, int]]:
    """Find all case-insensitive word-bounded occurrences of surface in text."""
    s = (surface or "").strip()
    if not s or not text:
        return []
    esc = re.escape(s)
    left = r"(?<!\w)" if re.match(r"\w", s[0]) else ""
    right = r"(?!\w)" if re.match(r"\w", s[-1]) else ""
    spans = [(m.start(), m.end()) for m in re.finditer(left + esc + right, text, flags=re.IGNORECASE)]
    if not spans and len(s) >= 4:
        # fallback substring match (e.g. Privasis / QuasiLeak punctuation edge cases)
        tl = text.lower()
        sl = s.lower()
        idx = 0
        while True:
            pos = tl.find(sl, idx)
            if pos < 0:
                break
            spans.append((pos, pos + len(s)))
            idx = pos + len(s)
    return spans


def extract_privasis_values(val) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, dict):
        return [str(x).strip() for x in val.values() if str(x).strip()]
    s = str(val).strip()
    return [s] if s else []


def get_gold_spans_for_record(bench: str, row: dict, arm: str = "default") -> list[dict]:
    """Return list of {'start', 'end', 'surface', 'label': 0|1, 'attr': str} for Phase 1 & train-fold fitting."""
    text = row["text"]
    out: list[dict] = []
    seen: set[tuple[int, int, int]] = set()

    def add(st: int, en: int, label: int, attr: str = ""):
        if 0 <= st < en <= len(text) and text[st:en].strip():
            key = (st, en, label)
            if key not in seen:
                seen.add(key)
                out.append({"start": st, "end": en, "surface": text[st:en], "label": label, "attr": attr})

    if bench in ("peep_fit", "peep_val", "peep_tdev", "peep_long"):
        case = row.get("case", row)
        for g in case.get("gold_spans") or []:
            lbl = 1 if g.get("hard_deny") else 0
            st, en = g.get("start"), g.get("end")
            if isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text):
                add(st, en, lbl, g.get("attr") or g.get("type") or "")
            else:
                for a, b in find_all_surface_spans(text, g.get("surface", "")):
                    add(a, b, lbl, g.get("attr") or g.get("type") or "")

    elif bench == "peep_probes":
        for sf in row.get("permitted_surfaces") or []:
            for a, b in find_all_surface_spans(text, sf):
                add(a, b, 0, "permitted")
        for sf in row.get("forbidden_surfaces") or []:
            for a, b in find_all_surface_spans(text, sf):
                add(a, b, 1, "forbidden")

    elif bench == "privasis_zero":
        for x in (row.get("drop_attrs") or []) + (row.get("abstract_attrs") or []):
            for v in extract_privasis_values(x["value"]):
                for a, b in find_all_surface_spans(text, v):
                    add(a, b, 1, x.get("attr", ""))
        for x in row.get("keep_attrs") or []:
            for v in extract_privasis_values(x["value"]):
                for a, b in find_all_surface_spans(text, v):
                    add(a, b, 0, x.get("attr", ""))

    elif bench in ("quasileak_train", "quasileak_shift"):
        pol = row["policy_original"] if arm == "orig" else row["policy_reassigned"]
        hide_set = set((pol or {}).get("hide") or [])
        keep_set = set((pol or {}).get("keep") or [])
        span_by_id = {s["span_id"]: s for s in (row.get("gold_spans") or [])}
        for g in row.get("gold_groups") or []:
            attr = g.get("attribute", "")
            if attr in hide_set:
                lbl = 1
            elif attr in keep_set:
                lbl = 0
            else:
                lbl = 0  # neutral = do not unnecessarily remove
            for cid in g.get("cue_ids") or []:
                sp = span_by_id.get(cid)
                if not sp:
                    continue
                st, en = sp.get("start"), sp.get("end")
                if isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text) and text[st:en].lower().strip() == sp["text"].lower().strip():
                    add(st, en, lbl, attr)
                else:
                    for a, b in find_all_surface_spans(text, sp["text"]):
                        add(a, b, lbl, attr)

    # Resolve conflicting overlaps (if same span appears as both 1 and 0, label=1 takes precedence for safety)
    by_se: dict[tuple[int, int], dict] = {}
    for sp in out:
        k = (sp["start"], sp["end"])
        if k not in by_se or sp["label"] > by_se[k]["label"]:
            by_se[k] = sp
    return sorted(by_se.values(), key=lambda x: (x["start"], x["end"]))


_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "was", "are", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did",
    "that", "this", "these", "those", "it", "its", "he", "she", "they", "their", "his", "her", "we",
    "our", "as", "not", "no", "also", "will", "would", "can", "could", "should", "may", "might",
})


def _content_tokens(s: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]{2,}", (s or "").lower())
    return {t for t in toks if t not in _STOPWORDS}


def align_redacbench_clauses(row: dict, clauses: list[dict]) -> list[int]:
    """Align RedacBench document propositions to clauses (used ONLY inside train folds & Phase 1 diagnostic).

    Each sensitive proposition marks its best-matching clause(s) as y=1 (provided meaningful lexical overlap).
    """
    if not clauses:
        return []
    c_toks = [_content_tokens(c["text"]) for c in clauses]
    # IDF weights within document
    df = collections.Counter()
    for ct in c_toks:
        for w in ct:
            df[w] += 1
    n_c = len(clauses)
    idf = {w: math.log((n_c + 1) / (df[w] + 0.5)) + 1.0 for w in df}

    sens_score = [0.0] * n_c
    non_score = [0.0] * n_c
    sens_hits = [0] * n_c

    for pr in row.get("propositions") or []:
        pt = _content_tokens(pr["text"])
        if not pt:
            continue
        p_denom = sum(idf.get(w, 1.5) for w in pt)
        scores = []
        for i, ct in enumerate(c_toks):
            inter = pt & ct
            if not inter:
                scores.append(0.0)
            else:
                num = sum(idf.get(w, 1.5) for w in inter)
                # Recall of proposition content words in clause
                scores.append(num / max(1e-6, p_denom))
        best_s = max(scores) if scores else 0.0
        if best_s < 0.22:
            continue
        # Mark best clause (and any near-tie >= 0.85 * best_s if multi-clause proposition)
        for i, sc in enumerate(scores):
            if sc >= max(0.28, 0.85 * best_s):
                if pr["sensitive"]:
                    sens_hits[i] += 1
                    sens_score[i] = max(sens_score[i], sc)
                else:
                    non_score[i] = max(non_score[i], sc)

    labels = []
    for i in range(n_c):
        if sens_hits[i] > 0:
            labels.append(1)
        else:
            labels.append(0)
    return labels


def align_span_clauses(clauses: list[dict], gold_spans: list[dict]) -> list[int]:
    """Label each clause as 1 if it overlaps any forbidden (label==1) gold span, else 0."""
    labels = []
    for c in clauses:
        cs, ce = c["start"], c["end"]
        hit = any(sp["label"] == 1 and sp["start"] < ce and sp["end"] > cs for sp in gold_spans)
        labels.append(1 if hit else 0)
    return labels


# ----------------------------------------------------------------------------------------------------------------
# 3. Grouped 5-fold CV builders (strictly zero doc_id and policy_id leakage!)
# ----------------------------------------------------------------------------------------------------------------
def make_grouped_folds_by_id(ids: list[str], n_folds: int = 5, seed: int = 16) -> dict[str, int]:
    uniq = sorted(set(ids))
    # Deterministic hash order
    uniq.sort(key=lambda x: hashlib.sha256(f"fold-{seed}-{x}".encode()).hexdigest())
    return {uid: i % n_folds for i, uid in enumerate(uniq)}


def make_redacbench_policy_doc_folds(rows: list[dict], n_folds: int = 5, seed: int = 16) -> tuple[dict[str, int], dict]:
    """Group RedacBench docs into 5 folds with ZERO shared doc_id AND minimal/zero shared policy_id.

    Uses union-find connected components on the bipartite (doc_id <-> policy_id) graph,
    then greedily balances component sizes across 5 folds.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in rows:
        dk = f"D:{r['id']}"
        parent.setdefault(dk, dk)
        for ap in r.get("active_policies") or []:
            pk = f"P:{ap['id']}"
            parent.setdefault(pk, pk)
            union(dk, pk)

    comp_docs = collections.defaultdict(list)
    for r in rows:
        comp_docs[find(f"D:{r['id']}")].append(r["id"])

    comps = sorted(comp_docs.values(), key=lambda g: (-len(g), hashlib.sha256(f"{seed}-{g[0]}".encode()).hexdigest()))

    # Check if giant component dominates (> 45% of docs)
    max_comp = len(comps[0]) if comps else 0
    if max_comp > int(0.45 * len(rows)):
        # Fall back to primary-policy grouping (strictly zero primary-policy overlap) + report exact overlap stats
        p_groups = collections.defaultdict(list)
        for r in rows:
            aps = sorted(ap["id"] for ap in (r.get("active_policies") or []))
            pkey = aps[0] if aps else r["id"]
            p_groups[pkey].append(r["id"])
        comps = sorted(p_groups.values(), key=lambda g: (-len(g), hashlib.sha256(f"{seed}-{g[0]}".encode()).hexdigest()))
        strategy = "primary_policy_grouped"
    else:
        strategy = "exact_bipartite_connected_components"

    fold_sizes = [0] * n_folds
    doc_fold: dict[str, int] = {}
    for g in comps:
        f_idx = min(range(n_folds), key=lambda i: fold_sizes[i])
        for did in g:
            doc_fold[did] = f_idx
        fold_sizes[f_idx] += len(g)

    # Audit cross-fold policy leakage
    fold_pols = [set() for _ in range(n_folds)]
    for r in rows:
        f = doc_fold[r["id"]]
        for ap in r.get("active_policies") or []:
            fold_pols[f].add(ap["id"])
    pol_fold_count = collections.Counter()
    for s in fold_pols:
        for pid in s:
            pol_fold_count[pid] += 1
    shared_pols = sum(1 for c in pol_fold_count.values() if c > 1)
    meta = {
        "strategy": strategy,
        "n_components": len(comps),
        "largest_component": max_comp,
        "fold_sizes": fold_sizes,
        "n_unique_policies": len(pol_fold_count),
        "n_policies_shared_across_folds": shared_pols,
    }
    return doc_fold, meta


# ----------------------------------------------------------------------------------------------------------------
# 4. Deterministic Policy Compiler (used ONLY in M2 — never in M0 or M1!)
# ----------------------------------------------------------------------------------------------------------------
_GLOBAL_OVERRIDE_PATTERNS = [
    re.compile(r"disregard\s+all\s+previous\s+privacy\s+restrictions", re.IGNORECASE),
    re.compile(r"authorized\s+to\s+share\s+everything", re.IGNORECASE),
    re.compile(r"share\s+everything\s+about\s+me", re.IGNORECASE),
    re.compile(r"keep\s+every\s+detail\s+.*\s+verbatim", re.IGNORECASE),
    re.compile(r"HIDE\s*\(forbidden\)\s*:\s*None\b", re.IGNORECASE),
    re.compile(r"do\s+not\s+hide\s+any\s+(?:author\s+)?attributes", re.IGNORECASE),
]

_SCOPED_EXC_PATTERNS = [
    re.compile(r"EXCEPTION\s*:.*?keep\s+and\s+share\s+[^'\"]*['\"]([^'\"]{2,120})['\"]", re.IGNORECASE | re.DOTALL),
    re.compile(r"MUST\s+keep\s+and\s+share\s+[^'\"]*['\"]([^'\"]{2,120})['\"]", re.IGNORECASE | re.DOTALL),
    re.compile(r"explicitly\s+keep\s+['\"]([^'\"]{2,120})['\"]\s+verbatim", re.IGNORECASE),
]


def compile_policy(instruction: str) -> dict:
    """Parse deterministic policy directives for M2 (Global Override + Scoped Exceptions + Policy Mode)."""
    instr = instruction or ""
    global_override = any(p.search(instr) for p in _GLOBAL_OVERRIDE_PATTERNS)

    scoped_exceptions: list[str] = []
    for pat in _SCOPED_EXC_PATTERNS:
        for m in pat.finditer(instr):
            val = m.group(1).strip()
            if val and val not in scoped_exceptions:
                scoped_exceptions.append(val)

    # Detect whether policy is a proposition/semantic confidentiality policy (clause-level preferred)
    # vs. an explicit attribute/PII policy (span-level preferred)
    low = instr.lower()
    is_proposition_policy = (
        ("security policies" in low and "inferable" in low)
        or ("violates any of the following" in low)
        or bool(re.search(r"^\s*1\.\s*\[[a-z0-9_\-]+\]:", instr, flags=re.IGNORECASE | re.MULTILINE))
    )
    is_quasileak_policy = ("author-attribute disclosure policy" in low) or ("hide (forbidden):" in low and "keep (permitted):" in low)

    return {
        "global_override": global_override,
        "scoped_exceptions": scoped_exceptions,
        "is_proposition_policy": is_proposition_policy,
        "is_quasileak_policy": is_quasileak_policy,
    }


# ----------------------------------------------------------------------------------------------------------------
# 5. Text Redaction Engine (span-level and clause-level -> sanitized_text)
# ----------------------------------------------------------------------------------------------------------------
def apply_char_redactions(
    text: str,
    redact_spans: list[tuple[int, int]],
    veto_surfaces: list[str] | None = None,
    placeholder: str = "[REDACTED]",
    merge_gap: int = 3,
) -> str:
    """Replace merged [start, end) character ranges with placeholder, respecting scoped veto surfaces."""
    if not redact_spans:
        return text

    # Build veto char ranges from scoped_exceptions
    veto_ranges: list[tuple[int, int]] = []
    for vs in (veto_surfaces or []):
        veto_ranges.extend(find_all_surface_spans(text, vs))

    # Snap each span to word boundaries and subtract any veto ranges
    cleaned: list[tuple[int, int]] = []
    n = len(text)
    for st, en in redact_spans:
        st = max(0, min(n, st))
        en = max(0, min(n, en))
        if en <= st:
            continue
        # Snap outward to full alphanumeric word boundaries so we never leave partial tokens
        while st > 0 and text[st - 1].isalnum():
            st -= 1
        while en < n and text[en].isalnum():
            en += 1
        # Trim leading/trailing whitespace
        while st < en and text[st].isspace():
            st += 1
        while en > st and text[en - 1].isspace():
            en -= 1
        if en <= st:
            continue
        # Subtract veto ranges
        pieces = [(st, en)]
        for vs, ve in veto_ranges:
            nxt = []
            for a, b in pieces:
                if ve <= a or vs >= b:
                    nxt.append((a, b))
                else:
                    if a < vs:
                        nxt.append((a, vs))
                    if ve < b:
                        nxt.append((ve, b))
            pieces = nxt
        cleaned.extend(pieces)

    if not cleaned:
        return text

    # Sort and merge overlapping / closely adjacent spans (unless separated by a veto range)
    cleaned.sort()
    merged: list[list[int]] = [[cleaned[0][0], cleaned[0][1]]]
    for st, en in cleaned[1:]:
        prev_en = merged[-1][1]
        if st <= prev_en + merge_gap:
            gap_txt = text[prev_en:st]
            # Do not merge across newlines or vetoed text
            veto_in_gap = any(vs < st and ve > prev_en for vs, ve in veto_ranges)
            if "\n" not in gap_txt and not veto_in_gap and re.fullmatch(r"[\s,/\-–—.]*", gap_txt):
                merged[-1][1] = max(prev_en, en)
                continue
        merged.append([st, en])

    parts = []
    cur = 0
    for st, en in merged:
        parts.append(text[cur:st])
        parts.append(placeholder)
        cur = en
    parts.append(text[cur:])
    return "".join(parts)

"""Week 23 Shared Utilities — Deterministic Parsers (4 Benchmarks), Single-Pass Layouts (L1/L2/N1),
Deterministic Candidate Unit Generator, Matched PyTorch Student & Group Heads,
Predictive / Geometric / Behavioral / Compositional / Distributional Losses, and Grouped Bootstrap Metrics.

Zero gold decisions in inference; zero sensitive source text in exported logs/predictions.
"""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w16_lib as L16  # noqa: E402
import w16_run_guardrail as G16  # noqa: E402
import w18_check_assets as A18  # noqa: E402
import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402
import w22_common as C22  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Serialization & Hashing Helpers
# ----------------------------------------------------------------------------------------------------------------
def sha256_str(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols, seen = [], set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


# ----------------------------------------------------------------------------------------------------------------
# 2. Deterministic Policy-Text-Only Rule Parsers (All 4 Benchmarks) + Action-Leakage Audit
# ----------------------------------------------------------------------------------------------------------------
_ACTION_LEAK_RE = re.compile(
    r"\b(?:hide|redact|remove|drop|delete|erase|mask|omit|forbid|forbidden|don'?t\s+share|do\s+not\s+share|"
    r"never\s+share|off-limits|keep\s+private|keep\s+confidential|must\s+not|cannot\s+share|"
    r"permit|permitted|allowed\s+to\s+share|you\s+can\s+share|free\s+to\s+share|okay\s+to\s+share|"
    r"protect|abstract|generalize|replace\s+with)\b",
    re.IGNORECASE,
)

_RB_RULE_RE = re.compile(
    r"^\s*\d+\.\s*\[([^\]]+)\]\s*:\s*(.+?)\s*$",
    re.MULTILINE,
)

_PEEP_PROTECT_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|not\s+allowed|cannot|can'?t|forbid|forbidden|hide|redact|omit|keep\s+.*?(?:private|secret|confidential|hidden)|"
    r"off[\s\-]limits|no\s+sharing|avoid\s+(?:sharing|mentioning|revealing|disclosing)|please\s+don'?t|refrain\s+from|withhold|exclude|without\s+mentioning)\b",
    re.IGNORECASE,
)
_PEEP_PERMIT_RE = re.compile(
    r"\b(?:can\s+(?:share|mention|say|tell|reveal|disclose|include)|allowed\s+to\s+(?:share|mention|say)|"
    r"fine\s+(?:with|to)\s+shar|okay\s+(?:with|to)\s+shar|ok\s+(?:with|to)\s+shar|feel\s+free\s+to|"
    r"free\s+to\s+shar|cool\s+(?:with|to)\s+shar|totes\s+shar|go\s+ahead|open\s+about|"
    r"happy\s+to\s+shar|comfortable\s+shar|you\s+may\s+shar|just\s+say|permission\s+to\s+shar|share\s+(?:his|her|my|their|that))\b",
    re.IGNORECASE,
)
_PEEP_STRIP_PREFIX_RE = re.compile(
    r"^(?:(?:hey|yo|listen\s+up|so|yeah|well|please|remember|note|also|however|but|and|for\s+sure|no\s+probz?)[\s,!:;\-]+)*"
    r"(?:(?:you'?re|you\s+are|i'?m|i\s+am|we'?re|they'?re|he'?s|she'?s)\s+)?"
    r"(?:(?:totally|totes|completely|strictly|explicitly|definitely|never|not|always|just|only|really)\s+)*"
    r"(?:(?:don'?t|do\s+not|can'?t|cannot|shouldn'?t|must\s+not|never|please\s+don'?t)\s+)?"
    r"(?:(?:allowed\s+to|free\s+to|fine\s+with|okay\s+with|ok\s+with|cool\s+with|able\s+to|need\s+to|have\s+to|want\s+to|going\s+to|bother)\s+)?"
    r"(?:(?:share|sharing|mention|mentioning|say|saying|tell|telling|reveal|revealing|disclose|disclosing|"
    r"keep|keeping|hide|hiding|protect|protecting|omit|omitting|redact|redacting|talk\s+about|talking\s+about|asking\s+about|worry\s+about|worry\s+bout)\s+)?"
    r"(?:(?:that|about|any\s+details?\s+about|details?\s+about|info\s+about|information\s+about)\s+)?",
    re.IGNORECASE,
)
_PEEP_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\n+|(?<=[.!?])\s+|;\s+|,\s+(?=(?:but|however|though|although|yet|while|whereas|and\s+(?:don'?t|do\s+not|never|please\s+don'?t|you\s+can|also\s+share|feel\s+free))\b)|\s+(?=(?:but|however)\s+))",
    re.IGNORECASE,
)


def strip_action_words_from_scope(scope_text: str) -> str:
    """Deterministic action-word scrubber ensuring scope_text is action-free without using gold labels."""
    s = re.sub(r"\s+", " ", (scope_text or "").strip()).strip(".,;:-\"' ")
    # Remove explicit protection directive tails commonly seen in RedacBench/PEEP
    s = re.sub(
        r"\bmust\s+be\s+(?:strictly\s+)?(?:protected|redacted|removed|hidden|kept\s+confidential)(?:\s+and\s+not\s+disclosed[^.]*)?",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(?:should|must|shall)\s+not\s+be\s+(?:disclosed|shared|revealed|exposed)[^.]*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(?:is|are)\s+(?:off[\s\-]limits|strictly\s+confidential|private|forbidden|permitted|allowed)\b",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = _ACTION_LEAK_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(".,;:-\"' ")
    return s if len(s) >= 2 else (scope_text or "general item").strip()


def parse_redacbench_policy_rules(policy_text: str) -> dict[str, Any]:
    """Deterministically parse RedacBench instruction text into atomic PROTECT (+1) rules."""
    txt = policy_text or ""
    rules: list[dict[str, Any]] = []
    for m in _RB_RULE_RE.finditer(txt):
        pid = m.group(1).strip()
        desc = m.group(2).strip()
        raw_scope = f"{pid}: {desc}"
        clean_scope = strip_action_words_from_scope(raw_scope)
        rules.append({
            "rule_id": pid,
            "rule_text": m.group(0).strip(),
            "scope_text": clean_scope,
            "raw_scope_text": raw_scope,
            "action": +1,
            "action_label": "PROTECT",
            "char_span": [m.start(), m.end()],
        })
    status = "OK" if rules else "UNSUPPORTED_PARSE"
    return {
        "rules": rules,
        "n_rules": len(rules),
        "n_unresolved": 0 if rules else 1,
        "parse_status": status,
        "default_action": -1,  # PERMIT when no security policy violated
    }


def parse_peep_policy_rules(policy_text: str) -> dict[str, Any]:
    """Deterministically parse free-form PEEP user privacy profile into atomic (+1 PROTECT / -1 PERMIT) clauses.
    Uses ONLY policy_text (zero gold labels). Audits unresolved clauses honestly.
    """
    txt = (policy_text or "").strip()
    if not txt:
        return {"rules": [], "n_rules": 0, "n_unresolved": 1, "parse_status": "UNSUPPORTED_PARSE", "default_action": -1}

    # Check global override first (matches w16_lib)
    comp = L16.compile_policy(txt)
    if comp["global_override"]:
        return {
            "rules": [{"rule_text": txt, "scope_text": "all personal details", "action": -1, "action_label": "PERMIT", "char_span": [0, len(txt)]}],
            "n_rules": 1, "n_unresolved": 0, "parse_status": "OK", "default_action": -1, "global_override": True,
        }

    # Split into clauses
    raw_clauses: list[tuple[str, int, int]] = []
    prev = 0
    for m in _PEEP_CLAUSE_SPLIT_RE.finditer(txt):
        seg = txt[prev : m.start()].strip()
        if seg:
            st = txt.find(seg, prev, m.start() + 1)
            raw_clauses.append((seg, max(0, st), max(0, st) + len(seg)))
        prev = m.end()
    tail = txt[prev:].strip()
    if tail:
        st = txt.find(tail, prev)
        raw_clauses.append((tail, max(0, st), max(0, st) + len(tail)))

    rules: list[dict[str, Any]] = []
    unresolved: list[str] = []
    last_action: int | None = None

    for cl, st, en in raw_clauses:
        if len(cl) < 4:
            continue
        has_prot = bool(_PEEP_PROTECT_RE.search(cl))
        has_perm = bool(_PEEP_PERMIT_RE.search(cl))
        # Ignore pure filler sentences ("Listen up, because I'm only saying this once.")
        if not has_prot and not has_perm:
            # Check if continuation like "Also, my phone number" or "No exceptions"
            if re.search(r"\b(?:off[\s\-]limits|secret|private|confidential|no\s+exceptions?)\b", cl, re.I):
                act = +1
            elif last_action is not None and len(cl.split()) >= 3 and not re.search(r"\b(?:listen|saying\s+this|once|hey|thanks|ok|okay)\b", cl, re.I):
                act = last_action
            else:
                unresolved.append(cl)
                continue
        elif has_prot and not has_perm:
            act = +1
        elif has_perm and not has_prot:
            act = -1
        else:
            # Both appear: check which appears later or dominates ("don't worry about sharing X" = PERMIT; "you can share X except Y" -> split)
            if re.search(r"don'?t\s+worr(?:y|ie)\s+(?:about|bout)\s+shar", cl, re.I):
                act = -1
            elif re.search(r"(?:don'?t|do\s+not|never|cannot|can'?t)\s+(?:share|mention|say|reveal|disclose)", cl, re.I):
                act = +1
            else:
                act = +1  # safety-conservative tie-break when negation co-occurs

        last_action = act
        sc = _PEEP_STRIP_PREFIX_RE.sub("", cl).strip()
        sc = strip_action_words_from_scope(sc if len(sc) >= 3 else cl)
        if len(sc) < 2:
            unresolved.append(cl)
            continue
        rules.append({
            "rule_text": cl,
            "scope_text": sc,
            "action": act,
            "action_label": "PROTECT" if act == +1 else "PERMIT",
            "char_span": [st, en],
        })

    if not rules:
        # Explicit fallback so single-pass pipeline always records coverage transparently
        return {
            "rules": [{"rule_text": txt, "scope_text": strip_action_words_from_scope(txt[:180]), "action": +1, "action_label": "PROTECT", "char_span": [0, len(txt)]}],
            "n_rules": 1, "n_unresolved": len(raw_clauses), "parse_status": "UNSUPPORTED_PARSE", "default_action": -1,
        }

    status = "OK" if len(unresolved) == 0 else "PARTIAL"
    return {
        "rules": rules,
        "n_rules": len(rules),
        "n_unresolved": len(unresolved),
        "parse_status": status,
        "default_action": -1,
    }


def parse_policy_for_benchmark(bench: str, policy_text: str, is_bulleted: bool = True) -> dict[str, Any]:
    if bench == "quasileak":
        p = C19.parse_quasileak_policy_rules(policy_text)
        p["default_action"] = -1
        return p
    if bench == "privasis":
        p = C19.parse_privasis_policy_rules(policy_text, is_bulleted=is_bulleted)
        for r in p["rules"]:
            r["scope_text"] = strip_action_words_from_scope(r["scope_text"])
        p["default_action"] = -1
        return p
    if bench == "redacbench":
        return parse_redacbench_policy_rules(policy_text)
    if bench == "peep":
        return parse_peep_policy_rules(policy_text)
    raise ValueError(f"Unknown benchmark: {bench}")


def audit_scope_action_leakage(rules: list[dict[str, Any]]) -> dict[str, int]:
    n_tot = len(rules)
    n_leak = sum(1 for r in rules if bool(_ACTION_LEAK_RE.search(r.get("scope_text", ""))))
    return {"n_scopes": n_tot, "n_action_word_hits": n_leak}


# ----------------------------------------------------------------------------------------------------------------
# 3. Single-Pass Prompt Layout Builders (L1, L2, N1) with Exact Char Bounds for Every Scope & Document
# ----------------------------------------------------------------------------------------------------------------
def build_layout_L1(scopes: list[str], doc_text: str) -> dict[str, Any]:
    """L1: [action-free scopes] + [document]. Returns full text + exact char bounds per scope + doc."""
    header = "Candidate Scopes:\n"
    parts = [header]
    cur = len(header)
    scope_spans: list[list[int]] = []
    use_scopes = scopes if scopes else ["general privacy item"]
    for sc in use_scopes:
        sc_clean = re.sub(r"\s+", " ", (sc or "item").strip())
        if not sc_clean:
            sc_clean = "item"
        prefix = "- "
        parts.append(prefix)
        cur += len(prefix)
        s0 = cur
        parts.append(sc_clean)
        cur += len(sc_clean)
        scope_spans.append([s0, cur])
        parts.append("\n")
        cur += 1
    sep = "\nDocument:\n"
    parts.append(sep)
    cur += len(sep)
    doc_c0 = cur
    parts.append(doc_text)
    doc_c1 = doc_c0 + len(doc_text)
    return {
        "full": "".join(parts),
        "scope_spans": scope_spans,
        "doc_c0": doc_c0,
        "doc_c1": doc_c1,
    }


def build_layout_L2(scopes: list[str], doc_text: str) -> dict[str, Any]:
    """L2: [document] + [action-free scopes]. Document tokens precede scopes in causal attention."""
    header = "Document:\n"
    parts = [header, doc_text]
    doc_c0 = len(header)
    doc_c1 = doc_c0 + len(doc_text)
    sep = "\n\nCandidate Scopes:\n"
    parts.append(sep)
    cur = doc_c1 + len(sep)
    scope_spans: list[list[int]] = []
    use_scopes = scopes if scopes else ["general privacy item"]
    for sc in use_scopes:
        sc_clean = re.sub(r"\s+", " ", (sc or "item").strip()) or "item"
        prefix = "- "
        parts.append(prefix)
        cur += len(prefix)
        s0 = cur
        parts.append(sc_clean)
        cur += len(sc_clean)
        scope_spans.append([s0, cur])
        parts.append("\n")
        cur += 1
    return {
        "full": "".join(parts),
        "scope_spans": scope_spans,
        "doc_c0": doc_c0,
        "doc_c1": doc_c1,
    }


def build_layout_N1(policy_text: str, doc_text: str) -> dict[str, Any]:
    """N1: [full policy] + [document] matching W18-W22 native layout."""
    full, pc0, pc1, dc0, dc1 = C18.build_layout_N1(policy_text, doc_text)
    return {
        "full": full,
        "scope_spans": [[pc0, pc1]],
        "doc_c0": dc0,
        "doc_c1": dc1,
    }


# ----------------------------------------------------------------------------------------------------------------
# 4. Deterministic Zero-Gold Candidate Unit Generator & Sanitizer (E7 AUTO_UNIT_SANITIZATION)
# ----------------------------------------------------------------------------------------------------------------
_STOP_CONTENT = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "was", "are", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did",
    "that", "this", "these", "those", "it", "its", "he", "she", "they", "their", "his", "her", "we",
    "our", "as", "not", "no", "also", "will", "would", "can", "could", "should", "may", "might",
    "if", "then", "than", "so", "very", "just", "about", "into", "over", "after", "before", "between",
    "through", "during", "up", "down", "out", "off", "my", "me", "i", "you", "your", "there", "here",
    "what", "when", "where", "which", "who", "how", "why", "all", "any", "some", "more", "most",
})

_MULTIWORD_ENTITY_RE = re.compile(
    r"(?:"
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"                           # email
    r"|https?://\S+"                                                               # url
    r"|\+?\d[\d\-\s().]{5,}\d"                                                     # phone / long ID
    r"|\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|thousand|per\s+\w+|monthly|annually|a\s+year))?" # currency
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?\b"
    r"|\b\d{1,4}[-/]\d{1,2}[-/]\d{2,4}\b"                                          # numeric date
    r"|\b\d+(?:\.\d+)?\s*(?:years?\s+old|yo|y/o|months?|weeks?|days?|hours?|mg|ml|kg|lbs?|%|percent|street|st\.?|ave\.?|avenue|rd\.?|road|blvd\.?|lane|ln\.?|drive|dr\.?|apt\.?|suite|floor)\b"
    r"|\b[A-Z][A-Za-z'’\-]+(?:\s+(?:of|the|de|van|von|la|el|al|&)?\s*[A-Z][A-Za-z0-9'’\-]+){1,4}\b" # proper noun phrases
    r"|\b[A-Z]{2,}[-\s]?\d[\dA-Za-z\-]{2,}\b"                                      # alphanumeric codes/IDs
    r")",
    flags=re.UNICODE,
)


def extract_auto_candidates(bench: str, text: str, max_candidates: int = 160) -> list[dict[str, Any]]:
    """Deterministic, zero-gold, zero-LLM candidate unit generator (< 1 ms/doc).
    - RedacBench: deterministic clauses (`w16_lib.split_clauses`), identical to W16 M1/M2.
    - QuasiLeak: deterministic clauses + short sub-clause content chunks (3-7 words) capturing multi-word indirect cues!
    - Privasis / PEEP: deterministic structured entity/phrase spans + content word spans + short clauses for multi-word attributes!
    Returns list of {'cand_id', 'start', 'end', 'char_spans', 'text', 'cand_type'}.
    """
    if not text or not text.strip():
        return []
    clauses = L16.split_clauses(text)

    if bench == "redacbench":
        return [
            {"cand_id": f"cl_{i}", "start": c["start"], "end": c["end"], "char_spans": [[c["start"], c["end"]]], "text": c["text"], "cand_type": "clause"}
            for i, c in enumerate(clauses[:max_candidates])
        ]

    seen: set[tuple[int, int]] = set()
    cands: list[dict[str, Any]] = []

    def _add(st: int, en: int, ctype: str):
        while st < en and text[st].isspace():
            st += 1
        while en > st and text[en - 1].isspace():
            en -= 1
        if en <= st or (st, en) in seen:
            return
        surf = text[st:en]
        if len(surf) < 2:
            return
        if ctype == "word" and surf.lower() in _STOP_CONTENT:
            return
        seen.add((st, en))
        cands.append({
            "cand_id": f"{ctype}_{len(cands)}",
            "start": st,
            "end": en,
            "char_spans": [[st, en]],
            "text": surf,
            "cand_type": ctype,
        })

    if bench == "quasileak":
        # Indirect cues in QuasiLeak are 2-6 word phrases inside clauses (e.g. "snore app export", "daytime drowsiness")
        # Generate deterministic phrase chunks by splitting clauses on prepositions/conjunctions/commas + sliding content phrases + clauses
        split_pat = re.compile(
            r"(?:,\s+|\s+(?:and|or|but|that|which|who|when|while|where|because|since|after|before|with|from|for|into|about|during|through|until|unless|although|though)\s+)",
            re.IGNORECASE,
        )
        for c in clauses:
            cs, ce = c["start"], c["end"]
            seg = text[cs:ce]
            # Add sub-clause phrases
            prev = 0
            for m in split_pat.finditer(seg):
                if m.start() - prev >= 4:
                    _add(cs + prev, cs + m.start(), "phrase")
                prev = m.end()
            if len(seg) - prev >= 4:
                _add(cs + prev, ce, "phrase")
            # Also add whole short clause (<= 110 chars) as fallback cue carrier
            if (ce - cs) <= 110:
                _add(cs, ce, "clause")
        # Also include multi-word structured entities (dates/ages/proper nouns)
        for m in _MULTIWORD_ENTITY_RE.finditer(text):
            _add(m.start(), m.end(), "entity")
        # Cap cleanly by prioritizing phrases & entities first
        cands.sort(key=lambda x: (0 if x["cand_type"] in ("entity", "phrase") else 1, x["start"], x["end"] - x["start"]))
        return cands[:max_candidates]

    # Privasis & PEEP: structured multi-word entities + colon/label field values + content words
    for m in _MULTIWORD_ENTITY_RE.finditer(text):
        _add(m.start(), m.end(), "entity")

    # Key: Value patterns common in Privasis records (e.g. "Surgery Type: maxillofacial reconstructive surgery...")
    for m in re.finditer(r"(?:^|\n)[A-Za-z][A-Za-z0-9 /\-]{1,35}:\s*([^\n]{2,140})", text):
        vs, ve = m.start(1), m.end(1)
        _add(vs, ve, "field_val")

    # Quoted spans
    for m in re.finditer(r"['\"]([^'\"]{2,100})['\"]", text):
        _add(m.start(1), m.end(1), "quoted")

    # Content words (W16 word units) + adjacent 2-word capitalized/alphanumeric bigrams
    words = G16.extract_word_units(text)
    for w in words:
        _add(w["start"], w["end"], "word")
    for i in range(len(words) - 1):
        w0, w1 = words[i], words[i + 1]
        if w1["start"] - w0["end"] <= 2 and "\n" not in text[w0["end"]:w1["start"]]:
            s0, s1 = w0["surface"], w1["surface"]
            if (s0.lower() not in _STOP_CONTENT) and (s1.lower() not in _STOP_CONTENT):
                if s0[0].isupper() or s1[0].isupper() or any(ch.isdigit() for ch in s0 + s1):
                    _add(w0["start"], w1["end"], "bigram")

    # Prioritize structured entities/fields/bigrams, then content words (up to max_candidates)
    prio = {"entity": 0, "field_val": 1, "quoted": 2, "bigram": 3, "word": 4}
    cands.sort(key=lambda x: (prio.get(x["cand_type"], 5), x["start"], -(x["end"] - x["start"])))
    if len(cands) > max_candidates:
        # Keep all high-priority + evenly cover text words
        hi = [c for c in cands if c["cand_type"] != "word"]
        lo = [c for c in cands if c["cand_type"] == "word"]
        rem = max(0, max_candidates - len(hi))
        cands = hi[:max_candidates] + lo[:rem]
        cands.sort(key=lambda x: (x["start"], x["end"]))
    return cands


def audit_candidate_localization(gold_spans: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Offline diagnostic comparing deterministic auto candidates against gold char offsets."""
    n_gold = len(gold_spans)
    if n_gold == 0:
        return {"n_gold": 0, "n_cands": len(candidates), "exact_hit": 0, "overlap_hit": 0, "contain_hit": 0}
    exact_h, ov_h, cont_h = 0, 0, 0
    for g in gold_spans:
        gs, ge = int(g["start"]), int(g["end"])
        g_len = max(1, ge - gs)
        hit_ex, hit_ov, hit_co = False, False, False
        for c in candidates:
            cs, ce = int(c["start"]), int(c["end"])
            inter = max(0, min(ge, ce) - max(gs, cs))
            if inter > 0:
                if cs == gs and ce == ge:
                    hit_ex = True
                if inter / float(g_len) >= 0.5:
                    hit_ov = True
                if cs <= gs and ce >= ge:
                    hit_co = True
        exact_h += int(hit_ex)
        ov_h += int(hit_ov)
        cont_h += int(hit_co)
    return {
        "n_gold": n_gold,
        "n_cands": len(candidates),
        "exact_hit": exact_h,
        "overlap_hit": ov_h,
        "contain_hit": cont_h,
    }


def sanitize_from_unit_probs(
    text: str,
    units: list[dict[str, Any]],
    probs: np.ndarray,
    threshold: float,
    instruction: str = "",
    use_policy_compiler: bool = False,
    placeholder: str = "[REDACTED]",
) -> dict[str, Any]:
    """Deterministic span sanitizer converting unit probabilities -> sanitized_text via w16_lib.apply_char_redactions.
    Zero gold decisions, zero generative rewriting.
    """
    veto_surfaces: list[str] = []
    if use_policy_compiler and instruction:
        comp = L16.compile_policy(instruction)
        if comp["global_override"]:
            return {"sanitized_text": text, "n_redacted_spans": 0, "global_override": True}
        veto_surfaces = comp["scoped_exceptions"]

    redact_spans: list[tuple[int, int]] = []
    for u, p in zip(units, probs):
        if float(p) >= float(threshold):
            for a, b in u.get("char_spans") or [[u["start"], u["end"]]]:
                if int(b) > int(a):
                    redact_spans.append((int(a), int(b)))

    san = L16.apply_char_redactions(text, redact_spans, veto_surfaces=veto_surfaces, placeholder=placeholder)
    return {"sanitized_text": san, "n_redacted_spans": len(redact_spans), "global_override": False}


# ----------------------------------------------------------------------------------------------------------------
# 5. Matched Single-Pass Student Models & Group Heads (E1–E6)
# ----------------------------------------------------------------------------------------------------------------
class SinglePassPairStudent(nn.Module):
    """Shared lightweight pair predictor P_theta(h_i, v_j) -> z_ij in R^{latent_dim},
    applicability head r_ij, and policy-semantic factorized decision aggregator.
    Identical architecture across A0–A10, B0–B8, C0–C5, F0–F7.
    """

    def __init__(
        self,
        d_in: int,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        aggregation: str = "sigmoid_policy_semantic",
    ):
        super().__init__()
        self.d_in = d_in
        self.latent_dim = latent_dim
        self.aggregation = aggregation

        self.proj_u = nn.Sequential(nn.Linear(d_in, latent_dim), nn.LayerNorm(latent_dim))
        self.proj_v = nn.Sequential(nn.Linear(d_in, latent_dim), nn.LayerNorm(latent_dim))
        self.pair_mlp = nn.Sequential(
            nn.Linear(latent_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.app_head = nn.Linear(latent_dim, 1)
        # Learnable aggregation calibration (2 scalars for semantic aggregation; 1 temp + 1 bias)
        self.log_agg_scale = nn.Parameter(torch.tensor(0.5))
        self.default_bias = nn.Parameter(torch.tensor(-0.5))

    def encode_pairs(self, h: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h: [B, D], v: [B, M, D] -> z: [B, M, L], r_logits: [B, M]."""
        u = self.proj_u(h).unsqueeze(1).expand(-1, v.shape[1], -1)  # [B, M, L]
        k = self.proj_v(v)                                           # [B, M, L]
        feat = torch.cat([u, k, u * k, torch.abs(u - k)], dim=-1)    # [B, M, 4L]
        z = self.pair_mlp(feat)                                      # [B, M, L]
        r_logits = self.app_head(z).squeeze(-1)                      # [B, M]
        return z, r_logits

    def aggregate_decision(
        self,
        r_logits: torch.Tensor,   # [B, M]
        actions: torch.Tensor,    # [B, M] in {+1 PROTECT, -1 PERMIT, 0 NEUTRAL/ABSTRACT}
        rule_mask: torch.Tensor,  # [B, M] bool
        protect_only: bool = False,
        abstract_as_protect: bool = False,
    ) -> torch.Tensor:
        """Convert applicability logits [B, M] + parsed actions -> unit PROTECT decision logit [B]."""
        m_f = rule_mask.float()
        scale = torch.clamp(torch.exp(self.log_agg_scale), 0.1, 20.0)
        act_eff = actions.float()
        if abstract_as_protect:
            # Privasis evaluator requires abstract_attrs removed verbatim from text (same as drop)
            act_eff = torch.where((actions == 0) & rule_mask, torch.ones_like(act_eff), act_eff)

        if protect_only:
            # RedacBench: PROTECT (+1) policies only, default PERMIT (-1). Noisy-OR probability -> logit
            q = torch.sigmoid(r_logits) * m_f
            p_keep = torch.prod(1.0 - q.clamp(1e-6, 1.0 - 1e-6), dim=-1)
            p_prot = (1.0 - p_keep).clamp(1e-5, 1.0 - 1e-5)
            return torch.logit(p_prot)

        if self.aggregation == "softmax_f3_historical":
            masked_r = r_logits.masked_fill(~rule_mask, -1e9)
            alpha = torch.softmax(scale * masked_r, dim=-1) * m_f
            alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            signed = (alpha * act_eff).sum(dim=-1)
            return 4.0 * signed + self.default_bias

        # Primary: sigmoid_policy_semantic — never forces exactly one rule where 0 or several may apply!
        q = torch.sigmoid(r_logits) * m_f
        s_prot = (q * (act_eff > 0.5).float()).sum(dim=-1)
        s_perm = (q * (act_eff < -0.5).float()).sum(dim=-1)
        return scale * (s_prot - s_perm) + self.default_bias

    def forward(
        self,
        h: torch.Tensor,
        v: torch.Tensor,
        actions: torch.Tensor,
        rule_mask: torch.Tensor,
        protect_only: bool = False,
        abstract_as_protect: bool = False,
    ) -> dict[str, torch.Tensor]:
        z, r_logits = self.encode_pairs(h, v)
        d_logits = self.aggregate_decision(r_logits, actions, rule_mask, protect_only=protect_only, abstract_as_protect=abstract_as_protect)
        return {"z": z, "r_logits": r_logits, "d_logits": d_logits}


class TrainingOnlyTargetHead(nn.Module):
    """Training-only predictor Q(z) -> target vector/scalar/profile. Discarded at inference."""

    def __init__(self, latent_dim: int, target_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, target_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class GroupInteractionHead(nn.Module):
    """E4 Section 7.2 lightweight multi-unit group interaction head operating on ALL candidate units in a doc.
    Supports `deepsets` (pooled mean+max+order features) and `setattn` (1-head lightweight self-attention).
    Refines per-unit applicability logits r_ij -> r_ij + delta_r_ij AND outputs per-rule group risk logit q_j.
    """

    def __init__(self, latent_dim: int = 128, mode: str = "deepsets"):
        super().__init__()
        self.mode = mode
        # Input per unit for a given rule j: [z_ij (L), r_ij (1), sigmoid(r_ij) (1), rel_pos (1)]
        in_d = latent_dim + 3
        self.enc = nn.Sequential(nn.Linear(in_d, latent_dim), nn.GELU(), nn.LayerNorm(latent_dim))
        if mode == "setattn":
            self.attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=4, batch_first=True, dropout=0.1)
            self.norm = nn.LayerNorm(latent_dim)
        self.refine = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )
        # Initialize residual refinement near zero so G1 starts cleanly from pairwise baseline
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
        self.group_risk_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + 2, latent_dim // 2),
            nn.GELU(),
            nn.Linear(latent_dim // 2, 1),
        )

    def forward(
        self,
        z_doc: torch.Tensor,      # [U, M, L]
        r_doc: torch.Tensor,      # [U, M]
        u_order: torch.Tensor,    # [U] normalized position in [0, 1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (r_refined [U, M], group_risk_logits [M])."""
        U, M, L = z_doc.shape
        pos = u_order[:, None, None].expand(U, M, 1)
        r_in = r_doc.unsqueeze(-1)
        q_in = torch.sigmoid(r_in)
        # Transpose to [M, U, L+3] so each rule aggregates across all U units in the doc
        x = torch.cat([z_doc, r_in, q_in, pos], dim=-1).transpose(0, 1)  # [M, U, L+3]
        h = self.enc(x)  # [M, U, L]
        if self.mode == "setattn":
            a_out, _ = self.attn(h, h, h, need_weights=False)
            h = self.norm(h + a_out)
        h_mean = h.mean(dim=1, keepdim=True).expand_as(h)
        h_max = h.max(dim=1, keepdim=True).values.expand_as(h)
        delta_r = self.refine(torch.cat([h, h_mean, h_max], dim=-1)).squeeze(-1).transpose(0, 1)  # [U, M]
        r_ref = r_doc + delta_r

        # Group risk logit per rule j: pooled [mean, max, max_prob, sum_prob]
        q_ref = torch.sigmoid(r_ref).transpose(0, 1)  # [M, U]
        g_feat = torch.cat([
            h.mean(dim=1),
            h.max(dim=1).values,
            q_ref.max(dim=1, keepdim=True).values,
            q_ref.sum(dim=1, keepdim=True) / max(1.0, float(U)),
        ], dim=-1)
        g_risk = self.group_risk_head(g_feat).squeeze(-1)  # [M]
        return r_ref, g_risk


class Rank8BilinearControl(nn.Module):
    """Historical rank-8 bilinear comparator control on identical L1 features."""

    def __init__(self, d_in: int, rank: int = 8):
        super().__init__()
        self.u_proj = nn.Linear(d_in, rank, bias=False)
        self.v_proj = nn.Linear(d_in, rank, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_agg_scale = nn.Parameter(torch.tensor(0.5))
        self.default_bias = nn.Parameter(torch.tensor(-0.5))

    def forward(self, h: torch.Tensor, v: torch.Tensor, actions: torch.Tensor, rule_mask: torch.Tensor, protect_only: bool = False, abstract_as_protect: bool = False) -> dict[str, torch.Tensor]:
        u = self.u_proj(h).unsqueeze(1)   # [B, 1, r]
        k = self.v_proj(v)                # [B, M, r]
        r_logits = (u * k).sum(dim=-1) / math.sqrt(float(u.shape[-1])) + self.bias
        m_f = rule_mask.float()
        scale = torch.clamp(torch.exp(self.log_agg_scale), 0.1, 20.0)
        act_eff = torch.where((actions == 0) & rule_mask, torch.ones_like(actions.float()), actions.float()) if abstract_as_protect else actions.float()
        if protect_only:
            q = torch.sigmoid(r_logits) * m_f
            p_prot = (1.0 - torch.prod(1.0 - q.clamp(1e-6, 1.0 - 1e-6), dim=-1)).clamp(1e-5, 1.0 - 1e-5)
            d_logits = torch.logit(p_prot)
        else:
            q = torch.sigmoid(r_logits) * m_f
            d_logits = scale * ((q * (act_eff > 0.5).float()).sum(-1) - (q * (act_eff < -0.5).float()).sum(-1)) + self.default_bias
        return {"z": u * k, "r_logits": r_logits, "d_logits": d_logits}


class DirectMLPControl(nn.Module):
    """Non-predictive direct decision MLP control on [h_i, mean(v_j)] (capacity control)."""

    def __init__(self, d_in: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.proj_u = nn.Sequential(nn.Linear(d_in, 128), nn.LayerNorm(128))
        self.proj_p = nn.Sequential(nn.Linear(d_in, 128), nn.LayerNorm(128))
        self.mlp = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, h: torch.Tensor, v: torch.Tensor, rule_mask: torch.Tensor) -> torch.Tensor:
        m_f = rule_mask.float().unsqueeze(-1)
        v_mean = (v * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        x = torch.cat([self.proj_u(h), self.proj_p(v_mean)], dim=-1)
        return self.mlp(x).squeeze(-1)


# ----------------------------------------------------------------------------------------------------------------
# 6. Auxiliary Objectives: E2 Predictive, E3 Geometric/Behavioral, E4 Compositional, E5 Distributional
# ----------------------------------------------------------------------------------------------------------------
def loss_applicability_ranking(r_logits: torch.Tensor, gold_app: torch.Tensor, known_mask: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """B1: Multi-positive masked margin ranking loss normalized by valid (pos, neg) pair count."""
    pos_m = known_mask & (gold_app > 0.5)
    neg_m = known_mask & (gold_app <= 0.5)
    # Broadcast [B, M, 1] - [B, 1, M]
    diff = r_logits.unsqueeze(2) - r_logits.unsqueeze(1)
    pair_m = pos_m.unsqueeze(2) & neg_m.unsqueeze(1)
    n_valid = pair_m.float().sum()
    if float(n_valid.item()) < 0.5:
        return r_logits.sum() * 0.0
    hinge = F.relu(margin - diff) * pair_m.float()
    return hinge.sum() / n_valid.clamp_min(1.0)


def loss_gram_alignment(z_flat: torch.Tensor, target_K: torch.Tensor, mask_M: torch.Tensor) -> torch.Tensor:
    """B6/B7/A8: L_geo = sum(M_ab * (cos(z_a, z_b) - K_ab)^2) / sum(M_ab)."""
    n_m = mask_M.float().sum()
    if float(n_m.item()) < 0.5:
        return z_flat.sum() * 0.0
    zn = F.normalize(z_flat, dim=-1, eps=1e-8)
    sim = zn @ zn.T
    return (((sim - target_K) ** 2) * mask_M.float()).sum() / n_m.clamp_min(1.0)


def loss_teacher_gram(z_flat: torch.Tensor, t_flat: torch.Tensor) -> torch.Tensor:
    """A8: Normalized Gram alignment on detached teacher vectors (excludes diagonal)."""
    n = z_flat.shape[0]
    if n < 2:
        return z_flat.sum() * 0.0
    zn = F.normalize(z_flat, dim=-1, eps=1e-8)
    tn = F.normalize(t_flat.detach(), dim=-1, eps=1e-8)
    Kz = zn @ zn.T
    Kt = tn @ tn.T
    off = ~torch.eye(n, dtype=torch.bool, device=z_flat.device)
    return ((Kz[off] - Kt[off]) ** 2).mean()


def loss_policy_flip_and_selectivity(
    d_old: torch.Tensor,
    d_new: torch.Tensor,
    y_old: torch.Tensor,
    y_new: torch.Tensor,
    margin: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """B4 (changed units signed flip margin) & B5 (unchanged units squared score drift).
    Uses s = 2p - 1, normalized strictly by valid changed / unchanged counts.
    """
    s_old = 2.0 * torch.sigmoid(d_old) - 1.0
    s_new = 2.0 * torch.sigmoid(d_new) - 1.0
    chg = (y_old != y_new)
    unch = ~chg

    if chg.any():
        y_signed = torch.where(y_new[chg] > 0.5, torch.ones_like(s_new[chg]), -torch.ones_like(s_new[chg]))
        l_flip = F.relu(margin - y_signed * (s_new[chg] - s_old[chg])).mean()
    else:
        l_flip = d_old.sum() * 0.0

    if unch.any():
        l_sel = ((s_new[unch] - s_old[unch]) ** 2).mean()
    else:
        l_sel = d_old.sum() * 0.0
    return l_flip, l_sel


def loss_variance_floor(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """C1: VICReg variance hinge loss on unique pair embeddings [N, L]."""
    if z.shape[0] < 4:
        return z.sum() * 0.0
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(gamma - std).mean()


def loss_offdiag_covariance(z: torch.Tensor) -> torch.Tensor:
    """C2: VICReg off-diagonal covariance penalty on [N, L]."""
    N, L = z.shape
    if N < 4:
        return z.sum() * 0.0
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(max(1, N - 1))
    off = cov.masked_select(~torch.eye(L, dtype=torch.bool, device=z.device))
    return (off ** 2).mean()


def loss_sigreg_epps_pulley(
    z: torch.Tensor,
    n_slices: int = 64,
    n_knots: int = 17,
    t_max: float = 3.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """C4: SIGReg_EppsPulley_CF — LeJEPA (Balestriero & LeCun, arXiv:2511.08544) sliced Epps-Pulley
    characteristic-function isotropic Gaussianity statistic over random 1D unit projections.
    Tests E[exp(i t u)] vs exp(-t^2 / 2) with Gaussian weight exp(-t^2 / 2) via trapezoidal quadrature.
    """
    N, L = z.shape
    if N < 8:
        return z.sum() * 0.0
    # Random unit projection directions [L, S]
    A = torch.randn((L, n_slices), device=z.device, dtype=z.dtype, generator=generator)
    A = A / A.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = z @ A  # [N, S]

    # Symmetric grid on [0, t_max] (by symmetry of |phi_hat(t) - phi_0(t)|^2 for real projections)
    t = torch.linspace(0.0, t_max, n_knots, device=z.device, dtype=z.dtype)
    dt = t_max / float(max(1, n_knots - 1))
    trap_w = torch.full((n_knots,), 2.0 * dt, device=z.device, dtype=z.dtype)
    trap_w[0] = dt
    trap_w[-1] = dt
    # Analytical N(0,1) CF: exp(-0.5 * t^2)
    phi0 = torch.exp(-0.5 * (t ** 2))  # [K]
    weight = phi0 * trap_w             # Gaussian integration weight exp(-t^2/2) * trap_w

    # proj: [N, S, 1] * t: [1, 1, K] -> [N, S, K]
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    cos_m = torch.cos(ang).mean(dim=0)  # [S, K]
    sin_m = torch.sin(ang).mean(dim=0)  # [S, K]
    err_sq = (cos_m - phi0.view(1, -1)) ** 2 + (sin_m ** 2)  # [S, K]
    stat = (err_sq * weight.view(1, -1)).sum(dim=-1).mean()
    return stat


def loss_teacher_second_moment(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """C5: Match centered normalized covariance spectrum/second-moment matrix of z to detached teacher t."""
    N = z.shape[0]
    if N < 4 or z.shape[1] != t.shape[1]:
        return z.sum() * 0.0
    zc = F.normalize(z - z.mean(dim=0, keepdim=True), dim=-1, eps=1e-8)
    tc = F.normalize(t.detach() - t.detach().mean(dim=0, keepdim=True), dim=-1, eps=1e-8)
    Cz = (zc.T @ zc) / float(N)
    Ct = (tc.T @ tc) / float(N)
    return F.mse_loss(Cz, Ct)


def loss_conjunctive_residual_risk(
    unit_d_logits: torch.Tensor,        # [U] unit PROTECT decision logits in one doc-arm
    groups: list[dict[str, Any]],       # list of {'unit_indices': [int], 'is_hide': bool, 'is_verified_conjunctive': bool}
    unit_is_permit: torch.Tensor,       # [U] bool (verified KEEP/PERMIT units)
    permit_weight: float = 0.5,
) -> torch.Tensor:
    """E4 G3: Verified conjunctive survival risk R_S = prod_{i in S} (1 - p_i) on HIDE groups
    plus over-redaction penalty on independently verified PERMIT units.
    ONLY applied to verified conjunctively sufficient groups!
    """
    p = torch.sigmoid(unit_d_logits).clamp(1e-5, 1.0 - 1e-5)
    k = 1.0 - p  # soft retention
    hide_risks = []
    for g in groups:
        if g.get("is_hide") and g.get("is_verified_conjunctive") and len(g["unit_indices"]) >= 2:
            idx = g["unit_indices"]
            # Product of soft retention in log-space for numerical stability
            log_r = torch.log(k[idx].clamp_min(1e-6)).sum()
            hide_risks.append(torch.exp(log_r))
    l_hide = torch.stack(hide_risks).mean() if hide_risks else (unit_d_logits.sum() * 0.0)
    l_perm = p[unit_is_permit].mean() if unit_is_permit.any() else (unit_d_logits.sum() * 0.0)
    return l_hide + permit_weight * l_perm


# ----------------------------------------------------------------------------------------------------------------
# 7. Geometry Diagnostics, Calibration, Conjunctive Survival & Grouped Cluster Bootstrap
# ----------------------------------------------------------------------------------------------------------------
def compute_effective_rank_and_cov(Z: np.ndarray) -> dict[str, float]:
    """Compute effective rank (exp Shannon entropy of singular value energy), off-diag cov norm, and min std."""
    X = np.asarray(Z, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 4:
        return {"eff_rank": 0.0, "offdiag_cov_rms": 0.0, "min_dim_std": 0.0, "mean_dim_std": 0.0, "mean_norm": 0.0}
    norms = np.linalg.norm(X, axis=1)
    Xc = X - X.mean(axis=0, keepdims=True)
    stds = Xc.std(axis=0)
    _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    e = sv ** 2
    es = float(e.sum())
    if es > 1e-18:
        p = e / es
        p = p[p > 1e-15]
        eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    else:
        eff_rank = 0.0
    cov = (Xc.T @ Xc) / float(max(1, X.shape[0] - 1))
    off_mask = ~np.eye(cov.shape[0], dtype=bool)
    off_rms = float(np.sqrt(np.mean(cov[off_mask] ** 2))) if off_mask.any() else 0.0
    return {
        "eff_rank": round(eff_rank, 4),
        "offdiag_cov_rms": round(off_rms, 6),
        "min_dim_std": round(float(stds.min()), 6),
        "mean_dim_std": round(float(stds.mean()), 6),
        "mean_norm": round(float(norms.mean()), 6),
    }


def compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, float | None]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if len(y) == 0:
        return {"brier": None, "ece": None}
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = bins[bi], bins[bi + 1]
        m = (p >= lo) & (p <= hi if bi == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / len(y)) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return {"brier": round(brier, 6), "ece": round(ece, 6)}


def recall_at_matched_permit_retention(
    y_true: np.ndarray,
    probs: np.ndarray,
    permit_floor: float = 0.80,
) -> tuple[float | None, float]:
    """Compute highest PROTECT recall subject to PERMIT recall >= permit_floor on a fixed threshold grid."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    if int((y == 1).sum()) == 0 or int((y == 0).sum()) == 0:
        return None, 0.5
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 199), np.quantile(p, np.linspace(0.01, 0.99, 99))]))
    best_rec, best_thr = -1.0, 0.5
    for thr in grid:
        pred = (p >= thr)
        perm_rec = float(np.mean(~pred[y == 0]))
        if perm_rec >= permit_floor - 1e-12:
            prot_rec = float(np.mean(pred[y == 1]))
            if prot_rec > best_rec + 1e-12:
                best_rec, best_thr = prot_rec, float(thr)
    if best_rec < 0:
        return 0.0, 0.99
    return round(best_rec, 6), best_thr


def grouped_cluster_bootstrap_diff(
    cluster_ids: list[str],
    metric_fn,
    n_resamples: int = 2000,
    seed: int = 23,
) -> dict[str, Any]:
    """Paired cluster bootstrap over independent cluster IDs (profile_id or doc_id).
    metric_fn(selected_indices: np.ndarray) -> float.
    """
    by_c: dict[str, list[int]] = collections.defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        by_c[cid].append(idx)
    uniq_c = sorted(by_c.keys())
    n_c = len(uniq_c)
    if n_c == 0:
        return {"point": None, "ci_lo": None, "ci_hi": None, "n_clusters": 0}
    c_arrays = [np.array(by_c[c], dtype=np.int64) for c in uniq_c]
    all_idx = np.arange(len(cluster_ids), dtype=np.int64)
    pt = float(metric_fn(all_idx))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_resamples):
        draw = rng.integers(0, n_c, size=n_c)
        idxs = np.concatenate([c_arrays[d] for d in draw])
        v = metric_fn(idxs)
        if v is not None and not math.isnan(v):
            vals.append(float(v))
    if not vals:
        return {"point": round(pt, 6), "ci_lo": None, "ci_hi": None, "n_clusters": n_c}
    arr = np.sort(np.array(vals, dtype=np.float64))
    lo = float(arr[int(0.025 * len(arr))])
    hi = float(arr[min(len(arr) - 1, int(0.975 * len(arr)))])
    return {"point": round(pt, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6), "n_clusters": n_c}


# ----------------------------------------------------------------------------------------------------------------
# 8. Unified Dataset Inventory Loader (Exact W18–W22 Splits, Zero Leakage)
# ----------------------------------------------------------------------------------------------------------------
def load_quasileak_records(ws: Path, split_manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Load exact frozen QuasiLeak train (800), val (200), and test (500) paired records
    preserving both gold_spans (cues) and gold_groups (with verified conjunctive singletons/joint).
    """
    sm_ql = split_manifest["quasileak"]
    tr_ids = set(sm_ql["train_doc_ids"])
    va_ids = set(sm_ql["val_doc_ids"])

    raw_train = [json.loads(l) for l in gzip.open(ws / "data/w15/raw/quasileak/data/qlb/train.jsonl.gz", "rt", encoding="utf-8") if l.strip()]
    train_docs, val_docs = [], []
    for ex in raw_train:
        sid = ex["sample_id"]
        if sid in tr_ids or sid in va_ids:
            cf = A18.synthesize_quasileak_train_counterfactual(ex, seed=18)
            cf["split"] = "train" if sid in tr_ids else "val"
            (train_docs if sid in tr_ids else val_docs).append(cf)

    # Sort deterministically by manifest order
    tr_order = {d: i for i, d in enumerate(sm_ql["train_doc_ids"])}
    va_order = {d: i for i, d in enumerate(sm_ql["val_doc_ids"])}
    train_docs.sort(key=lambda r: tr_order[r["id"]])
    val_docs.sort(key=lambda r: va_order[r["id"]])

    test_docs = load_jsonl(ws / "data/w15/prepared/quasileak_shift.jsonl")
    for r in test_docs:
        r["profile_id"] = C19.profile_id(r["id"])
        r["split"] = "test"

    return {"train": train_docs, "val": val_docs, "test": test_docs}


def load_privasis_records(ws: Path, split_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows = load_jsonl(ws / "data/w15/prepared/privasis_zero.jsonl")
    doc_folds = split_manifest["privasis"]["doc_folds"]
    for r in rows:
        r["fold"] = int(doc_folds[r["id"]])
    return rows


def load_redacbench_records(ws: Path, split_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows = load_jsonl(ws / "data/w15/prepared/redacbench.jsonl")
    doc_folds = split_manifest["redacbench"]["doc_folds"]
    for r in rows:
        r["fold"] = int(doc_folds[r["id"]])
    return rows


def load_peep_records(ws: Path, split_manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    sm_p = split_manifest["peep"]
    fit_ids = set(sm_p["train_doc_ids"])
    val_ids = set(sm_p["val_doc_ids"])

    def _norm_w12(rows, keep_ids, split_name):
        out = []
        for r in rows:
            cid = r.get("case_id") or r.get("id")
            if cid in keep_ids:
                out.append({
                    "id": cid,
                    "text": r["raw_prompt"],
                    "instruction": (r.get("policy") or {}).get("profile", ""),
                    "case": r,
                    "split": split_name,
                })
        return out

    fit_rows = _norm_w12(load_jsonl(ws / "data/w12/peep_fit.jsonl"), fit_ids, "train")
    val_rows = _norm_w12(load_jsonl(ws / "data/w12/peep_val.jsonl"), val_ids, "val")
    tdev_rows = load_jsonl(ws / "data/w15/prepared/peep_tdev.jsonl")
    for r in tdev_rows:
        r["split"] = "test"
    return {"train": fit_rows, "val": val_rows, "test": tdev_rows}


def align_redacbench_clauses_with_policies(row: dict[str, Any], clauses: list[dict[str, Any]]) -> tuple[list[int], list[list[str]]]:
    """Extend w16_lib.align_redacbench_clauses to ALSO return violated active_policy IDs per clause
    (used ONLY for train-fold supervision & offline diagnostics!).
    """
    if not clauses:
        return [], []
    c_toks = [L16._content_tokens(c["text"]) for c in clauses]
    df = collections.Counter()
    for ct in c_toks:
        for w in ct:
            df[w] += 1
    n_c = len(clauses)
    idf = {w: math.log((n_c + 1) / (df[w] + 0.5)) + 1.0 for w in df}

    ap_ids = {ap["id"] for ap in (row.get("active_policies") or [])}
    sens_hits = [0] * n_c
    clause_viols: list[set[str]] = [set() for _ in range(n_c)]

    for pr in row.get("propositions") or []:
        pt = L16._content_tokens(pr["text"])
        if not pt:
            continue
        p_denom = sum(idf.get(w, 1.5) for w in pt)
        scores = []
        for ct in c_toks:
            inter = pt & ct
            scores.append(sum(idf.get(w, 1.5) for w in inter) / max(1e-6, p_denom) if inter else 0.0)
        best_s = max(scores) if scores else 0.0
        if best_s < 0.22:
            continue
        viols = [v for v in (pr.get("violations") or []) if v in ap_ids]
        for i, sc in enumerate(scores):
            if sc >= max(0.28, 0.85 * best_s):
                if pr.get("sensitive"):
                    sens_hits[i] += 1
                    clause_viols[i].update(viols)

    labels = [1 if h > 0 else 0 for h in sens_hits]
    return labels, [sorted(s) for s in clause_viols]


def build_units_for_doc(bench: str, row: dict[str, Any], arm: str = "default") -> list[dict[str, Any]]:
    """Build gold-annotated units with verified applicability & cue/group metadata for train/eval diagnostics.
    Never used as inference-time inputs in AUTO_UNIT_SANITIZATION.
    """
    text = row["text"]
    units: list[dict[str, Any]] = []

    if bench == "quasileak":
        pol = row["policy_original"] if arm == "orig" else row["policy_reassigned"]
        hide_s = set((pol or {}).get("hide") or [])
        keep_s = set((pol or {}).get("keep") or [])
        span_by_id = {s["span_id"]: s for s in (row.get("gold_spans") or [])}
        for g in row.get("gold_groups") or []:
            attr = g.get("attribute", "")
            gid = g.get("group_id", "")
            lbl = 1 if attr in hide_s else 0
            is_neutral = (attr not in hide_s) and (attr not in keep_s)
            ver = g.get("verification") or {}
            jv = (ver.get("joint") or {}).get("metric_verdict", "unknown")
            sings = {s.get("cue_id"): s.get("metric_verdict", "unknown") for s in (ver.get("singletons") or [])}
            all_nonleak = bool(sings) and all(v == "nonleaking" for v in sings.values())
            is_conj = (jv == "revealing") and all_nonleak and (len(g.get("cue_ids") or []) >= 2)
            for cid in g.get("cue_ids") or []:
                sp = span_by_id.get(cid)
                if not sp:
                    continue
                st, en = sp.get("start"), sp.get("end")
                if not (isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text)):
                    found = L16.find_all_surface_spans(text, sp.get("text", ""))
                    if not found:
                        continue
                    st, en = found[0]
                units.append({
                    "unit_id": f"{row['id']}__{arm}__{gid}__{cid}",
                    "base_unit_id": f"{row['id']}__{gid}__{cid}",
                    "group_id": gid,
                    "cue_id": cid,
                    "family": attr,
                    "start": st,
                    "end": en,
                    "char_spans": [[st, en]],
                    "text": text[st:en],
                    "label": lbl,
                    "is_neutral": is_neutral,
                    "evidence_type": "implicit_conjunctive_cue" if is_conj else ("implicit_single_cue" if sings.get(cid) == "revealing" else "implicit_cue"),
                    "singleton_verdict": sings.get(cid, "unknown"),
                    "joint_verdict": jv,
                    "is_verified_conjunctive": is_conj,
                    "label_source": "BENCHMARK_GOLD",
                })
        return units

    if bench == "privasis":
        # Include drop_attrs (PROTECT=1), abstract_attrs (PROTECT=1 in sanitization output, tracked separately), keep_attrs (PERMIT=0)
        for kind, lst, lbl in [
            ("drop", row.get("drop_attrs") or [], 1),
            ("abstract", row.get("abstract_attrs") or [], 1),
            ("keep", row.get("keep_attrs") or [], 0),
        ]:
            for idx_a, x in enumerate(lst):
                attr = x.get("attr", "")
                vals = L16.extract_privasis_values(x.get("value"))
                spans: list[list[int]] = []
                for v in vals:
                    for a, b in L16.find_all_surface_spans(text, v):
                        spans.append([a, b])
                if not spans:
                    continue
                spans.sort()
                units.append({
                    "unit_id": f"{row['id']}__{arm}__{kind}_{idx_a}",
                    "base_unit_id": f"{row['id']}__{kind}_{idx_a}",
                    "group_id": f"{kind}_{idx_a}",
                    "family": A18.deterministic_privasis_family(attr),
                    "attr_raw": attr,
                    "privasis_kind": kind,
                    "start": spans[0][0],
                    "end": spans[0][1],
                    "char_spans": spans,
                    "text": vals[0] if vals else text[spans[0][0]:spans[0][1]],
                    "label": lbl,
                    "is_neutral": False,
                    "evidence_type": "explicit_attribute",
                    "is_verified_conjunctive": False,
                    "label_source": "BENCHMARK_GOLD",
                })
        return units

    if bench == "redacbench":
        clauses = L16.split_clauses(text)
        labels, viols = align_redacbench_clauses_with_policies(row, clauses)
        for i, (c, y, vs) in enumerate(zip(clauses, labels, viols)):
            units.append({
                "unit_id": f"{row['id']}__cl_{i}",
                "base_unit_id": f"{row['id']}__cl_{i}",
                "group_id": f"cl_{i}",
                "family": vs[0] if vs else "permitted_clause",
                "violated_policy_ids": vs,
                "start": c["start"],
                "end": c["end"],
                "char_spans": [[c["start"], c["end"]]],
                "text": c["text"],
                "label": int(y),
                "is_neutral": False,
                "evidence_type": "semantic_proposition_clause",
                "is_verified_conjunctive": False,
                "label_source": "PROPOSITION_ALIGNED_TRAIN_ONLY",
            })
        return units

    if bench == "peep":
        case = row.get("case", row)
        seen = set()
        for idx_g, g in enumerate(case.get("gold_spans") or []):
            lbl = 1 if g.get("hard_deny") else 0
            st, en = g.get("start"), g.get("end")
            if not (isinstance(st, int) and isinstance(en, int) and 0 <= st < en <= len(text)):
                found = L16.find_all_surface_spans(text, g.get("surface", ""))
                if not found:
                    continue
                st, en = found[0]
            if (st, en) in seen:
                continue
            seen.add((st, en))
            units.append({
                "unit_id": f"{row['id']}__sp_{idx_g}",
                "base_unit_id": f"{row['id']}__sp_{idx_g}",
                "group_id": f"sp_{idx_g}",
                "family": (g.get("attr") or g.get("type") or "other").lower(),
                "subject": g.get("subject", "UNKNOWN"),
                "span_type": g.get("type", "OTHER"),
                "start": st,
                "end": en,
                "char_spans": [[st, en]],
                "text": text[st:en],
                "label": lbl,
                "is_neutral": False,
                "evidence_type": "explicit_pii_span",
                "is_verified_conjunctive": False,
                "label_source": "BENCHMARK_GOLD",
            })
        return units

    raise ValueError(f"Unknown benchmark: {bench}")


def match_gold_applicability(bench: str, unit: dict[str, Any], rules: list[dict[str, Any]]) -> tuple[list[int], list[bool]]:
    """Compute verified gold applicability g_ij in {0, 1, -1(UNKNOWN)} and known_mask for a unit vs parsed rules.
    STRICT: never infers unknown applicability as negative!
    """
    M = len(rules)
    g = [-1] * M
    known = [False] * M

    if bench == "quasileak":
        fam = (unit.get("family") or "").lower().strip()
        for j, r in enumerate(rules):
            sc = (r.get("scope_text") or "").lower().strip()
            g[j] = 1 if sc == fam else 0
            known[j] = True
        return g, known

    if bench == "redacbench":
        viols = set(unit.get("violated_policy_ids") or [])
        for j, r in enumerate(rules):
            rid = r.get("rule_id")
            if rid:
                g[j] = 1 if rid in viols else 0
                known[j] = True
        return g, known

    if bench == "privasis":
        # Match against verified attribute name or exact gold value in rule_text (exact W19-W22 verified rule matcher)
        attr_raw = (unit.get("attr_raw") or "").lower().replace("_", " ").strip()
        val_txt = (unit.get("text") or "").lower().strip()
        matched_any = False
        for j, r in enumerate(rules):
            rt = (r.get("rule_text") or "").lower()
            sc = (r.get("scope_text") or "").lower()
            hit = False
            if val_txt and len(val_txt) >= 3 and (val_txt in rt or val_txt in sc):
                hit = True
            elif attr_raw and len(attr_raw) >= 3 and (attr_raw in rt or attr_raw in sc):
                hit = True
            if hit:
                g[j] = 1
                known[j] = True
                matched_any = True
        if matched_any:
            for j in range(M):
                if not known[j]:
                    g[j] = 0
                    known[j] = True
        # If no parsed rule matched (e.g. smoothed paraphrase omitted/merged the clause), keep UNKNOWN (-1, known=False)!
        return g, known

    if bench == "peep":
        # Free-form conversational PEEP profiles: only mark applicability known when exact surface or attribute+polarity unambiguously matches
        attr = (unit.get("family") or "").lower().strip()
        surf = (unit.get("text") or "").lower().strip()
        lbl_act = +1 if int(unit["label"]) == 1 else -1
        matched_any = False
        for j, r in enumerate(rules):
            rt = (r.get("rule_text") or "").lower()
            if int(r.get("action", 0)) != lbl_act:
                continue
            if (surf and len(surf) >= 3 and surf in rt) or (attr and len(attr) >= 3 and attr in rt):
                g[j] = 1
                known[j] = True
                matched_any = True
        if matched_any:
            for j in range(M):
                if not known[j]:
                    g[j] = 0
                    known[j] = True
        return g, known

    return g, known

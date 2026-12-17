"""Week 24 Shared Utilities — End-to-End Policy-Conditioned Sanitization with JEPA.

Contains:
  1. Frozen protocol & deterministic dataset/split loaders (wrapping exact W18-W23 frozen manifests)
  2. Training-only reference builders (`y_edit` exact source-aligned KEEP/MASK + sentinel targets,
     plus deterministic Privasis abstraction `y_gen_abstract` where verifiable) with full provenance
  3. External JEPA architecture (`ExternalJEPASanitizer`: frozen LLM + 2-block global predictor with
     bidirectional self-attention & policy cross-attention + parallel token KEEP/MASK decoder +
     deterministic source-offset renderer) and matched losses (`L_edit`, `L_JEPA`, `L_group`)
  4. Internal JEPA architecture (`InternalPrefixPredictor` + `InternalJEPAWrapper`: LoRA + K=16
     learned query slots + prefix-only middle-layer predictor + optional gated residual injection
     at query slots during prefill only + KV-cached batched greedy decoding)
  5. Train-fitted PCA target projector (`TrainPCAProjector`, d=256)
  6. Deterministic validation selection rule, paired cluster bootstrap, and output/format audit helpers

Zero gold spans/labels/actions/target states at inference; zero test leakage; zero external APIs.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w15_eval as E15  # noqa: E402
import w16_lib as L16  # noqa: E402
import w18_common as C18  # noqa: E402
import w23_common as C23  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Serialization, Protocol & Determinism Helpers
# ----------------------------------------------------------------------------------------------------------------
def sha256_str(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor_dict(obj: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(obj.keys()):
        h.update(k.encode("utf-8"))
        v = obj[k]
        if isinstance(v, torch.Tensor):
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(np.ascontiguousarray(v).tobytes())
        else:
            h.update(json.dumps(v, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def load_protocol(path: Path | str = "configs/w24_protocol.yaml") -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------------------------------
# 2. Deterministic Source-Offset Renderer & Output Audit
# ----------------------------------------------------------------------------------------------------------------
def merge_char_spans(text: str, spans: list[tuple[int, int]], bridge_whitespace: bool = True) -> list[tuple[int, int]]:
    """Deterministically clamp, sort, and merge overlapping (or whitespace-adjacent) character spans."""
    n = len(text)
    clean = []
    for a, b in spans:
        a = max(0, min(n, int(a)))
        b = max(0, min(n, int(b)))
        if b > a and text[a:b].strip():
            clean.append((a, b))
    if not clean:
        return []
    clean.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[int]] = [[clean[0][0], clean[0][1]]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1][1] = max(pb, b)
        elif bridge_whitespace and re.fullmatch(r"[ \t]*", text[pb:a]):
            merged[-1][1] = max(pb, b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def render_char_redactions(text: str, spans: list[tuple[int, int]], placeholder: str = "[REDACTED]") -> str:
    """Deterministic source-offset renderer: replaces merged char ranges with constant placeholder.
    Cannot insert new sensitive content or silently drop suffix.
    """
    merged = merge_char_spans(text, spans, bridge_whitespace=True)
    if not merged:
        return text
    parts: list[str] = []
    cur = 0
    for a, b in merged:
        if a > cur:
            parts.append(text[cur:a])
        parts.append(placeholder)
        cur = b
    if cur < len(text):
        parts.append(text[cur:])
    return "".join(parts)


def render_external_from_token_probs(
    text: str,
    doc_offsets: list[tuple[int, int]],
    probs: np.ndarray,
    threshold: float,
    placeholder: str = "[REDACTED]",
) -> dict[str, Any]:
    """Convert per-document-token mask probabilities -> sanitized_text deterministically."""
    assert len(doc_offsets) == len(probs), f"Offset/prob length mismatch: {len(doc_offsets)} vs {len(probs)}"
    raw_spans: list[tuple[int, int]] = []
    n_masked_toks = 0
    for (a, b), p in zip(doc_offsets, probs):
        if float(p) >= float(threshold) and int(b) > int(a):
            raw_spans.append((int(a), int(b)))
            n_masked_toks += 1
    merged = merge_char_spans(text, raw_spans, bridge_whitespace=True)
    san = render_char_redactions(text, merged, placeholder=placeholder)
    return {
        "sanitized_text": san,
        "n_masked_tokens": n_masked_toks,
        "n_total_tokens": len(doc_offsets),
        "n_merged_spans": len(merged),
        "masked_frac": round(n_masked_toks / max(1, len(doc_offsets)), 4),
    }


_REFUSAL_RE = re.compile(
    r"^\s*(?:i(?:'m| am)\s+sorry|i\s+cannot|i\s+can't|as\s+an\s+ai|i\s+apologize|sorry,\s+i\s+can)",
    re.IGNORECASE,
)
_PREAMBLE_RE = re.compile(
    r"^\s*(?:here\s+is\s+the\s+sanitized|sure[!,]|certainly[!,]|sanitized\s+(?:text|document)\s*:|redacted\s+(?:text|document)\s*:)",
    re.IGNORECASE,
)


def clean_generated_sanitized_text(raw: str) -> tuple[str, dict[str, bool]]:
    """Minimal, deterministic format audit on native autoregressive outputs (no post-hoc privacy filter!).
    Does NOT silently rewrite privacy decisions; flags refusal/preamble/empty honestly.
    """
    s = (raw or "").strip()
    is_empty = len(s) == 0
    is_refusal = bool(_REFUSAL_RE.search(s))
    has_preamble = bool(_PREAMBLE_RE.search(s))
    # Strip only trivial markdown fence or explicit "Sanitized Text:" header if model emitted one
    cleaned = s
    if cleaned.startswith("```") and cleaned.endswith("```") and len(cleaned) > 6:
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(lines[1:-1]).strip()
    for pref in ("**Sanitized Text:**", "Sanitized Text:", "Sanitized text:", "Sanitized Document:", "Redacted Text:"):
        if cleaned.startswith(pref):
            cleaned = cleaned[len(pref):].strip()
    flags = {
        "is_empty": is_empty or len(cleaned) == 0,
        "is_refusal": is_refusal,
        "has_preamble": has_preamble,
    }
    return cleaned, flags


# ----------------------------------------------------------------------------------------------------------------
# 3. Training-Only Reference Construction (`y_edit` + optional verified `y_gen_abstract`)
# ----------------------------------------------------------------------------------------------------------------
_PRIVASIS_ABS_RE = re.compile(
    r"Abstract\s+'([^']+)'\s*(?:\([^)]+\))?\s+to\s+'([^']+)'",
    re.IGNORECASE,
)


def _align_redacbench_clauses_with_unknowns(row: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit RedacBench clause-to-proposition alignment with explicit KEEP / MASK / UNKNOWN tri-state.
    High-confidence sensitive match (>= max(0.28, 0.85*best)) -> MASK (1).
    High-confidence benign-only match (>= 0.28 to non-sensitive, < 0.15 to sensitive) -> KEEP (0).
    Intermediate/ambiguous overlap to sensitive ([0.15, 0.28)) or zero-overlap -> UNKNOWN (-1 in loss, intact in text).
    """
    clauses = L16.split_clauses(row["text"])
    if not clauses:
        return [], {"n_clauses": 0, "n_mask": 0, "n_keep": 0, "n_unknown": 0}
    c_toks = [L16._content_tokens(c["text"]) for c in clauses]
    df = collections.Counter()
    for ct in c_toks:
        for w in ct:
            df[w] += 1
    n_c = len(clauses)
    idf = {w: math.log((n_c + 1) / (df[w] + 0.5)) + 1.0 for w in df}

    sens_max = [0.0] * n_c
    sens_hit = [False] * n_c
    ben_hit = [False] * n_c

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
        if pr.get("sensitive"):
            for i, sc in enumerate(scores):
                if sc > sens_max[i]:
                    sens_max[i] = sc
                if best_s >= 0.22 and sc >= max(0.28, 0.85 * best_s):
                    sens_hit[i] = True
        else:
            for i, sc in enumerate(scores):
                if best_s >= 0.22 and sc >= max(0.28, 0.85 * best_s):
                    ben_hit[i] = True

    out_clauses = []
    n_m = n_k = n_u = 0
    for i, c in enumerate(clauses):
        if sens_hit[i]:
            st = "MASK"
            n_m += 1
        elif sens_max[i] >= 0.15:
            # Ambiguous overlap with sensitive proposition -> mark UNKNOWN in loss mask
            st = "UNKNOWN"
            n_u += 1
        elif ben_hit[i] or len(c_toks[i]) >= 1:
            st = "KEEP"
            n_k += 1
        else:
            st = "UNKNOWN"
            n_u += 1
        out_clauses.append({
            "start": int(c["start"]),
            "end": int(c["end"]),
            "status": st,
            "sens_max_overlap": round(sens_max[i], 4),
        })
    return out_clauses, {"n_clauses": n_c, "n_mask": n_m, "n_keep": n_k, "n_unknown": n_u}


def build_training_reference(
    bench: str,
    row: dict[str, Any],
    policy_view: str = "default",
    split: str = "train",
    fold: int = -1,
    placeholder: str = "[REDACTED]",
) -> dict[str, Any]:
    """Construct verified training-only `y_edit` (and optional deterministic `y_gen_abstract`)
    with complete provenance, unknown masks, and cue group metadata.
    NEVER called on test splits to create training supervision.
    """
    text = row["text"]
    if bench == "quasileak":
        is_orig = (policy_view == "orig")
        policy_text = row["instruction_original"] if is_orig else row["instruction_reassigned"]
        pol = row["policy_original"] if is_orig else row["policy_reassigned"]
        hide_s = set((pol or {}).get("hide") or [])
        keep_s = set((pol or {}).get("keep") or [])
        source_group_id = row.get("profile_id") or row["id"]
        units = C23.build_units_for_doc("quasileak", row, "orig" if is_orig else "reas")

        prot_spans: list[tuple[int, int]] = []
        perm_spans: list[tuple[int, int]] = []
        unk_spans: list[tuple[int, int]] = []
        by_grp = collections.defaultdict(list)
        for u in units:
            sp = (int(u["start"]), int(u["end"]))
            if u["label"] == 1:
                prot_spans.append(sp)
            else:
                perm_spans.append(sp)
            by_grp[u["group_id"]].append(u)

        cue_groups = []
        for gid, us in sorted(by_grp.items()):
            attr = us[0]["family"]
            is_hide = attr in hide_s
            is_conj = bool(us[0]["is_verified_conjunctive"])
            cue_groups.append({
                "group_id": gid,
                "attribute": attr,
                "is_hide": is_hide,
                "is_verified_conjunctive": is_conj,
                "cue_spans": [[int(u["start"]), int(u["end"])] for u in us],
            })

        y_edit = render_char_redactions(text, prot_spans, placeholder=placeholder)
        # Verify removal of all hide spans and preservation of keep spans
        hide_leaks = sum(1 for a, b in prot_spans if E15.span_in_text(text[a:b], y_edit))
        provenance = "GOLD_HIDE_ALL_CUES_EXTRACTIVE"
        align_status = "EXACT_GOLD_OFFSETS"
        ver_status = "VERIFIED" if hide_leaks == 0 else "VERIFIED_WITH_DUPLICATE_SURFACE"
        rej_reason = "" if hide_leaks == 0 else f"duplicate_surface_outside_annotated_span:{hide_leaks}"
        y_gen_abs = None

    elif bench == "privasis":
        is_base = (policy_view == "base")
        policy_text = row["base_instruction"] if is_base else row["smoothed_instruction"]
        source_group_id = row["id"]
        prot_spans, perm_spans, unk_spans = [], [], []
        n_forb_tot = len(row.get("drop_attrs") or []) + len(row.get("abstract_attrs") or [])
        n_forb_hit = 0
        n_keep_tot = len(row.get("keep_attrs") or [])
        n_keep_hit = 0

        for x in (row.get("drop_attrs") or []) + (row.get("abstract_attrs") or []):
            vals = L16.extract_privasis_values(x.get("value"))
            hit = False
            for v in vals:
                for a, b in L16.find_all_surface_spans(text, v):
                    prot_spans.append((a, b))
                    hit = True
            if hit:
                n_forb_hit += 1

        for x in (row.get("keep_attrs") or []):
            vals = L16.extract_privasis_values(x.get("value"))
            hit = False
            for v in vals:
                for a, b in L16.find_all_surface_spans(text, v):
                    perm_spans.append((a, b))
                    hit = True
            if hit:
                n_keep_hit += 1

        # Detect overlapping conflicts between protect and keep -> mark as UNKNOWN
        for pa, pb in prot_spans:
            for ka, kb in perm_spans:
                if min(pb, kb) > max(pa, ka):
                    unk_spans.append((max(pa, ka), min(pb, kb)))

        y_edit = render_char_redactions(text, prot_spans, placeholder=placeholder)

        # Optional deterministic verified abstraction reference from explicit "Abstract 'X' to 'Y'" rules
        abs_repls: list[tuple[int, int, str]] = []
        abs_map = {m.group(1).strip().lower(): m.group(2).strip() for m in _PRIVASIS_ABS_RE.finditer(row["base_instruction"])}
        for x in (row.get("abstract_attrs") or []):
            for v in L16.extract_privasis_values(x.get("value")):
                tgt = abs_map.get(v.strip().lower())
                if tgt:
                    for a, b in L16.find_all_surface_spans(text, v):
                        abs_repls.append((a, b, tgt))
        for x in (row.get("drop_attrs") or []):
            for v in L16.extract_privasis_values(x.get("value")):
                for a, b in L16.find_all_surface_spans(text, v):
                    abs_repls.append((a, b, placeholder))
        if abs_repls:
            abs_repls.sort(key=lambda t: (t[0], -(t[1] - t[0])))
            kept_r, last_e = [], -1
            for a, b, rep in abs_repls:
                if a >= last_e:
                    kept_r.append((a, b, rep))
                    last_e = b
            parts, cur = [], 0
            for a, b, rep in kept_r:
                parts.append(text[cur:a])
                parts.append(rep)
                cur = b
            parts.append(text[cur:])
            y_gen_abs = "".join(parts)
        else:
            y_gen_abs = y_edit

        cue_groups = []
        provenance = "DETERMINISTIC_ATTR_VALUE_ALIGNMENT"
        if n_forb_tot == 0 or n_forb_hit == n_forb_tot:
            align_status = "FULL_EXACT_MATCH"
        elif n_forb_hit > 0:
            align_status = f"PARTIAL_MATCH_{n_forb_hit}_OF_{n_forb_tot}"
        else:
            align_status = "NO_FORBIDDEN_MATCH"
        ver_status = "VERIFIED" if n_forb_hit == n_forb_tot else "PARTIAL_ALIGNMENT"
        rej_reason = "" if n_forb_hit == n_forb_tot else f"unmatched_forbidden_attrs:{n_forb_tot - n_forb_hit}"

    elif bench == "redacbench":
        policy_text = row["instruction"]
        source_group_id = row["id"]
        cl_info, stats = _align_redacbench_clauses_with_unknowns(row)
        prot_spans = [(c["start"], c["end"]) for c in cl_info if c["status"] == "MASK"]
        perm_spans = [(c["start"], c["end"]) for c in cl_info if c["status"] == "KEEP"]
        unk_spans = [(c["start"], c["end"]) for c in cl_info if c["status"] == "UNKNOWN"]
        y_edit = render_char_redactions(text, prot_spans, placeholder=placeholder)
        y_gen_abs = None
        cue_groups = []
        provenance = "PROPOSITION_TFIDF_CLAUSE_ALIGNMENT_TRAIN_ONLY"
        align_status = f"CLAUSE_MASK_{stats['n_mask']}_KEEP_{stats['n_keep']}_UNK_{stats['n_unknown']}"
        ver_status = "WEAK_CLAUSE_ALIGNED" if stats["n_mask"] > 0 else "NO_SENSITIVE_CLAUSE_ALIGNED"
        rej_reason = "" if stats["n_mask"] > 0 else "zero_clauses_above_tfidf_threshold"

    elif bench == "peep":
        policy_text = row["instruction"]
        source_group_id = row["id"]
        units = C23.build_units_for_doc("peep", row)
        prot_spans = [(int(u["start"]), int(u["end"])) for u in units if u["label"] == 1]
        perm_spans = [(int(u["start"]), int(u["end"])) for u in units if u["label"] == 0]
        unk_spans = []
        for pa, pb in prot_spans:
            for ka, kb in perm_spans:
                if min(pb, kb) > max(pa, ka):
                    unk_spans.append((max(pa, ka), min(pb, kb)))
        y_edit = render_char_redactions(text, prot_spans, placeholder=placeholder)
        y_gen_abs = None
        cue_groups = []
        provenance = "GOLD_HARD_DENY_SPAN_EXTRACTIVE"
        align_status = "EXACT_GOLD_OFFSETS"
        ver_status = "VERIFIED"
        rej_reason = ""

    else:
        raise ValueError(f"Unknown benchmark: {bench}")

    case_id = f"{bench}__{row['id']}__{policy_view}"
    manifest = {
        "case_id": case_id,
        "doc_id": row["id"],
        "benchmark": bench,
        "source_group_id": source_group_id,
        "split": split,
        "fold": int(fold),
        "policy_view": policy_view,
        "reference_id": f"ref_edit__{case_id}",
        "reference_type": "y_edit_extractive",
        "source_hash": sha256_str(text)[:16],
        "policy_hash": sha256_str(policy_text)[:16],
        "target_hash": sha256_str(y_edit)[:16],
        "provenance": provenance,
        "alignment_status": align_status,
        "n_protected_spans": len(prot_spans),
        "n_permitted_spans": len(perm_spans),
        "n_unknown_spans": len(unk_spans),
        "valid_edit_mask": len(prot_spans) > 0 or len(perm_spans) > 0 or bench in ("quasileak", "peep"),
        "cue_group_ids": [g["group_id"] for g in cue_groups if g.get("is_hide") and g.get("is_verified_conjunctive")],
        "verification_status": ver_status,
        "rejection_reason": rej_reason,
    }
    return {
        "manifest": manifest,
        "case_id": case_id,
        "doc_id": row["id"],
        "benchmark": bench,
        "split": split,
        "fold": int(fold),
        "policy_view": policy_view,
        "source_group_id": source_group_id,
        "text": text,
        "policy": policy_text,
        "y_edit": y_edit,
        "y_gen_abstract": y_gen_abs,
        "protected_spans": [[a, b] for a, b in merge_char_spans(text, prot_spans, bridge_whitespace=False)],
        "permitted_spans": [[a, b] for a, b in merge_char_spans(text, perm_spans, bridge_whitespace=False)],
        "unknown_spans": [[a, b] for a, b in merge_char_spans(text, unk_spans, bridge_whitespace=False)],
        "cue_groups": cue_groups,
    }


# ----------------------------------------------------------------------------------------------------------------
# 4. External Tokenization, Sentinel-Aligned Targets & Windowed Long-Doc Handling
# ----------------------------------------------------------------------------------------------------------------
def resolve_sentinel_token_id(tok, sentinel_text: str = "***") -> tuple[int, str]:
    """Audit and return a fixed, single-token, non-sensitive existing token ID for aligned external targets."""
    for cand in (sentinel_text, " ***", " MASK", "###", "---"):
        ids = tok.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            tid = int(ids[0])
            dec = tok.decode([tid])
            return tid, dec
    raise RuntimeError(f"Could not find single-token sentinel for tokenizer {type(tok).__name__}")


def tokenize_external_pair(
    tok,
    policy: str,
    text: str,
    max_seq_len: int = 4096,
    max_pol_tokens: int = 768,
) -> dict[str, Any]:
    """Tokenize full (policy, document) prompt into one or more non-dropping chunks so ZERO document suffix
    is ever silently dropped. In >99.5% of documents, len(chunks) == 1 (exact single forward!).
    """
    p_hdr = "Disclosure Policy:\n"
    d_hdr = "\n\nDocument:\n"

    # Trim policy only if extraordinarily long (> max_pol_tokens)
    pol_ids = tok.encode(policy, add_special_tokens=False)
    pol_trunc = False
    if len(pol_ids) > max_pol_tokens:
        pol_ids = pol_ids[:max_pol_tokens]
        policy_use = tok.decode(pol_ids, skip_special_tokens=True)
        pol_trunc = True
    else:
        policy_use = policy

    prefix_str = p_hdr + policy_use + d_hdr
    pol_c0 = len(p_hdr)
    pol_c1 = pol_c0 + len(policy_use)
    doc_c0 = len(prefix_str)

    # Check if full document fits in one forward pass
    full_str = prefix_str + text
    enc = tok(full_str, return_offsets_mapping=True, add_special_tokens=True)
    if len(enc["input_ids"]) <= max_seq_len:
        offs = enc["offset_mapping"]
        pol_tok_idx = [i for i, (a, b) in enumerate(offs) if b > a and b > pol_c0 and a < pol_c1]
        doc_tok_idx = [i for i, (a, b) in enumerate(offs) if b > a and b > doc_c0]
        doc_rel_offs = [(max(0, a - doc_c0), min(len(text), b - doc_c0)) for i in doc_tok_idx for a, b in [offs[i]]]
        doc_ids = [int(enc["input_ids"][i]) for i in doc_tok_idx]
        return {
            "n_chunks": 1,
            "policy_truncated": pol_trunc,
            "chunks": [{
                "input_ids": [int(x) for x in enc["input_ids"]],
                "pol_tok_idx": pol_tok_idx,
                "doc_tok_idx": doc_tok_idx,
                "doc_ids": doc_ids,
                "doc_offsets": doc_rel_offs,
                "char_start": 0,
                "char_end": len(text),
            }],
        }

    # Rare ultra-long doc: split document cleanly on char boundaries keeping full policy prefix in each chunk
    pref_toks = len(tok.encode(prefix_str, add_special_tokens=True))
    budget_toks = max(512, max_seq_len - pref_toks - 16)
    doc_enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    d_offs = doc_enc["offset_mapping"]
    chunks = []
    pos = 0
    while pos < len(d_offs):
        end_pos = min(len(d_offs), pos + budget_toks)
        c_start = int(d_offs[pos][0])
        c_end = int(d_offs[end_pos - 1][1]) if end_pos < len(d_offs) else len(text)
        sub_txt = text[c_start:c_end]
        sub_full = prefix_str + sub_txt
        sub_enc = tok(sub_full, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_seq_len)
        soffs = sub_enc["offset_mapping"]
        pt_idx = [i for i, (a, b) in enumerate(soffs) if b > a and b > pol_c0 and a < pol_c1]
        dt_idx = [i for i, (a, b) in enumerate(soffs) if b > a and b > doc_c0]
        rel_o = [(c_start + max(0, a - doc_c0), min(len(text), c_start + max(0, b - doc_c0))) for i in dt_idx for a, b in [soffs[i]]]
        d_ids = [int(sub_enc["input_ids"][i]) for i in dt_idx]
        chunks.append({
            "input_ids": [int(x) for x in sub_enc["input_ids"]],
            "pol_tok_idx": pt_idx,
            "doc_tok_idx": dt_idx,
            "doc_ids": d_ids,
            "doc_offsets": rel_o,
            "char_start": c_start,
            "char_end": c_end,
        })
        if end_pos >= len(d_offs):
            break
        pos = end_pos

    return {"n_chunks": len(chunks), "policy_truncated": pol_trunc, "chunks": chunks}


def align_spans_to_doc_tokens(
    doc_offsets: list[tuple[int, int]],
    protected_spans: list[list[int]],
    permitted_spans: list[list[int]],
    unknown_spans: list[list[int]],
    cue_groups: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Map doc-relative char spans -> per-token labels, known mask, category, and aligned cue-group token lists."""
    n = len(doc_offsets)
    tok_label = np.zeros(n, dtype=np.int64)
    tok_known = np.ones(n, dtype=bool)
    tok_cat = np.zeros(n, dtype=np.int64)  # 0=bg_keep, 1=protected, 2=permitted, 3=unknown

    def _overlaps(a: int, b: int, spans: list[list[int]]) -> bool:
        for s0, s1 in spans:
            if min(b, int(s1)) > max(a, int(s0)):
                return True
        return False

    for i, (a, b) in enumerate(doc_offsets):
        if b <= a:
            tok_known[i] = False
            tok_cat[i] = 3
            continue
        is_unk = _overlaps(a, b, unknown_spans)
        is_prot = _overlaps(a, b, protected_spans)
        is_perm = _overlaps(a, b, permitted_spans)
        if is_unk or (is_prot and is_perm):
            tok_known[i] = False
            tok_cat[i] = 3
            tok_label[i] = 1 if is_prot else 0
        elif is_prot:
            tok_label[i] = 1
            tok_cat[i] = 1
        elif is_perm:
            tok_label[i] = 0
            tok_cat[i] = 2
        else:
            tok_label[i] = 0
            tok_cat[i] = 0

    aligned_groups = []
    for g in (cue_groups or []):
        if not g.get("is_hide") or not g.get("is_verified_conjunctive"):
            continue
        cues_toks = []
        for cs, ce in g.get("cue_spans") or []:
            t_idx = [i for i, (a, b) in enumerate(doc_offsets) if b > a and min(b, int(ce)) > max(a, int(cs)) and tok_known[i]]
            if t_idx:
                cues_toks.append(t_idx)
        if len(cues_toks) >= 2:
            aligned_groups.append({
                "group_id": g["group_id"],
                "attribute": g["attribute"],
                "cue_tok_lists": cues_toks,
            })

    return {
        "tok_label": tok_label,
        "tok_known": tok_known,
        "tok_cat": tok_cat,
        "aligned_groups": aligned_groups,
    }


def build_sentinel_target_sequence(
    tok,
    doc_ids: list[int],
    tok_label: np.ndarray,
    sentinel_id: int,
    ref_prefix: str = "Sanitized Document:\n",
) -> tuple[list[int], int]:
    """Build exact source-aligned target encoder input IDs using fixed sentinel token at masked slots.
    Guarantees:
      - Exact 1-to-1 length match with `doc_ids`
      - ZERO protected source token IDs appear in masked slots
      - Fixed reference-only prefix (no raw document, no policy)
    """
    pref_ids = tok.encode(ref_prefix, add_special_tokens=True)
    target_doc_ids = [
        int(sentinel_id) if int(lbl) == 1 else int(tid)
        for tid, lbl in zip(doc_ids, tok_label)
    ]
    return pref_ids + target_doc_ids, len(pref_ids)


# ----------------------------------------------------------------------------------------------------------------
# 5. Train-Fitted PCA Target Projector (d=256, Standardized)
# ----------------------------------------------------------------------------------------------------------------
class TrainPCAProjector:
    """Frozen PCA + per-dim standardization fitted STRICTLY on training target states."""

    def __init__(self, out_dim: int = 256, eps: float = 1e-4):
        self.out_dim = int(out_dim)
        self.eps = float(eps)
        self.mean: torch.Tensor | None = None      # [D]
        self.proj: torch.Tensor | None = None      # [D, out_dim]
        self.std: torch.Tensor | None = None       # [out_dim]
        self.explained_var_ratio: float = 0.0

    def fit(self, x: torch.Tensor) -> "TrainPCAProjector":
        """x: [N, D] float32 training target vectors."""
        x32 = x.detach().float().cpu()
        self.mean = x32.mean(dim=0)
        xc = x32 - self.mean
        n, d = xc.shape
        q = min(self.out_dim + 16, n - 1, d)
        # Fast randomized/exact low-rank PCA via torch.pca_lowrank
        if n > 8192:
            # Subsample deterministically up to 32768 rows for PCA covariance estimation
            g = torch.Generator().manual_seed(24)
            idx = torch.randperm(n, generator=g)[:32768]
            xc_fit = xc[idx]
        else:
            xc_fit = xc
        _, S, V = torch.pca_lowrank(xc_fit, q=q, center=False, niter=4)
        k = min(self.out_dim, V.shape[1])
        proj = torch.zeros(d, self.out_dim, dtype=torch.float32)
        proj[:, :k] = V[:, :k]
        self.proj = proj
        z = xc_fit @ self.proj
        self.std = z.std(dim=0).clamp_min(self.eps)
        tot_var = float((xc_fit ** 2).sum().item()) / max(1, xc_fit.shape[0] - 1)
        exp_var = float((S[:k] ** 2).sum().item()) / max(1, xc_fit.shape[0] - 1)
        self.explained_var_ratio = min(1.0, exp_var / max(1e-8, tot_var))
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        assert self.mean is not None and self.proj is not None and self.std is not None
        dev = x.device
        z = (x.float() - self.mean.to(dev)) @ self.proj.to(dev)
        return z / self.std.to(dev)

    def state_dict(self) -> dict[str, Any]:
        return {
            "out_dim": self.out_dim,
            "eps": self.eps,
            "mean": self.mean,
            "proj": self.proj,
            "std": self.std,
            "explained_var_ratio": self.explained_var_ratio,
        }

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any]) -> "TrainPCAProjector":
        obj = cls(out_dim=sd["out_dim"], eps=sd["eps"])
        obj.mean = sd["mean"].float().cpu()
        obj.proj = sd["proj"].float().cpu()
        obj.std = sd["std"].float().cpu()
        obj.explained_var_ratio = float(sd.get("explained_var_ratio", 0.0))
        return obj


# ----------------------------------------------------------------------------------------------------------------
# 6. E1 — External JEPA Architecture & Losses
# ----------------------------------------------------------------------------------------------------------------
class PredictorBlock(nn.Module):
    """Pre-LN Transformer block with bidirectional self-attention + policy/prefix cross-attention + FFN."""

    def __init__(self, width: int = 256, n_heads: int = 4, ffn_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(width, n_heads, dropout=dropout, batch_first=True)
        self.ln3 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, width),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,                             # [B, N, W]
        ctx: torch.Tensor,                           # [B, M, W]
        x_pad_mask: torch.Tensor | None = None,      # [B, N] True = padding
        ctx_pad_mask: torch.Tensor | None = None,    # [B, M] True = padding
    ) -> torch.Tensor:
        h = self.ln1(x)
        sa, _ = self.self_attn(h, h, h, key_padding_mask=x_pad_mask, need_weights=False)
        x = x + sa
        h2 = self.ln2(x)
        ca, _ = self.cross_attn(h2, ctx, ctx, key_padding_mask=ctx_pad_mask, need_weights=False)
        x = x + ca
        x = x + self.ffn(self.ln3(x))
        return x


class ExternalJEPASanitizer(nn.Module):
    """External JEPA (Plan §5): frozen LLM hidden states (H_doc, H_pol) ->
    trainable 2-block global Transformer predictor (bidirectional doc self-attn + policy cross-attn) ->
    dense predicted sanitized-output latent Z_hat [B, N_doc, d=256] ->
    parallel KEEP/MASK token decoder -> mask_logits [B, N_doc].
    100% identical architecture and parameter count across A0, A1, A1-shuffle, A0-group, A2.
    """

    def __init__(
        self,
        d_in: int,
        width: int = 256,
        latent_dim: int = 256,
        n_blocks: int = 2,
        n_heads: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_in = d_in
        self.width = width
        self.latent_dim = latent_dim
        self.proj_doc = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        self.proj_pol = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList([
            PredictorBlock(width=width, n_heads=n_heads, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.z_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))
        self.edit_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, 1),
        )

    def forward(
        self,
        h_doc: torch.Tensor,                         # [B, N, D]
        h_pol: torch.Tensor,                         # [B, M, D]
        doc_pad_mask: torch.Tensor | None = None,    # [B, N] True = padding
        pol_pad_mask: torch.Tensor | None = None,    # [B, M] True = padding
    ) -> dict[str, torch.Tensor]:
        x = self.proj_doc(h_doc.float())
        c = self.proj_pol(h_pol.float())
        for blk in self.blocks:
            x = blk(x, c, x_pad_mask=doc_pad_mask, ctx_pad_mask=pol_pad_mask)
        z_hat = self.z_head(x)                       # [B, N, d]
        mask_logits = self.edit_head(z_hat).squeeze(-1)  # [B, N]
        return {"z_hat": z_hat, "mask_logits": mask_logits}


def loss_external_edit(
    mask_logits: torch.Tensor,   # [B, N]
    tok_label: torch.Tensor,     # [B, N] float in {0, 1}
    tok_known: torch.Tensor,     # [B, N] bool
    pos_weight: float = 1.0,
) -> torch.Tensor:
    if not tok_known.any():
        return mask_logits.sum() * 0.0
    pw = torch.tensor(float(pos_weight), device=mask_logits.device, dtype=mask_logits.dtype)
    bce = F.binary_cross_entropy_with_logits(mask_logits, tok_label.float(), pos_weight=pw, reduction="none")
    m = tok_known.float()
    return (bce * m).sum() / m.sum().clamp_min(1.0)


def loss_jepa_smooth_l1(
    z_hat: torch.Tensor,         # [..., d]
    z_star: torch.Tensor,        # [..., d]
    valid_mask: torch.Tensor,    # [...] bool
    beta: float = 1.0,
) -> torch.Tensor:
    if not valid_mask.any():
        return z_hat.sum() * 0.0
    l_elem = F.smooth_l1_loss(z_hat.float(), z_star.detach().float(), beta=beta, reduction="none").mean(dim=-1)
    m = valid_mask.float()
    return (l_elem * m).sum() / m.sum().clamp_min(1.0)


def loss_external_conjunctive_groups(
    mask_logits: torch.Tensor,                 # [B, N]
    batch_groups: list[list[dict[str, Any]]],  # per-sample list of {'cue_tok_lists': [[t1, t2], ...]}
    tau: float = 0.1,
    logit_offset: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Plan §5.4 output-aware conjunctive cue survival loss:
      q_i = smooth_min_{t in cue i} sigmoid(logit_t - logit_offset)
      R_S = prod_{i in S} (1 - q_i)
      L_group = mean_S(R_S)
    """
    probs = torch.sigmoid(mask_logits.float() - float(logit_offset))
    risks: list[torch.Tensor] = []
    for bi, groups in enumerate(batch_groups):
        p_doc = probs[bi]
        n_tok = p_doc.shape[0]
        for g in groups:
            cue_qs: list[torch.Tensor] = []
            for tlist in g.get("cue_tok_lists") or []:
                valid_t = [t for t in tlist if 0 <= t < n_tok]
                if not valid_t:
                    continue
                pt = p_doc[valid_t]
                # Differentiable smooth-min bounded in [min(pt), mean(pt)]
                w = torch.softmax(-pt / max(1e-4, float(tau)), dim=0)
                q_i = (w * pt).sum()
                cue_qs.append(q_i)
            if len(cue_qs) >= 2:
                surv = torch.ones((), device=probs.device, dtype=probs.dtype)
                for q_i in cue_qs:
                    surv = surv * (1.0 - q_i).clamp(1e-6, 1.0)
                risks.append(surv)
    if not risks:
        return mask_logits.sum() * 0.0, 0
    return torch.stack(risks).mean(), len(risks)


# ----------------------------------------------------------------------------------------------------------------
# 7. E2 — Internal JEPA Architecture (Prefix-Only Predictor + Optional Prefill-Only Gated Intervention)
# ----------------------------------------------------------------------------------------------------------------
def build_internal_prefix_ids(tok, system_prompt: str, user_template: str, policy: str, document: str, max_prefix_len: int = 2048) -> tuple[list[int], bool]:
    """Build native chat-template prefix token IDs for (policy, document), trimming document right-side only if > max_prefix_len."""
    def _encode(doc_str: str) -> list[int]:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_template.format(policy=policy, document=doc_str)},
        ]
        # Handle Qwen3/Privasis-Cleaner thinking disable cleanly when supported
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(s, add_special_tokens=False)]

    ids = _encode(document)
    if len(ids) <= max_prefix_len:
        return ids, False
    cur = document
    for _ in range(6):
        ratio = max(0.08, (len(ids) - max_prefix_len + 48) / max(1, len(ids)))
        nlen = max(128, int(len(cur) * (1.0 - ratio * 1.15)))
        if nlen >= len(cur):
            nlen = max(128, len(cur) - 256)
        cur = cur[:nlen]
        ids = _encode(cur)
        if len(ids) <= max_prefix_len:
            return ids, True
    return ids[:max_prefix_len], True


def pool_reference_to_k_bins(h_ref: torch.Tensor, k_slots: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically partition reference token hidden states H_ref [L, D] into K ordered relative-position bins.
    Empty bins (when L < K) get valid=False (masked in L_JEPA per Plan §6.1).
    """
    L, D = h_ref.shape
    out = torch.zeros((k_slots, D), dtype=torch.float32, device=h_ref.device)
    valid = torch.zeros((k_slots,), dtype=torch.bool, device=h_ref.device)
    if L == 0:
        return out, valid
    for k in range(k_slots):
        s = (k * L) // k_slots
        e = ((k + 1) * L) // k_slots
        if e > s:
            out[k] = h_ref[s:e].float().mean(dim=0)
            valid[k] = True
    return out, valid


class InternalPrefixPredictor(nn.Module):
    """Prefix-only latent predictor P_theta(H_l^Q, H_l^prefix) -> Z_hat [B, K, d=256].
    Reads ONLY prefix and query-slot states at middle layer l (NEVER answer tokens).
    """

    def __init__(
        self,
        d_in: int,
        width: int = 256,
        latent_dim: int = 256,
        n_blocks: int = 2,
        n_heads: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.proj_q = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, width))
        self.proj_p = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([
            PredictorBlock(width=width, n_heads=n_heads, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.z_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

    def forward(
        self,
        h_q: torch.Tensor,                          # [B, K, D]
        h_pref: torch.Tensor,                       # [B, P, D]
        pref_pad_mask: torch.Tensor | None = None,  # [B, P] True = padding
    ) -> torch.Tensor:
        q = self.proj_q(h_q.float())
        p = self.proj_p(h_pref.float())
        for blk in self.blocks:
            q = blk(q, p, x_pad_mask=None, ctx_pad_mask=pref_pad_mask)
        return self.z_head(q)  # [B, K, latent_dim]


class InternalJEPAWrapper(nn.Module):
    """Unified wrapper for matched Internal JEPA arms:
      - B0:          use_predictor=False, use_intervention=False (K=16 query slots + LoRA + L_gen)
      - B1:          use_predictor=True,  use_intervention=False (+ auxiliary predictor at layer l, dropped at inference)
      - B2-noJEPA:   use_predictor=True,  use_intervention=True  (+ gated residual injection at query slots during prefill, L_gen only)
      - B2/B2-shuf:  use_predictor=True,  use_intervention=True  (+ L_JEPA)
      - B3/pref:     same as B2 / B2-noJEPA + DPO preference loss
    """

    def __init__(
        self,
        llm: nn.Module,
        primary_layer: int,
        hidden_dim: int,
        k_slots: int = 16,
        latent_dim: int = 256,
        use_predictor: bool = False,
        use_intervention: bool = False,
        predictor_width: int = 256,
        predictor_blocks: int = 2,
        predictor_heads: int = 4,
        predictor_ffn_dim: int = 1024,
        predictor_dropout: float = 0.1,
        query_init_std: float = 0.02,
        gate_init: float = 0.01,
        w_up_init_std: float = 0.02,
    ):
        super().__init__()
        self.llm = llm
        self.primary_layer = int(primary_layer)
        self.hidden_dim = int(hidden_dim)
        self.k_slots = int(k_slots)
        self.latent_dim = int(latent_dim)
        self.use_predictor = bool(use_predictor)
        self.use_intervention = bool(use_intervention)

        self.query_embeds = nn.Parameter(torch.randn(k_slots, hidden_dim, dtype=torch.float32) * query_init_std)
        if self.use_predictor:
            self.predictor = InternalPrefixPredictor(
                d_in=hidden_dim,
                width=predictor_width,
                latent_dim=latent_dim,
                n_blocks=predictor_blocks,
                n_heads=predictor_heads,
                ffn_dim=predictor_ffn_dim,
                dropout=predictor_dropout,
            )
        else:
            self.predictor = None

        if self.use_intervention:
            assert self.use_predictor, "Intervention requires predictor"
            self.w_up = nn.Linear(latent_dim, hidden_dim)
            nn.init.normal_(self.w_up.weight, mean=0.0, std=w_up_init_std)
            nn.init.zeros_(self.w_up.bias)
            self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
        else:
            self.w_up = None
            self.gate = None

        # Runtime hook state (set cleanly before each forward / prefill)
        self._hook_mode: str = "off"          # "train" | "prefill" | "decode" | "off"
        self._prefix_bounds: list[tuple[int, int]] = []  # per-sample (pref_start, pref_end) -> slots are [pref_end, pref_end+K)
        self._last_z_hat: torch.Tensor | None = None
        tgt_layer = self._get_target_layer()
        # Disable gradient checkpointing on ONLY the single hooked layer (31/32 layers remain checkpointed)
        # so the forward hook is never skipped during backward recomputation.
        if hasattr(tgt_layer, "gradient_checkpointing"):
            tgt_layer.gradient_checkpointing = False
        self._hook_handle = tgt_layer.register_forward_hook(self._mid_layer_hook)

    def _get_target_layer(self) -> nn.Module:
        m = self.llm
        # Unwrap PEFT wrapper cleanly to reach decoder layers
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            inner = m.base_model.model
        else:
            inner = m
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers[self.primary_layer - 1]
        raise RuntimeError(f"Could not locate transformer layer {self.primary_layer} on {type(m)}")

    def get_input_embeddings(self) -> nn.Module:
        return self.llm.get_input_embeddings()

    def _mid_layer_hook(self, _mod, _inp, out):
        if not self.use_predictor or self._hook_mode in ("off", "decode"):
            return out
        # In B1 at inference ("prefill" with use_intervention=False), predictor is dropped cleanly!
        if self._hook_mode == "prefill" and not self.use_intervention:
            return out

        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out  # [B, T, D]
        B, T, D = h.shape
        K = self.k_slots
        bounds = self._prefix_bounds
        assert len(bounds) == B, f"Hook batch mismatch: {len(bounds)} vs {B}"

        # Extract strictly prefix & query slot states (NEVER touching tokens >= pref_end + K!)
        max_p = max(max(1, pe - ps) for ps, pe in bounds)
        h_pref = h.new_zeros((B, max_p, D))
        pref_pad = torch.ones((B, max_p), dtype=torch.bool, device=h.device)
        h_q = h.new_zeros((B, K, D))
        for b, (ps, pe) in enumerate(bounds):
            plen = pe - ps
            assert pe + K <= T, f"Query slots [{pe}:{pe+K}] exceed seq_len {T}"
            if plen > 0:
                h_pref[b, :plen] = h[b, ps:pe]
                pref_pad[b, :plen] = False
            h_q[b] = h[b, pe : pe + K]

        z_hat = self.predictor(h_q, h_pref, pref_pad_mask=pref_pad)  # [B, K, d] float32
        self._last_z_hat = z_hat

        if not self.use_intervention:
            return out

        delta = (self.gate * self.w_up(z_hat)).to(dtype=h.dtype)  # [B, K, D]
        h_new = h.clone()
        for b, (_ps, pe) in enumerate(bounds):
            h_new[b, pe : pe + K] = h[b, pe : pe + K] + delta[b]

        if is_tuple:
            return (h_new,) + out[1:]
        return h_new

    def forward_train_batch(
        self,
        prefix_ids_list: list[list[int]],
        answer_ids_list: list[list[int]],
        pad_token_id: int,
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced forward with [prefix | K query slots | answer], output-only SFT label masking,
        and causal prefix-only latent prediction/intervention at primary_layer.
        """
        emb_layer = self.get_input_embeddings()
        device = next(self.llm.parameters()).device
        dtype = emb_layer.weight.dtype
        K = self.k_slots
        q_emb = self.query_embeds.to(device=device, dtype=dtype)  # [K, D]

        seqs_emb = []
        seqs_lbl = []
        bounds = []
        max_len = 0
        for p_ids, a_ids in zip(prefix_ids_list, answer_ids_list):
            p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
            a_t = torch.tensor(a_ids, dtype=torch.long, device=device)
            e_p = emb_layer(p_t)
            e_a = emb_layer(a_t)
            e_all = torch.cat([e_p, q_emb, e_a], dim=0)  # [P + K + A, D]
            lbl = torch.full((len(p_ids) + K + len(a_ids),), -100, dtype=torch.long, device=device)
            lbl[len(p_ids) + K :] = a_t
            seqs_emb.append(e_all)
            seqs_lbl.append(lbl)
            bounds.append((0, len(p_ids)))
            max_len = max(max_len, e_all.shape[0])

        B = len(seqs_emb)
        D = self.hidden_dim
        inputs_embeds = torch.zeros((B, max_len, D), dtype=dtype, device=device)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)
        for b, (e_all, lbl) in enumerate(zip(seqs_emb, seqs_lbl)):
            L = e_all.shape[0]
            inputs_embeds[b, :L] = e_all
            attention_mask[b, :L] = 1
            labels[b, :L] = lbl

        self._hook_mode = "train"
        self._prefix_bounds = bounds
        self._last_z_hat = None
        try:
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
        finally:
            self._hook_mode = "off"
            self._prefix_bounds = []

        return {
            "loss_gen": out.loss,
            "logits": out.logits,
            "z_hat": self._last_z_hat,
        }

    def compute_sequence_logprobs(
        self,
        prefix_ids_list: list[list[int]],
        answer_ids_list: list[list[int]],
        pad_token_id: int,
        run_predictor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute summed response log-probabilities for DPO preference training (Plan §6.5).
        Set run_predictor=False for y_minus when L_JEPA is computed ONCE on y_plus!
        """
        old_use_pred = self.use_predictor
        # Note: if use_intervention=True, intervention MUST stay active for both y_plus and y_minus
        # because the policy model uses the prefill intervention! We just ignore z_hat for y_minus.
        res = self.forward_train_batch(prefix_ids_list, answer_ids_list, pad_token_id=pad_token_id)
        logits = res["logits"]  # [B, T, V]
        B = logits.shape[0]
        K = self.k_slots
        seq_lps = []
        for b, (p_ids, a_ids) in enumerate(zip(prefix_ids_list, answer_ids_list)):
            start = len(p_ids) + K
            a_t = torch.tensor(a_ids, dtype=torch.long, device=logits.device)
            # Logit at position (start - 1 + t) predicts a_ids[t]
            sub_logits = logits[b, start - 1 : start - 1 + len(a_ids), :].float()
            lsm = F.log_softmax(sub_logits, dim=-1)
            tok_lp = lsm.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)
            seq_lps.append(tok_lp.sum())
        self.use_predictor = old_use_pred
        return torch.stack(seq_lps), (res["z_hat"] if run_predictor else None)

    @torch.no_grad()
    def generate_greedy_batched(
        self,
        prefix_ids_list: list[list[int]],
        max_new_tokens_list: list[int],
        eos_token_ids: set[int],
        pad_token_id: int,
    ) -> list[dict[str, Any]]:
        """Deterministic KV-cached batched greedy generation with prefill-only latent intervention!
        Left-pads prefixes so query slots end cleanly at position max_pre + K - 1 for all batch items,
        applies intervention ONCE during prefill (layers > l cache intervened KV states), and runs
        standard autoregressive decoding with hook in strict no-op 'decode' mode.
        """
        emb_layer = self.get_input_embeddings()
        device = next(self.llm.parameters()).device
        dtype = emb_layer.weight.dtype
        B = len(prefix_ids_list)
        K = self.k_slots
        q_emb = self.query_embeds.to(device=device, dtype=dtype)

        max_p = max(len(p) for p in prefix_ids_list)
        total_pre = max_p + K
        inputs_embeds = torch.zeros((B, total_pre, self.hidden_dim), dtype=dtype, device=device)
        attention_mask = torch.zeros((B, total_pre), dtype=torch.long, device=device)
        bounds = []
        for b, p_ids in enumerate(prefix_ids_list):
            L = len(p_ids)
            pad_left = max_p - L
            p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
            inputs_embeds[b, pad_left : pad_left + L] = emb_layer(p_t)
            inputs_embeds[b, max_p : max_p + K] = q_emb
            attention_mask[b, pad_left : max_p + K] = 1
            bounds.append((pad_left, max_p))

        # Explicit RoPE position_ids so left-padded B > 1 batches get exact 0-based positions!
        pos_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
        next_pos = pos_ids[:, -1:] + 1  # [B, 1]

        # 1. Prefill forward (intervention fires ONCE at primary_layer if use_intervention=True)
        self._hook_mode = "prefill"
        self._prefix_bounds = bounds
        self._last_z_hat = None
        try:
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                use_cache=True,
            )
        finally:
            self._hook_mode = "decode"
            self._prefix_bounds = []

        past_kv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)  # [B]

        max_steps = max(max_new_tokens_list)
        gen_ids: list[list[int]] = [[] for _ in range(B)]
        hit_eos = [False] * B
        orig_map = list(range(B))  # maps active row index -> original index 0..B-1
        can_compact = hasattr(past_kv, "batch_select_indices")

        for step in range(max_steps):
            keep_local: list[int] = []
            for local_b, orig_b in enumerate(orig_map):
                tid = int(next_tok[local_b].item())
                if tid in eos_token_ids:
                    hit_eos[orig_b] = True
                else:
                    gen_ids[orig_b].append(tid)
                    if len(gen_ids[orig_b]) < max_new_tokens_list[orig_b]:
                        keep_local.append(local_b)

            if not keep_local or step == max_steps - 1:
                break

            if can_compact and len(keep_local) < len(orig_map):
                keep_t = torch.tensor(keep_local, dtype=torch.long, device=device)
                past_kv.batch_select_indices(keep_t)
                next_tok = next_tok[keep_t]
                attention_mask = attention_mask[keep_t]
                next_pos = next_pos[keep_t]
                orig_map = [orig_map[i] for i in keep_local]

            cur_b = len(orig_map)
            step_ids = next_tok.unsqueeze(1)  # [cur_b, 1]
            attention_mask = torch.cat(
                [attention_mask, torch.ones((cur_b, 1), dtype=torch.long, device=device)], dim=1
            )
            out = self.llm(
                input_ids=step_ids,
                attention_mask=attention_mask,
                position_ids=next_pos,
                past_key_values=past_kv,
                use_cache=True,
            )
            next_pos = next_pos + 1
            past_kv = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)

        self._hook_mode = "off"
        results = []
        for b in range(B):
            results.append({
                "generated_ids": gen_ids[b],
                "n_gen_tokens": len(gen_ids[b]),
                "n_prefix_tokens": len(prefix_ids_list[b]) + K,
                "hit_eos": hit_eos[b],
                "truncated": (not hit_eos[b]) and (len(gen_ids[b]) >= max_new_tokens_list[b]),
            })
        return results


# ----------------------------------------------------------------------------------------------------------------
# 8. Deterministic Validation Selection Rule & Paired Cluster Bootstrap (Plan §7.1 & §8.3)
# ----------------------------------------------------------------------------------------------------------------
def compute_effective_rank(x: torch.Tensor) -> float:
    """Roy & Vetterli (2007) effective rank exp(H(p_singular)) on centered matrix [N, d]."""
    x32 = x.detach().float().cpu()
    if x32.ndim != 2 or x32.shape[0] < 2:
        return 0.0
    xc = x32 - x32.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    ent = -(p * torch.log(p)).sum().item()
    return float(math.exp(ent))


def select_validation_candidate(
    candidates: list[dict[str, Any]],
    bench: str,
    baseline_retention: float | None = None,
    retention_tol_pp: float = 2.0,
    max_empty_rate: float = 0.05,
    min_char_ratio: float = 0.15,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Predeclared deterministic validation-only checkpoint/threshold selection (Plan §7.1).
    Each candidate dict must have:
      - 'priv_score': higher is better (0..100 scale)
      - 'ret_score': preservation score higher is better (0..100 scale)
      - 'primary_score': dataset primary balance score (0..100 scale)
      - 'tie_1', 'tie_2': higher is better tie-breakers
      - 'empty_rate': fraction in [0, 1]
      - 'char_ret_ratio': mean len(san)/len(src)
    """
    non_collapsed = [
        c for c in candidates
        if float(c.get("empty_rate", 0.0)) <= max_empty_rate
        and float(c.get("char_ret_ratio", 1.0)) >= min_char_ratio
    ]
    pool = non_collapsed if non_collapsed else list(candidates)

    if baseline_retention is not None:
        floor = float(baseline_retention) - float(retention_tol_pp)
        eligible = [c for c in pool if float(c["ret_score"]) >= floor]
    else:
        eligible = list(pool)

    used_fallback = False
    if eligible:
        chosen = max(
            eligible,
            key=lambda c: (
                round(float(c["primary_score"]), 6),
                round(float(c.get("tie_1", 0.0)), 6),
                round(float(c.get("tie_2", 0.0)), 6),
            ),
        )
    else:
        used_fallback = True
        def _hm(c: dict[str, Any]) -> float:
            a = max(0.0, float(c["priv_score"]))
            b = max(0.0, float(c["ret_score"]))
            return (2.0 * a * b / (a + b)) if (a + b) > 0 else 0.0
        chosen = max(
            pool,
            key=lambda c: (
                round(_hm(c), 6),
                round(float(c.get("tie_1", 0.0)), 6),
                round(float(c.get("tie_2", 0.0)), 6),
            ),
        )

    meta = {
        "bench": bench,
        "n_candidates": len(candidates),
        "n_non_collapsed": len(non_collapsed),
        "n_eligible": len(eligible),
        "baseline_retention": baseline_retention,
        "retention_floor": None if baseline_retention is None else round(float(baseline_retention) - float(retention_tol_pp), 4),
        "used_fallback": used_fallback,
    }
    return chosen, meta


def paired_cluster_bootstrap_delta(
    cluster_ids: list[str],
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 24,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for (mean(vals_a) - mean(vals_b)) on identical held-out groups."""
    assert len(cluster_ids) == len(vals_a) == len(vals_b)
    if len(cluster_ids) == 0:
        return {"delta": None, "ci_lo": None, "ci_hi": None, "n_clusters": 0}
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    by_c: dict[str, list[int]] = collections.defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        by_c[cid].append(i)
    uniq = sorted(by_c.keys())
    c_sums = np.array([diff[by_c[c]].sum() for c in uniq], dtype=np.float64)
    c_cnts = np.array([len(by_c[c]) for c in uniq], dtype=np.float64)
    pt = float(c_sums.sum() / max(1.0, c_cnts.sum()))
    rng = np.random.default_rng(seed)
    n_c = len(uniq)
    draws = rng.integers(0, n_c, size=(n_resamples, n_c))
    boot = c_sums[draws].sum(axis=1) / np.maximum(1.0, c_cnts[draws].sum(axis=1))
    boot.sort()
    lo = float(boot[int(0.025 * n_resamples)])
    hi = float(boot[min(n_resamples - 1, int(0.975 * n_resamples))])
    return {
        "delta": round(pt, 4),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "n_clusters": n_c,
    }

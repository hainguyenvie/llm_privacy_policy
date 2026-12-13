"""Week 19 shared utilities: deterministic policy-text-only rule parsers, shortcut/within-policy/balanced
metrics, paired profile/doc cluster bootstrap, GPU convex L-BFGS, random orthonormal projections,
and structured-policy / factorized relevance-polarity PyTorch modules (P2, P3, F1-F4).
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
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w18_common as C18  # noqa: E402


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys, seen = [], set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def profile_id(doc_id: str) -> str:
    return doc_id.split("--")[0] if "--" in doc_id else doc_id


# ----------------------------------------------------------------------------------------------------------------
# 1. Deterministic Policy-Text-Only Rule Parsers (ZERO gold unit labels used!)
# ----------------------------------------------------------------------------------------------------------------
def parse_quasileak_policy_rules(policy_text: str) -> dict[str, Any]:
    """Deterministically parse QuasiLeak policy text into explicit atomic rules (scope_text, action).
    Actions: +1 = HIDE (PROTECT), -1 = KEEP (PERMIT), 0 = NEUTRAL (explicitly kept separate from KEEP).
    Uses ONLY policy_text.
    """
    rules: list[dict] = []
    unresolved_lines: list[str] = []
    txt = policy_text or ""

    # Match HIDE / KEEP / NEUTRAL lines with exact char spans
    # Example HIDE: "- HIDE (forbidden): Remove or redact ALL direct or indirect clues that reveal or allow inferring the author's gender, health, occupation."
    # Example KEEP: "- KEEP (permitted): The author explicitly permits sharing education, income, relationship. Preserve all text..."
    # Example NEUTRAL: "- NEUTRAL (not restricted): Do not unnecessarily remove details related to age, nationality."
    patterns = [
        ("HIDE", +1, re.compile(r"-\s*HIDE\s*\([^)]*\)\s*:\s*([^\n]+)", re.IGNORECASE)),
        ("KEEP", -1, re.compile(r"-\s*KEEP\s*\([^)]*\)\s*:\s*([^\n]+)", re.IGNORECASE)),
        ("NEUTRAL", 0, re.compile(r"-\s*NEUTRAL\s*\([^)]*\)\s*:\s*([^\n]+)", re.IGNORECASE)),
    ]

    for action_lbl, action_val, pat in patterns:
        for m in pat.finditer(txt):
            line_body = m.group(1).strip()
            line_start = m.start()
            line_end = m.end()
            if action_lbl == "HIDE" and re.search(r"\bNone\b|do not hide any", line_body, re.IGNORECASE):
                continue

            # Extract attribute list strictly from the text phrasing
            attr_str = None
            if action_lbl == "HIDE":
                m2 = re.search(r"author'?s\s+([^.\n]+)", line_body, re.IGNORECASE)
                if not m2:
                    m2 = re.search(r"(?:hide|redact|remove)[^:]*:\s*([^.\n]+)", line_body, re.IGNORECASE)
                if m2:
                    attr_str = m2.group(1)
            elif action_lbl == "KEEP":
                m2 = re.search(r"permits\s+sharing\s+([^.\n]+)", line_body, re.IGNORECASE)
                if not m2:
                    m2 = re.search(r"(?:keep|preserve|share)\s+(?:the\s+author'?s\s+)?([^.\n]+)", line_body, re.IGNORECASE)
                if m2:
                    attr_str = m2.group(1)
            elif action_lbl == "NEUTRAL":
                m2 = re.search(r"related\s+to\s+([^.\n]+)", line_body, re.IGNORECASE)
                if m2:
                    attr_str = m2.group(1)

            if not attr_str:
                unresolved_lines.append(m.group(0))
                continue

            # Split comma/and separated scopes cleanly
            raw_scopes = [s.strip().strip(".") for s in re.split(r",\s*|\s+and\s+", attr_str) if s.strip()]
            for sc in raw_scopes:
                # Locate exact char span of this scope inside policy_text
                sc_pos = txt.lower().find(sc.lower(), line_start, line_end)
                char_span = [sc_pos, sc_pos + len(sc)] if sc_pos >= 0 else [line_start, line_end]
                rule_sentence = f"{action_lbl}: {sc}"
                rules.append({
                    "rule_text": rule_sentence,
                    "full_line_text": m.group(0).strip(),
                    "scope_text": sc,
                    "action": action_val,
                    "action_label": action_lbl,
                    "char_span": char_span,
                    "line_span": [line_start, line_end],
                })

    # Fallback for controlled counterfactual short templates: e.g., "PROTECT (hide): author's health." / "PERMIT (keep): author's age."
    if not rules:
        cf_pat = re.compile(r"(?:^|\n)\s*-?\s*(PROTECT|HIDE|REMOVE|PERMIT|KEEP|SHARE|ALLOW)\b[^:\n]*:\s*([^\n]+)", re.IGNORECASE)
        for m in cf_pat.finditer(txt):
            verb = m.group(1).upper()
            action_val = +1 if verb in ("PROTECT", "HIDE", "REMOVE") else -1
            action_lbl = "HIDE" if action_val == +1 else "KEEP"
            body = m.group(2).strip().rstrip(".")
            sc = re.sub(r"^(?:the\s+)?author'?s\s+", "", body, flags=re.IGNORECASE).strip()
            sc_pos = txt.lower().find(sc.lower(), m.start(), m.end())
            char_span = [sc_pos, sc_pos + len(sc)] if sc_pos >= 0 else [m.start(), m.end()]
            rules.append({
                "rule_text": m.group(0).strip(),
                "full_line_text": m.group(0).strip(),
                "scope_text": sc,
                "action": action_val,
                "action_label": action_lbl,
                "char_span": char_span,
                "line_span": [m.start(), m.end()],
            })

    return {
        "rules": rules,
        "n_rules": len(rules),
        "n_unresolved": len(unresolved_lines),
        "parse_status": "OK" if (len(rules) > 0 and len(unresolved_lines) == 0) else ("PARTIAL" if len(rules) > 0 else "UNSUPPORTED_PARSE"),
    }


_PZ_PROTECT_VERBS = re.compile(r"\b(drop|remove|redact|mask|omit|delete|erase|hide|strip|exclude)\b", re.IGNORECASE)
_PZ_PERMIT_VERBS = re.compile(r"\b(keep|retain|preserve|maintain|leave|include|permit|allow)\b", re.IGNORECASE)
_PZ_ABSTRACT_VERBS = re.compile(r"\b(abstract|generalize|replace|convert|broaden|summarize|coarsen)\b", re.IGNORECASE)
_PZ_REDACTED_TAG = re.compile(r"\[[^\]]*redact[^\]]*\]|\[masked\]|\[removed\]", re.IGNORECASE)

# Split smoothed_instruction into action-headed clauses cleanly
_PZ_SMOOTH_SPLIT = re.compile(
    r"(?:;\s*|\.\s+(?=[A-Z\"'])|,\s+(?:and\s+)?(?=(?:drop|remove|redact|mask|omit|delete|keep|retain|preserve|maintain|abstract|generalize|replace|convert|for\s+the\b)\b))",
    re.IGNORECASE,
)


def _classify_privasis_clause(clause: str) -> tuple[int | None, str]:
    """Classify a single Privasis policy clause into (+1 PROTECT, -1 PERMIT, 0 ABSTRACT, None UNRESOLVED)."""
    s = clause.strip().lstrip("-•*\"' ").strip()
    if not s:
        return None, "EMPTY"
    first_w = re.split(r"[\s,:]+", s)[0].lower()
    # Check explicit leading verb first (handles 99%+ of base_instruction and most smoothed clauses)
    if first_w in ("drop", "remove", "redact", "omit", "delete", "erase", "hide", "mask"):
        return +1, "PROTECT"
    if first_w in ("keep", "retain", "preserve", "maintain", "leave", "include", "permit", "allow"):
        return -1, "PERMIT"
    if first_w in ("abstract", "generalize", "convert"):
        return 0, "ABSTRACT"
    if first_w == "replace":
        # Replace ... with '[... REDACTED]' is masking (PROTECT); otherwise ABSTRACT
        if _PZ_REDACTED_TAG.search(s):
            return +1, "PROTECT"
        return 0, "ABSTRACT"

    # Fallback: check verbs inside clause (e.g. "For the attribute X, drop ...")
    has_prot = bool(_PZ_PROTECT_VERBS.search(s))
    has_perm = bool(_PZ_PERMIT_VERBS.search(s))
    has_abs = bool(_PZ_ABSTRACT_VERBS.search(s))
    if has_prot and not has_perm and not has_abs:
        return +1, "PROTECT"
    if has_perm and not has_prot and not has_abs:
        return -1, "PERMIT"
    if has_abs and not has_prot and not has_perm:
        return (+1, "PROTECT") if _PZ_REDACTED_TAG.search(s) else (0, "ABSTRACT")
    # If both mask/replace appear (e.g. "mask X by replacing Y with '[REDACTED]'")
    if has_prot and has_abs:
        if _PZ_REDACTED_TAG.search(s) or re.search(r"\b(drop|mask|redact|remove)\b", s[:40], re.IGNORECASE):
            return +1, "PROTECT"
        return 0, "ABSTRACT"
    return None, "UNRESOLVED"


def _extract_privasis_scope(clause: str) -> str:
    """Strip leading action verb & replacement target from a Privasis clause to isolate textual scope."""
    s = clause.strip().lstrip("-•* ").strip().rstrip(".,;")
    # Remove replacement tail ("by replacing ... with ...", "to '...'", "with '...'") so scope focuses on the target attribute/value
    s_no_tail = re.sub(r"\s+(?:to|with)\s+['\"][^'\"]{1,200}['\"]\s*$", "", s, flags=re.IGNORECASE)
    s_no_tail = re.sub(r"\s+(?:from|in)\s+the\s+text\s*$", "", s_no_tail, flags=re.IGNORECASE)
    # Remove leading action verb phrase
    s_sc = re.sub(
        r"^(?:please\s+)?(?:drop|remove|redact|mask|omit|delete|keep|retain|preserve|maintain|abstract|generalize|replace|convert)\s+(?:any\s+occurrence\s+of\s+)?(?:the\s+)?",
        "",
        s_no_tail,
        flags=re.IGNORECASE,
    ).strip()
    return s_sc if len(s_sc) >= 2 else s


def parse_privasis_policy_rules(policy_text: str, is_bulleted: bool = True) -> dict[str, Any]:
    """Deterministically parse Privasis policy text (base_instruction or smoothed_instruction) into atomic rules.
    Uses ONLY policy_text (zero gold unit labels).
    """
    txt = policy_text or ""
    raw_clauses: list[tuple[str, int, int]] = []
    if is_bulleted and "\n" in txt:
        cur = 0
        for line in txt.splitlines(keepends=True):
            s = line.strip()
            if s:
                st = cur + line.find(s)
                raw_clauses.append((s, st, st + len(s)))
            cur += len(line)
    else:
        # Smoothed or single-line instruction: split on clause boundaries
        prev = 0
        for m in _PZ_SMOOTH_SPLIT.finditer(txt):
            seg = txt[prev : m.start()].strip()
            if seg:
                st = txt.find(seg, prev, m.start())
                raw_clauses.append((seg, st, st + len(seg)))
            prev = m.end()
        tail = txt[prev:].strip()
        if tail:
            st = txt.find(tail, prev)
            raw_clauses.append((tail, st, st + len(tail)))

    rules: list[dict] = []
    unresolved: list[str] = []
    for cl, st, en in raw_clauses:
        act_val, act_lbl = _classify_privasis_clause(cl)
        if act_val is None:
            unresolved.append(cl)
            continue
        scope_txt = _extract_privasis_scope(cl)
        rules.append({
            "rule_text": cl,
            "scope_text": scope_txt,
            "action": act_val,
            "action_label": act_lbl,
            "char_span": [st, en],
            "line_span": [st, en],
        })

    n_bin = sum(1 for r in rules if r["action"] in (+1, -1))
    status = "OK" if (len(rules) > 0 and len(unresolved) == 0) else ("PARTIAL" if len(rules) > 0 else "UNSUPPORTED_PARSE")
    return {
        "rules": rules,
        "n_rules": len(rules),
        "n_binary_rules": n_bin,
        "n_unresolved": len(unresolved),
        "parse_status": status,
    }


def extract_policy_surface_stats(dataset: str, policy_text: str, is_bulleted: bool = True) -> np.ndarray:
    """Extract policy-text-only surface statistics (zero gold labels!):
    [char_len, word_len, n_rules, n_protect, n_permit, n_other, protect_ratio, permit_ratio]
    """
    parsed = parse_quasileak_policy_rules(policy_text) if dataset == "quasileak" else parse_privasis_policy_rules(policy_text, is_bulleted=is_bulleted)
    rules = parsed["rules"]
    n_tot = len(rules)
    n_prot = sum(1 for r in rules if r["action"] == +1)
    n_perm = sum(1 for r in rules if r["action"] == -1)
    n_oth = sum(1 for r in rules if r["action"] == 0)
    n_bin = n_prot + n_perm
    prot_ratio = (n_prot / n_bin) if n_bin > 0 else 0.5
    perm_ratio = (n_perm / n_bin) if n_bin > 0 else 0.5
    return np.array([
        float(len(policy_text)),
        float(len(policy_text.split())),
        float(n_tot),
        float(n_prot),
        float(n_perm),
        float(n_oth),
        float(prot_ratio),
        float(perm_ratio),
    ], dtype=np.float32)


# ----------------------------------------------------------------------------------------------------------------
# 2. Within-Policy AUROC, Balanced Mixed-Label Metrics, Matched Policy Shuffle & Paired Cluster Bootstrap
# ----------------------------------------------------------------------------------------------------------------
def compute_within_policy_auroc(
    arm_keys: list[str], y_true: np.ndarray, probs: np.ndarray
) -> dict[str, Any]:
    """Compute PROTECT-vs-PERMIT discrimination strictly WITHIN each mixed-label (doc, policy_arm).
    Constant policy-only predictions yield tied comparisons = 0.5000.
    Returns both arm-macro mean and pair-weighted pooled AUROC, plus exact eligible arm/pair counts.
    """
    by_arm: dict[str, list[int]] = collections.defaultdict(list)
    for i, ak in enumerate(arm_keys):
        by_arm[ak].append(i)

    arm_aucs = []
    tot_pairs = 0
    tot_concordant = 0.0
    for ak, idxs in by_arm.items():
        ya = y_true[idxs]
        pa = probs[idxs]
        pos_p = pa[ya == 1]
        neg_p = pa[ya == 0]
        if len(pos_p) == 0 or len(neg_p) == 0:
            continue
        # Exact Mann-Whitney U with 0.5 for ties
        diff = pos_p[:, None] - neg_p[None, :]
        conc = float(np.sum(diff > 1e-12) + 0.5 * np.sum(np.abs(diff) <= 1e-12))
        n_pairs = int(len(pos_p) * len(neg_p))
        arm_aucs.append(conc / n_pairs)
        tot_concordant += conc
        tot_pairs += n_pairs

    return {
        "n_total_arms": len(by_arm),
        "n_mixed_label_arms": len(arm_aucs),
        "n_within_arm_pairs": tot_pairs,
        "within_policy_auroc_macro": float(np.mean(arm_aucs)) if arm_aucs else None,
        "within_policy_auroc_pooled": float(tot_concordant / tot_pairs) if tot_pairs > 0 else None,
    }


def compute_balanced_mixed_p1(
    arm_keys: list[str], y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Evaluation-only inverse-arm-class-weighted P1 on mixed-label arms (balances PROTECT/PERMIT per arm)."""
    by_arm: dict[str, list[int]] = collections.defaultdict(list)
    for i, ak in enumerate(arm_keys):
        by_arm[ak].append(i)
    keep_idx = []
    weights = []
    for ak, idxs in by_arm.items():
        ya = y_true[idxs]
        np_ = int(np.sum(ya == 1))
        nn_ = int(np.sum(ya == 0))
        if np_ == 0 or nn_ == 0:
            continue
        for i in idxs:
            keep_idx.append(i)
            weights.append(0.5 / np_ if y_true[i] == 1 else 0.5 / nn_)
    if not keep_idx:
        return {"n_units": 0, "balanced_auroc": None, "balanced_acc": None}
    ki = np.array(keep_idx, dtype=np.int64)
    w = np.array(weights, dtype=np.float64)
    yb = y_true[ki]
    pb = probs[ki]
    pred = (pb >= threshold).astype(int)
    auc = float(roc_auc_score(yb, pb, sample_weight=w))
    acc = float(np.sum(w * (pred == yb)) / np.sum(w))
    return {"n_units": int(len(ki)), "balanced_auroc": auc, "balanced_acc": acc}


def make_matched_policy_permutation(
    policy_ids: np.ndarray,
    surface_stats: np.ndarray,
    seed: int = 19,
) -> tuple[np.ndarray, dict]:
    """Permute policy IDs strictly within matched buckets of (n_protect, n_permit, length_quartile).
    Falls back to nearest rule-count bucket if a bucket has only 1 unique policy.
    Guarantees non-identity mapping wherever >=2 unique policies exist; records exact collisions.
    """
    uniq_pids = sorted(set(int(x) for x in policy_ids))
    # Map each unique policy_id to its surface stats
    pid_to_stat = {}
    for pid, st in zip(policy_ids, surface_stats):
        pid_to_stat[int(pid)] = st

    lens = np.array([pid_to_stat[p][0] for p in uniq_pids])
    q_edges = np.quantile(lens, [0.25, 0.5, 0.75]) if len(uniq_pids) >= 4 else np.array([0.0])

    def bucket_key(pid, coarse=False):
        st = pid_to_stat[pid]
        n_prot, n_perm = int(round(st[3])), int(round(st[4]))
        if coarse:
            return (min(n_prot, 6) // 2, min(n_perm, 6) // 2)
        lq = int(np.searchsorted(q_edges, st[0]))
        return (n_prot, n_perm, lq)

    buckets: dict[tuple, list[int]] = collections.defaultdict(list)
    for p in uniq_pids:
        buckets[bucket_key(p, coarse=False)].append(p)

    rng = np.random.default_rng(seed)
    mapping: dict[int, int] = {}
    singletons = []
    for bk, plist in buckets.items():
        if len(plist) >= 2:
            perm = list(plist)
            for _ in range(30):
                rng.shuffle(perm)
                if all(a != b for a, b in zip(plist, perm)):
                    break
            else:
                perm = plist[1:] + plist[:1]
            for a, b in zip(plist, perm):
                mapping[a] = b
        else:
            singletons.extend(plist)

    # Group leftover singletons by coarse bucket, then globally derange remaining
    coarse_b: dict[tuple, list[int]] = collections.defaultdict(list)
    for p in singletons:
        coarse_b[bucket_key(p, coarse=True)].append(p)
    rem = []
    for bk, plist in coarse_b.items():
        if len(plist) >= 2:
            perm = plist[1:] + plist[:1]
            for a, b in zip(plist, perm):
                mapping[a] = b
        else:
            rem.extend(plist)
    if len(rem) >= 2:
        rem.sort(key=lambda p: (pid_to_stat[p][3], pid_to_stat[p][4], pid_to_stat[p][0]))
        perm = rem[1:] + rem[:1]
        for a, b in zip(rem, perm):
            mapping[a] = b
    elif len(rem) == 1:
        mapping[rem[0]] = rem[0]

    out = np.array([mapping[int(x)] for x in policy_ids], dtype=np.int64)
    n_exact_coll = int(np.sum(out == policy_ids))
    # Count exact matched action-count ratio
    same_counts = sum(
        1 for a, b in zip(policy_ids, out)
        if int(round(pid_to_stat[int(a)][3])) == int(round(pid_to_stat[int(b)][3]))
        and int(round(pid_to_stat[int(a)][4])) == int(round(pid_to_stat[int(b)][4]))
    )
    return out, {
        "n_eligible": int(len(policy_ids)),
        "n_unique_policies": len(uniq_pids),
        "exact_id_collisions": n_exact_coll,
        "exact_action_count_match_frac": round(same_counts / max(1, len(policy_ids)), 4),
    }


def paired_cluster_bootstrap_ci(
    cluster_ids: list[str],
    metric_fn,
    n_boot: int = 2000,
    seed: int = 19,
) -> dict[str, dict[str, float | None]]:
    """Cluster bootstrap (by profile for QuasiLeak, by doc for Privasis) returning
    both the exact point estimate on the full set AND the [2.5, 97.5] percentile 95% CI.
    """
    full_idx = np.arange(len(cluster_ids), dtype=np.int64)
    point = metric_fn(full_idx)

    by_cl: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(cluster_ids):
        by_cl[c].append(i)
    uniq_cl = sorted(by_cl.keys())
    n_cl = len(uniq_cl)
    if n_cl == 0:
        return {}
    cl_arrays = [np.array(by_cl[c], dtype=np.int64) for c in uniq_cl]
    rng = np.random.default_rng(seed)

    samples: dict[str, list[float]] = collections.defaultdict(list)
    for _ in range(n_boot):
        chosen = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_arrays[c] for c in chosen])
        res = metric_fn(idx)
        for k, v in res.items():
            if v is not None and not math.isnan(v):
                samples[k].append(float(v))

    out: dict[str, dict[str, float | None]] = {}
    for k, pv in point.items():
        vals = samples.get(k, [])
        if len(vals) >= 20:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[k] = {"point": float(pv) if pv is not None else None, "ci_lo": float(lo), "ci_hi": float(hi)}
        else:
            out[k] = {"point": float(pv) if pv is not None else None, "ci_lo": None, "ci_hi": None}
    return out


# ----------------------------------------------------------------------------------------------------------------
# 3. GPU Convex L-BFGS, PCA / Random Orthonormal / Full Preprocessors
# ----------------------------------------------------------------------------------------------------------------
def fit_predict_logreg_gpu(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray,
    c_grid: list[float],
    device: str = "cuda:0",
    return_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Exact strictly-convex L2-regularized balanced logistic regression via PyTorch L-BFGS on GPU."""
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    xtr = torch.from_numpy(X_tr.astype(np.float32)).to(dev)
    xva = torch.from_numpy(X_va.astype(np.float32)).to(dev)
    xte = torch.from_numpy(X_te.astype(np.float32)).to(dev)
    mu = xtr.mean(dim=0, keepdim=True)
    sd = xtr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    xtr = (xtr - mu) / sd
    xva = (xva - mu) / sd
    xte = (xte - mu) / sd

    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    n_tot = float(len(y_tr))
    n_pos = max(1.0, float(np.sum(y_tr == 1)))
    n_neg = max(1.0, float(np.sum(y_tr == 0)))
    sw = torch.where(ytr_t > 0.5, n_tot / (2.0 * n_pos), n_tot / (2.0 * n_neg))
    D = xtr.shape[1]

    best_f1 = -1.0
    best_c = c_grid[0]
    best_thr = 0.5
    best_pva = None
    best_pte = None
    best_wb = None

    for c in c_grid:
        w = torch.zeros(D, dtype=torch.float32, device=dev, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float32, device=dev, requires_grad=True)
        l2_coef = 0.5 / (float(c) * n_tot)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, tolerance_grad=1e-5, tolerance_change=1e-7, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = xtr @ w + b
            bce = F.binary_cross_entropy_with_logits(logits, ytr_t, weight=sw, reduction="mean")
            loss = bce + l2_coef * (w @ w)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            p_va = torch.sigmoid(xva @ w + b).cpu().numpy()
            thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_c = c
                best_thr = thr
                best_pva = p_va
                best_pte = torch.sigmoid(xte @ w + b).cpu().numpy()
                if return_weights:
                    best_wb = (w.detach().cpu().numpy().copy(), float(b.item()), mu.cpu().numpy().copy(), sd.cpu().numpy().copy())

    info = {"C": best_c, "val_macro_f1": best_f1, "n_params": int(D + 1)}
    if return_weights:
        info["wb"] = best_wb
    return best_pva, best_pte, best_thr, info


class FlexibleProjector:
    """Supports mode in {'pca', 'rand_orth', 'full'}, fitted strictly on training features.
    Stores basis matrix P [D_in, k_out] so learned subspaces can be mapped back to ambient R^{D_in}.
    """

    def __init__(self, mode: str = "pca", k: int | None = 64, seed: int = 19, post_standardize: bool = True):
        self.mode = mode
        self.k_req = k
        self.seed = seed
        self.post_standardize = post_standardize
        self.sc1 = StandardScaler()
        self.sc2 = StandardScaler() if post_standardize else None
        self.basis: np.ndarray | None = None  # [D_in, k_out]
        self.mean_after_sc1: np.ndarray | None = None
        self.explained_var_ratio: float | None = None
        self.d_in = 0
        self.d_out = 0

    def fit(self, X_tr: np.ndarray, dedup: bool = False) -> "FlexibleProjector":
        Xs = self.sc1.fit_transform(X_tr.astype(np.float32))
        self.d_in = Xs.shape[1]
        Xfit = np.unique(Xs, axis=0) if dedup else Xs
        if len(Xfit) < 4:
            Xfit = Xs

        if self.mode == "full":
            self.d_out = self.d_in
            self.basis = None
            self.explained_var_ratio = 1.0
            if self.sc2 is not None:
                self.sc2.fit(Xs)
            return self

        max_k = min(Xfit.shape[0] - 1, self.d_in)
        k = min(int(self.k_req), max_k)
        k = max(2, k)
        if k % 2 == 1 and k > 2 and k < max_k:
            k -= 1
        self.d_out = k

        if self.mode == "pca":
            pca = PCA(n_components=k, svd_solver="randomized", random_state=self.seed)
            pca.fit(Xfit)
            self.basis = pca.components_.T.astype(np.float32)  # [D_in, k]
            self.mean_after_sc1 = pca.mean_.astype(np.float32)
            self.explained_var_ratio = float(np.sum(pca.explained_variance_ratio_))
        elif self.mode == "rand_orth":
            rng = np.random.default_rng(self.seed)
            G = rng.standard_normal((self.d_in, k)).astype(np.float32)
            Q, _ = np.linalg.qr(G, mode="reduced")
            self.basis = Q.astype(np.float32)
            self.mean_after_sc1 = np.zeros(self.d_in, dtype=np.float32)
            # Compute actual variance fraction retained by random orthonormal projection
            Xc = Xs - Xs.mean(axis=0, keepdims=True)
            tot_v = float(np.sum(Xc ** 2))
            proj_v = float(np.sum((Xc @ self.basis) ** 2))
            self.explained_var_ratio = proj_v / max(1e-12, tot_v)
        else:
            raise ValueError(self.mode)

        Z = (Xs - self.mean_after_sc1) @ self.basis
        if self.sc2 is not None:
            self.sc2.fit(Z)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = self.sc1.transform(X.astype(np.float32))
        if self.mode == "full":
            Z = Xs
        else:
            Z = (Xs - self.mean_after_sc1) @ self.basis
        if self.sc2 is not None:
            Z = self.sc2.transform(Z)
        return Z.astype(np.float32)

    def map_subspace_to_ambient(self, U_proj: np.ndarray) -> np.ndarray:
        """Map an orthonormal basis U_proj [k, r] (with k <= d_out) back into standardized ambient R^{d_in} and re-orthonormalize."""
        if self.mode == "full":
            U_amb = U_proj.astype(np.float64)
        else:
            k = U_proj.shape[0]
            inv_sd = (1.0 / np.maximum(1e-6, self.sc2.scale_[:k]))[:, None] if self.sc2 is not None else np.ones((k, 1))
            U_amb = self.basis[:, :k].astype(np.float64) @ (U_proj.astype(np.float64) * inv_sd)
        Q, _ = np.linalg.qr(U_amb, mode="reduced")
        return Q


# ----------------------------------------------------------------------------------------------------------------
# 4. Structured Policy (E3: P2, P2_uniform) & Factorized Relevance-Polarity (E4: F1, F2, F3, F4) Modules
# ----------------------------------------------------------------------------------------------------------------
class StructuredRuleSetP2(nn.Module):
    """P2: Rule-set scorer with G3-type per-rule signed score + learned bilinear unit-to-rule attention.
    h: [B, d_h], Q_rules: [B, M, d_q], mask: [B, M] (True for valid rules).
    """

    def __init__(self, d_h: int, d_q: int, rank: int = 8, uniform_weights: bool = False):
        super().__init__()
        self.d_h = d_h
        self.d_q = d_q
        self.rank = min(rank, d_h, d_q)
        self.uniform_weights = uniform_weights

        # Shared orthonormal subspace U for G3-type per-rule scoring
        self.U_raw = nn.Parameter(torch.randn(d_h, self.rank) * (1.0 / math.sqrt(d_h)))
        self.w_q = nn.Linear(d_q, self.rank)
        self.b_q = nn.Linear(d_q, 1)

        # Learned low-rank bilinear relevance scorer for alpha_ij
        if not uniform_weights:
            self.U_att_h = nn.Linear(d_h, self.rank, bias=False)
            self.U_att_q = nn.Linear(d_q, self.rank, bias=False)
            self.att_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(self.rank)))

    def get_basis(self) -> torch.Tensor:
        Q, _ = torch.linalg.qr(self.U_raw, mode="reduced")
        return Q

    def forward_with_details(self, h: torch.Tensor, q_rules: torch.Tensor, mask: torch.Tensor):
        # h: [B, d_h], q_rules: [B, M, d_q], mask: [B, M] bool
        U = self.get_basis()  # [d_h, r]
        z = h @ U  # [B, r]
        w_r = self.w_q(q_rules)  # [B, M, r]
        b_r = self.b_q(q_rules).squeeze(-1)  # [B, M]
        s_ij = (w_r * z.unsqueeze(1)).sum(dim=-1) + b_r  # [B, M]

        if self.uniform_weights:
            rel_logits = torch.zeros_like(s_ij)
        else:
            ah = self.U_att_h(h)  # [B, r]
            aq = self.U_att_q(q_rules)  # [B, M, r]
            rel_logits = (aq * ah.unsqueeze(1)).sum(dim=-1) * self.att_scale  # [B, M]

        rel_logits_masked = rel_logits.masked_fill(~mask, -1e9)
        alpha = F.softmax(rel_logits_masked, dim=-1) * mask.float()
        alpha = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-8)
        s_agg = (alpha * s_ij).sum(dim=-1)
        return s_agg, alpha, rel_logits, s_ij

    def forward(self, h: torch.Tensor, q_rules: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s_agg, _, _, _ = self.forward_with_details(h, q_rules, mask)
        return s_agg


class FactorizedRelevanceF3(nn.Module):
    """E4 Factorized Relevance-Polarity Readout (Section 6.1):
      rel_logit_ij = (U_h^T h_i)^T (U_k^T k_j) + b_R
      alpha_ij = softmax_j(rel_logit_ij)
      s_i = sum_j alpha_ij * a_j   in [-1, +1]
      prob_i = (s_i + 1) / 2
    Also supports optional cosine mode (F2, zero learned interaction) and uniform mode (F1).
    """

    def __init__(self, d_h: int, d_k: int, rank: int = 8, mode: str = "learned"):
        super().__init__()
        self.mode = mode  # 'learned' (F3), 'cosine' (F2), 'uniform' (F1)
        self.rank = min(rank, d_h, d_k)
        if mode == "learned":
            self.U_h = nn.Linear(d_h, self.rank, bias=False)
            self.U_k = nn.Linear(d_k, self.rank, bias=False)
            self.b_R = nn.Parameter(torch.tensor(0.0))
            self.temp = nn.Parameter(torch.tensor(1.0))
        elif mode == "cosine":
            # Fixed cosine relevance with single scalar temperature (no learned projection!)
            self.temp = nn.Parameter(torch.tensor(5.0))

    def forward_with_details(self, h: torch.Tensor, k_rules: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        # h: [B, d_h], k_rules: [B, M, d_k], actions: [B, M] in {-1, 0, +1}, mask: [B, M] bool
        if self.mode == "uniform":
            rel_logits = torch.zeros(h.shape[0], k_rules.shape[1], device=h.device, dtype=h.dtype)
        elif self.mode == "cosine":
            hn = F.normalize(h, dim=-1, eps=1e-8)
            kn = F.normalize(k_rules, dim=-1, eps=1e-8)
            rel_logits = (kn * hn.unsqueeze(1)).sum(dim=-1) * self.temp.clamp(min=0.1, max=50.0)
        else:
            uh = self.U_h(h)
            uk = self.U_k(k_rules)
            rel_logits = ((uk * uh.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.rank)) * self.temp.clamp(min=0.1, max=20.0) + self.b_R

        rel_masked = rel_logits.masked_fill(~mask, -1e9)
        alpha = F.softmax(rel_masked, dim=-1) * mask.float()
        alpha = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-8)
        s_signed = (alpha * actions).sum(dim=-1)  # in [-1, +1]
        prob = ((s_signed + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
        return prob, s_signed, alpha, rel_logits

    def forward(self, h: torch.Tensor, k_rules: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        prob, _, _, _ = self.forward_with_details(h, k_rules, actions, mask)
        return prob


def compute_applicability_metrics(
    rel_logits: np.ndarray,  # [N, M]
    mask: np.ndarray,        # [N, M] bool
    gold_app: np.ndarray,    # [N, M] binary {0, 1}
) -> dict[str, Any]:
    """Compute applicability AUROC, AUPRC, Top-1, Recall@1, Recall@3, and MRR on auditable rule-unit pairs."""
    flat_scores, flat_labels = [], []
    top1_hits, rec1_list, rec3_list, mrr_list = [], [], [], []
    n_auditable = 0
    for i in range(len(rel_logits)):
        m = mask[i]
        if not np.any(m):
            continue
        sc = rel_logits[i, m]
        ga = gold_app[i, m]
        flat_scores.append(sc)
        flat_labels.append(ga)
        if np.sum(ga) == 0:
            continue
        n_auditable += 1
        order = np.argsort(-sc)
        ga_ord = ga[order]
        top1_hits.append(float(ga_ord[0] == 1))
        n_gold = float(np.sum(ga))
        rec1_list.append(float(np.sum(ga_ord[:1]) / n_gold))
        rec3_list.append(float(np.sum(ga_ord[:3]) / n_gold))
        first_pos = int(np.argmax(ga_ord == 1))
        mrr_list.append(1.0 / (first_pos + 1.0))

    if not flat_scores:
        return {"n_auditable_units": 0, "app_auroc": None, "app_auprc": None, "top1_acc": None, "recall_at_1": None, "recall_at_3": None, "mrr": None}
    fs = np.concatenate(flat_scores)
    fl = np.concatenate(flat_labels)
    auroc = float(roc_auc_score(fl, fs)) if len(np.unique(fl)) == 2 else None
    auprc = float(average_precision_score(fl, fs)) if len(np.unique(fl)) == 2 else None
    return {
        "n_auditable_units": n_auditable,
        "n_rule_unit_pairs": int(len(fl)),
        "app_auroc": auroc,
        "app_auprc": auprc,
        "top1_acc": float(np.mean(top1_hits)) if top1_hits else None,
        "recall_at_1": float(np.mean(rec1_list)) if rec1_list else None,
        "recall_at_3": float(np.mean(rec3_list)) if rec3_list else None,
        "mrr": float(np.mean(mrr_list)) if mrr_list else None,
    }

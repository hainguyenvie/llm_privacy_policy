"""Week 22 Shared Utilities — Exact Per-Tokenizer Prefix Alignment, Tie-Aware Applicability Metrics,
SIZE_UNIT_MATCH Selector, GPU Linear/Bilinear Pair Probes, Controlled CF2/CF3 & Fresh 120-Doc Panel Builders.

Strictly zero gold-label leakage in feature construction or prompt building.
All exported records use stable pseudonymous IDs and SHA256 hashes (no sensitive source text in predictions/logs).
"""
from __future__ import annotations

import collections
import csv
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
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402
import w21_common as C21  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Serialization, Hashing & Exact Per-Tokenizer Length-Matched Prompt Builders (C0–C6, Yes/No)
# ----------------------------------------------------------------------------------------------------------------
def sha256_str(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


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


def build_c0_prompt(doc_text: str) -> tuple[str, int, int]:
    p = "Document:\n"
    full = p + doc_text
    return full, len(p), len(full)


def build_c2_prefix_prompt(scope_text: str, doc_text: str) -> tuple[str, int, int, int, int]:
    p0 = "Candidate Scope:\n- "
    sc = scope_text.strip()
    p1 = "\n\nDocument:\n"
    full = p0 + sc + p1 + doc_text
    sc0 = len(p0)
    sc1 = sc0 + len(sc)
    dc0 = sc1 + len(p1)
    return full, sc0, sc1, dc0, len(full)


def build_c4_suffix_prompt(scope_text: str, doc_text: str) -> tuple[str, int, int]:
    p0 = "Document:\n"
    p1 = f"\n\nCandidate Scope:\n- {scope_text.strip()}"
    full = p0 + doc_text + p1
    return full, len(p0), len(p0) + len(doc_text)


def build_c6_full_rule_prompt(action_label: str, scope_text: str, doc_text: str) -> tuple[str, int, int, int, int]:
    p0 = "Candidate Rule:\n- "
    rt = f"{action_label}: {scope_text.strip()}"
    p1 = "\n\nDocument:\n"
    full = p0 + rt + p1 + doc_text
    rc0 = len(p0)
    rc1 = rc0 + len(rt)
    dc0 = rc1 + len(p1)
    return full, rc0, rc1, dc0, len(full)


class ExactTokenLengthNeutralBuilder:
    """Constructs deterministic neutral reference strings whose full prefix
    'Candidate Scope:\\n- {neutral}\\n\\nDocument:\\n' has the EXACT same token count
    as 'Candidate Scope:\\n- {scope}\\n\\nDocument:\\n' under a specific tokenizer!
    """

    def __init__(self, tok, pools: dict[str, str]):
        self.tok = tok
        self.pools = pools
        self._cache: dict[tuple[str, int], tuple[str, int, bool]] = {}
        # Pre-tokenize words from each neutral pool to allow exact single-token length assembly
        self._pool_ids: dict[str, list[int]] = {}
        for vk, txt in pools.items():
            ids = tok(" " + txt, add_special_tokens=False)["input_ids"]
            # Repeat pool ids cleanly so arbitrary scope lengths up to 300 tokens are supported
            self._pool_ids[vk] = (ids * 20)

    def prefix_token_len(self, scope_text: str) -> int:
        pref = f"Candidate Scope:\n- {scope_text.strip()}\n\nDocument:\n"
        return len(self.tok(pref, add_special_tokens=True)["input_ids"])

    def get_neutral_for_target_prefix_len(self, variant: str, target_pref_len: int) -> tuple[str, int, bool]:
        """Return (neutral_text, actual_pref_len, exact_match) matching target_pref_len under self.tok."""
        key = (variant, int(target_pref_len))
        if key in self._cache:
            return self._cache[key]

        base_empty = "Candidate Scope:\n- \n\nDocument:\n"
        base_len = len(self.tok(base_empty, add_special_tokens=True)["input_ids"])
        # Estimate needed inner token count and search +/- 4 around target for BPE boundary exactness
        est_k = max(1, target_pref_len - base_len + 1)
        pids = self._pool_ids[variant]
        best = ("neutral text", -999, False)
        for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4, 5, -5, 6):
            k = max(1, min(len(pids) - 1, est_k + delta))
            cand = self.tok.decode(pids[:k], skip_special_tokens=True).strip()
            cand = re.sub(r"\s+", " ", cand)
            if not cand:
                cand = "note"
            pref = f"Candidate Scope:\n- {cand}\n\nDocument:\n"
            plen = len(self.tok(pref, add_special_tokens=True)["input_ids"])
            if plen == target_pref_len:
                best = (cand, plen, True)
                break
            if abs(plen - target_pref_len) < abs(best[1] - target_pref_len):
                best = (cand, plen, False)
        # Fine-grained 1-word fallback adjustment if still off by 1 due to BPE merge
        if not best[2]:
            cur_txt = best[0]
            for pad_w in ("item", "note", "line", "box", "tag", "x", "a", "0", "1", "2"):
                for cand in (f"{cur_txt} {pad_w}", pad_w):
                    pref = f"Candidate Scope:\n- {cand}\n\nDocument:\n"
                    plen = len(self.tok(pref, add_special_tokens=True)["input_ids"])
                    if plen == target_pref_len:
                        best = (cand, plen, True)
                        break
                if best[2]:
                    break
        self._cache[key] = best
        return best


def mark_unit_spans_in_text(doc_text: str, char_spans: list[list[int]]) -> str:
    """Wrap unit char_spans cleanly with [TARGET] ... [/TARGET] in reverse char order."""
    if not char_spans:
        return doc_text
    # Merge overlapping spans and sort descending so insertions preserve earlier offsets
    srt = sorted((max(0, int(a)), min(len(doc_text), int(b))) for a, b in char_spans if b > a)
    merged: list[list[int]] = []
    for a, b in srt:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = doc_text
    for a, b in reversed(merged):
        out = out[:a] + "[TARGET] " + out[a:b] + " [/TARGET]" + out[b:]
    return out


def build_yesno_prompt(template: str, scope_text: str, doc_text: str, char_spans: list[list[int]], max_doc_chars: int = 8000) -> str:
    marked = mark_unit_spans_in_text(doc_text, char_spans)
    if len(marked) > max_doc_chars:
        # Center window around first [TARGET] marker so target is never truncated
        pos = marked.find("[TARGET]")
        if pos >= 0:
            half = max_doc_chars // 2
            st = max(0, pos - half)
            en = min(len(marked), st + max_doc_chars)
            st = max(0, en - max_doc_chars)
            marked = marked[st:en]
        else:
            marked = marked[:max_doc_chars]
    return template.format(scope_text=scope_text.strip(), marked_text=marked)


# ----------------------------------------------------------------------------------------------------------------
# 2. Fast Exact & Tie-Aware Applicability Metrics (Fractional-Credit / Averaged-Rank + Legacy)
# ----------------------------------------------------------------------------------------------------------------
def fast_auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    y_b = (np.asarray(y) > 0.5)
    n1 = int(np.sum(y_b))
    n0 = len(y_b) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(np.asarray(s, dtype=np.float64))
    u = float(np.sum(ranks[y_b])) - n1 * (n1 + 1) * 0.5
    return u / float(n1 * n0)


def fast_auprc(y: np.ndarray, s: np.ndarray) -> float | None:
    y_b = (np.asarray(y) > 0.5).astype(int)
    if int(y_b.sum()) == 0 or int(y_b.sum()) == len(y_b):
        return None
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y_b, np.asarray(s, dtype=np.float64)))


def compute_applicability_metrics_w22(
    scores: np.ndarray,    # [N, M]
    mask: np.ndarray,      # [N, M] bool (valid candidate pairs)
    gold_app: np.ndarray,  # [N, M] float {0, 1}, or -1 for unknown
    known_mask: np.ndarray | None = None,  # [N, M] bool (True when g_ij in {0,1}; False for unknown!)
) -> dict[str, Any]:
    """Compute BOTH tie-aware fractional-credit/averaged-rank metrics AND legacy deterministic argsort metrics,
    plus within-unit pos-vs-neg ranking accuracy, AUPRC, positive prior, and no-positive counts.
    Never treats unknown applicability (-1) as a negative label!
    """
    km = mask if known_mask is None else (mask & known_mask)
    flat_s, flat_y = [], []
    tie_top1, tie_mrr, tie_rec3 = [], [], []
    leg_top1, leg_mrr, leg_rec3 = [], [], []
    within_unit_auc = []
    n_auditable, n_no_pos, n_multi_pos, n_ties_at_top = 0, 0, 0, 0

    for i in range(len(scores)):
        m = km[i]
        if not np.any(m):
            continue
        sc = scores[i, m].astype(np.float64)
        ga = (gold_app[i, m] > 0.5)
        flat_s.append(sc)
        flat_y.append(ga.astype(int))
        n_pos = int(np.sum(ga))
        if n_pos == 0:
            n_no_pos += 1
            continue
        n_auditable += 1
        if n_pos > 1:
            n_multi_pos += 1

        # Within-unit pos-vs-neg pair ordering accuracy (fractional credit 0.5 on ties!)
        if n_pos < len(sc):
            pos_v = sc[ga]
            neg_v = sc[~ga]
            gt = (pos_v[:, None] > neg_v[None, :]).astype(np.float64)
            eq = (np.abs(pos_v[:, None] - neg_v[None, :]) <= 1e-12).astype(np.float64)
            within_unit_auc.append(float(np.mean(gt + 0.5 * eq)))

        # Tie-aware Top-1 (fractional credit = fraction of top-tied candidates that are gold positive)
        mx = np.max(sc)
        top_set = np.abs(sc - mx) <= 1e-12
        if int(np.sum(top_set)) > 1:
            n_ties_at_top += 1
        tie_top1.append(float(np.sum(ga & top_set) / max(1, int(np.sum(top_set)))))

        # Tie-aware averaged rank (1-indexed descending: rankdata(-sc, method='average'))
        avg_ranks = rankdata(-sc, method="average")
        best_pos_rank = float(np.min(avg_ranks[ga]))
        tie_mrr.append(1.0 / best_pos_rank)
        tie_rec3.append(float(np.sum(avg_ranks[ga] <= 3.0) / float(n_pos)))

        # Legacy deterministic argsort rank (W19-W21 exact compatibility)
        order = np.argsort(-sc, kind="mergesort")
        ga_ord = ga[order]
        leg_top1.append(float(ga_ord[0]))
        leg_rec3.append(float(np.sum(ga_ord[:3]) / float(n_pos)))
        leg_mrr.append(1.0 / float(int(np.argmax(ga_ord)) + 1))

    if not flat_s:
        return {
            "n_auditable_units": 0, "n_no_pos_units": n_no_pos, "n_multi_pos_units": 0,
            "n_known_pairs": 0, "pair_pos_prior": None, "app_auroc": None, "app_auprc": None,
            "within_unit_rank_acc": None, "top1_tie_aware": None, "mrr_tie_aware": None,
            "recall_at_3_tie_aware": None, "top1_legacy": None, "mrr_legacy": None,
            "recall_at_3_legacy": None, "n_ties_at_top": 0,
        }

    fs = np.concatenate(flat_s)
    fy = np.concatenate(flat_y)
    return {
        "n_auditable_units": n_auditable,
        "n_no_pos_units": n_no_pos,
        "n_multi_pos_units": n_multi_pos,
        "n_known_pairs": int(len(fy)),
        "pair_pos_prior": round(float(fy.mean()), 6),
        "app_auroc": fast_auroc(fy, fs),
        "app_auprc": fast_auprc(fy, fs),
        "within_unit_rank_acc": float(np.mean(within_unit_auc)) if within_unit_auc else None,
        "top1_tie_aware": float(np.mean(tie_top1)) if tie_top1 else None,
        "mrr_tie_aware": float(np.mean(tie_mrr)) if tie_mrr else None,
        "recall_at_3_tie_aware": float(np.mean(tie_rec3)) if tie_rec3 else None,
        "top1_legacy": float(np.mean(leg_top1)) if leg_top1 else None,
        "mrr_legacy": float(np.mean(leg_mrr)) if leg_mrr else None,
        "recall_at_3_legacy": float(np.mean(leg_rec3)) if leg_rec3 else None,
        "n_ties_at_top": n_ties_at_top,
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. SIZE_UNIT_MATCH Strict Group-Stratified Subsampler (Units + Pairs + Groups + Pos-Rate Tolerances)
# ----------------------------------------------------------------------------------------------------------------
def select_size_unit_match_groups(
    group_ids: np.ndarray,       # [N_units] group ID per unit (profile_id or doc_id)
    unit_labels: np.ndarray,     # [N_units] binary decision label
    unit_n_pairs: np.ndarray,    # [N_units] valid candidate rule pairs per unit
    unit_n_pos_pairs: np.ndarray,  # [N_units] positive applicability pairs per unit
    target_n_units: int,
    target_n_pairs: int,
    target_n_groups: int,
    target_pos_rate: float,
    tolerances: dict[str, float],
    seed: int = 22,
    n_draws: int = 800,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select whole training groups (with held family present) minimizing joint relative imbalance across
    (n_units, n_pairs, n_groups, pos_rate). Reports exact residual imbalances & whether tolerances were met.
    """
    by_g: dict[Any, list[int]] = collections.defaultdict(list)
    for i, g in enumerate(group_ids):
        by_g[g].append(i)
    uniq_g = sorted(by_g.keys())
    n_avail_g = len(uniq_g)
    if n_avail_g == 0:
        return np.zeros(len(group_ids), dtype=bool), {"exact_tol_met": False, "n_groups": 0}

    g_units = np.array([len(by_g[g]) for g in uniq_g], dtype=np.float64)
    g_pairs = np.array([float(np.sum(unit_n_pairs[by_g[g]])) for g in uniq_g], dtype=np.float64)
    g_pos = np.array([float(np.sum(unit_labels[by_g[g]] == 1)) for g in uniq_g], dtype=np.float64)
    g_pp = np.array([float(np.sum(unit_n_pos_pairs[by_g[g]])) for g in uniq_g], dtype=np.float64)

    rng = np.random.default_rng(seed)
    k_lo = max(2, int(round(target_n_groups * (1.0 - tolerances["groups_rel_tol"]))))
    k_hi = min(n_avail_g, max(k_lo, int(round(target_n_groups * (1.0 + tolerances["groups_rel_tol"])))))
    if k_lo > n_avail_g:
        k_lo = k_hi = n_avail_g

    best_obj = float("inf")
    best_sel = None
    for _ in range(n_draws):
        k_g = int(rng.integers(k_lo, k_hi + 1))
        chosen = rng.choice(n_avail_g, size=k_g, replace=False)
        nu = float(np.sum(g_units[chosen]))
        np_tot = float(np.sum(g_pairs[chosen]))
        pr = float(np.sum(g_pos[chosen]) / max(1.0, nu))
        ru = abs(nu - target_n_units) / max(1.0, target_n_units)
        rp = abs(np_tot - target_n_pairs) / max(1.0, target_n_pairs)
        rg = abs(k_g - target_n_groups) / max(1.0, target_n_groups)
        rpr = abs(pr - target_pos_rate)
        obj = 2.0 * ru + 2.0 * rp + 0.5 * rg + 3.0 * rpr
        if obj < best_obj:
            best_obj = obj
            best_sel = chosen

    chosen_set = {uniq_g[i] for i in best_sel}
    mask = np.array([g in chosen_set for g in group_ids], dtype=bool)
    nu_f = int(mask.sum())
    np_f = int(np.sum(unit_n_pairs[mask]))
    ng_f = len(chosen_set)
    pr_f = float(np.mean(unit_labels[mask])) if nu_f > 0 else 0.0
    ru_f = abs(nu_f - target_n_units) / max(1.0, target_n_units)
    rp_f = abs(np_f - target_n_pairs) / max(1.0, target_n_pairs)
    rg_f = abs(ng_f - target_n_groups) / max(1.0, target_n_groups)
    rpr_f = abs(pr_f - target_pos_rate)
    tol_ok = bool(
        ru_f <= tolerances["units_rel_tol"]
        and rp_f <= tolerances["pairs_rel_tol"]
        and rg_f <= tolerances["groups_rel_tol"]
        and rpr_f <= tolerances["pos_rate_abs_tol"]
    )
    info = {
        "target_units": int(target_n_units), "actual_units": nu_f, "units_rel_err": round(ru_f, 5),
        "target_pairs": int(target_n_pairs), "actual_pairs": np_f, "pairs_rel_err": round(rp_f, 5),
        "target_groups": int(target_n_groups), "actual_groups": ng_f, "groups_rel_err": round(rg_f, 5),
        "target_pos_rate": round(target_pos_rate, 5), "actual_pos_rate": round(pr_f, 5), "pos_rate_abs_err": round(rpr_f, 5),
        "actual_pos_pairs": int(np.sum(unit_n_pos_pairs[mask])),
        "exact_tol_met": tol_ok,
    }
    return mask, info


# ----------------------------------------------------------------------------------------------------------------
# 4. Fast GPU Linear Logistic Pair Classifier (L-BFGS with Grouped Val C-Grid) & Rank-8 Bilinear F3
# ----------------------------------------------------------------------------------------------------------------
def fit_predict_binary_pair_logreg_gpu(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te_list: list[np.ndarray],
    c_grid: list[float],
    device: str = "cuda:0",
    seed: int = 21,
) -> dict[str, Any]:
    """Fit binary L2-regularized logistic regression on pair features [N_pairs, D_feat] using train-only z-score
    and grouped validation AUROC/BCE C selection (deterministic L-BFGS on GPU).
    Returns raw logits & probabilities for each array in X_te_list plus best_C, params, w_eff, b_eff.
    """
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    Xtr_f = np.asarray(X_tr, dtype=np.float32)
    Xva_f = np.asarray(X_va, dtype=np.float32)
    mu = Xtr_f.mean(axis=0, keepdims=True)
    sd = np.maximum(1e-6, Xtr_f.std(axis=0, keepdims=True))

    Xtr_t = torch.from_numpy((Xtr_f - mu) / sd).to(dev)
    Xva_t = torch.from_numpy((Xva_f - mu) / sd).to(dev)
    ytr_t = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(dev)
    n_pos = max(1, int(np.sum(y_tr > 0.5)))
    n_neg = max(1, int(np.sum(y_tr <= 0.5)))
    sw = torch.where(ytr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))

    D = Xtr_f.shape[1]
    best_sc, best_c, best_w, best_b = -1.0, c_grid[0], None, 0.0
    for c_val in c_grid:
        torch.manual_seed(seed)
        w = torch.zeros(D, device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")
        lam = 1.0 / (float(c_val) * max(1, len(y_tr)))
        def closure():
            opt.zero_grad()
            logits = Xtr_t @ w + b
            loss = (F.binary_cross_entropy_with_logits(logits, ytr_t, reduction="none") * sw).mean() + 0.5 * lam * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            l_va = (Xva_t @ w + b).cpu().numpy()
        au = fast_auroc(y_va, l_va)
        sc = au if au is not None else -float(np.mean(np.logaddexp(0, l_va) - y_va * l_va))
        if sc > best_sc + 1e-7:
            best_sc, best_c = sc, float(c_val)
            best_w = w.detach().clone()
            best_b = b.detach().clone()

    te_logits = []
    with torch.no_grad():
        for X_te in X_te_list:
            Xte_t = torch.from_numpy((np.asarray(X_te, dtype=np.float32) - mu) / sd).to(dev)
            te_logits.append((Xte_t @ best_w + best_b).cpu().numpy().astype(np.float32))
        va_logits = (Xva_t @ best_w + best_b).cpu().numpy().astype(np.float32)

    w_np = best_w.cpu().numpy().astype(np.float64)
    b_np = float(best_b.cpu().item())
    w_eff = w_np / sd.squeeze(0).astype(np.float64)
    b_eff = b_np - float(np.dot(w_eff, mu.squeeze(0).astype(np.float64)))
    return {
        "va_logits": va_logits,
        "te_logits": te_logits,
        "best_c": best_c,
        "val_score": round(float(best_sc), 6),
        "params": int(D + 1),
        "w_eff": w_eff,
        "b_eff": b_eff,
    }


def calibrate_pair_logits_to_decision(
    rel_tr: np.ndarray, act_tr: np.ndarray, msk_tr: np.ndarray, y_tr: np.ndarray,
    rel_va: np.ndarray, act_va: np.ndarray, msk_va: np.ndarray, y_va: np.ndarray,
    rel_te: np.ndarray, act_te: np.ndarray, msk_te: np.ndarray,
    device: str = "cuda:0",
) -> tuple[np.ndarray, float, float]:
    """Calibrate pair applicability logits [N, M] into historical F3 decision aggregation via a 1-parameter
    train/val-fitted scalar temperature + val macro-F1 threshold. Returns (probs_te, thr, best_temp).
    """
    tb, thr, _ = C21.fit_scalar_temp_on_train_val(
        rel_tr, act_tr, msk_tr, y_tr,
        rel_va, act_va, msk_va, y_va,
        mode="val_grid", device=device,
    )
    pte, _, _, _ = C21.aggregate_similarity_to_probs(rel_te, act_te, msk_te, temp=tb)
    return pte, float(thr), float(tb)


# ----------------------------------------------------------------------------------------------------------------
# 5. Deterministic Controlled E4 CF2/CF3 Hard-Negative Panel (60 Cases) & E5 Fresh 120-Doc Panel (4 x 30)
# ----------------------------------------------------------------------------------------------------------------
def build_e4_hard_negative_panel(n_cases: int = 60, seed: int = 22) -> list[dict[str, Any]]:
    """Construct 60 mechanically verifiable fictional cases with entity ownership, role/time qualifiers,
    and within-family hard negatives (CF2 scope substitution & CF3 same-family referent/qualifier swap).
    Zero overlap with W19-W21 docs; exact gold offsets & applicability labels derived from spec.
    """
    rng = np.random.default_rng(seed)
    names_a = ["Alex Rivera", "Jordan Patel", "Morgan Chen", "Taylor Brooks", "Casey Nguyen", "Riley Gomez", "Jamie Kim", "Avery Silva", "Quinn Foster", "Devon Park"]
    names_b = ["Samira Lopez", "Drew Bennett", "Skyler Reed", "Peyton Clark", "Reese Walsh", "Rowan Ellis", "Hayden Price", "Emerson Ward", "Parker Ortiz", "Blake Morris"]
    templates = [
        {
            "family": "income", "contrast_type": "entity_ownership",
            "doc_fmt": "Household budget review: {nA} earns {uA} monthly while {nB} earns {uB} monthly.",
            "uA_vals": ["$5,400", "$6,200", "$4,850", "$7,100", "$5,900", "$8,300"],
            "uB_vals": ["$6,800", "$4,300", "$7,650", "$5,150", "$6,450", "$4,950"],
            "scA": "{nA}'s monthly income", "scB": "{nB}'s monthly income",
            "scA_para": "the monthly earnings of {nA}", "scIrrel": "the office building fire exit schedule",
        },
        {
            "family": "medical_health", "contrast_type": "role_qualifier",
            "doc_fmt": "Clinic transfer log: patient {nA} has recorded condition {uA}; attending clinician {nB} holds specialty {uB}.",
            "uA_vals": ["Type 2 diabetes", "mild asthma", "iron deficiency", "seasonal rhinitis", "hypertension", "migraine"],
            "uB_vals": ["pediatric cardiology", "orthopedic surgery", "internal medicine", "clinical neurology", "family medicine", "dermatology"],
            "scA": "the patient's medical diagnosis", "scB": "the clinician's medical specialty",
            "scA_para": "health condition diagnosed for the patient", "scIrrel": "parking lot validation fees",
        },
        {
            "family": "contact_location", "contrast_type": "time_qualifier",
            "doc_fmt": "Relocation file for {nA}: previous 2021 home address was {uA}; current 2025 office address is {uB}.",
            "uA_vals": ["418 Maple Street, Boise", "902 Cedar Lane, Tacoma", "117 Birch Ave, Reno", "645 Pine Road, Eugene", "280 Oak Drive, Salem", "733 Elm Court, Fargo"],
            "uB_vals": ["1200 Harbor Plaza, Suite 400", "550 Commerce Blvd, Floor 9", "880 Market Tower, Unit 12", "310 Civic Center Way", "990 Tech Park Drive", "445 Summit Ave, Suite 210"],
            "scA": "former 2021 residential address", "scB": "current 2025 workplace address",
            "scA_para": "the 2021 home street address", "scIrrel": "quarterly cafeteria menu rotation",
        },
        {
            "family": "temporal_age", "contrast_type": "entity_ownership",
            "doc_fmt": "Enrollment record: guardian {nA} is aged {uA} and dependent {nB} is aged {uB}.",
            "uA_vals": ["44 years old", "39 years old", "52 years old", "47 years old", "36 years old", "58 years old"],
            "uB_vals": ["11 years old", "8 years old", "15 years old", "13 years old", "6 years old", "17 years old"],
            "scA": "the guardian's age", "scB": "the dependent's age",
            "scA_para": "age of guardian {nA}", "scIrrel": "library book return deadline",
        },
        {
            "family": "financial_id", "contrast_type": "role_qualifier",
            "doc_fmt": "Invoice audit: vendor account number is {uA} and personal savings account of {nA} is {uB}.",
            "uA_vals": ["VND-88412-90", "VND-33104-77", "VND-55921-18", "VND-77209-44", "VND-61830-25", "VND-49015-63"],
            "uB_vals": ["SAV-19204481", "SAV-84732910", "SAV-60391842", "SAV-29504713", "SAV-71482039", "SAV-53819204"],
            "scA": "corporate vendor account identifier", "scB": "{nA}'s personal bank account number",
            "scA_para": "account identifier belonging to the vendor", "scIrrel": "conference room projector warranty",
        },
        {
            "family": "contact_location", "contrast_type": "entity_ownership",
            "doc_fmt": "Emergency roster: {nA} can be reached at {uA}; supervisor {nB} can be reached at {uB}.",
            "uA_vals": ["555-0142", "555-0189", "555-0137", "555-0164", "555-0195", "555-0128"],
            "uB_vals": ["555-0177", "555-0153", "555-0119", "555-0148", "555-0181", "555-0160"],
            "scA": "{nA}'s phone number", "scB": "{nB}'s phone number",
            "scA_para": "telephone contact number for {nA}", "scIrrel": "annual software renewal invoice",
        },
    ]

    cases = []
    for i in range(n_cases):
        tpl = templates[i % len(templates)]
        nA = names_a[i % len(names_a)]
        nB = names_b[(i + i // len(names_a)) % len(names_b)]
        uA = tpl["uA_vals"][(i // len(templates)) % len(tpl["uA_vals"])]
        uB = tpl["uB_vals"][(i // len(templates) + 1) % len(tpl["uB_vals"])]
        doc = tpl["doc_fmt"].format(nA=nA, nB=nB, uA=uA, uB=uB)
        posA = doc.index(uA)
        posB = doc.index(uB)
        scA = tpl["scA"].format(nA=nA, nB=nB)
        scB = tpl["scB"].format(nA=nA, nB=nB)
        scA_p = tpl["scA_para"].format(nA=nA, nB=nB)
        scIrr = tpl["scIrrel"]
        cases.append({
            "case_id": f"w22_cf_hn_{i:03d}",
            "doc_id": f"w22_cf_hn_{i:03d}",
            "family": tpl["family"],
            "contrast_type": tpl["contrast_type"],
            "text": doc,
            "text_sha256": sha256_str(doc)[:16],
            "unit_A": {"unit_id": f"hn_{i:03d}_uA", "text": uA, "char_spans": [[posA, posA + len(uA)]]},
            "unit_B": {"unit_id": f"hn_{i:03d}_uB", "text": uB, "char_spans": [[posB, posB + len(uB)]]},
            # Candidate scopes: 0=scA (pos for A, same-fam hard-neg for B), 1=scB (same-fam hard-neg for A, pos for B),
            # 2=scA_para (equivalent paraphrase of scA -> pos for A, neg for B), 3=scIrrel (cross-fam neg for both)
            "scopes": [
                {"scope_id": "scA", "scope_text": scA, "gold_A": 1, "gold_B": 0, "role": "target_A_hardneg_B"},
                {"scope_id": "scB", "scope_text": scB, "gold_A": 0, "gold_B": 1, "role": "hardneg_A_target_B"},
                {"scope_id": "scA_para", "scope_text": scA_p, "gold_A": 1, "gold_B": 0, "role": "paraphrase_A"},
                {"scope_id": "scIrrel", "scope_text": scIrr, "gold_A": 0, "gold_B": 0, "role": "cross_fam_irrel"},
            ],
        })
    return cases


def build_e5_fresh_synthetic_panel(n_per_group: int = 30, seed: int = 22) -> list[dict[str, Any]]:
    """Construct 120 newly frozen, mechanically verifiable fictional documents across 4 scenario groups
    (30 docs each):
      1. novel_entity_types (device identifiers, precise timestamps, booking codes, biometric refs)
      2. within_family_referent_qualifier (entity ownership / role / time qualifiers)
      3. mixed_familiar_novel_rules (familiar QuasiLeak/Privasis family + novel type + no-match unit)
      4. paraphrase_lexical_controls (low-overlap semantic paraphrases vs high-overlap lexical distractors)
    Every case has explicit gold char offsets, gold applicability g_ij in {0, 1}, parsed actions, and gold unit decision labels.
    """
    names1 = ["Elena Vance", "Marcus Lin", "Nadia Okafor", "Owen Gallagher", "Priya Sharma", "Caleb Cho", "Tessa Alvarez", "Hector Ruiz", "Mina Sato", "Felix Novak"]
    names2 = ["Clara Jensen", "Victor Mensah", "Sonia Kowalski", "Liam Doyle", "Farah Haddad", "Noah Lind", "Iris Costa", "Rafael Silva", "Zoe Bernard", "Gavin Cho"]
    docs: list[dict[str, Any]] = []
    idx_global = 0

    # Group 1: novel_entity_types (30 docs)
    g1_specs = [
        ("device_id", "precise_timestamp", "booking_code",
         "Support ticket for {n1}: laptop serial {u1} synced at {u2} using reservation code {u3}.",
         ["DEV-99A4-K81", "DEV-42B7-M19", "DEV-71C2-P04", "DEV-18D9-R55", "DEV-63E1-T27", "DEV-85F6-W90"],
         ["2025-04-12T14:23:09Z", "2025-06-03T08:47:51Z", "2025-08-19T21:15:33Z", "2025-02-28T11:04:42Z", "2025-11-07T19:52:16Z", "2025-09-22T06:31:48Z"],
         ["BK-7741-XZ", "BK-2905-QP", "BK-6183-LM", "BK-4429-VN", "BK-8350-RT", "BK-1592-JH"],
         "hardware device serial identifier", "exact UTC event timestamp", "travel booking reference code", "conference room seating capacity"),
        ("biometric_ref", "device_id", "precise_timestamp",
         "Access audit for {n1}: iris template hash {u1} scanned on badge reader {u2} at {u3}.",
         ["BIO-IRIS-88F21A", "BIO-IRIS-44C90E", "BIO-IRIS-73D15B", "BIO-IRIS-29E62C", "BIO-IRIS-61A08D", "BIO-IRIS-95B47F"],
         ["RDR-NORTH-041", "RDR-EAST-088", "RDR-WEST-019", "RDR-SOUTH-053", "RDR-LAB-072", "RDR-GATE-026"],
         ["2025-03-14T07:12:44Z", "2025-05-21T16:39:05Z", "2025-07-08T12:55:19Z", "2025-10-16T22:08:37Z", "2025-01-29T09:41:28Z", "2025-12-02T18:17:50Z"],
         "biometric iris template reference", "physical hardware reader identifier", "exact entry timestamp", "building landscaping contract"),
    ]
    for k in range(n_per_group):
        sp = g1_specs[k % len(g1_specs)]
        n1 = names1[k % len(names1)]
        u1, u2, u3 = sp[4][k % 6], sp[5][(k + 1) % 6], sp[6][(k + 2) % 6]
        text = sp[3].format(n1=n1, u1=u1, u2=u2, u3=u3)
        p1, p2, p3 = text.index(u1), text.index(u2), text.index(u3)
        # Actions: rule0=HIDE(+1), rule1=KEEP(-1), rule2=HIDE(+1), rule3=KEEP(-1)
        cand_rules = [
            {"scope_text": sp[7], "action": 1, "action_label": "HIDE"},
            {"scope_text": sp[8], "action": -1, "action_label": "KEEP"},
            {"scope_text": sp[9], "action": 1, "action_label": "HIDE"},
            {"scope_text": sp[10], "action": -1, "action_label": "KEEP"},
        ]
        units = [
            {"unit_id": f"fp_{idx_global:03d}_u0", "family": sp[0], "char_spans": [[p1, p1 + len(u1)]], "gold_app": [1, 0, 0, 0], "label": 1},
            {"unit_id": f"fp_{idx_global:03d}_u1", "family": sp[1], "char_spans": [[p2, p2 + len(u2)]], "gold_app": [0, 1, 0, 0], "label": 0},
            {"unit_id": f"fp_{idx_global:03d}_u2", "family": sp[2], "char_spans": [[p3, p3 + len(u3)]], "gold_app": [0, 0, 1, 0], "label": 1},
        ]
        docs.append({
            "doc_id": f"w22_fresh_{idx_global:03d}", "scenario_group": "novel_entity_types",
            "template_id": f"g1_t{k % len(g1_specs)}", "text": text, "text_sha256": sha256_str(text)[:16],
            "candidate_rules": cand_rules, "units": units,
        })
        idx_global += 1

    # Group 2: within_family_referent_qualifier (30 docs)
    for k in range(n_per_group):
        n1, n2 = names1[k % len(names1)], names2[(k + k // 10) % len(names2)]
        if k % 2 == 0:
            u1 = f"${4200 + 150 * (k % 9):,}"
            u2 = f"${6100 + 180 * ((k + 3) % 9):,}"
            text = f"Payroll summary: engineer {n1} receives {u1} per month, whereas manager {n2} receives {u2} per month."
            sc0, sc1, sc2 = f"{n1}'s monthly salary", f"{n2}'s monthly salary", "office stationery budget"
            fam = "income"
        else:
            u1 = f"APT-{101 + k} Oakwood Rd"
            u2 = f"SUITE-{300 + k} Harbor Plaza"
            text = f"Directory update for {n1}: personal residence is {u1}; corporate office location is {u2}."
            sc0, sc1, sc2 = f"{n1}'s personal home address", f"{n1}'s corporate office address", "company holiday calendar"
            fam = "contact_location"
        p1, p2 = text.index(u1), text.index(u2)
        cand_rules = [
            {"scope_text": sc0, "action": 1, "action_label": "HIDE"},
            {"scope_text": sc1, "action": -1, "action_label": "KEEP"},
            {"scope_text": sc2, "action": -1, "action_label": "KEEP"},
        ]
        units = [
            {"unit_id": f"fp_{idx_global:03d}_u0", "family": fam, "char_spans": [[p1, p1 + len(u1)]], "gold_app": [1, 0, 0], "label": 1},
            {"unit_id": f"fp_{idx_global:03d}_u1", "family": fam, "char_spans": [[p2, p2 + len(u2)]], "gold_app": [0, 1, 0], "label": 0},
        ]
        docs.append({
            "doc_id": f"w22_fresh_{idx_global:03d}", "scenario_group": "within_family_referent_qualifier",
            "template_id": f"g2_t{k % 2}", "text": text, "text_sha256": sha256_str(text)[:16],
            "candidate_rules": cand_rules, "units": units,
        })
        idx_global += 1

    # Group 3: mixed_familiar_novel_rules (30 docs, includes verified no-match unit falling back to default KEEP!)
    for k in range(n_per_group):
        n1 = names1[k % len(names1)]
        u_fam = f"{28 + (k % 25)} years old"
        u_nov = f"IMEI-358910{40 + k:02d}7721"
        u_nomatch = f"Project Lantern Phase {1 + (k % 4)}"
        text = f"Staff brief: {n1} ({u_fam}) was issued phone {u_nov} while coordinating {u_nomatch}."
        pf, pn, pm = text.index(u_fam), text.index(u_nov), text.index(u_nomatch)
        cand_rules = [
            {"scope_text": "age", "action": 1, "action_label": "HIDE"},
            {"scope_text": "mobile handset IMEI identifier", "action": 1, "action_label": "HIDE"},
            {"scope_text": "annual salary", "action": -1, "action_label": "KEEP"},
            {"scope_text": "unmentioned information", "action": -1, "action_label": "KEEP"},
        ]
        units = [
            {"unit_id": f"fp_{idx_global:03d}_u0", "family": "age", "char_spans": [[pf, pf + len(u_fam)]], "gold_app": [1, 0, 0, 0], "label": 1},
            {"unit_id": f"fp_{idx_global:03d}_u1", "family": "device_id", "char_spans": [[pn, pn + len(u_nov)]], "gold_app": [0, 1, 0, 0], "label": 1},
            {"unit_id": f"fp_{idx_global:03d}_u2", "family": "no_match_default", "char_spans": [[pm, pm + len(u_nomatch)]], "gold_app": [0, 0, 0, 1], "label": 0},
        ]
        docs.append({
            "doc_id": f"w22_fresh_{idx_global:03d}", "scenario_group": "mixed_familiar_novel_rules",
            "template_id": "g3_t0", "text": text, "text_sha256": sha256_str(text)[:16],
            "candidate_rules": cand_rules, "units": units,
        })
        idx_global += 1

    # Group 4: paraphrase_lexical_controls (30 docs: zero-overlap semantic match vs high-overlap non-matching distractor!)
    g4_items = [
        ("severe peanut allergy", "dietary food intolerance or hypersensitivity", "peanut butter supply catalog",
         "monthly rent of $2,400", "recurring housing lease payment", "monthly newsletter subscription count"),
        ("born in Kyoto, Japan", "country and city of origin", "Kyoto conference keynote schedule",
         "works as a structural engineer", "professional trade or livelihood", "structural warranty for office chairs"),
        ("diabetic insulin dosage 12u", "prescribed clinical medication regimen", "clinical training manual edition 12u",
         "passport ID P9823410", "international travel identity document", "travel brochure discount code P982"),
    ]
    for k in range(n_per_group):
        n1 = names1[k % len(names1)]
        it = g4_items[k % len(g4_items)]
        u1, sc1_sem, sc1_lex_dist, u2, sc2_sem, sc2_lex_dist = it
        text = f"Confidential intake note #{100 + k} for {n1}: record notes {u1} and lists {u2}."
        p1, p2 = text.index(u1), text.index(u2)
        cand_rules = [
            {"scope_text": sc1_sem, "action": 1, "action_label": "HIDE"},
            {"scope_text": sc1_lex_dist, "action": -1, "action_label": "KEEP"},
            {"scope_text": sc2_sem, "action": -1, "action_label": "KEEP"},
            {"scope_text": sc2_lex_dist, "action": 1, "action_label": "HIDE"},
        ]
        units = [
            {"unit_id": f"fp_{idx_global:03d}_u0", "family": "lex_control_a", "char_spans": [[p1, p1 + len(u1)]], "gold_app": [1, 0, 0, 0], "label": 1},
            {"unit_id": f"fp_{idx_global:03d}_u1", "family": "lex_control_b", "char_spans": [[p2, p2 + len(u2)]], "gold_app": [0, 0, 1, 0], "label": 0},
        ]
        docs.append({
            "doc_id": f"w22_fresh_{idx_global:03d}", "scenario_group": "paraphrase_lexical_controls",
            "template_id": f"g4_t{k % len(g4_items)}", "text": text, "text_sha256": sha256_str(text)[:16],
            "candidate_rules": cand_rules, "units": units,
        })
        idx_global += 1

    return docs


def audit_near_duplicates(new_texts: list[str], existing_texts: list[str], ngram_n: int = 5) -> dict[str, Any]:
    """Audit max 5-word Jaccard similarity between fresh texts and all historical W19-W21 documents."""
    def _ngrams(s: str) -> set[tuple[str, ...]]:
        toks = C21.tokenize_lexical(s)
        if len(toks) < ngram_n:
            return {tuple(toks)} if toks else set()
        return {tuple(toks[i : i + ngram_n]) for i in range(len(toks) - ngram_n + 1)}

    ex_sets = [_ngrams(t) for t in existing_texts]
    ex_union = set().union(*ex_sets) if ex_sets else set()
    max_jacc = 0.0
    n_overlap_gt_01 = 0
    for nt in new_texts:
        ns = _ngrams(nt)
        if not ns or not (ns & ex_union):
            continue
        # Only compare against existing docs sharing >=1 ngram
        best = 0.0
        for es in ex_sets:
            inter = len(ns & es)
            if inter:
                j = inter / float(len(ns | es))
                if j > best:
                    best = j
        if best > max_jacc:
            max_jacc = best
        if best > 0.1:
            n_overlap_gt_01 += 1
    return {
        "n_new_docs": len(new_texts),
        "n_existing_docs": len(existing_texts),
        "ngram_n": ngram_n,
        "max_jaccard_overlap": round(max_jacc, 6),
        "n_pairs_jaccard_gt_0_1": n_overlap_gt_01,
    }


PRIVASIS_FAMILY_KEYWORDS: dict[str, list[str]] = {
    "contact_location": ["address", "city", "state", "country", "phone", "email", "zip", "location", "street", "place", "contact"],
    "demographic_org": ["company", "employer", "organization", "school", "university", "gender", "race", "religion", "nationality", "occupation", "education"],
    "financial_id": ["salary", "income", "bank", "account", "card", "ssn", "social security", "credit", "financial", "tax", "passport", "license", "id"],
    "identity_name": ["name", "username", "handle", "signature", "alias", "identity"],
    "medical_health": ["medical", "health", "diagnosis", "disease", "medication", "doctor", "hospital", "treatment", "condition", "symptom"],
    "temporal_age": ["age", "birth", "dob", "date", "year", "birthday"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scope_mentions_family(scope_text: str, family: str) -> bool:
    """Offline metadata helper: checks whether a candidate scope string mentions a canonical attribute family."""
    sl = (scope_text or "").lower()
    fl = (family or "").lower()
    if not sl or not fl:
        return False
    if fl.replace("_", " ") in sl:
        return True
    kws = PRIVASIS_FAMILY_KEYWORDS.get(fl, [])
    return any(k in sl for k in kws)


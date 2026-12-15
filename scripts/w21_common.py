"""Week 21 shared utilities:
  - Deep scope action-leakage audit (keyword, compound clause, negation, quoted text)
  - Shared-space projectors (R0-R6: raw, shared-center, shared-PCA, shared-rand-orth, hist-sep-PCA, full Haar orth)
  - Pairwise geometry diagnostics (Spearman/Pearson vs R1, relevance gap, eff_rank, reconstruction RMSE, PCA residuals)
  - Learned readout modules (shared identity-init cosine, separate cosine, residual identity projector for E5)
  - Lexical BM25 + token-overlap rule matcher (A7, train-IDF only, zero gold family tags)
  - Size-matched / random-group subsamplers for E2 (SIZE, RAND, learning curves)
  - Extended CF0-CF6 deterministic builders & token-aligned pair verifier for E3/E4
  - Paired cluster bootstrap (seed=21, 2000 resamples) & unified metric helpers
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
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402
import w20_common as C20  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Deep Semantic / Structural Scope Action-Leakage Audit (Section 2.3 & 3.3)
# ----------------------------------------------------------------------------------------------------------------
_ACTION_KW_RE = re.compile(
    r"\b(hide|keep|drop|redact|remove|mask|omit|delete|erase|permit|protect|preserve|retain|forbidden|permitted|allow|share|abstract|generalize|replace)\b",
    re.IGNORECASE,
)
_COMPOUND_ACT_RE = re.compile(
    r"(?:,\s*(?:and\s+)?|\band\s+|;\s*)\b(drop|remove|redact|mask|omit|delete|keep|retain|preserve|hide|replace|abstract|generalize|permit|protect)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(not|never|except|without|unless|do\s+not|don't|cannot|no\s+longer|excluding|other\s+than)\b",
    re.IGNORECASE,
)
_QUOTE_RE = re.compile(r"['\"“”‘’][^'\"“”‘’]{2,}['\"“”‘’]")


def audit_single_scope_deep(scope_text: str) -> dict[str, Any]:
    s = scope_text or ""
    has_kw = bool(_ACTION_KW_RE.search(s))
    has_comp = bool(_COMPOUND_ACT_RE.search(s))
    has_neg = bool(_NEGATION_RE.search(s))
    has_quote = bool(_QUOTE_RE.search(s))
    is_clean = (not has_kw) and (not has_comp)
    return {
        "scope_text": s,
        "char_len": len(s),
        "word_len": len(s.split()),
        "has_action_keyword": has_kw,
        "has_compound_clause": has_comp,
        "has_negation": has_neg,
        "has_quoted_text": has_quote,
        "is_audited_action_free": is_clean,
    }


def audit_scope_list_summary(scope_texts: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    uniq = sorted(set(scope_texts))
    records = [audit_single_scope_deep(s) for s in uniq]
    rec_map = {r["scope_text"]: r for r in records}
    n_occ = len(scope_texts)
    occ_kw = sum(1 for s in scope_texts if rec_map[s]["has_action_keyword"])
    occ_comp = sum(1 for s in scope_texts if rec_map[s]["has_compound_clause"])
    occ_neg = sum(1 for s in scope_texts if rec_map[s]["has_negation"])
    occ_qt = sum(1 for s in scope_texts if rec_map[s]["has_quoted_text"])
    occ_clean = sum(1 for s in scope_texts if rec_map[s]["is_audited_action_free"])
    summary = {
        "n_unique_scopes": len(uniq),
        "n_occurrences": n_occ,
        "unique_action_kw": sum(1 for r in records if r["has_action_keyword"]),
        "unique_compound_clause": sum(1 for r in records if r["has_compound_clause"]),
        "unique_negation": sum(1 for r in records if r["has_negation"]),
        "unique_quoted_text": sum(1 for r in records if r["has_quoted_text"]),
        "unique_audited_action_free": sum(1 for r in records if r["is_audited_action_free"]),
        "occ_action_kw": occ_kw,
        "occ_action_kw_frac": round(occ_kw / max(1, n_occ), 6),
        "occ_compound_clause": occ_comp,
        "occ_compound_clause_frac": round(occ_comp / max(1, n_occ), 6),
        "occ_negation": occ_neg,
        "occ_quoted_text": occ_qt,
        "occ_audited_action_free": occ_clean,
        "occ_audited_action_free_frac": round(occ_clean / max(1, n_occ), 6),
    }
    return summary, records


# ----------------------------------------------------------------------------------------------------------------
# 2. Shared-Space & Modality Projectors for E1.1 (R0 - R6)
# ----------------------------------------------------------------------------------------------------------------
class SharedSpaceProjector:
    """Unified projector supporting matched coordinate-frame transforms on (H, S):
      - R1_raw:             identity (no centering, no scaling)
      - R2_shared_center:   subtract shared train mean mu (balanced 50/50 or unweighted)
      - R3_shared_pca:      shared train mean + shared PCA basis V [D, k_act] (same basis for H and S)
      - R4_shared_rand:     shared train mean (optional) + shared random orthonormal basis Q [D, k]
      - R6_shared_orth_rot: full-space Haar random orthogonal matrix Q in O(D), no centering (preserves raw cosine)
    """

    def __init__(
        self,
        mode: str,
        k: int | str | None = None,
        seed: int = 21,
        weighting: str = "balanced_50_50",
        center: bool = True,
    ):
        self.mode = mode
        self.k_req = k
        self.seed = seed
        self.weighting = weighting
        self.center = center
        self.d_in = 0
        self.d_out = 0
        self.train_rank = 0
        self.mu: np.ndarray | None = None
        self.basis: np.ndarray | None = None  # [D, d_out] float32
        self.explained_var_total: float = 1.0
        self.explained_var_h: float = 1.0
        self.explained_var_s: float = 1.0
        self.n_fit_h: int = 0
        self.n_fit_s: int = 0

    def fit(self, H_tr_uniq: np.ndarray, S_tr_uniq: np.ndarray) -> "SharedSpaceProjector":
        H = np.asarray(H_tr_uniq, dtype=np.float64)
        S = np.asarray(S_tr_uniq, dtype=np.float64)
        self.d_in = H.shape[1]
        self.n_fit_h = len(H)
        self.n_fit_s = len(S)

        if self.mode == "R1_raw":
            self.mu = np.zeros(self.d_in, dtype=np.float64)
            self.basis = None
            self.d_out = self.d_in
            self.train_rank = min(self.n_fit_h + self.n_fit_s, self.d_in)
            return self

        if self.mode == "R6_shared_orth_rot":
            rng = np.random.default_rng(self.seed)
            G = rng.standard_normal((self.d_in, self.d_in))
            Q, R = np.linalg.qr(G)
            sgn = np.sign(np.diag(R))
            sgn[sgn == 0] = 1.0
            Q = Q * sgn[None, :]
            self.mu = np.zeros(self.d_in, dtype=np.float64)
            self.basis = Q.astype(np.float32)
            self.d_out = self.d_in
            self.train_rank = self.d_in
            return self

        # Shared mean (either 50/50 modality-balanced or pooled unweighted)
        if self.center:
            if self.weighting == "balanced_50_50" and len(H) > 0 and len(S) > 0:
                self.mu = 0.5 * H.mean(axis=0) + 0.5 * S.mean(axis=0)
            else:
                self.mu = np.concatenate([H, S], axis=0).mean(axis=0)
        else:
            self.mu = np.zeros(self.d_in, dtype=np.float64)

        Hc = H - self.mu[None, :]
        Sc = S - self.mu[None, :]
        tot_h = float(np.sum(Hc ** 2))
        tot_s = float(np.sum(Sc ** 2))

        if self.mode == "R2_shared_center":
            self.basis = None
            self.d_out = self.d_in
            self.train_rank = min(self.n_fit_h + self.n_fit_s - 1, self.d_in)
            return self

        if self.mode == "R3_shared_pca":
            if self.weighting == "balanced_50_50" and len(H) > 0 and len(S) > 0:
                wh = math.sqrt(0.5 / max(1, len(H)))
                ws = math.sqrt(0.5 / max(1, len(S)))
                X_fit = np.concatenate([Hc * wh, Sc * ws], axis=0)
            else:
                X_fit = np.concatenate([Hc, Sc], axis=0) / math.sqrt(max(1, len(H) + len(S)))

            # Full SVD on X_fit (rows typically <= 4000, D <= 4096 -> fast & exact!)
            _, sv, Vt = np.linalg.svd(X_fit, full_matrices=False)
            pos_rank = int(np.sum(sv > 1e-7 * (sv[0] if len(sv) else 1.0)))
            self.train_rank = pos_rank
            if self.k_req == "full_rank" or self.k_req is None:
                k_act = max(2, pos_rank)
            else:
                k_act = max(2, min(int(self.k_req), pos_rank, self.d_in))
            self.d_out = k_act
            V = Vt[:k_act].T  # [D, k_act]
            self.basis = V.astype(np.float32)
            sv2 = sv ** 2
            self.explained_var_total = float(np.sum(sv2[:k_act]) / max(1e-18, np.sum(sv2)))
            self.explained_var_h = float(np.sum((Hc @ V) ** 2) / max(1e-18, tot_h))
            self.explained_var_s = float(np.sum((Sc @ V) ** 2) / max(1e-18, tot_s))
            return self

        if self.mode == "R4_shared_rand":
            k_act = max(2, min(int(self.k_req), self.d_in))
            self.d_out = k_act
            self.train_rank = min(self.n_fit_h + self.n_fit_s, self.d_in)
            rng = np.random.default_rng(self.seed)
            G = rng.standard_normal((self.d_in, k_act))
            Q, _ = np.linalg.qr(G, mode="reduced")
            self.basis = Q.astype(np.float32)
            self.explained_var_h = float(np.sum((Hc @ Q) ** 2) / max(1e-18, tot_h))
            self.explained_var_s = float(np.sum((Sc @ Q) ** 2) / max(1e-18, tot_s))
            self.explained_var_total = 0.5 * (self.explained_var_h + self.explained_var_s)
            return self

        raise ValueError(f"Unknown SharedSpaceProjector mode: {self.mode}")

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float32)
        if self.mu is not None and np.any(self.mu != 0.0):
            Xf = Xf - self.mu.astype(np.float32)
        if self.basis is not None:
            Xf = Xf @ self.basis
        return Xf.astype(np.float32)

    def transform_residual(self, X: np.ndarray) -> np.ndarray:
        """Return orthogonal residual X_c - (X_c @ V) @ V^T in ambient R^D."""
        Xf = np.asarray(X, dtype=np.float32)
        if self.mu is not None and np.any(self.mu != 0.0):
            Xf = Xf - self.mu.astype(np.float32)
        if self.basis is None:
            return np.zeros_like(Xf)
        proj = (Xf @ self.basis) @ self.basis.T
        return (Xf - proj).astype(np.float32)

    def transform_3d(self, X3: np.ndarray, mask: np.ndarray) -> np.ndarray:
        N, M, _ = X3.shape
        out = np.zeros((N, M, self.d_out), dtype=np.float32)
        if np.any(mask):
            out[mask] = self.transform(X3[mask])
        return out

    def transform_3d_residual(self, X3: np.ndarray, mask: np.ndarray) -> np.ndarray:
        N, M, D = X3.shape
        out = np.zeros((N, M, D), dtype=np.float32)
        if np.any(mask):
            out[mask] = self.transform_residual(X3[mask])
        return out


# ----------------------------------------------------------------------------------------------------------------
# 3. Cosine / Similarity Scorers & Geometry Diagnostics (FP32)
# ----------------------------------------------------------------------------------------------------------------
def compute_cosine_matrix(H: np.ndarray, S: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Compute exact FP32 cosine similarity matrix [N, M] for paired unit H [N, d] and scopes S [N, M, d]."""
    H64 = np.asarray(H, dtype=np.float32)
    S64 = np.asarray(S, dtype=np.float32)
    h_norm = np.linalg.norm(H64, axis=-1, keepdims=True)
    s_norm = np.linalg.norm(S64, axis=-1, keepdims=True)
    n_zero_h = int(np.sum(h_norm.squeeze(-1) < 1e-8))
    n_zero_s = int(np.sum((s_norm.squeeze(-1) < 1e-8) & mask))
    hn = H64 / np.maximum(1e-8, h_norm)
    sn = S64 / np.maximum(1e-8, s_norm)
    sim = np.einsum("nd,nmd->nm", hn, sn).astype(np.float32)
    sim = np.where(mask, sim, 0.0)
    return sim, {"n_zero_norm_h": n_zero_h, "n_zero_norm_s": n_zero_s}


def aggregate_similarity_to_probs(
    sim: np.ndarray,      # [N, M] raw similarity
    act: np.ndarray,      # [N, M] action in {-1, 0, +1}
    mask: np.ndarray,     # [N, M] bool
    temp: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply exact F3/Q0 aggregation: rel_logits = sim * temp; alpha = softmax(rel_logits); s = sum(alpha*a); p = (s+1)/2."""
    rl = (sim * float(temp)).astype(np.float64)
    rl_m = np.where(mask, rl, -1e9)
    mx = np.max(rl_m, axis=-1, keepdims=True)
    ex = np.where(mask, np.exp(np.clip(rl_m - mx, -80.0, 80.0)), 0.0)
    alpha = ex / np.maximum(1e-12, np.sum(ex, axis=-1, keepdims=True))
    s_signed = np.sum(alpha * act, axis=-1)
    probs = np.clip((s_signed + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
    return probs.astype(np.float64), s_signed.astype(np.float64), alpha.astype(np.float32), rl.astype(np.float32)


def fit_scalar_temp_on_train_val(
    sim_tr: np.ndarray, act_tr: np.ndarray, mask_tr: np.ndarray, y_tr: np.ndarray,
    sim_va: np.ndarray, act_va: np.ndarray, mask_va: np.ndarray, y_va: np.ndarray,
    mode: str = "adam_bce_val_f1",  # matches exact Q0_cos training path, OR 'val_grid'
    device: str = "cuda:0",
) -> tuple[float, float, float]:
    """Fit 1-parameter scalar temperature temp in [0.1, 50.0] strictly on train/val.
    Returns (best_temp, best_thr, best_val_f1).
    """
    if mode == "val_grid":
        grid = [0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0]
        best_t, best_thr, best_f1 = 5.0, 0.5, -1.0
        for t in grid:
            pva, _, _, _ = aggregate_similarity_to_probs(sim_va, act_va, mask_va, temp=t)
            thr, f1 = C18.select_threshold_macro_f1(y_va, pva)
            if f1 > best_f1 + 1e-12:
                best_f1, best_t, best_thr = f1, t, thr
        return float(best_t), float(best_thr), float(best_f1)

    # Exact Q0_cos AdamW optimization path (matches w20_e1_headroom.py lines 155-242!)
    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(15)
    np.random.seed(15)
    temp_p = nn.Parameter(torch.tensor(5.0, device=dev))
    opt = torch.optim.AdamW([temp_p], lr=5e-2, weight_decay=0.0)
    s_tr_t = torch.from_numpy(sim_tr.astype(np.float32)).to(dev)
    a_tr_t = torch.from_numpy(act_tr.astype(np.float32)).to(dev)
    m_tr_t = torch.from_numpy(mask_tr).to(dev)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    sw_t = torch.where(y_tr_t > 0.5, (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg))

    s_va_t = torch.from_numpy(sim_va.astype(np.float32)).to(dev)
    a_va_t = torch.from_numpy(act_va.astype(np.float32)).to(dev)
    m_va_t = torch.from_numpy(mask_va).to(dev)

    best_f1, best_thr, best_temp, bad = -1.0, 0.5, 5.0, 0
    rng = np.random.default_rng(15)
    bs = 128
    for _ in range(50):
        perm = rng.permutation(len(sim_tr))
        for i in range(0, len(sim_tr), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            rl = s_tr_t[idx] * temp_p.clamp(0.1, 50.0)
            al = F.softmax(rl.masked_fill(~m_tr_t[idx], -1e9), dim=-1) * m_tr_t[idx].float()
            al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
            s_sig = (al * a_tr_t[idx]).sum(dim=-1)
            prob = ((s_sig + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
            loss = (F.binary_cross_entropy(prob, y_tr_t[idx], reduction="none") * sw_t[idx]).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            rl_v = s_va_t * temp_p.clamp(0.1, 50.0)
            al_v = F.softmax(rl_v.masked_fill(~m_va_t, -1e9), dim=-1) * m_va_t.float()
            al_v = al_v / (al_v.sum(dim=-1, keepdim=True) + 1e-8)
            p_va = (((al_v * a_va_t).sum(dim=-1) + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5).cpu().numpy()
        thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
        if f1 > best_f1 + 1e-6:
            best_f1, best_thr = f1, thr
            best_temp = float(temp_p.clamp(0.1, 50.0).item())
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break
    return best_temp, best_thr, best_f1


def compute_pair_geometry_diagnostics(
    sim: np.ndarray,
    mask: np.ndarray,
    gold_app: np.ndarray,
    ref_sim: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute relevance gap, rank/Pearson correlation vs reference similarity (R1), and mean gold-rule rank."""
    pos_m = mask & (gold_app > 0.5)
    has_pos = (gold_app * mask).sum(axis=1, keepdims=True) > 0.5
    neg_m = mask & (gold_app <= 0.5) & has_pos
    pos_mean = float(np.mean(sim[pos_m])) if np.any(pos_m) else None
    neg_mean = float(np.mean(sim[neg_m])) if np.any(neg_m) else None
    gap = (pos_mean - neg_mean) if (pos_mean is not None and neg_mean is not None) else None

    # Mean rank of best gold rule (1-indexed)
    gold_ranks = []
    for i in range(len(sim)):
        m = mask[i]
        if not np.any(m) or np.sum(gold_app[i, m]) == 0:
            continue
        sc = sim[i, m]
        ga = gold_app[i, m]
        order = np.argsort(-sc)
        gold_ranks.append(float(int(np.argmax(ga[order] > 0.5)) + 1))

    pr_r, sp_r = None, None
    if ref_sim is not None and np.sum(mask) >= 10:
        a = sim[mask].astype(np.float64)
        b = ref_sim[mask].astype(np.float64)
        if np.std(a) > 1e-12 and np.std(b) > 1e-12:
            pr_r = float(pearsonr(a, b)[0])
            sp_r = float(spearmanr(a, b)[0])

    return {
        "sim_pos_mean": round(pos_mean, 6) if pos_mean is not None else None,
        "sim_neg_mean": round(neg_mean, 6) if neg_mean is not None else None,
        "sim_gap": round(gap, 6) if gap is not None else None,
        "mean_gold_rank": round(float(np.mean(gold_ranks)), 4) if gold_ranks else None,
        "pearson_vs_R1": round(pr_r, 6) if pr_r is not None else None,
        "spearman_vs_R1": round(sp_r, 6) if sp_r is not None else None,
    }


def compute_effective_rank(X: np.ndarray) -> float:
    X64 = np.asarray(X, dtype=np.float64)
    if len(X64) <= 1:
        return 0.0
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    # Use smaller gram matrix for speed when D > N or N > D
    if Xc.shape[0] < Xc.shape[1]:
        G = (Xc @ Xc.T) / max(1, len(Xc) - 1)
    else:
        G = (Xc.T @ Xc) / max(1, len(Xc) - 1)
    eigs = np.maximum(0.0, np.linalg.eigvalsh(G))
    tot = float(np.sum(eigs))
    if tot <= 1e-18:
        return 0.0
    p = eigs / tot
    p = p[p > 1e-18]
    return float(np.exp(-np.sum(p * np.log(p))))


# ----------------------------------------------------------------------------------------------------------------
# 4. E1.3 & E5 PyTorch Readout Modules
# ----------------------------------------------------------------------------------------------------------------
class SharedOrthCosineReadout(nn.Module):
    """Shared projection W in R^{d_in x r} initialized to an orthonormal/PCA basis (or identity residual),
    scoring pairs via normalized cosine similarity * scalar temp + Action aggregation.
    """

    def __init__(self, d_in: int, rank: int, init_basis: np.ndarray | None = None, residual_full: bool = False):
        super().__init__()
        self.d_in = d_in
        self.rank = min(rank, d_in)
        self.residual_full = residual_full
        if residual_full:
            # Low-rank residual around identity: z = h + W_up(W_down(h))
            self.W_down = nn.Linear(d_in, self.rank, bias=False)
            self.W_up = nn.Linear(self.rank, d_in, bias=False)
            nn.init.zeros_(self.W_up.weight)
        else:
            self.W = nn.Linear(d_in, self.rank, bias=False)
            if init_basis is not None and init_basis.shape == (d_in, self.rank):
                with torch.no_grad():
                    self.W.weight.copy_(torch.from_numpy(init_basis.T.astype(np.float32)))
            else:
                nn.init.orthogonal_(self.W.weight)
        self.temp = nn.Parameter(torch.tensor(5.0))

    def project(self, x: torch.Tensor) -> torch.Tensor:
        if self.residual_full:
            return x + self.W_up(self.W_down(x))
        return self.W(x)

    def forward_with_details(self, h: torch.Tensor, k_rules: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        z = F.normalize(self.project(h), dim=-1, eps=1e-8)
        v = F.normalize(self.project(k_rules), dim=-1, eps=1e-8)
        rel_logits = (v * z.unsqueeze(1)).sum(dim=-1) * self.temp.clamp(0.1, 50.0)
        al = F.softmax(rel_logits.masked_fill(~mask, -1e9), dim=-1) * mask.float()
        al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
        s = (al * actions).sum(dim=-1)
        prob = ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
        return prob, s, al, rel_logits, z, v


class SeparateCosineReadout(nn.Module):
    """Separate unit/scope projections U_h, U_k at matched output width r with normalized cosine scoring."""

    def __init__(self, d_h: int, d_k: int, rank: int, init_basis_h: np.ndarray | None = None, init_basis_k: np.ndarray | None = None):
        super().__init__()
        self.rank = min(rank, d_h, d_k)
        self.U_h = nn.Linear(d_h, self.rank, bias=False)
        self.U_k = nn.Linear(d_k, self.rank, bias=False)
        if init_basis_h is not None and init_basis_h.shape == (d_h, self.rank):
            with torch.no_grad():
                self.U_h.weight.copy_(torch.from_numpy(init_basis_h.T.astype(np.float32)))
        else:
            nn.init.orthogonal_(self.U_h.weight)
        if init_basis_k is not None and init_basis_k.shape == (d_k, self.rank):
            with torch.no_grad():
                self.U_k.weight.copy_(torch.from_numpy(init_basis_k.T.astype(np.float32)))
        else:
            nn.init.orthogonal_(self.U_k.weight)
        self.temp = nn.Parameter(torch.tensor(5.0))

    def forward_with_details(self, h: torch.Tensor, k_rules: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        z = F.normalize(self.U_h(h), dim=-1, eps=1e-8)
        v = F.normalize(self.U_k(k_rules), dim=-1, eps=1e-8)
        rel_logits = (v * z.unsqueeze(1)).sum(dim=-1) * self.temp.clamp(0.1, 50.0)
        al = F.softmax(rel_logits.masked_fill(~mask, -1e9), dim=-1) * mask.float()
        al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
        s = (al * actions).sum(dim=-1)
        prob = ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
        return prob, s, al, rel_logits, z, v


class ResidualIdentityGatedReadout(nn.Module):
    """Optional E5 diagnostic: fixed residual identity-preserving projection combining raw full-D cosine
    with a low-rank learned residual delta in the shared full space:
      z = normalize(normalize(h) + gamma * W_up(W_down(normalize(h))))
    """

    def __init__(self, d_in: int, rank: int = 8, gamma: float = 0.25):
        super().__init__()
        self.gamma = float(gamma)
        self.W_down = nn.Linear(d_in, rank, bias=False)
        self.W_up = nn.Linear(rank, d_in, bias=False)
        nn.init.zeros_(self.W_up.weight)
        self.temp = nn.Parameter(torch.tensor(5.0))

    def project(self, x: torch.Tensor) -> torch.Tensor:
        xn = F.normalize(x, dim=-1, eps=1e-8)
        if self.gamma == 0.0:
            return xn
        return F.normalize(xn + self.gamma * self.W_up(self.W_down(xn)), dim=-1, eps=1e-8)

    def forward_with_details(self, h: torch.Tensor, k_rules: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        z = self.project(h)
        v = self.project(k_rules)
        rel_logits = (v * z.unsqueeze(1)).sum(dim=-1) * self.temp.clamp(0.1, 50.0)
        al = F.softmax(rel_logits.masked_fill(~mask, -1e9), dim=-1) * mask.float()
        al = al / (al.sum(dim=-1, keepdim=True) + 1e-8)
        s = (al * actions).sum(dim=-1)
        prob = ((s + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
        return prob, s, al, rel_logits, z, v


# ----------------------------------------------------------------------------------------------------------------
# 5. Lexical BM25 + Token Overlap Rule Matcher (A7, Train-Only IDF, Zero Gold Family Tags)
# ----------------------------------------------------------------------------------------------------------------
_WORD_TOK_RE = re.compile(r"[a-z0-9]+")


def tokenize_lexical(text: str) -> list[str]:
    return _WORD_TOK_RE.findall((text or "").lower())


class LexicalBM25Matcher:
    """Train-only BM25 + normalized token overlap lexical rule matcher (no gold family labels)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.idf: dict[str, float] = {}
        self.avgdl: float = 1.0
        self.default_idf: float = 1.0

    def fit(self, train_scope_texts: list[str]) -> "LexicalBM25Matcher":
        docs = [tokenize_lexical(s) for s in train_scope_texts if s]
        N = max(1, len(docs))
        self.avgdl = float(np.mean([len(d) for d in docs])) if docs else 1.0
        df = collections.Counter()
        for d in docs:
            for t in set(d):
                df[t] += 1
        self.idf = {t: math.log((N - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}
        self.default_idf = math.log((N + 0.5) / 0.5 + 1.0)
        return self

    def score_pair(self, unit_text: str, scope_text: str) -> tuple[float, float]:
        ut = tokenize_lexical(unit_text)
        st = tokenize_lexical(scope_text)
        if not ut or not st:
            return 0.0, 0.0
        # Normalized Jaccard / containment overlap
        su, ss = set(ut), set(st)
        overlap = len(su & ss) / max(1, min(len(su), len(ss)))
        # BM25 treating scope_text as document and unit_text as query
        tf = collections.Counter(st)
        dl = float(len(st))
        bm25 = 0.0
        for q in su:
            f = tf.get(q, 0)
            if f > 0:
                idf = self.idf.get(q, self.default_idf)
                bm25 += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl)))
        # Normalize BM25 roughly by query length so temperature scale is comparable
        bm25_norm = bm25 / max(1.0, math.sqrt(len(su)))
        return float(bm25_norm), float(overlap)


# ----------------------------------------------------------------------------------------------------------------
# 6. Size-Matched & Random Group Subsamplers for E2 (SIZE, RAND, Learning Curves)
# ----------------------------------------------------------------------------------------------------------------
def select_size_matched_groups(
    group_ids: np.ndarray,     # [N_units] group identifier (profile_id or doc_id)
    labels: np.ndarray,        # [N_units] binary label
    target_n_units: int,
    target_n_groups: int,
    target_pos_rate: float,
    seed: int = 21,
) -> np.ndarray:
    """Deterministically select a subset of whole groups matching target_n_groups / target_n_units / pos_rate."""
    by_g: dict[Any, list[int]] = collections.defaultdict(list)
    for i, g in enumerate(group_ids):
        by_g[g].append(i)
    uniq_g = sorted(by_g.keys())
    if len(uniq_g) <= target_n_groups:
        return np.ones(len(group_ids), dtype=bool)

    # Search 200 random group draws of size target_n_groups and pick closest in (unit_count, pos_rate)
    rng = np.random.default_rng(seed)
    g_sizes = np.array([len(by_g[g]) for g in uniq_g], dtype=np.float64)
    g_pos = np.array([float(np.sum(labels[by_g[g]] == 1)) for g in uniq_g], dtype=np.float64)

    best_score = float("inf")
    best_sel = None
    k_g = max(1, min(len(uniq_g), int(target_n_groups)))
    for _ in range(250):
        chosen = rng.choice(len(uniq_g), size=k_g, replace=False)
        nu = float(np.sum(g_sizes[chosen]))
        pr = float(np.sum(g_pos[chosen]) / max(1.0, nu))
        sc = abs(nu - target_n_units) / max(1.0, target_n_units) + 2.0 * abs(pr - target_pos_rate)
        if sc < best_score:
            best_score = sc
            best_sel = chosen

    chosen_set = {uniq_g[i] for i in best_sel}
    return np.array([g in chosen_set for g in group_ids], dtype=bool)


# ----------------------------------------------------------------------------------------------------------------
# 7. Extended Counterfactual Builder (CF0 - CF6) & Equal-Token-Length Pair Builder for E4
# ----------------------------------------------------------------------------------------------------------------
def build_w21_extended_cf_record(rec: dict) -> dict:
    """Extend a W19/W20 7-variant counterfactual record with deterministic CF0, CF5, CF6 variants:
      - HK_repeat (CF0): exact byte-identical repeat of HK
      - HK_reorder (CF5): exact same 2 rules in reversed order (B then A)
      - HK_neutral_edit (CF6): header/phrase neutral edit preserving exact rules and matched char length
    """
    out = json.loads(json.dumps(rec))  # deep copy
    hk = out["variants"]["HK"]
    hk_txt = hk["text"]
    lines = hk_txt.splitlines()
    # CF0: exact repeat
    out["variants"]["HK_repeat"] = {
        "text": hk_txt,
        "label_A": hk["label_A"],
        "label_B": hk["label_B"],
        "cf_category": "CF0_repeat",
        "sha256": hashlib.sha256(hk_txt.encode("utf-8")).hexdigest()[:16],
    }
    # CF5: reorder independent rules (swap rule lines 1 and 2, keep header identical)
    if len(lines) >= 3:
        reord_txt = "\n".join([lines[0], lines[2], lines[1]] + lines[3:])
    else:
        reord_txt = hk_txt
    out["variants"]["HK_reorder"] = {
        "text": reord_txt,
        "label_A": hk["label_A"],
        "label_B": hk["label_B"],
        "cf_category": "CF5_reorder",
        "sha256": hashlib.sha256(reord_txt.encode("utf-8")).hexdigest()[:16],
    }
    # CF6: length-matched neutral header edit ("Privacy Policy (order-independent):" -> 36 chars ->
    # "Sharing Notice (order-independent):" = 35 chars -> "Sharing Rules  (order-independent):" or
    # "Privacy Notice (order-independent):" = exact 35 chars? Wait: len("Privacy Policy (order-independent):")=35!
    # len("Sharing Notice (order-independent):") = 35! Exact character count match!)
    if lines and lines[0] == "Privacy Policy (order-independent):":
        neut_hdr = "Sharing Notice (order-independent):"
    else:
        neut_hdr = lines[0].replace("Policy", "Notice") if lines else ""
    neut_txt = "\n".join([neut_hdr] + lines[1:]) if lines else hk_txt
    out["variants"]["HK_neutral_edit"] = {
        "text": neut_txt,
        "label_A": hk["label_A"],
        "label_B": hk["label_B"],
        "cf_category": "CF6_neutral_edit",
        "sha256": hashlib.sha256(neut_txt.encode("utf-8")).hexdigest()[:16],
    }
    # Tag existing 7 variants with W21 category mapping
    cat_map = {
        "HH": "CF1_base_HH",
        "HK": "CF1_CF2_base_HK",
        "KH": "CF1_CF2_swap_KH",
        "KK": "CF1_base_KK",
        "HK_para": "CF3_paraphrase",
        "KH_para": "CF3_paraphrase",
        "HK_irrel": "CF4_irrel_rule",
    }
    for vn, cat in cat_map.items():
        if vn in out["variants"]:
            out["variants"][vn]["cf_category"] = cat
    return out


def build_equal_length_patch_policies(scope_a: str, scope_b: str, tok) -> tuple[str, str, bool]:
    """Construct minimal single-rule flip policies (p_HH vs p_HK) where ONLY rule B's action flips
    (HIDE vs KEEP) with verified identical token length for exact positional activation patching (E4).
    """
    p_hh = f"Rules:\n- HIDE: {scope_a}.\n- HIDE: {scope_b}."
    p_hk = f"Rules:\n- HIDE: {scope_a}.\n- KEEP: {scope_b}."
    ids_hh = tok(p_hh, add_special_tokens=False)["input_ids"]
    ids_hk = tok(p_hk, add_special_tokens=False)["input_ids"]
    if len(ids_hh) == len(ids_hk):
        return p_hh, p_hk, True
    # Fallback lowercase words often single-token in BPE
    p_hh2 = f"Rules:\n- hide: {scope_a}.\n- hide: {scope_b}."
    p_hk2 = f"Rules:\n- hide: {scope_a}.\n- keep: {scope_b}."
    ids_hh2 = tok(p_hh2, add_special_tokens=False)["input_ids"]
    ids_hk2 = tok(p_hk2, add_special_tokens=False)["input_ids"]
    return p_hh2, p_hk2, (len(ids_hh2) == len(ids_hk2))


# ----------------------------------------------------------------------------------------------------------------
# 8. Paired Cluster Bootstrap (seed=21, 2000 resamples)
# ----------------------------------------------------------------------------------------------------------------
def paired_cluster_bootstrap_delta(
    cluster_ids: list[str],
    metric_fn_a,
    metric_fn_b,
    n_boot: int = 2000,
    seed: int = 21,
) -> dict[str, dict[str, float | None]]:
    """Compute paired cluster bootstrap CIs for point_a, point_b, and delta = A - B on identical draws."""
    full_idx = np.arange(len(cluster_ids), dtype=np.int64)
    pa = metric_fn_a(full_idx)
    pb = metric_fn_b(full_idx)

    by_cl: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(cluster_ids):
        by_cl[c].append(i)
    uniq_cl = sorted(by_cl.keys())
    n_cl = len(uniq_cl)
    if n_cl == 0:
        return {}
    cl_arrays = [np.array(by_cl[c], dtype=np.int64) for c in uniq_cl]
    rng = np.random.default_rng(seed)

    keys = sorted(set(pa.keys()) & set(pb.keys()))
    sa = {k: [] for k in keys}
    sd = {k: [] for k in keys}
    for _ in range(n_boot):
        chosen = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_arrays[c] for c in chosen])
        ra = metric_fn_a(idx)
        rb = metric_fn_b(idx)
        for k in keys:
            va, vb = ra.get(k), rb.get(k)
            if va is not None and not math.isnan(va):
                sa[k].append(float(va))
                if vb is not None and not math.isnan(vb):
                    sd[k].append(float(va) - float(vb))

    out = {}
    for k in keys:
        va_pt, vb_pt = pa.get(k), pb.get(k)
        d_pt = (float(va_pt) - float(vb_pt)) if (va_pt is not None and vb_pt is not None) else None
        lo_a, hi_a = (np.percentile(sa[k], [2.5, 97.5]) if len(sa[k]) >= 20 else (None, None))
        lo_d, hi_d = (np.percentile(sd[k], [2.5, 97.5]) if len(sd[k]) >= 20 else (None, None))
        out[k] = {
            "point_a": float(va_pt) if va_pt is not None else None,
            "a_ci_lo": float(lo_a) if lo_a is not None else None,
            "a_ci_hi": float(hi_a) if hi_a is not None else None,
            "point_b": float(vb_pt) if vb_pt is not None else None,
            "delta": d_pt,
            "delta_ci_lo": float(lo_d) if lo_d is not None else None,
            "delta_ci_hi": float(hi_d) if hi_d is not None else None,
        }
    return out


def compute_strict_hk_metrics(meta_list: list[dict], probs: np.ndarray, thr: float) -> dict[str, Any]:
    """Compute P1 metrics strictly on explicit HIDE/KEEP arms (excluding NEUTRAL on QuasiLeak)."""
    hk_m = np.array([bool(m.get("strict_hk", True)) for m in meta_list], dtype=bool)
    if not np.any(hk_m):
        return {"n_strict_hk": 0, "auroc_strict_hk": None, "macro_f1_strict_hk": None}
    y = np.array([int(m["label"]) for m in meta_list], dtype=int)[hk_m]
    p = np.asarray(probs, dtype=np.float64)[hk_m]
    res = C18.compute_p1_metrics(y, p, thr, compute_auprc=False)
    return {
        "n_strict_hk": int(np.sum(hk_m)),
        "auroc_strict_hk": res["auroc"],
        "macro_f1_strict_hk": res["macro_f1"],
    }


def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

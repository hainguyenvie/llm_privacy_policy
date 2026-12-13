"""Week 20 shared utilities: versioned parsers (preserving W19 v1 + W20 v2),
scope-only NS-all prompt builder & leakage audit, P1-P4 + binding metrics,
paired cluster bootstrap, geometry/health diagnostics, and W20 PyTorch modules (G1-G8, Q0-Q6).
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
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# 1. Versioned Parsers (W20 v2 fixes documented W19 CF parser & surface-stats bugs; W19 v1 preserved in w19_common)
# ----------------------------------------------------------------------------------------------------------------
_ACTION_LEAK_RE = re.compile(
    r"\b(hide|keep|drop|redact|remove|mask|omit|delete|erase|permit|protect|preserve|retain|forbidden|permitted|allow|share)\b",
    re.IGNORECASE,
)


def parse_cf_policy_rules_v2(policy_text: str) -> dict[str, Any]:
    """W20 versioned deterministic policy-text-only parser for controlled counterfactual templates
    (HH, HK, KH, KK, HK_para, KH_para, HK_irrel) across BOTH QuasiLeak and Privasis.
    Extracts exact action-free scope_text consistently across all 7 variants without dropping KEEP rules
    or falling back to raw full sentences.
    """
    txt = policy_text or ""
    rules: list[dict[str, Any]] = []
    unresolved: list[str] = []

    line_pat = re.compile(
        r"^\s*-\s*(HIDE|KEEP|NEUTRAL|PROTECT|PERMIT)\s*(?:\([^)]*\))?\s*:\s*(.+?)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    for m in line_pat.finditer(txt):
        verb = m.group(1).upper()
        body = m.group(2).strip().rstrip(".")
        if verb in ("HIDE", "PROTECT"):
            act_val, act_lbl = +1, "HIDE"
        elif verb in ("KEEP", "PERMIT"):
            act_val, act_lbl = -1, "KEEP"
        else:
            act_val, act_lbl = 0, "NEUTRAL"

        # Strip boilerplate wrapper phrases strictly from policy text to isolate exact scope string
        sc = body
        # Patterns used in W19 build_cf_policies:
        #   "Remove or redact all details revealing {scope}"
        #   "Explicitly permit sharing all details about {scope}"
        #   "Preserve all information regarding {scope}"
        #   "Omit or mask all information regarding {scope}"
        m_sc = re.search(
            r"(?:revealing|about|regarding|related\s+to|pertaining\s+to|concerning)\s+(.+)$",
            sc,
            re.IGNORECASE,
        )
        if m_sc:
            sc = m_sc.group(1).strip().rstrip(".")
        # Normalize optional leading "the author's " / "author's " for QuasiLeak canonical scope matching
        sc_clean = re.sub(r"^(?:the\s+)?author'?s\s+", "", sc, flags=re.IGNORECASE).strip()
        if not sc_clean:
            unresolved.append(m.group(0))
            continue

        sc_pos = txt.lower().find(sc_clean.lower(), m.start(), m.end())
        char_span = [sc_pos, sc_pos + len(sc_clean)] if sc_pos >= 0 else [m.start(), m.end()]
        rules.append({
            "rule_text": f"{act_lbl}: {sc_clean}",
            "full_line_text": m.group(0).strip(),
            "scope_text": sc_clean,
            "action": act_val,
            "action_label": act_lbl,
            "char_span": char_span,
            "line_span": [m.start(), m.end()],
        })

    status = "OK" if (len(rules) > 0 and len(unresolved) == 0) else ("PARTIAL" if len(rules) > 0 else "UNSUPPORTED_PARSE")
    return {
        "rules": rules,
        "n_rules": len(rules),
        "n_unresolved": len(unresolved),
        "parse_status": status,
        "parser_version": "w20_cf_parser_v2",
    }


def extract_policy_surface_stats_v2(dataset: str, policy_text: str, is_bulleted: bool = True) -> np.ndarray:
    """Correct argument-order wrapper around C19.extract_policy_surface_stats(dataset, policy_text)."""
    return C19.extract_policy_surface_stats(dataset, policy_text, is_bulleted=is_bulleted)


def build_layout_NS_all(scope_texts: list[str], doc_text: str) -> tuple[str, int, int, int, int, list[str]]:
    """Action-free contextual prompt layout: [All action-free scopes (sorted deterministically)] + [Doc].
    Scope ordering is strictly alphabetical (independent of action values).
    Returns (full_str, sc_c0, sc_c1, doc_c0, doc_c1, ordered_scopes).
    """
    ordered = sorted(set(s.strip() for s in scope_texts if s and s.strip()), key=lambda x: x.lower())
    scope_block = "\n".join(f"- {s}" for s in ordered) if ordered else "- none"
    p1 = "Disclosure Scopes:\n"
    p2 = "\n\nDocument:\n"
    full = p1 + scope_block + p2 + doc_text
    sc_c0 = len(p1)
    sc_c1 = sc_c0 + len(scope_block)
    doc_c0 = sc_c1 + len(p2)
    doc_c1 = doc_c0 + len(doc_text)
    return full, sc_c0, sc_c1, doc_c0, doc_c1, ordered


def audit_scope_action_leakage(scope_texts: list[str]) -> dict[str, Any]:
    """Audit whether action/polarity words appear inside parsed action-free scope strings."""
    n_tot = len(scope_texts)
    flagged = [s for s in scope_texts if _ACTION_LEAK_RE.search(s or "")]
    return {
        "n_scopes": n_tot,
        "n_with_action_word": len(flagged),
        "frac_with_action_word": round(len(flagged) / max(1, n_tot), 6),
        "sample_flagged": sorted(set(flagged))[:15],
    }


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def dedup_rows_fast(X: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
    """Fast O(N) deterministic row deduplication (avoids O(N log N * D) np.unique(axis=0))."""
    if len(X) <= 1:
        return X
    if ids is not None:
        _, first_idx = np.unique(ids, return_index=True)
        return X[np.sort(first_idx)]
    Xc = np.ascontiguousarray(X, dtype=np.float32)
    seen: dict[bytes, int] = {}
    keep = []
    for i in range(len(Xc)):
        h = hashlib.blake2b(Xc[i].tobytes(), digest_size=12).digest()
        if h not in seen:
            seen[h] = i
            keep.append(i)
    return X[keep]


def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# 2. Training-Only Counterfactual Pair Builders (strictly from train/val sources, ZERO test leakage)
# ----------------------------------------------------------------------------------------------------------------
QL_PARAPHRASE_TEMPLATES = [
    "{s}",
    "the author's {s}",
    "details about {s}",
    "information related to {s}",
]

PZ_PARAPHRASE_TEMPLATES = [
    "{s}",
    "the {s}",
    "details about {s}",
    "information concerning {s}",
]


def make_scope_paraphrase(scope_text: str, dataset: str, variant_idx: int = 1) -> str:
    """Deterministic action-free equivalent scope paraphrase (no gold family name, no action words)."""
    s = (scope_text or "").strip()
    if dataset == "quasileak":
        tpl = QL_PARAPHRASE_TEMPLATES[variant_idx % len(QL_PARAPHRASE_TEMPLATES)]
    else:
        tpl = PZ_PARAPHRASE_TEMPLATES[variant_idx % len(PZ_PARAPHRASE_TEMPLATES)]
    return tpl.format(s=s)


# ----------------------------------------------------------------------------------------------------------------
# 3. Representation Health & Geometry Diagnostics (Section 7)
# ----------------------------------------------------------------------------------------------------------------
def compute_repr_health(Z: np.ndarray, prefix: str = "") -> dict[str, Any]:
    """Compute representation health statistics on unique embeddings Z [N, r]."""
    Z64 = np.asarray(Z, dtype=np.float64)
    n_nonfinite = int(np.sum(~np.isfinite(Z64)))
    if n_nonfinite > 0:
        Z64 = np.nan_to_num(Z64, nan=0.0, posinf=0.0, neginf=0.0)
    N, r = Z64.shape
    norms = np.linalg.norm(Z64, axis=1)
    near_zero = int(np.sum(norms < 1e-4))
    mean_v = Z64.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_v))
    Zc = Z64 - mean_v[None, :]
    var_d = np.var(Zc, axis=0)
    cov = (Zc.T @ Zc) / max(1, N - 1) if N > 1 else np.zeros((r, r), dtype=np.float64)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(0.0, eigvals)
    tot_e = float(np.sum(eigvals))
    if tot_e > 1e-18:
        p = eigvals / tot_e
        p_pos = p[p > 1e-18]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        top1_var_frac = float(eigvals[0] / tot_e)
    else:
        eff_rank = 0.0
        top1_var_frac = 0.0
    off_mask = ~np.eye(r, dtype=bool)
    off_cov_rms = float(np.sqrt(np.mean(cov[off_mask] ** 2))) if r > 1 else 0.0

    # Fixed train-independent projected Gaussianity statistic (empirical CF distance to N(0,1) along 64 fixed dirs)
    rng = np.random.default_rng(2020)
    dirs = rng.standard_normal((r, 64))
    dirs = dirs / np.maximum(1e-12, np.linalg.norm(dirs, axis=0, keepdims=True))
    sd_z = np.maximum(1e-6, np.std(Zc, axis=0, keepdims=True))
    Z_std = Zc / sd_z
    proj = Z_std @ dirs  # [N, 64]
    t_grid = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    cf_diffs = []
    for t in t_grid:
        re_emp = np.mean(np.cos(t * proj), axis=0)
        im_emp = np.mean(np.sin(t * proj), axis=0)
        target = math.exp(-0.5 * t * t)
        cf_diffs.append(np.mean((re_emp - target) ** 2 + im_emp ** 2))
    proj_gauss_stat = float(np.mean(cf_diffs))

    p_str = f"{prefix}_" if prefix else ""
    return {
        f"{p_str}n_unique": int(N),
        f"{p_str}dim": int(r),
        f"{p_str}nonfinite": n_nonfinite,
        f"{p_str}near_zero_norm": near_zero,
        f"{p_str}mean_norm": round(mean_norm, 6),
        f"{p_str}norm_p50": round(float(np.median(norms)), 6) if N else 0.0,
        f"{p_str}norm_p95": round(float(np.quantile(norms, 0.95)), 6) if N else 0.0,
        f"{p_str}var_min": round(float(np.min(var_d)), 6) if r else 0.0,
        f"{p_str}var_median": round(float(np.median(var_d)), 6) if r else 0.0,
        f"{p_str}var_max": round(float(np.max(var_d)), 6) if r else 0.0,
        f"{p_str}off_cov_rms": round(off_cov_rms, 6),
        f"{p_str}eff_rank": round(eff_rank, 4),
        f"{p_str}top1_eig_frac": round(top1_var_frac, 6),
        f"{p_str}proj_gauss_cf_err": round(proj_gauss_stat, 6),
        f"{p_str}eigvals_top8": [round(float(x), 6) for x in eigvals[:8]],
    }


def compute_pair_distance_stats(
    Z: np.ndarray,       # [N, r]
    V: np.ndarray,       # [N, M, r]
    mask: np.ndarray,    # [N, M] bool
    gold_app: np.ndarray,  # [N, M] {0, 1}
    rel_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute relevant vs irrelevant pair Euclidean distance, cosine similarity, and logit stats."""
    Zn = Z / np.maximum(1e-8, np.linalg.norm(Z, axis=-1, keepdims=True))
    Vn = V / np.maximum(1e-8, np.linalg.norm(V, axis=-1, keepdims=True))
    cos = np.sum(Vn * Zn[:, None, :], axis=-1)  # [N, M]
    dist_n = np.linalg.norm(Vn - Zn[:, None, :], axis=-1)
    dist_raw = np.linalg.norm(V - Z[:, None, :], axis=-1)

    pos_m = mask & (gold_app > 0.5)
    # Only treat pairs as irrelevant negatives on units that have >=1 known positive match
    has_pos = (gold_app * mask).sum(axis=1, keepdims=True) > 0.5
    neg_m = mask & (gold_app <= 0.5) & has_pos

    def sstats(arr, m):
        if not np.any(m):
            return None, None
        vals = arr[m]
        return round(float(np.mean(vals)), 6), round(float(np.median(vals)), 6)

    dp_m, dp_med = sstats(dist_n, pos_m)
    dn_m, dn_med = sstats(dist_n, neg_m)
    cp_m, _ = sstats(cos, pos_m)
    cn_m, _ = sstats(cos, neg_m)
    out = {
        "n_pos_pairs": int(np.sum(pos_m)),
        "n_neg_pairs": int(np.sum(neg_m)),
        "norm_dist_pos_mean": dp_m,
        "norm_dist_pos_p50": dp_med,
        "norm_dist_neg_mean": dn_m,
        "norm_dist_neg_p50": dn_med,
        "norm_dist_gap": round(dn_m - dp_m, 6) if (dp_m is not None and dn_m is not None) else None,
        "cos_pos_mean": cp_m,
        "cos_neg_mean": cn_m,
        "raw_dist_pos_mean": sstats(dist_raw, pos_m)[0],
        "raw_dist_neg_mean": sstats(dist_raw, neg_m)[0],
    }
    if rel_logits is not None:
        out["logit_pos_mean"] = sstats(rel_logits, pos_m)[0]
        out["logit_neg_mean"] = sstats(rel_logits, neg_m)[0]
    return out


def principal_angle_cosines(U1: np.ndarray, U2: np.ndarray) -> dict[str, float]:
    """Compute principal angle cosines between two subspaces [D, r] in the same ambient coordinate system."""
    Q1, _ = np.linalg.qr(U1.astype(np.float64), mode="reduced")
    Q2, _ = np.linalg.qr(U2.astype(np.float64), mode="reduced")
    svals = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    return {
        "mean_cos": round(float(np.mean(svals)), 6),
        "min_cos": round(float(np.min(svals)), 6),
        "max_cos": round(float(np.max(svals)), 6),
        "grassmann_proj_dist": round(float(np.sqrt(max(0.0, Q1.shape[1] - float(np.sum(svals ** 2))))), 6),
    }


# ----------------------------------------------------------------------------------------------------------------
# 4. Week 20 PyTorch Modules (E1 Probes Q2/Q3/Q6 & E3 Geometry Arms G1-G8)
# ----------------------------------------------------------------------------------------------------------------
class PairMLPRelevance(nn.Module):
    """Q3: Parameter-matched nonlinear pair MLP for unit-scope relevance scoring."""

    def __init__(self, d_h: int, d_k: int, hidden: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(d_h + d_k, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward_with_details(self, h: torch.Tensor, k_rules: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        B, M, _ = k_rules.shape
        h_exp = h.unsqueeze(1).expand(B, M, h.shape[-1])
        x = torch.cat([h_exp, k_rules], dim=-1)
        rel_logits = self.fc2(F.gelu(self.fc1(x))).squeeze(-1)
        rel_masked = rel_logits.masked_fill(~mask, -1e9)
        alpha = F.softmax(rel_masked, dim=-1) * mask.float()
        alpha = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-8)
        s_signed = (alpha * actions).sum(dim=-1)
        prob = ((s_signed + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
        return prob, s_signed, alpha, rel_logits


class UnifiedFactorizedGeometry(nn.Module):
    """Shared F3-scaffold projector & scorer supporting:
      - scorer_type = 'bilinear'        (G0/F3, G1, G2, G4, G5, G6, G8a)
      - scorer_type = 'bilinear_norm'   (G1_norm_ctrl: L2-normalized latent dot product)
      - scorer_type = 'euclid'          (G3_euclid / G3_iso_gauss: -0.5 * ||z - mu||^2)
      - scorer_type = 'diag_gauss'      (G3_diag_gauss: diagonal Gaussian log-likelihood)
      - scorer_type = 'bilinear_cap'    (G3_cap_ctrl: matched extra capacity on scope projector)
    Optionally attaches a shared anchor map A_psi(k) for G2 (zero per-family lookup).
    """

    def __init__(
        self,
        d_h: int,
        d_k: int,
        rank: int = 8,
        scorer_type: str = "bilinear",
        use_anchor: bool = False,
        logvar_clip: tuple[float, float] = (-4.0, 4.0),
    ):
        super().__init__()
        self.d_h = d_h
        self.d_k = d_k
        self.rank = min(rank, d_h, d_k)
        self.scorer_type = scorer_type
        self.use_anchor = use_anchor
        self.logvar_clip = logvar_clip

        self.U_h = nn.Linear(d_h, self.rank, bias=False)
        self.U_k = nn.Linear(d_k, self.rank, bias=False)
        self.b_R = nn.Parameter(torch.tensor(0.0))
        self.temp = nn.Parameter(torch.tensor(1.0))

        if scorer_type == "diag_gauss":
            self.logvar_k = nn.Linear(d_k, self.rank, bias=True)
            nn.init.zeros_(self.logvar_k.weight)
            nn.init.zeros_(self.logvar_k.bias)
        elif scorer_type == "bilinear_cap":
            # Exact parameter match to logvar_k (d_k * rank + rank)
            self.U_k_res = nn.Linear(d_k, self.rank, bias=True)
            nn.init.zeros_(self.U_k_res.weight)
            nn.init.zeros_(self.U_k_res.bias)

        if use_anchor:
            self.anchor_net = nn.Sequential(
                nn.Linear(d_k, self.rank),
                nn.GELU(),
                nn.Linear(self.rank, self.rank),
            )

    def project(self, h: torch.Tensor, k_rules: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.U_h(h)
        v = self.U_k(k_rules)
        if self.scorer_type == "bilinear_cap":
            v = v + 0.1 * F.gelu(self.U_k_res(k_rules))
        return z, v

    def get_anchor(self, k_rules: torch.Tensor) -> torch.Tensor | None:
        if not self.use_anchor:
            return None
        return self.anchor_net(k_rules)

    def forward_full(self, h: torch.Tensor, k_rules: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor):
        z, v = self.project(h, k_rules)  # z: [B, r], v: [B, M, r]
        logvar = None
        temp = self.temp.clamp(min=0.1, max=20.0)

        if self.scorer_type in ("bilinear", "bilinear_cap"):
            rel_logits = ((v * z.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.rank)) * temp + self.b_R
        elif self.scorer_type == "bilinear_norm":
            zn = F.normalize(z, dim=-1, eps=1e-8)
            vn = F.normalize(v, dim=-1, eps=1e-8)
            rel_logits = (vn * zn.unsqueeze(1)).sum(dim=-1) * temp + self.b_R
        elif self.scorer_type == "euclid":
            sq = ((z.unsqueeze(1) - v) ** 2).sum(dim=-1) / math.sqrt(self.rank)
            rel_logits = (-0.5 * sq) * temp + self.b_R
        elif self.scorer_type == "diag_gauss":
            logvar = self.logvar_k(k_rules).clamp(min=self.logvar_clip[0], max=self.logvar_clip[1])
            var = torch.exp(logvar)
            ll = -0.5 * (((z.unsqueeze(1) - v) ** 2) / var + logvar).sum(dim=-1) / math.sqrt(self.rank)
            rel_logits = ll * temp + self.b_R
        else:
            raise ValueError(self.scorer_type)

        rel_masked = rel_logits.masked_fill(~mask, -1e9)
        alpha = F.softmax(rel_masked, dim=-1) * mask.float()
        alpha = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-8)
        s_signed = (alpha * actions).sum(dim=-1)
        prob = ((s_signed + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
        anchor = self.get_anchor(k_rules) if self.use_anchor else None
        return {
            "prob": prob,
            "s_signed": s_signed,
            "alpha": alpha,
            "rel_logits": rel_logits,
            "z": z,
            "v": v,
            "logvar": logvar,
            "anchor": anchor,
        }


# ----------------------------------------------------------------------------------------------------------------
# 5. Geometry Auxiliary Loss Functions (G1, G2, G4, G5, G6)
# ----------------------------------------------------------------------------------------------------------------
def loss_g1_distance(z: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, gold_app: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    zn = F.normalize(z, dim=-1, eps=1e-8)
    vn = F.normalize(v, dim=-1, eps=1e-8)
    d = torch.sqrt(((vn - zn.unsqueeze(1)) ** 2).sum(dim=-1) + 1e-8)  # [B, M]
    pos_m = mask & (gold_app > 0.5)
    has_pos = pos_m.any(dim=-1, keepdim=True)
    neg_m = mask & (gold_app <= 0.5) & has_pos
    l_pos = (d[pos_m] ** 2).mean() if pos_m.any() else z.new_tensor(0.0)
    l_neg = (F.relu(margin - d[neg_m]) ** 2).mean() if neg_m.any() else z.new_tensor(0.0)
    return l_pos + l_neg


def loss_g1_infonce(z: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, gold_app: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    zn = F.normalize(z, dim=-1, eps=1e-8)
    vn = F.normalize(v, dim=-1, eps=1e-8)
    sim = (vn * zn.unsqueeze(1)).sum(dim=-1) / temp  # [B, M]
    pos_m = mask & (gold_app > 0.5)
    has_pos = pos_m.any(dim=-1)
    if not has_pos.any():
        return z.new_tensor(0.0)
    sim_v = sim[has_pos].masked_fill(~mask[has_pos], -1e9)
    log_p = F.log_softmax(sim_v, dim=-1)
    tgt = gold_app[has_pos] * mask[has_pos].float()
    tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return -(tgt * log_p).sum(dim=-1).mean()


def loss_var_floor(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    if x.shape[0] < 3:
        return x.new_tensor(0.0)
    sd = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
    return F.relu(1.0 - sd).mean()


def loss_g2_intersection(
    z: torch.Tensor, v: torch.Tensor, c: torch.Tensor,
    mask: torch.Tensor, gold_app: torch.Tensor,
    margin: float = 0.5, t_lo: float = 0.2, t_hi: float = 0.8,
    midpoint: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bounded normalized segment-to-anchor intersection loss + degenerate segment count."""
    zn = F.normalize(z, dim=-1, eps=1e-8).unsqueeze(1).expand_as(v)  # [B, M, r]
    vn = F.normalize(v, dim=-1, eps=1e-8)
    cn = F.normalize(c, dim=-1, eps=1e-8)

    d = vn - zn
    d_sq = (d ** 2).sum(dim=-1)  # [B, M]
    non_degen = d_sq > 1e-4
    if midpoint:
        t_star = torch.full_like(d_sq, 0.5)
    else:
        num = ((cn - zn) * d).sum(dim=-1)
        t_star = (num / (d_sq + 1e-6)).clamp(min=t_lo, max=t_hi)
    pt = zn + t_star.unsqueeze(-1) * d
    d_seg = ((cn - pt) ** 2).sum(dim=-1)  # [B, M]

    pos_m = mask & (gold_app > 0.5) & non_degen
    has_pos = (mask & (gold_app > 0.5)).any(dim=-1, keepdim=True)
    neg_m = mask & (gold_app <= 0.5) & has_pos & non_degen

    l_pos = d_seg[pos_m].mean() if pos_m.any() else z.new_tensor(0.0)
    l_neg = (F.relu(margin - torch.sqrt(d_seg[neg_m] + 1e-6)) ** 2).mean() if neg_m.any() else z.new_tensor(0.0)
    # Anti-collapse floor on unnormalized z, v, c
    v_flat = v[mask]
    c_flat = c[mask]
    l_floor = 0.05 * (loss_var_floor(z) + loss_var_floor(v_flat) + loss_var_floor(c_flat))
    stats = {
        "n_degen": int((mask & (~non_degen)).sum().item()),
        "mean_seg_len": float(torch.sqrt(d_sq[mask] + 1e-8).mean().item()) if mask.any() else 0.0,
    }
    return l_pos + l_neg + l_floor, stats


def loss_g4_relational_displacement(
    z: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, gold_app: torch.Tensor,
    scope_group_ids: torch.Tensor, margin: float = 1.0,
) -> torch.Tensor:
    """Pull positive displacement vectors d_ij = z_i - v_j within the same scope equivalence group together,
    with margin against irrelevant displacement vectors + anti-collapse variance floor.
    """
    pos_m = mask & (gold_app > 0.5)
    has_pos = pos_m.any(dim=-1, keepdim=True)
    neg_m = mask & (gold_app <= 0.5) & has_pos

    d = z.unsqueeze(1) - v  # [B, M, r]
    # Normalize displacement scale gently via L2 norm of z,v to avoid scale shrinkage shortcut
    loss_same = z.new_tensor(0.0)
    if pos_m.any():
        d_pos = d[pos_m]
        g_pos = scope_group_ids[pos_m]
        uniq_g = torch.unique(g_pos)
        terms = []
        for g in uniq_g:
            if g.item() < 0:
                continue
            gm = g_pos == g
            if gm.sum() >= 2:
                dg = d_pos[gm]
                mu_g = dg.mean(dim=0, keepdim=True)
                terms.append(((dg - mu_g) ** 2).sum(dim=-1).mean())
        if terms:
            loss_same = torch.stack(terms).mean()
        # Margin: negative displacements should stay separated from positive group centroids
        if neg_m.any() and terms:
            d_neg = d[neg_m]
            # Compare against batch positive mean centroid (fast O(N))
            mu_all = d_pos.mean(dim=0, keepdim=True)
            dist_neg = torch.sqrt(((d_neg - mu_all) ** 2).sum(dim=-1) + 1e-6)
            loss_neg = (F.relu(margin - dist_neg) ** 2).mean()
            loss_same = loss_same + 0.5 * loss_neg

    l_floor = 0.05 * (loss_var_floor(z) + loss_var_floor(v[mask]))
    return loss_same + l_floor


def _unique_rows_by_id(X: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Deduplicate rows in a batch using integer IDs so repeated identical scopes/units do not bias covariance."""
    if X.shape[0] <= 1:
        return X
    seen: dict[int, int] = {}
    keep = []
    for i, val in enumerate(ids.tolist()):
        if val not in seen:
            seen[val] = i
            keep.append(i)
    return X[keep]


def loss_g5_vc(z: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, unit_ids: torch.Tensor, scope_ids: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    zu = _unique_rows_by_id(z, unit_ids)
    vu = _unique_rows_by_id(v[mask], scope_ids[mask]) if mask.any() else v.new_zeros((0, z.shape[1]))

    def vc(X):
        if X.shape[0] < 4:
            return X.new_tensor(0.0)
        Xc = X - X.mean(dim=0, keepdim=True)
        sd = torch.sqrt(Xc.var(dim=0, unbiased=False) + eps)
        l_var = F.relu(1.0 - sd).mean()
        cov = (Xc.T @ Xc) / float(X.shape[0] - 1)
        r = cov.shape[0]
        off = cov[~torch.eye(r, dtype=torch.bool, device=X.device)]
        l_cov = (off ** 2).mean() if off.numel() > 0 else X.new_tensor(0.0)
        return l_var + l_cov

    return vc(zu) + vc(vu)


def loss_g5_moment(z: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, unit_ids: torch.Tensor, scope_ids: torch.Tensor) -> torch.Tensor:
    zu = _unique_rows_by_id(z, unit_ids)
    vu = _unique_rows_by_id(v[mask], scope_ids[mask]) if mask.any() else v.new_zeros((0, z.shape[1]))

    def mom(X):
        if X.shape[0] < 4:
            return X.new_tensor(0.0)
        mu = X.mean(dim=0)
        Xc = X - mu.unsqueeze(0)
        cov = (Xc.T @ Xc) / float(X.shape[0] - 1)
        r = cov.shape[0]
        eye = torch.eye(r, device=X.device, dtype=X.dtype)
        return (mu ** 2).mean() + ((cov - eye) ** 2).sum() / float(r)

    return mom(zu) + mom(vu)


def loss_g5_rp_gaussianity(
    z: torch.Tensor, v: torch.Tensor, mask: torch.Tensor,
    unit_ids: torch.Tensor, scope_ids: torch.Tensor,
    dirs: torch.Tensor, t_grid: torch.Tensor,
) -> torch.Tensor:
    """Empirical random-projection characteristic-function Gaussianity approximation (explicitly NOT exact SIGReg)."""
    zu = _unique_rows_by_id(z, unit_ids)
    vu = _unique_rows_by_id(v[mask], scope_ids[mask]) if mask.any() else v.new_zeros((0, z.shape[1]))

    def cf_pen(X):
        if X.shape[0] < 4:
            return X.new_tensor(0.0)
        proj = X @ dirs  # [N, K]
        errs = []
        for t in t_grid:
            re_emp = torch.cos(t * proj).mean(dim=0)
            im_emp = torch.sin(t * proj).mean(dim=0)
            tgt = torch.exp(-0.5 * t * t)
            errs.append(((re_emp - tgt) ** 2 + im_emp ** 2).mean())
        return torch.stack(errs).mean()

    return cf_pen(zu) + cf_pen(vu)


# ----------------------------------------------------------------------------------------------------------------
# 6. G7 Token-Level Alignment / Optimal Transport Module (Balanced & Unbalanced Sinkhorn)
# ----------------------------------------------------------------------------------------------------------------
def sinkhorn_ot_cost(
    C: torch.Tensor,           # [B, M, Tu, Ts] non-negative cost
    u_mask: torch.Tensor,      # [B, Tu] bool
    s_mask: torch.Tensor,      # [B, M, Ts] bool
    eps: float = 0.1,
    n_iters: int = 20,
    unbalanced: bool = False,
    tau_kl: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute entropic Sinkhorn OT cost normalized by transported mass.
    Returns (norm_cost [B, M], total_mass [B, M], max_marg_resid [B, M]).
    """
    B, M, Tu, Ts = C.shape
    um = u_mask.unsqueeze(1).expand(B, M, Tu)  # [B, M, Tu]
    sm = s_mask  # [B, M, Ts]
    pair_valid = um.unsqueeze(-1) & sm.unsqueeze(-2)  # [B, M, Tu, Ts]

    # Uniform probability masses over valid tokens
    a = um.float()
    a = a / a.sum(dim=-1, keepdim=True).clamp_min(1.0)
    b = sm.float()
    b = b / b.sum(dim=-1, keepdim=True).clamp_min(1.0)

    log_a = torch.where(um, torch.log(a.clamp_min(1e-8)), C.new_full(a.shape, -1e4))
    log_b = torch.where(sm, torch.log(b.clamp_min(1e-8)), C.new_full(b.shape, -1e4))

    K_log = -C / eps
    K_log = K_log.masked_fill(~pair_valid, -1e4)

    f = torch.zeros_like(log_a)
    g = torch.zeros_like(log_b)
    rho = tau_kl / (tau_kl + eps) if unbalanced else 1.0

    for _ in range(n_iters):
        # Update f: log_a - logsumexp_j(K_log_ij + g_j)
        lse_g = torch.logsumexp(K_log + g.unsqueeze(-2), dim=-1)
        f = rho * (log_a - lse_g)
        f = torch.where(um, f, C.new_zeros(f.shape))

        lse_f = torch.logsumexp(K_log + f.unsqueeze(-1), dim=-2)
        g = rho * (log_b - lse_f)
        g = torch.where(sm, g, C.new_zeros(g.shape))

    log_P = K_log + f.unsqueeze(-1) + g.unsqueeze(-2)
    P = torch.exp(log_P.clamp(min=-40.0, max=10.0)) * pair_valid.float()
    tot_mass = P.sum(dim=(-2, -1)).clamp_min(1e-6)
    cost = (P * C).sum(dim=(-2, -1)) / tot_mass
    resid_u = (P.sum(dim=-1) - a).abs().masked_fill(~um, 0.0).sum(dim=-1)
    resid_s = (P.sum(dim=-2) - b).abs().masked_fill(~sm, 0.0).sum(dim=-1)
    max_resid = torch.maximum(resid_u, resid_s)
    return cost, tot_mass, max_resid


class TokenAlignmentScorer(nn.Module):
    """G7 / Q6 Token-level alignment module supporting:
      - 'mean_ctrl': mean-pool projected tokens -> bilinear dot
      - 'max_cos':   max pairwise token cosine similarity (fixed temp or learned projector)
      - 'tok_attn':  shallow trainable token-attention pooling -> bilinear dot
      - 'ot_bal':    balanced entropic Sinkhorn OT
      - 'ot_unbal':  unbalanced entropic Sinkhorn OT
    """

    def __init__(self, d_u: int, d_s: int | None = None, rank: int = 8, mode: str = "ot_unbal", ot_eps: float = 0.1, ot_iters: int = 20, tau_kl: float = 0.5):
        super().__init__()
        if d_s is None:
            d_s = d_u
        self.mode = mode
        self.rank = rank
        self.ot_eps = ot_eps
        self.ot_iters = ot_iters
        self.tau_kl = tau_kl
        self.U_h = nn.Linear(d_u, rank, bias=False)
        self.U_k = nn.Linear(d_s, rank, bias=False)
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        if mode == "tok_attn":
            self.att_u = nn.Linear(rank, 1)
            self.att_s = nn.Linear(rank, 1)

    def forward_full(self, u_toks: torch.Tensor, u_mask: torch.Tensor, s_toks: torch.Tensor, s_mask: torch.Tensor, actions: torch.Tensor, rule_mask: torch.Tensor):
        # u_toks: [B, Tu, D], s_toks: [B, M, Ts, D]
        zu = self.U_h(u_toks)  # [B, Tu, r]
        zv = self.U_k(s_toks)  # [B, M, Ts, r]
        ot_mass = None
        ot_resid = None

        if self.mode == "mean_ctrl":
            um = u_mask.unsqueeze(-1).float()
            sm = s_mask.unsqueeze(-1).float()
            z_p = (zu * um).sum(dim=1) / um.sum(dim=1).clamp_min(1.0)
            v_p = (zv * sm).sum(dim=2) / sm.sum(dim=2).clamp_min(1.0)
            rel_logits = ((v_p * z_p.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.rank)) * self.scale.clamp(0.1, 20.0) + self.bias
        elif self.mode == "tok_attn":
            au = F.softmax(self.att_u(zu).squeeze(-1).masked_fill(~u_mask, -1e9), dim=-1).unsqueeze(-1)
            as_ = F.softmax(self.att_s(zv).squeeze(-1).masked_fill(~s_mask, -1e9), dim=-1).unsqueeze(-1)
            z_p = (zu * au).sum(dim=1)
            v_p = (zv * as_).sum(dim=2)
            rel_logits = ((v_p * z_p.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.rank)) * self.scale.clamp(0.1, 20.0) + self.bias
        elif self.mode == "max_cos":
            zun = F.normalize(zu, dim=-1, eps=1e-8)
            zvn = F.normalize(zv, dim=-1, eps=1e-8)
            sim = torch.einsum("bur,bmsr->bmus", zun, zvn)  # [B, M, Tu, Ts]
            valid = u_mask.unsqueeze(1).unsqueeze(-1) & s_mask.unsqueeze(-2)
            sim = sim.masked_fill(~valid, -1e4)
            # Max over scope tokens, mean over valid unit tokens
            max_s = sim.max(dim=-1).values  # [B, M, Tu]
            um = u_mask.unsqueeze(1).float()
            score = (max_s * um).sum(dim=-1) / um.sum(dim=-1).clamp_min(1.0)
            rel_logits = score * self.scale.clamp(0.1, 20.0) + self.bias
        elif self.mode in ("ot_bal", "ot_unbal"):
            zun = F.normalize(zu, dim=-1, eps=1e-8)
            zvn = F.normalize(zv, dim=-1, eps=1e-8)
            sim = torch.einsum("bur,bmsr->bmus", zun, zvn).clamp(-1.0, 1.0)
            C = (2.0 - 2.0 * sim).clamp_min(0.0)  # ||norm(z_a) - norm(v_b)||^2 in [0, 4]
            cost, ot_mass, ot_resid = sinkhorn_ot_cost(
                C, u_mask, s_mask, eps=self.ot_eps, n_iters=self.ot_iters,
                unbalanced=(self.mode == "ot_unbal"), tau_kl=self.tau_kl,
            )
            rel_logits = -cost * self.scale.clamp(0.1, 20.0) + self.bias
        else:
            raise ValueError(self.mode)

        rel_masked = rel_logits.masked_fill(~rule_mask, -1e9)
        alpha = F.softmax(rel_masked, dim=-1) * rule_mask.float()
        alpha = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-8)
        s_signed = (alpha * actions).sum(dim=-1)
        prob = ((s_signed + 1.0) * 0.5).clamp(1e-5, 1.0 - 1e-5)
        return {
            "prob": prob,
            "s_signed": s_signed,
            "alpha": alpha,
            "rel_logits": rel_logits,
            "ot_mass": ot_mass,
            "ot_resid": ot_resid,
        }

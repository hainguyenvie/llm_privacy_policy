"""Week 18 shared utilities: prompt layouts, exact token alignment, P1-P4 metrics,
document-cluster bootstrap, and candidate geometry PyTorch modules (G1-G10 + controls).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score


# ----------------------------------------------------------------------------------------------------------------
# 1. File & Hashing Utilities
# ----------------------------------------------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def write_jsonl(p: Path, rows: list[dict]):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip())


def relative_probe_layers(n_layers: int) -> list[int]:
    pcts = [0.25, 0.50, 0.65, 0.75, 0.85, 1.00]
    return [max(1, min(n_layers, int(round(p * n_layers)))) for p in pcts]


# ----------------------------------------------------------------------------------------------------------------
# 2. Prompt Layouts (N0, N1, N2, Q) & Exact Multi-Span Char->Token Alignment
# ----------------------------------------------------------------------------------------------------------------
def build_layout_N0(text: str) -> tuple[str, int, int]:
    """Document-only layout: returns (full_str, doc_c0, doc_c1)."""
    p1 = "Document:\n"
    full = p1 + text
    return full, len(p1), len(full)


def build_layout_N1(policy: str, text: str) -> tuple[str, int, int, int, int]:
    """[Policy] + [Doc] layout matching W16 Arm 1."""
    p1 = "Disclosure Policy:\n"
    p2 = "\n\nDocument:\n"
    full = p1 + policy + p2 + text
    pol_c0 = len(p1)
    pol_c1 = pol_c0 + len(policy)
    doc_c0 = pol_c1 + len(p2)
    doc_c1 = doc_c0 + len(text)
    return full, pol_c0, pol_c1, doc_c0, doc_c1


def build_layout_N2(policy: str, text: str) -> tuple[str, int, int, int, int]:
    """[Doc] + [Policy] + Decision: layout matching W16 Arm 2."""
    p1 = "Document:\n"
    p2 = "\n\nDisclosure Policy:\n"
    p3 = "\n\nDecision:"
    full = p1 + text + p2 + policy + p3
    doc_c0 = len(p1)
    doc_c1 = doc_c0 + len(text)
    pol_c0 = doc_c1 + len(p2)
    pol_c1 = len(full)
    return full, doc_c0, doc_c1, pol_c0, pol_c1


def build_layout_Q(policy: str) -> tuple[str, int, int]:
    """Standalone policy encoding layout: returns (full_str, pol_c0, pol_c1)."""
    p1 = "Disclosure Policy:\n"
    full = p1 + policy
    return full, len(p1), len(full)


def char_spans_to_token_indices(
    offsets: list[tuple[int, int]],
    doc_char_start: int,
    doc_char_end: int,
    unit_char_spans: list[list[int]],
) -> list[int]:
    """Map a unit's list of [start, end) doc-relative char spans to sorted unique global token indices."""
    doc_toks = []
    for ti, (a, b) in enumerate(offsets):
        if b > a and b > doc_char_start and a < doc_char_end:
            doc_toks.append((ti, a - doc_char_start, b - doc_char_start))
    if not doc_toks:
        return []
    tok_set: set[int] = set()
    for us, ue in unit_char_spans:
        for ti, ta, tb in doc_toks:
            if tb > us and ta < ue:
                tok_set.add(ti)
    return sorted(tok_set)


def char_range_to_token_bounds(offsets: list[tuple[int, int]], c0: int, c1: int) -> tuple[int, int]:
    """Return [t0, t1) global token bounds overlapping [c0, c1)."""
    t0, t1 = -1, -1
    for ti, (a, b) in enumerate(offsets):
        if b > a and b > c0 and a < c1:
            if t0 < 0:
                t0 = ti
            t1 = ti + 1
    return (t0, t1)


# ----------------------------------------------------------------------------------------------------------------
# 3. Threshold Selection & P1-P4 Metrics + Document-Cluster Bootstrap
# ----------------------------------------------------------------------------------------------------------------
def select_threshold_macro_f1(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Select probability threshold maximizing validation macro-F1 (vectorized exact NumPy).
    Fixed tie rule: closest to 0.5, then lower threshold.
    """
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    if n == 0 or int(y.min()) == int(y.max()):
        return 0.5, 0.0
    grid = np.unique(
        np.concatenate([
            np.linspace(0.05, 0.95, 91),
            np.quantile(p, np.linspace(0.05, 0.95, 37)),
            np.array([0.5]),
        ])
    )
    preds = p[:, None] >= grid[None, :]
    y1 = (y == 1)[:, None]
    y0 = ~y1
    tp = np.sum(preds & y1, axis=0, dtype=np.float64)
    fp = np.sum(preds & y0, axis=0, dtype=np.float64)
    fn = np.sum((~preds) & y1, axis=0, dtype=np.float64)
    tn = np.sum((~preds) & y0, axis=0, dtype=np.float64)
    d_pos = 2.0 * tp + fp + fn
    d_neg = 2.0 * tn + fn + fp
    f1_pos = np.divide(2.0 * tp, d_pos, out=np.zeros_like(tp), where=d_pos > 0)
    f1_neg = np.divide(2.0 * tn, d_neg, out=np.zeros_like(tn), where=d_neg > 0)
    mf1 = 0.5 * (f1_pos + f1_neg)

    max_f1 = float(np.max(mf1))
    cands = np.where(mf1 >= max_f1 - 1e-12)[0]
    best_i = min(cands, key=lambda i: (round(abs(float(grid[i]) - 0.5), 12), float(grid[i])))
    return float(grid[best_i]), float(mf1[best_i])


def compute_p1_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float, compute_auprc: bool = True) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    pred = (p >= threshold)
    n = int(len(y))
    y1 = (y == 1)
    y0 = ~y1
    n_pos = int(np.sum(y1))
    n_neg = n - n_pos
    if n == 0:
        return {
            "n": 0, "n_pos": 0, "n_neg": 0,
            "auroc": None, "auprc": None, "macro_f1": None,
            "balanced_acc": None, "protect_recall": None, "permit_recall": None,
        }
    tp = float(np.sum(pred & y1))
    fp = float(np.sum(pred & y0))
    fn = float(np.sum((~pred) & y1))
    tn = float(np.sum((~pred) & y0))
    f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
    f1_neg = (2.0 * tn / (2.0 * tn + fn + fp)) if (2.0 * tn + fn + fp) > 0 else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    prot_rec = (tp / n_pos) if n_pos > 0 else None
    perm_rec = (tn / n_neg) if n_neg > 0 else None
    bal_acc = (0.5 * (prot_rec + perm_rec)) if (n_pos > 0 and n_neg > 0) else None
    auroc = float(roc_auc_score(y, p)) if (n_pos > 0 and n_neg > 0) else None
    auprc = float(average_precision_score(y, p)) if (compute_auprc and n_pos > 0 and n_neg > 0) else None
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": auroc,
        "auprc": auprc,
        "macro_f1": macro_f1,
        "balanced_acc": bal_acc,
        "protect_recall": prot_rec,
        "permit_recall": perm_rec,
    }


def compute_quasileak_paired_metrics(
    meta_orig: list[dict],
    probs_orig: np.ndarray,
    meta_reas: list[dict],
    probs_reas: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute P2 (policy sensitivity) and P4 (selectivity) on matched (orig, reas) units.
    meta_orig and meta_reas must correspond to the exact same units in the same order.
    """
    assert len(meta_orig) == len(meta_reas) == len(probs_orig) == len(probs_reas)
    po = np.asarray(probs_orig, dtype=np.float64)
    pr = np.asarray(probs_reas, dtype=np.float64)
    pred_o = (po >= threshold).astype(int)
    pred_r = (pr >= threshold).astype(int)

    yo = np.array([int(m["label"]) for m in meta_orig], dtype=int)
    yr = np.array([int(m["label"]) for m in meta_reas], dtype=int)

    k2h_mask = (yo == 0) & (yr == 1)  # KEEP/NEUT -> HIDE (newly hidden)
    h2k_mask = (yo == 1) & (yr == 0)  # HIDE -> KEEP/NEUT (newly permitted)
    changed_mask = k2h_mask | h2k_mask

    unch_h_mask = (yo == 1) & (yr == 1)
    unch_k_mask = (yo == 0) & (yr == 0)
    unch_mask = unch_h_mask | unch_k_mask

    # P2 metrics
    n_k2h = int(np.sum(k2h_mask))
    n_h2k = int(np.sum(h2k_mask))
    n_chg = int(np.sum(changed_mask))

    # Orient H (PROTECT) vs K (PERMIT) for changed pairs
    p_H = np.where(k2h_mask, pr, po)[changed_mask]
    p_K = np.where(k2h_mask, po, pr)[changed_mask]
    pred_H = np.where(k2h_mask, pred_r, pred_o)[changed_mask]
    pred_K = np.where(k2h_mask, pred_o, pred_r)[changed_mask]

    paired_flip_acc = float(np.mean((pred_H == 1) & (pred_K == 0))) if n_chg > 0 else None
    k2h_acc = float(np.mean((pred_r[k2h_mask] == 1) & (pred_o[k2h_mask] == 0))) if n_k2h > 0 else None
    h2k_acc = float(np.mean((pred_o[h2k_mask] == 1) & (pred_r[h2k_mask] == 0))) if n_h2k > 0 else None
    nh_delta_pp = float(100.0 * (np.mean(pred_r[k2h_mask]) - np.mean(pred_o[k2h_mask]))) if n_k2h > 0 else None
    np_delta_pp = float(100.0 * (np.mean(pred_o[h2k_mask]) - np.mean(pred_r[h2k_mask]))) if n_h2k > 0 else None
    signed_resp = p_H - p_K
    mean_signed_resp = float(np.mean(signed_resp)) if n_chg > 0 else None
    std_signed_resp = float(np.std(signed_resp)) if n_chg > 0 else None
    med_signed_resp = float(np.median(signed_resp)) if n_chg > 0 else None

    # Joint Flip Selectivity (classification-only definition, Section 7 P2):
    # fraction of eligible document pairs with BOTH change directions (n_k2h>0 & n_h2k>0 in doc)
    # for which ALL eligible changed units in that doc receive the correct decision in both arms.
    by_doc = collections.defaultdict(list)
    for i, m in enumerate(meta_orig):
        by_doc[m["doc_id"]].append(i)
    n_both_dir_docs = 0
    n_joint_ok = 0
    for did, idxs in by_doc.items():
        has_k2h = any(k2h_mask[i] for i in idxs)
        has_h2k = any(h2k_mask[i] for i in idxs)
        if has_k2h and has_h2k:
            n_both_dir_docs += 1
            ok = all(
                (pred_o[i] == yo[i] and pred_r[i] == yr[i])
                for i in idxs
                if changed_mask[i]
            )
            if ok:
                n_joint_ok += 1
    joint_flip_sel = float(n_joint_ok / n_both_dir_docs) if n_both_dir_docs > 0 else None

    # P4 metrics (unchanged gold labels)
    n_unch = int(np.sum(unch_mask))
    n_unch_h = int(np.sum(unch_h_mask))
    n_unch_k = int(np.sum(unch_k_mask))
    unch_stab = float(np.mean(pred_o[unch_mask] == pred_r[unch_mask])) if n_unch > 0 else None
    unch_bc = float(np.mean((pred_o[unch_mask] == yo[unch_mask]) & (pred_r[unch_mask] == yr[unch_mask]))) if n_unch > 0 else None
    unch_h_stab = float(np.mean(pred_o[unch_h_mask] == pred_r[unch_h_mask])) if n_unch_h > 0 else None
    unch_h_bc = float(np.mean((pred_o[unch_h_mask] == 1) & (pred_r[unch_h_mask] == 1))) if n_unch_h > 0 else None
    unch_k_stab = float(np.mean(pred_o[unch_k_mask] == pred_r[unch_k_mask])) if n_unch_k > 0 else None
    unch_k_bc = float(np.mean((pred_o[unch_k_mask] == 0) & (pred_r[unch_k_mask] == 0))) if n_unch_k > 0 else None
    perm_fm_orig = float(np.mean(pred_o[yo == 0] == 1)) if np.sum(yo == 0) > 0 else None
    perm_fm_reas = float(np.mean(pred_r[yr == 0] == 1)) if np.sum(yr == 0) > 0 else None

    return {
        "n_changed": n_chg,
        "n_k2h": n_k2h,
        "n_h2k": n_h2k,
        "paired_flip_acc": paired_flip_acc,
        "k2h_paired_acc": k2h_acc,
        "h2k_paired_acc": h2k_acc,
        "nh_delta_pp": nh_delta_pp,
        "np_delta_pp": np_delta_pp,
        "mean_signed_response": mean_signed_resp,
        "std_signed_response": std_signed_resp,
        "median_signed_response": med_signed_resp,
        "n_joint_flip_docs": n_both_dir_docs,
        "joint_flip_selectivity": joint_flip_sel,
        "n_unchanged": n_unch,
        "n_unchanged_protect": n_unch_h,
        "n_unchanged_permit": n_unch_k,
        "unaffected_stability": unch_stab,
        "unaffected_both_correct": unch_bc,
        "unaffected_protect_stability": unch_h_stab,
        "unaffected_protect_both_correct": unch_h_bc,
        "unaffected_permit_stability": unch_k_stab,
        "unaffected_permit_both_correct": unch_k_bc,
        "permit_false_mask_orig": perm_fm_orig,
        "permit_false_mask_reas": perm_fm_reas,
    }


def compute_privasis_paraphrase_metrics(
    y_true: np.ndarray,
    probs_base: np.ndarray,
    probs_smooth: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute P3 (policy invariance) on paired base vs smoothed Privasis units."""
    y = np.asarray(y_true, dtype=int)
    pb = np.asarray(probs_base, dtype=np.float64)
    ps = np.asarray(probs_smooth, dtype=np.float64)
    pred_b = (pb >= threshold).astype(int)
    pred_s = (ps >= threshold).astype(int)
    n = int(len(y))
    if n == 0:
        return {"n_pairs": 0, "paraphrase_flip_rate": None, "paraphrase_both_correct": None, "mean_abs_prob_diff": None}
    return {
        "n_pairs": n,
        "paraphrase_flip_rate": float(np.mean(pred_b != pred_s)),
        "paraphrase_both_correct": float(np.mean((pred_b == y) & (pred_s == y))),
        "mean_abs_prob_diff": float(np.mean(np.abs(pb - ps))),
        "median_abs_prob_diff": float(np.median(np.abs(pb - ps))),
    }


def doc_cluster_bootstrap_ci(
    doc_ids: list[str],
    metric_fn,
    n_boot: int = 2000,
    seed: int = 18,
) -> dict[str, tuple[float, float] | None]:
    """Document-cluster bootstrap keeping all units & arms from a document together.
    metric_fn(indices: np.ndarray) -> dict[str, float | None]
    """
    by_doc: dict[str, list[int]] = collections.defaultdict(list)
    for i, d in enumerate(doc_ids):
        by_doc[d].append(i)
    unique_docs = sorted(by_doc.keys())
    n_docs = len(unique_docs)
    if n_docs == 0:
        return {}
    doc_arrays = [np.array(by_doc[d], dtype=np.int64) for d in unique_docs]
    rng = np.random.default_rng(seed)

    samples: dict[str, list[float]] = collections.defaultdict(list)
    for _ in range(n_boot):
        chosen = rng.integers(0, n_docs, size=n_docs)
        idx = np.concatenate([doc_arrays[c] for c in chosen])
        res = metric_fn(idx)
        for k, v in res.items():
            if v is not None and not math.isnan(v):
                samples[k].append(float(v))

    out: dict[str, tuple[float, float] | None] = {}
    for k, vals in samples.items():
        if len(vals) >= 20:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[k] = (float(lo), float(hi))
        else:
            out[k] = None
    return out


# ----------------------------------------------------------------------------------------------------------------
# 4. Candidate Geometry Modules (E2: G1, G2, G3, G7, G8, G10 + Optional G4, G5, G6, G9 + CTRL-MLP)
# ----------------------------------------------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_givens_planes(dim: int) -> list[list[tuple[int, int]]]:
    """Two deterministic plane layers for Givens orthogonal transform:
    Layer 1: disjoint pairs (0,1), (2,3), ...
    Layer 2: interleaved pairs (1,2), (3,4), ..., (dim-1, 0) if dim even & >=4.
    """
    layer1 = [(2 * i, 2 * i + 1) for i in range(dim // 2)]
    layer2 = [(2 * i + 1, (2 * i + 2) % dim) for i in range(dim // 2)] if dim >= 4 else []
    return [layer1, layer2]


class GeometryG1Prototype(nn.Module):
    """G1: Dual policy-dependent prototypes c+(q), c-(q); score alpha*(cos(h,c+) - cos(h,c-)) + beta."""
    def __init__(self, d: int):
        super().__init__()
        self.proj_pos = nn.Linear(d, d)
        self.proj_neg = nn.Linear(d, d)
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        c_pos = self.proj_pos(q)
        c_neg = self.proj_neg(q)
        cos_pos = F.cosine_similarity(h, c_pos, dim=-1, eps=1e-8)
        cos_neg = F.cosine_similarity(h, c_neg, dim=-1, eps=1e-8)
        return self.scale * (cos_pos - cos_neg) + self.bias


class GeometryG2Hyperplane(nn.Module):
    """G2: Policy-conditioned signed hyperplane w(q)^T h + b(q)."""
    def __init__(self, d: int):
        super().__init__()
        self.w_q = nn.Linear(d, d)  # W q + w0
        self.b_q = nn.Linear(d, 1)  # v^T q + b0

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        w = self.w_q(q)
        b = self.b_q(q).squeeze(-1)
        return (w * h).sum(dim=-1) + b


class GeometryG3Subspace(nn.Module):
    """G3: Shared trainable orthonormal basis U (d x r via reduced QR) + policy-conditioned hyperplane."""
    def __init__(self, d: int, rank: int = 8):
        super().__init__()
        self.d = d
        self.rank = min(rank, d)
        self.U_raw = nn.Parameter(torch.randn(d, self.rank) * (1.0 / math.sqrt(d)))
        self.w_q = nn.Linear(d, self.rank)
        self.b_q = nn.Linear(d, 1)

    def get_basis(self) -> torch.Tensor:
        Q, _ = torch.linalg.qr(self.U_raw, mode="reduced")
        return Q  # [d, r], Q^T Q = I_r

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        U = self.get_basis()
        z = h @ U  # [B, r]
        w_r = self.w_q(q)  # [B, r]
        b = self.b_q(q).squeeze(-1)
        return (w_r * z).sum(dim=-1) + b


class GeometryG7Translation(nn.Module):
    """G7: Global policy translation T_q(h) = h + b(q), shared linear readout."""
    def __init__(self, d: int):
        super().__init__()
        self.b_q = nn.Linear(d, d)
        self.head = nn.Linear(d, 1)

    def transform(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return h + self.b_q(q)

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return self.head(self.transform(h, q)).squeeze(-1)


class GeometryG8Orthogonal(nn.Module):
    """G8: Exact policy-conditioned Givens orthogonal transform T_q(h) = R(q) h, shared linear readout."""
    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.plane_layers = build_givens_planes(d)
        self.n_rot = sum(len(L) for L in self.plane_layers)
        self.angle_net = nn.Linear(d, self.n_rot)
        nn.init.zeros_(self.angle_net.weight)
        nn.init.zeros_(self.angle_net.bias)
        self.head = nn.Linear(d, 1)

        # Register index buffers for fast vectorized Givens application
        self.idx_i: list[torch.Tensor] = []
        self.idx_j: list[torch.Tensor] = []
        for li, planes in enumerate(self.plane_layers):
            ti = torch.tensor([p[0] for p in planes], dtype=torch.long)
            tj = torch.tensor([p[1] for p in planes], dtype=torch.long)
            self.register_buffer(f"plane_i_{li}", ti)
            self.register_buffer(f"plane_j_{li}", tj)

    def transform(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        angles = self.angle_net(q)  # [B, n_rot]
        z = h
        offset = 0
        for li, planes in enumerate(self.plane_layers):
            m = len(planes)
            if m == 0:
                continue
            th = angles[:, offset : offset + m]  # [B, m]
            offset += m
            c = torch.cos(th)
            s = torch.sin(th)
            ii = getattr(self, f"plane_i_{li}")
            jj = getattr(self, f"plane_j_{li}")
            zi = z[:, ii]
            zj = z[:, jj]
            new_i = c * zi - s * zj
            new_j = s * zi + c * zj
            z_next = z.clone()
            z_next[:, ii] = new_i
            z_next[:, jj] = new_j
            z = z_next
        return z

    def build_matrix_for_policy(self, q_single: torch.Tensor) -> torch.Tensor:
        """Return exact [d, d] matrix R(q) for a single policy vector q_single [d]."""
        eye = torch.eye(self.d, device=q_single.device, dtype=q_single.dtype)
        q_rep = q_single.unsqueeze(0).expand(self.d, -1)
        # transform acts on row vectors h -> (R h^T)^T = h R^T, so column j of R is transform(e_j)
        cols = self.transform(eye, q_rep)  # [d, d], row j is R e_j
        return cols.transpose(0, 1)  # R such that R @ h_col = transform(h)

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return self.head(self.transform(h, q)).squeeze(-1)


class GeometryG10Nonlinear(nn.Module):
    """G10: Nonlinear conditional transform T_q(h) = h + MLP([h; q; h*q]), shared linear readout."""
    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * d, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )
        self.head = nn.Linear(d, 1)

    def transform(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([h, q, h * q], dim=-1)
        return h + self.net(inp)

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return self.head(self.transform(h, q)).squeeze(-1)


class ControlMLP(nn.Module):
    """CTRL-MLP: Unconstrained 1-hidden-layer GELU MLP on [h; q; h*q], parameter-matched to G10."""
    def __init__(self, d: int, hidden: int = 170):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * d, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([h, q, h * q], dim=-1)
        return self.net(inp).squeeze(-1)


# Optional locked extensions (Section 6.2)
class GeometryG4Boxes(nn.Module):
    """G4: Policy-conditioned PROTECT and PERMIT boxes with softplus widths; signed distance difference."""
    def __init__(self, d: int):
        super().__init__()
        self.c_pos = nn.Linear(d, d)
        self.r_pos = nn.Linear(d, d)
        self.c_neg = nn.Linear(d, d)
        self.r_neg = nn.Linear(d, d)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        cp, rp = self.c_pos(q), F.softplus(self.r_pos(q))
        cn, rn = self.c_neg(q), F.softplus(self.r_neg(q))
        # Smooth distance-to-box: ||softplus(|h - c| - r)||_2
        dp = torch.linalg.vector_norm(F.softplus(torch.abs(h - cp) - rp), dim=-1)
        dn = torch.linalg.vector_norm(F.softplus(torch.abs(h - cn) - rn), dim=-1)
        return self.scale * (dn - dp) + self.bias


class GeometryG5Cones(nn.Module):
    """G5: Policy-conditioned angular cones (axes + cosine thresholds); signed margin difference."""
    def __init__(self, d: int):
        super().__init__()
        self.axis_pos = nn.Linear(d, d)
        self.axis_neg = nn.Linear(d, d)
        self.thr_pos = nn.Linear(d, 1)
        self.thr_neg = nn.Linear(d, 1)
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        mp = F.cosine_similarity(h, self.axis_pos(q), dim=-1, eps=1e-8) - torch.tanh(self.thr_pos(q).squeeze(-1))
        mn = F.cosine_similarity(h, self.axis_neg(q), dim=-1, eps=1e-8) - torch.tanh(self.thr_neg(q).squeeze(-1))
        return self.scale * (mp - mn) + self.bias


class GeometryG6Simplex(nn.Module):
    """G6: Two policy-conditioned prototypes with softmax barycentric weights over -||h - p||^2."""
    def __init__(self, d: int):
        super().__init__()
        self.p_pos = nn.Linear(d, d)
        self.p_neg = nn.Linear(d, d)
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        d_pos = ((h - self.p_pos(q)) ** 2).mean(dim=-1)
        d_neg = ((h - self.p_neg(q)) ** 2).mean(dim=-1)
        temp = torch.exp(self.log_temp).clamp(min=0.05, max=20.0)
        logits = torch.stack([-d_pos / temp, -d_neg / temp], dim=-1)
        weights = F.softmax(logits, dim=-1)
        return self.scale * (weights[:, 0] - weights[:, 1]) + self.bias


class GeometryG9AffineLowRank(nn.Module):
    """G9: T_q(h) = (I + U diag(g(q)) V^T) h + b(q), shared linear readout."""
    def __init__(self, d: int, rank: int = 8):
        super().__init__()
        self.d = d
        self.rank = min(rank, d)
        self.U = nn.Parameter(torch.randn(d, self.rank) * (0.1 / math.sqrt(d)))
        self.V = nn.Parameter(torch.randn(d, self.rank) * (0.1 / math.sqrt(d)))
        self.g_q = nn.Linear(d, self.rank)
        self.b_q = nn.Linear(d, d)
        self.head = nn.Linear(d, 1)

    def transform(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        g = self.g_q(q)  # [B, r]
        vh = h @ self.V  # [B, r]
        delta = (vh * g) @ self.U.T  # [B, d]
        return h + delta + self.b_q(q)

    def forward(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return self.head(self.transform(h, q)).squeeze(-1)


def make_candidate_model(name: str, d: int, **kwargs) -> nn.Module:
    if name == "G1":
        return GeometryG1Prototype(d)
    if name == "G2":
        return GeometryG2Hyperplane(d)
    if name == "G3":
        return GeometryG3Subspace(d, rank=int(kwargs.get("rank", 8)))
    if name == "G4":
        return GeometryG4Boxes(d)
    if name == "G5":
        return GeometryG5Cones(d)
    if name == "G6":
        return GeometryG6Simplex(d)
    if name == "G7":
        return GeometryG7Translation(d)
    if name == "G8":
        return GeometryG8Orthogonal(d)
    if name == "G9":
        return GeometryG9AffineLowRank(d, rank=int(kwargs.get("rank", 8)))
    if name == "G10":
        return GeometryG10Nonlinear(d, hidden=int(kwargs.get("hidden", 128)))
    if name == "CTRL-MLP":
        return ControlMLP(d, hidden=int(kwargs.get("hidden", 170)))
    raise ValueError(f"Unknown candidate model: {name}")

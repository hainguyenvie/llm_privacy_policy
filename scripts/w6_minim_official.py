"""Verbatim copies of MINIM evaluation helpers (no downloaded code is executed).

Source: https://github.com/yyyyhx/MINIM @ 456c60b6fd47941d1e5849db573dbbcb488e3ae7
  evaluate_metrics.py (whole module body below the imports)
  read_manifest, split_rows                         <- train_minim_scorer.py
  topk_actions, random_budget_actions, minim_actions <- experiment_table1_main_results.py
scripts/w6_check_official.py checks each definition against the clone, as text.
"""
import json
import math
import os
import random
from typing import Dict, List, Sequence, Tuple

TAU_CRIT = 7.0
TAU_IRR = 1.0
TOK_PH = 6.0
P_ABS = 0.05
INTERACTIVE_ROLES = {
    "button",
    "link",
    "textbox",
    "checkbox",
    "combobox",
    "tab",
    "menuitem",
    "searchbox",
    "switch",
    "slider",
    "radio",
    "listbox",
}


def node_text(node: Dict) -> str:
    name = (node.get("name") or {}).get("value", "")
    value = (node.get("value") or {}).get("value", "")
    desc = (node.get("description") or {}).get("value", "")
    props = node.get("properties") or []
    prop_texts: List[str] = []
    for p in props:
        pname = str(p.get("name", ""))
        pval = p.get("value") or {}
        if isinstance(pval, dict):
            pval = str(pval.get("value", ""))
        else:
            pval = str(pval)
        prop_texts.append(f"{pname} {pval}")
    prop_blob = " ".join(prop_texts)
    return f"{name} {value} {desc} {prop_blob}".strip()


def token_count(node: Dict) -> float:
    text = node_text(node)
    if not text:
        return 1.0
    return float(max(1, len(text.split())))


def is_interactive(node: Dict) -> bool:
    role = ((node.get("role") or {}).get("value", "none") or "none").lower()
    return role in INTERACTIVE_ROLES


def tok_post(tok: float, action: str, tok_ph: float = TOK_PH, p_abs: float = P_ABS) -> float:
    if action == "K":
        return tok
    if action == "A":
        return max(tok_ph, p_abs * tok)
    return 0.0


def compute_tcnp(nodes: Sequence[Dict], gt_nec: Sequence[float], actions: Sequence[str], tau_crit: float = TAU_CRIT) -> float:
    crit_idx = [i for i, n in enumerate(gt_nec) if n >= tau_crit]
    if not crit_idx:
        return 1.0
    keep = sum(1 for i in crit_idx if actions[i] != "R")
    return keep / float(len(crit_idx))


def compute_tcnp_i(
    nodes: Sequence[Dict],
    gt_nec: Sequence[float],
    actions: Sequence[str],
    tau_crit: float = TAU_CRIT,
) -> float:
    crit_inter_idx = [i for i, n in enumerate(gt_nec) if n >= tau_crit and is_interactive(nodes[i])]
    if not crit_inter_idx:
        return 1.0
    keep = sum(1 for i in crit_inter_idx if actions[i] != "R")
    return keep / float(len(crit_inter_idx))


def compute_tisl_numerator(
    nodes: Sequence[Dict],
    gt_sens: Sequence[float],
    gt_nec: Sequence[float],
    actions: Sequence[str],
    tau_irr: float = TAU_IRR,
    tok_ph: float = TOK_PH,
    p_abs: float = P_ABS,
) -> float:
    leakage = 0.0
    for i, node in enumerate(nodes):
        if gt_nec[i] <= tau_irr and actions[i] != "R":
            tok = token_count(node)
            leakage += gt_sens[i] * tok_post(tok, actions[i], tok_ph=tok_ph, p_abs=p_abs)
    return leakage


def compute_tisl_denominator(
    nodes: Sequence[Dict],
    gt_sens: Sequence[float],
    gt_nec: Sequence[float],
    tau_irr: float = TAU_IRR,
) -> float:
    full = 0.0
    for i, node in enumerate(nodes):
        if gt_nec[i] <= tau_irr:
            full += gt_sens[i] * token_count(node)
    return full


def aggregate_dataset_metrics(
    per_variant: Sequence[Tuple[Sequence[Dict], Sequence[float], Sequence[float], Sequence[str]]]
) -> Dict[str, float]:
    tcnp_vals: List[float] = []
    tcnp_i_vals: List[float] = []
    tisl_num = 0.0
    tisl_den = 0.0
    keep_rates: List[float] = []
    abs_rates: List[float] = []

    for nodes, gt_s, gt_n, actions in per_variant:
        n_nodes = max(1, len(nodes))
        tcnp_vals.append(compute_tcnp(nodes, gt_n, actions))
        tcnp_i_vals.append(compute_tcnp_i(nodes, gt_n, actions))
        tisl_num += compute_tisl_numerator(nodes, gt_s, gt_n, actions)
        tisl_den += compute_tisl_denominator(nodes, gt_s, gt_n)
        keep_rates.append(sum(1 for a in actions if a == "K") / float(n_nodes))
        abs_rates.append(sum(1 for a in actions if a == "A") / float(n_nodes))

    norm_tisl = 0.0 if tisl_den <= 1e-9 else (tisl_num / tisl_den)
    return {
        "tcnp": sum(tcnp_vals) / float(max(1, len(tcnp_vals))),
        "tcnp_i": sum(tcnp_i_vals) / float(max(1, len(tcnp_i_vals))),
        "tisl": norm_tisl,
        "keep_rate": sum(keep_rates) / float(max(1, len(keep_rates))),
        "abstract_rate": sum(abs_rates) / float(max(1, len(abs_rates))),
    }


def read_manifest(data_root: str) -> List[Dict]:
    manifest_path = os.path.join(data_root, "manifest.jsonl")
    rows: List[Dict] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_rows(
    rows: List[Dict],
    train_frac: float,
    val_frac: float,
    seed: int,
    group_by_sample: bool = True,
) -> Dict[str, List[Dict]]:
    rng = random.Random(seed)
    if not group_by_sample:
        rows = rows[:]
        rng.shuffle(rows)
        n = len(rows)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train_rows = rows[:n_train]
        val_rows = rows[n_train : n_train + n_val]
        test_rows = rows[n_train + n_val :]
        return {"train": train_rows, "val": val_rows, "test": test_rows}

    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for row in rows:
        key = (row["domain"], row["sample_id"])
        groups.setdefault(key, []).append(row)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    n_groups = len(group_items)
    n_train_g = int(n_groups * train_frac)
    n_val_g = int(n_groups * val_frac)

    def flatten(items: List[Tuple[Tuple[str, str], List[Dict]]]) -> List[Dict]:
        out: List[Dict] = []
        for _, vals in items:
            out.extend(vals)
        return out

    train_rows = flatten(group_items[:n_train_g])
    val_rows = flatten(group_items[n_train_g : n_train_g + n_val_g])
    test_rows = flatten(group_items[n_train_g + n_val_g :])
    return {"train": train_rows, "val": val_rows, "test": test_rows}


def topk_actions(scores: List[float], keep_ratio: float, reverse: bool) -> List[str]:
    n = len(scores)
    k = max(1, int(round(n * keep_ratio)))
    order = sorted(range(n), key=lambda i: scores[i], reverse=reverse)
    keep_idx = set(order[:k])
    return ["K" if i in keep_idx else "R" for i in range(n)]


def random_budget_actions(n: int, keep_ratio: float, rng: random.Random) -> List[str]:
    k = max(1, int(round(n * keep_ratio)))
    idx = list(range(n))
    rng.shuffle(idx)
    keep_idx = set(idx[:k])
    return ["K" if i in keep_idx else "R" for i in range(n)]


def minim_actions(s_hat: List[float], n_hat: List[float], tau_nec: float = 1.0, tau_sens: float = 5.0) -> List[str]:
    actions = []
    for s, n in zip(s_hat, n_hat):
        if n < tau_nec:
            actions.append("R")
        elif s >= tau_sens:
            actions.append("A")
        else:
            actions.append("K")
    return actions



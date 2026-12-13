"""Week 19 Steps E3 & E4 — Whole-Policy vs Structured Policy (P0-P3) & Factorized Relevance-Polarity (F0-F4, separate O1-O3).

Stage 1 (GPU): Extract frozen rule & scope embeddings from B1 (L23) and B2 (L16) under BOTH:
  - independent: each unique rule_text / scope_text encoded standalone
  - contextual:  each rule / scope span mean-pooled inside the full policy string (ZERO document text)
Saved compactly to $WS/runs/w19/rule_features/{bkey}__{dname}_rules.pt.

Stage 2 (E3): P0, P1, P2, P2_uniform, P3, CTRL-MLP on N0 and N1, k={64, 256}, r=8, regular & unseen-family,
              independent vs contextual rule encodings, full eligible panel & common unambiguous subset.

Stage 3 (E4): F0, F1, F2, F3, F3_direct (train-only applicability supervision), F4 (learned action classifier),
              and SEPARATE Oracle diagnostics O1, O2, O3 with applicability metrics, 2x2 error cross-tab,
              same-scope sign-flip relevance stability, and irrelevant-rule response.

Produces:
  structured_policy_metrics.csv
  binding_action_metrics.csv
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w19_common as C19  # noqa: E402
import w19_e1_compression as E1  # noqa: E402


DEFAULT_RULE_TEXT = "Default: preserve unmentioned information."
DEFAULT_SCOPE_TEXT = "unmentioned information"


# ----------------------------------------------------------------------------------------------------------------
# Stage 1: Frozen Rule & Scope Feature Extraction (Independent & Contextual within Full Policy)
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def encode_texts_batched(model, tok, texts: list[str], layer_1idx: int, device: str, batch_size: int = 48, max_len: int = 512) -> np.ndarray:
    """Mean-pool hidden state at layer_1idx over non-padding tokens for each standalone string."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[layer_1idx].float()  # [B, T, D]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        vecs.append(pooled.cpu().numpy().astype(np.float32))
    return np.concatenate(vecs, axis=0)


@torch.no_grad()
def encode_contextual_policy_rules(
    model, tok, unique_policies: list[str], parsed_policies: list[dict],
    layer_1idx: int, device: str, batch_size: int = 24, max_len: int = 1024,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run frozen model on full policy strings (ZERO doc text) and pool each rule's line_span & scope char_span."""
    rule_ctx_list: list[np.ndarray] = []
    scope_ctx_list: list[np.ndarray] = []
    D = model.config.hidden_size

    for i in range(0, len(unique_policies), batch_size):
        batch_txt = unique_policies[i : i + batch_size]
        enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=max_len, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping").numpy()  # [B, T, 2]
        enc_dev = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc_dev, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[layer_1idx].float().cpu().numpy()  # [B, T, D]
        attn = enc["attention_mask"].numpy()

        for bi in range(len(batch_txt)):
            rules = parsed_policies[i + bi]["rules"]
            offs = offsets[bi]
            valid_tok = (attn[bi] == 1) & ((offs[:, 1] - offs[:, 0]) > 0)
            full_mean = hs[bi, valid_tok].mean(axis=0) if np.any(valid_tok) else hs[bi].mean(axis=0)

            r_vecs, s_vecs = [], []
            for r in rules:
                l0, l1 = r.get("line_span", [0, 0])
                c0, c1 = r.get("char_span", [l0, l1])
                rm = valid_tok & (offs[:, 1] > l0) & (offs[:, 0] < l1)
                sm = valid_tok & (offs[:, 1] > c0) & (offs[:, 0] < c1)
                r_vecs.append(hs[bi, rm].mean(axis=0) if np.any(rm) else full_mean)
                s_vecs.append(hs[bi, sm].mean(axis=0) if np.any(sm) else (hs[bi, rm].mean(axis=0) if np.any(rm) else full_mean))
            rule_ctx_list.append(np.stack(r_vecs, axis=0).astype(np.float32) if r_vecs else np.zeros((0, D), dtype=np.float32))
            scope_ctx_list.append(np.stack(s_vecs, axis=0).astype(np.float32) if s_vecs else np.zeros((0, D), dtype=np.float32))
    return rule_ctx_list, scope_ctx_list


def extract_or_load_rule_features(bkey: str, manifest: dict, ws: Path, device: str) -> dict[str, dict]:
    bcfg = manifest["backbones"][bkey]
    prim_mid = int(bcfg["primary_middle_layer"])
    cache_dir = ws / "runs/w19/rule_features"
    cache_dir.mkdir(parents=True, exist_ok=True)

    loaded = {}
    need_model = []
    for dname in ("quasileak", "privasis"):
        cp = cache_dir / f"{bkey}__{dname}__L{prim_mid}_rules.pt"
        if cp.exists():
            loaded[dname] = torch.load(cp, map_location="cpu", weights_only=False)
        else:
            need_model.append((dname, cp))

    if need_model:
        model_dir = ws / bcfg["local_dir"]
        print(f"  [E3/E4] Loading frozen {bkey} ({model_dir}) on {device} for rule/scope extraction...", flush=True)
        tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(device)
        model.eval()

        for dname, cp in need_model:
            pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
            uniq_pols = pt["unique_policies"]
            parser = C19.parse_quasileak_policy_rules if dname == "quasileak" else C19.parse_privasis_policy_rules
            parsed = [parser(p) for p in uniq_pols]

            # Collect unique independent rule_text & scope_text strings (+ default rule for Privasis)
            uniq_rtxt = sorted(set([r["rule_text"] for p in parsed for r in p["rules"]] + [DEFAULT_RULE_TEXT]))
            uniq_stxt = sorted(set([r["scope_text"] for p in parsed for r in p["rules"]] + [DEFAULT_SCOPE_TEXT]))
            rtxt_to_id = {s: i for i, s in enumerate(uniq_rtxt)}
            stxt_to_id = {s: i for i, s in enumerate(uniq_stxt)}

            R_ind_table = encode_texts_batched(model, tok, uniq_rtxt, prim_mid, device)
            S_ind_table = encode_texts_batched(model, tok, uniq_stxt, prim_mid, device)
            R_ctx_list, S_ctx_list = encode_contextual_policy_rules(model, tok, uniq_pols, parsed, prim_mid, device)

            # Build per-policy compact arrays (independent & contextual)
            D = R_ind_table.shape[1]
            pol_records = []
            for pi, p in enumerate(parsed):
                rules = p["rules"]
                r_ind = np.stack([R_ind_table[rtxt_to_id[r["rule_text"]]] for r in rules], axis=0) if rules else np.zeros((0, D), dtype=np.float32)
                s_ind = np.stack([S_ind_table[stxt_to_id[r["scope_text"]]] for r in rules], axis=0) if rules else np.zeros((0, D), dtype=np.float32)
                pol_records.append({
                    "rules_meta": [{"rule_text": r["rule_text"], "scope_text": r["scope_text"], "action": int(r["action"]), "action_label": r["action_label"]} for r in rules],
                    "parse_status": p["parse_status"],
                    "n_unresolved": int(p["n_unresolved"]),
                    "r_ind": torch.from_numpy(r_ind.astype(np.float16)),
                    "s_ind": torch.from_numpy(s_ind.astype(np.float16)),
                    "r_ctx": torch.from_numpy(R_ctx_list[pi].astype(np.float16)),
                    "s_ctx": torch.from_numpy(S_ctx_list[pi].astype(np.float16)),
                })

            obj = {
                "backbone": bkey, "dataset": dname, "layer": prim_mid, "hidden_dim": D,
                "default_r_vec": torch.from_numpy(R_ind_table[rtxt_to_id[DEFAULT_RULE_TEXT]].astype(np.float16)),
                "default_s_vec": torch.from_numpy(S_ind_table[stxt_to_id[DEFAULT_SCOPE_TEXT]].astype(np.float16)),
                "policies": pol_records,
            }
            torch.save(obj, cp)
            loaded[dname] = obj
            print(f"  [E3/E4] Saved {cp.name}: {len(pol_records)} policies, {len(uniq_rtxt)} uniq rules, {len(uniq_stxt)} uniq scopes", flush=True)

        del model
        torch.cuda.empty_cache()
    return loaded


# ----------------------------------------------------------------------------------------------------------------
# Helper: Build Independent Gold Rule-Unit Applicability & Gold Rule Action Annotations
# ----------------------------------------------------------------------------------------------------------------
def load_source_docs_map(ws: Path, dname: str) -> dict[str, dict]:
    fn = "quasileak_shift.jsonl" if dname == "quasileak" else "privasis_zero.jsonl"
    out = {}
    with (ws / "data/w15/prepared" / fn).open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def build_policy_rule_tensors(
    dname: str,
    meta: list[dict],
    q_idx: np.ndarray,
    rule_obj: dict,
    src_docs: dict[str, dict],
    enc_mode: str,
    include_default_slot: bool,
) -> dict[str, Any]:
    """Construct padded tensors across all units in meta:
      R_vecs [N, M, D], S_vecs [N, M, D], actions_parsed [N, M], actions_gold [N, M],
      mask [N, M], gold_app [N, M], is_common_unambiguous [N], has_explicit_match [N].
    ZERO gold unit decisions (y_i) are ever used to construct R_vecs, S_vecs, actions_parsed, or gold_app!
    """
    pols = rule_obj["policies"]
    D = int(rule_obj["hidden_dim"])
    def_r = rule_obj["default_r_vec"].float().numpy()
    def_s = rule_obj["default_s_vec"].float().numpy()

    # Determine max rule slots M
    max_rules = max(len(p["rules_meta"]) for p in pols)
    M = max_rules + (1 if include_default_slot else 0)
    N = len(meta)

    R_vecs = np.zeros((N, M, D), dtype=np.float32)
    S_vecs = np.zeros((N, M, D), dtype=np.float32)
    act_parsed = np.zeros((N, M), dtype=np.float32)
    act_gold = np.zeros((N, M), dtype=np.float32)
    mask = np.zeros((N, M), dtype=bool)
    gold_app = np.zeros((N, M), dtype=np.float32)
    is_unambiguous = np.zeros(N, dtype=bool)
    has_explicit_match = np.zeros(N, dtype=bool)

    rk_key = "r_ind" if enc_mode == "independent" else "r_ctx"
    sk_key = "s_ind" if enc_mode == "independent" else "s_ctx"

    # Pre-cache per-policy arrays in float32
    pol_r = [p[rk_key].float().numpy() for p in pols]
    pol_s = [p[sk_key].float().numpy() for p in pols]

    # Privasis doc attribute value lookup (strictly from dataset annotation, independent of binary unit label y_i)
    pz_val_map: dict[tuple[str, str], tuple[str, int]] = {}
    if dname == "privasis":
        for did, doc in src_docs.items():
            for role, aval in [("drop_attrs", +1), ("keep_attrs", -1), ("abstract_attrs", 0)]:
                for item in doc.get(role, []):
                    if isinstance(item, dict) and item.get("attr"):
                        pz_val_map[(did, item["attr"])] = (str(item.get("value", "")).lower(), aval)

    for i, m in enumerate(meta):
        pid = int(q_idx[i])
        pinfo = pols[pid]
        rmeta = pinfo["rules_meta"]
        nr = len(rmeta)
        did = m["doc_id"]
        attr = m["attr"]
        doc = src_docs.get(did, {})

        if nr > 0:
            R_vecs[i, :nr] = pol_r[pid]
            S_vecs[i, :nr] = pol_s[pid]
            mask[i, :nr] = True

        matched_js = []
        if dname == "quasileak":
            pdict = doc.get("policy_original" if m["policy_arm"] == "orig" else "policy_reassigned", {})
            role_to_act = {"hide": +1.0, "keep": -1.0, "neutral": 0.0}
            for j, rm in enumerate(rmeta):
                act_parsed[i, j] = float(rm["action"])
                sc_low = rm["scope_text"].lower()
                act_gold[i, j] = role_to_act.get(str(pdict.get(sc_low, "")).lower(), float(rm["action"]))
                if sc_low == attr.lower():
                    gold_app[i, j] = 1.0
                    matched_js.append(j)
            has_explicit_match[i] = len(matched_js) > 0
            # Common unambiguous binary subset: HIDE or KEEP only (strict_hk == True) & uniquely matched parsed rule
            is_unambiguous[i] = bool(m.get("strict_hk", False) and len(matched_js) == 1 and act_parsed[i, matched_js[0]] in (-1.0, +1.0))
        else:
            attr_sp = attr.replace("_", " ").lower()
            val_str, _ = pz_val_map.get((did, attr), ("", 0))
            for j, rm in enumerate(rmeta):
                # Parsed binary action: PROTECT=+1, PERMIT=-1, ABSTRACT=0
                act_parsed[i, j] = float(rm["action"])
                rt_low = rm["rule_text"].lower()
                sc_low = rm["scope_text"].lower()
                # Check gold rule action independently by matching rule text against doc's drop/keep/abstract lists
                g_act = float(rm["action"])
                for role, aval in [("drop_attrs", +1.0), ("keep_attrs", -1.0), ("abstract_attrs", 0.0)]:
                    for item in doc.get(role, []):
                        if isinstance(item, dict):
                            an = str(item.get("attr", "")).replace("_", " ").lower()
                            av = str(item.get("value", "")).lower()
                            if (an and an in rt_low) or (len(av) >= 3 and av in rt_low):
                                g_act = aval
                                break
                act_gold[i, j] = g_act

                # Independent applicability: attr name or attr value appears in rule/scope text
                if (attr_sp and (attr_sp in sc_low or attr_sp in rt_low)) or (len(val_str) >= 3 and val_str in rt_low):
                    gold_app[i, j] = 1.0
                    matched_js.append(j)

            has_explicit_match[i] = len(matched_js) > 0
            if include_default_slot:
                R_vecs[i, nr] = def_r
                S_vecs[i, nr] = def_s
                act_parsed[i, nr] = -1.0  # Default preserve unmentioned info
                act_gold[i, nr] = -1.0
                mask[i, nr] = True
                if not matched_js:
                    gold_app[i, nr] = 1.0
            # Unambiguous explicit binary match: >=1 explicit matched rule & all matched parsed actions agree in {-1, +1}
            if matched_js:
                m_acts = set(act_parsed[i, j] for j in matched_js)
                is_unambiguous[i] = (len(m_acts) == 1) and (next(iter(m_acts)) in (-1.0, +1.0)) and (pinfo["parse_status"] != "UNSUPPORTED_PARSE")

    return {
        "R_vecs": R_vecs, "S_vecs": S_vecs, "act_parsed": act_parsed, "act_gold": act_gold,
        "mask": mask, "gold_app": gold_app, "is_unambiguous": is_unambiguous,
        "has_explicit_match": has_explicit_match, "M": M,
    }


def project_3d(proj: C19.FlexibleProjector, X3: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply train-fitted projector to valid entries of [N, M, D] tensor."""
    N, M, _ = X3.shape
    out = np.zeros((N, M, proj.d_out), dtype=np.float32)
    flat_m = mask.reshape(-1)
    if np.any(flat_m):
        out_f = out.reshape(-1, proj.d_out)
        out_f[flat_m] = proj.transform(X3.reshape(-1, X3.shape[-1])[flat_m])
    return out


# ----------------------------------------------------------------------------------------------------------------
# Training Loops for P2 / P2_uniform / F1-F4 / F3_direct
# ----------------------------------------------------------------------------------------------------------------
def train_eval_p2(
    Htr, Rtr, Mtr, y_tr, Hva, Rva, Mva, y_va, Hte, Rte, Mte,
    seeds: list[int], opt_cfg: dict, device: str, rank: int = 8, uniform: bool = False,
) -> tuple[list[np.ndarray], list[float], int, list[np.ndarray]]:
    dev = torch.device(device)
    htr_t, rtr_t, mtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Rtr).to(dev), torch.from_numpy(Mtr).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    hva_t, rva_t, mva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Rva).to(dev), torch.from_numpy(Mva).to(dev)
    hte_t, rte_t, mte_t = torch.from_numpy(Hte).to(dev), torch.from_numpy(Rte).to(dev), torch.from_numpy(Mte).to(dev)
    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=dev))
    bs = int(opt_cfg["batch_size"])

    s_probs, s_thrs, s_rel = [], [], []
    n_params = 0
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        mod = C19.StructuredRuleSetP2(Htr.shape[1], Rtr.shape[2], rank=rank, uniform_weights=uniform).to(dev)
        n_params = C18.count_params(mod)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(opt_cfg["fixed_lr"]), weight_decay=float(opt_cfg["fixed_wd"]))
        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        rng = np.random.default_rng(sd)
        for _ in range(int(opt_cfg["max_epochs"])):
            mod.train()
            perm = rng.permutation(len(Htr))
            for i in range(0, len(Htr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                loss = loss_fn(mod(htr_t[idx], rtr_t[idx], mtr_t[idx]), ytr_t[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
                opt.step()
            mod.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(mod(hva_t, rva_t, mva_t)).cpu().numpy()
            thr, f1 = C18.select_threshold_macro_f1(y_va, p_va)
            if f1 > best_f1 + 1e-6:
                best_f1, best_thr = f1, thr
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(opt_cfg["patience"]):
                    break
        if best_st:
            mod.load_state_dict(best_st)
        mod.eval()
        with torch.no_grad():
            s_te, _, rel_te, _ = mod.forward_with_details(hte_t, rte_t, mte_t)
            s_probs.append(torch.sigmoid(s_te).cpu().numpy())
            s_rel.append(rel_te.cpu().numpy())
        s_thrs.append(best_thr)
    return s_probs, s_thrs, n_params, s_rel


def train_eval_f3(
    Htr, Str, Atr, Mtr, y_tr, Hva, Sva, Ava, Mva, y_va, Hte, Ste, Ate, Mte,
    seeds: list[int], opt_cfg: dict, device: str,
    mode: str = "learned", rank: int = 8,
    direct_app_tr: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[float], int, list[np.ndarray], list[np.ndarray]]:
    """Train & eval FactorizedRelevanceF3 (modes: 'uniform', 'cosine', 'learned', or 'learned'+direct_app_tr).
    Returns (seed_probs, seed_thrs, n_params, seed_rel_logits, seed_alphas).
    """
    dev = torch.device(device)
    htr_t, str_t, atr_t, mtr_t = torch.from_numpy(Htr).to(dev), torch.from_numpy(Str).to(dev), torch.from_numpy(Atr).to(dev), torch.from_numpy(Mtr).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    hva_t, sva_t, ava_t, mva_t = torch.from_numpy(Hva).to(dev), torch.from_numpy(Sva).to(dev), torch.from_numpy(Ava).to(dev), torch.from_numpy(Mva).to(dev)
    hte_t, ste_t, ate_t, mte_t = torch.from_numpy(Hte).to(dev), torch.from_numpy(Ste).to(dev), torch.from_numpy(Ate).to(dev), torch.from_numpy(Mte).to(dev)
    app_tr_t = torch.from_numpy(direct_app_tr.astype(np.float32)).to(dev) if direct_app_tr is not None else None

    n_pos, n_neg = max(1, int(np.sum(y_tr == 1))), max(1, int(np.sum(y_tr == 0)))
    w_pos, w_neg = (n_pos + n_neg) / (2.0 * n_pos), (n_pos + n_neg) / (2.0 * n_neg)
    sw_t = torch.where(ytr_t > 0.5, w_pos, w_neg)
    bs = int(opt_cfg["batch_size"])

    run_seeds = [seeds[0]] if mode == "uniform" else seeds
    s_probs, s_thrs, s_rel, s_alp = [], [], [], []
    n_params = 0
    for sd in run_seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        mod = C19.FactorizedRelevanceF3(Htr.shape[1], Str.shape[2], rank=rank, mode=mode).to(dev)
        n_params = C18.count_params(mod)
        if mode == "uniform":
            mod.eval()
            with torch.no_grad():
                p_va, _, _, _ = mod.forward_with_details(hva_t, sva_t, ava_t, mva_t)
                thr, _ = C18.select_threshold_macro_f1(y_va, p_va.cpu().numpy())
                p_te, _, alp_te, rel_te = mod.forward_with_details(hte_t, ste_t, ate_t, mte_t)
                s_probs.append(p_te.cpu().numpy())
                s_thrs.append(thr)
                s_rel.append(rel_te.cpu().numpy())
                s_alp.append(alp_te.cpu().numpy())
            continue

        lr = 5e-2 if mode == "cosine" else float(opt_cfg["fixed_lr"])
        wd = 0.0 if mode == "cosine" else float(opt_cfg["fixed_wd"])
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=wd)
        best_f1, best_thr, best_st, bad = -1.0, 0.5, None, 0
        rng = np.random.default_rng(sd)
        for _ in range(int(opt_cfg["max_epochs"])):
            mod.train()
            perm = rng.permutation(len(Htr))
            for i in range(0, len(Htr), bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                prob, _, alp, rel_l = mod.forward_with_details(htr_t[idx], str_t[idx], atr_t[idx], mtr_t[idx])
                if app_tr_t is not None:
                    # Direct train-only rule-applicability supervision (soft cross-entropy on masked rules)
                    tgt = app_tr_t[idx]
                    has_tgt = tgt.sum(dim=-1) > 0
                    if torch.any(has_tgt):
                        tgt_n = tgt[has_tgt] / tgt[has_tgt].sum(dim=-1, keepdim=True).clamp_min(1.0)
                        log_a = F.log_softmax(rel_l[has_tgt].masked_fill(~mtr_t[idx][has_tgt], -1e9), dim=-1)
                        loss = -(tgt_n * log_a).sum(dim=-1).mean()
                    else:
                        loss = (F.binary_cross_entropy(prob, ytr_t[idx], reduction="none") * sw_t[idx]).mean()
                else:
                    loss = (F.binary_cross_entropy(prob, ytr_t[idx], reduction="none") * sw_t[idx]).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(mod.parameters(), 5.0)
                opt.step()
            mod.eval()
            with torch.no_grad():
                p_va, _, _, _ = mod.forward_with_details(hva_t, sva_t, ava_t, mva_t)
            thr, f1 = C18.select_threshold_macro_f1(y_va, p_va.cpu().numpy())
            if f1 > best_f1 + 1e-6:
                best_f1, best_thr = f1, thr
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(opt_cfg["patience"]):
                    break
        if best_st:
            mod.load_state_dict(best_st)
        mod.eval()
        with torch.no_grad():
            p_te, _, alp_te, rel_te = mod.forward_with_details(hte_t, ste_t, ate_t, mte_t)
            s_probs.append(p_te.cpu().numpy())
            s_rel.append(rel_te.cpu().numpy())
            s_alp.append(alp_te.cpu().numpy())
        s_thrs.append(best_thr)
    return s_probs, s_thrs, n_params, s_rel, s_alp


def compute_2x2_error_crosstab(
    rel_logits: np.ndarray, mask: np.ndarray, gold_app: np.ndarray,
    act_used: np.ndarray, act_gold: np.ndarray,
) -> dict[str, Any]:
    """2x2 count table of (correct/incorrect top-1 rule selection) x (correct/incorrect action on selected rule)
    strictly on uniquely applicable annotated units.
    """
    c_rr_ar = c_rr_aw = c_rw_ar = c_rw_aw = 0
    n_uniq = 0
    for i in range(len(rel_logits)):
        m = mask[i]
        ga = gold_app[i]
        if int(np.sum(ga[m] > 0.5)) != 1:
            continue
        n_uniq += 1
        gold_j = int(np.where(m & (ga > 0.5))[0][0])
        sc = np.where(m, rel_logits[i], -1e9)
        pred_j = int(np.argmax(sc))
        rel_ok = (pred_j == gold_j)
        # Action correctness: compare predicted action of pred_j against gold action of gold_j
        act_pred_bin = 1 if act_used[i, pred_j] > 0 else 0
        act_gold_bin = 1 if act_gold[i, gold_j] > 0 else 0
        act_ok = (act_pred_bin == act_gold_bin)
        if rel_ok and act_ok:
            c_rr_ar += 1
        elif rel_ok and not act_ok:
            c_rr_aw += 1
        elif not rel_ok and act_ok:
            c_rw_ar += 1
        else:
            c_rw_aw += 1
    return {
        "n_uniq_applicable": n_uniq,
        "ct_rel_ok_act_ok": c_rr_ar,
        "ct_rel_ok_act_err": c_rr_aw,
        "ct_rel_err_act_ok": c_rw_ar,
        "ct_rel_err_act_err": c_rw_aw,
    }


def compute_rule_action_accuracy(act_used: np.ndarray, act_gold: np.ndarray, mask: np.ndarray) -> float | None:
    m = mask & ((act_gold == 1.0) | (act_gold == -1.0))
    if not np.any(m):
        return None
    pred = (act_used[m] > 0).astype(int)
    gold = (act_gold[m] > 0).astype(int)
    return float(np.mean(pred == gold))


def fit_rule_action_classifier(
    R_tr: np.ndarray, act_gold_tr: np.ndarray, mask_tr: np.ndarray,
    R_va: np.ndarray, act_gold_va: np.ndarray, mask_va: np.ndarray,
    R_te: np.ndarray, mask_te: np.ndarray, device: str,
) -> tuple[np.ndarray, float | None]:
    """F4: Train logistic regression on rule embeddings (independent of units) to predict PROTECT (+1) vs PERMIT (-1)."""
    tr_m = mask_tr & ((act_gold_tr == 1.0) | (act_gold_tr == -1.0))
    va_m = mask_va & ((act_gold_va == 1.0) | (act_gold_va == -1.0))
    Xtr = R_tr[tr_m]
    ytr = (act_gold_tr[tr_m] > 0).astype(int)
    Xva = R_va[va_m]
    yva = (act_gold_va[va_m] > 0).astype(int)
    te_m = mask_te
    Xte = R_te[te_m]
    if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2 or len(Xte) == 0:
        return np.zeros(mask_te.shape, dtype=np.float32), None
    _, p_te, thr, _ = C19.fit_predict_logreg_gpu(Xtr, ytr, Xva, yva, Xte, [1e-2, 1e-1, 1.0, 10.0], device=device)
    out = np.zeros(mask_te.shape, dtype=np.float32)
    # Continuous signed action in [-1, +1] = 2*p - 1 (or thresholded)
    out[te_m] = (2.0 * p_te - 1.0).astype(np.float32)
    return out, float(thr)


# ----------------------------------------------------------------------------------------------------------------
# Main E3 + E4 Runner
# ----------------------------------------------------------------------------------------------------------------
def run_e3_e4_for_backbone(bkey: str, manifest: dict, ws: Path, device: str) -> tuple[list[dict], list[dict]]:
    e3_rows, e4_rows = [], []
    bcfg = manifest["backbones"][bkey]
    prim_mid = int(bcfg["primary_middle_layer"])
    seeds = manifest["seeds"]
    opt_cfg = manifest["optimization"]
    rank = int(manifest["e3_e4_structured"]["shared_rank"])
    ql_unseen_folds = manifest["datasets"]["quasileak"]["unseen_attribute_folds"]

    rule_feats = extract_or_load_rule_features(bkey, manifest, ws, device)

    for dname in ("quasileak", "privasis"):
        pt = torch.load(ws / f"runs/w18/features/{bkey}__{dname}.pt", map_location="cpu", weights_only=False)
        meta = pt["meta"]
        k_ext = pt["extracted_layers"].index(prim_mid)
        q_idx = pt["q_indices"].numpy()
        Q_lay = pt["Q"][:, k_ext, :].float().numpy()
        src_docs = load_source_docs_map(ws, dname)

        if dname == "quasileak":
            tr_o, tr_r, tr_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, va_mo, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            te_o, te_r, te_mo, te_mr = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "test")
            tr_i, va_i, te_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r]), np.concatenate([te_o, te_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
            y_te = np.array([meta[i]["label"] for i in te_i], dtype=int)
            te_lo = np.array([m["label"] for m in te_mo], dtype=int)
            te_lr = np.array([m["label"] for m in te_mr], dtype=int)
            n_te_o = len(te_mo)
        else:
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            idx_2arm = np.concatenate([idx_b, idx_s])
            y_u = np.array([m["label"] for m in mb], dtype=int)
            y_2arm = np.concatenate([y_u, y_u])
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            folds_2 = np.concatenate([folds_u, folds_u])
            n_u = len(mb)
            fam_docs: dict[str, set[str]] = collections.defaultdict(set)
            for m in mb:
                fam_docs[m["attr_family"]].add(m["doc_id"])
            pz_fams = sorted([f for f, ds in fam_docs.items() if len(ds) >= 10])

        for enc_mode in ("independent", "contextual"):
            rt = build_policy_rule_tensors(
                dname, meta, q_idx, rule_feats[dname], src_docs, enc_mode=enc_mode,
                include_default_slot=(dname == "privasis"),
            )
            R_all, S_all = rt["R_vecs"], rt["S_vecs"]
            Act_p, Act_g = rt["act_parsed"], rt["act_gold"]
            Mask_all, Gapp_all = rt["mask"], rt["gold_app"]
            Unamb_all = rt["is_unambiguous"]

            # Rule-mean vector Q_rulemean for P1 (exact mean of valid rule vectors)
            cnt = np.maximum(1.0, Mask_all.sum(axis=1, keepdims=True).astype(np.float32))
            Q_rmean = (R_all * Mask_all[:, :, None]).sum(axis=1) / cnt

            # Coverage summary
            if dname == "quasileak":
                te_unamb = Unamb_all[te_i]
                te_unamb_o = Unamb_all[te_o] & Unamb_all[te_r]
                cov_info = {
                    "n_full": int(len(te_i)),
                    "n_unambiguous": int(np.sum(te_unamb)),
                    "n_excluded_neutral_or_ambig": int(len(te_i) - np.sum(te_unamb)),
                    "n_explicit_rule_match": int(np.sum(rt["has_explicit_match"][te_i])),
                    "mean_rules_per_unit": round(float(Mask_all[te_i].sum(axis=1).mean()), 2),
                }
            else:
                te_unamb_u = Unamb_all[idx_b] & Unamb_all[idx_s]
                cov_info = {
                    "n_full": int(n_u),
                    "n_unambiguous": int(np.sum(te_unamb_u)),
                    "n_excluded_default_or_ambig": int(n_u - np.sum(te_unamb_u)),
                    "n_explicit_rule_match": int(np.sum(rt["has_explicit_match"][idx_b])),
                    "mean_rules_per_unit": round(float(Mask_all[idx_b].sum(axis=1).mean()), 2),
                }

            # Layouts & dims: N0 at k=64, 256; N1 at k=256 (for independent; keep contextual on N0 k=256 to stay crisp)
            combos = [("N0", 64), ("N0", 256), ("N1", 256)] if enc_mode == "independent" else [("N0", 256)]

            for h_key, k_dim in combos:
                H_all = pt[h_key][:, k_ext, :].float().numpy()

                if dname == "quasileak":
                    ph = C19.FlexibleProjector("pca", k_dim, seed=19).fit(H_all[tr_i])
                    pq0 = C19.FlexibleProjector("pca", k_dim, seed=19).fit(Q_lay[q_idx[tr_i]], dedup=True)
                    pq1 = C19.FlexibleProjector("pca", k_dim, seed=19).fit(Q_rmean[tr_i], dedup=True)
                    pr = C19.FlexibleProjector("pca", k_dim, seed=19).fit(R_all[tr_i][Mask_all[tr_i]], dedup=True)
                    ps = C19.FlexibleProjector("pca", k_dim, seed=19).fit(S_all[tr_i][Mask_all[tr_i]], dedup=True)

                    Htr, Hva, Hte = ph.transform(H_all[tr_i]), ph.transform(H_all[va_i]), ph.transform(H_all[te_i])
                    Q0tr, Q0va, Q0te = pq0.transform(Q_lay[q_idx[tr_i]]), pq0.transform(Q_lay[q_idx[va_i]]), pq0.transform(Q_lay[q_idx[te_i]])
                    Q1tr, Q1va, Q1te = pq1.transform(Q_rmean[tr_i]), pq1.transform(Q_rmean[va_i]), pq1.transform(Q_rmean[te_i])
                    Rtr, Rva, Rte = project_3d(pr, R_all[tr_i], Mask_all[tr_i]), project_3d(pr, R_all[va_i], Mask_all[va_i]), project_3d(pr, R_all[te_i], Mask_all[te_i])
                    Str, Sva, Ste = project_3d(ps, S_all[tr_i], Mask_all[tr_i]), project_3d(ps, S_all[va_i], Mask_all[va_i]), project_3d(ps, S_all[te_i], Mask_all[te_i])

                    def eval_both_subsets_ql(sp, st, do_boot=False):
                        m_full = E1.eval_quasileak_probs(sp, st, te_mo, te_mr, do_boot=do_boot)
                        # Unambiguous strict binary subset (matched pairs where BOTH arms are strict_hk & uniquely parsed)
                        idx_u = np.where(te_unamb_o)[0]
                        sp_u = [np.concatenate([p[:n_te_o][idx_u], p[n_te_o:][idx_u]]) for p in sp]
                        m_sub = E1.eval_quasileak_probs(sp_u, st, [te_mo[i] for i in idx_u], [te_mr[i] for i in idx_u], do_boot=False)
                        return m_full, m_sub

                    # ---- E3: P0, P0_MLP, P1, P2, P2_uniform, P3 ----
                    km0 = min(Htr.shape[1], Q0tr.shape[1])
                    sp_p0, st_p0, np_p0 = E1.fit_eval_cand_fixed("G3", Htr[:, :km0], Q0tr[:, :km0], y_tr, Hva[:, :km0], Q0va[:, :km0], y_va, Hte[:, :km0], Q0te[:, :km0], seeds, opt_cfg, device, rank=rank)
                    sp_mlp, st_mlp, np_mlp = E1.fit_eval_cand_fixed("CTRL-MLP", Htr[:, :km0], Q0tr[:, :km0], y_tr, Hva[:, :km0], Q0va[:, :km0], y_va, Hte[:, :km0], Q0te[:, :km0], seeds, opt_cfg, device, hidden=128)
                    km1 = min(Htr.shape[1], Q1tr.shape[1])
                    sp_p1, st_p1, np_p1 = E1.fit_eval_cand_fixed("G3", Htr[:, :km1], Q1tr[:, :km1], y_tr, Hva[:, :km1], Q1va[:, :km1], y_va, Hte[:, :km1], Q1te[:, :km1], seeds, opt_cfg, device, rank=rank)
                    sp_p2, st_p2, np_p2, rel_p2 = train_eval_p2(Htr, Rtr, Mask_all[tr_i], y_tr, Hva, Rva, Mask_all[va_i], y_va, Hte, Rte, Mask_all[te_i], seeds, opt_cfg, device, rank=rank, uniform=False)
                    sp_p2u, st_p2u, np_p2u, _ = train_eval_p2(Htr, Rtr, Mask_all[tr_i], y_tr, Hva, Rva, Mask_all[va_i], y_va, Hte, Rte, Mask_all[te_i], seeds, opt_cfg, device, rank=rank, uniform=True)
                    sp_f3, st_f3, np_f3, rel_f3, alp_f3 = train_eval_f3(
                        Htr, Str, Act_p[tr_i], Mask_all[tr_i], y_tr,
                        Hva, Sva, Act_p[va_i], Mask_all[va_i], y_va,
                        Hte, Ste, Act_p[te_i], Mask_all[te_i],
                        seeds, opt_cfg, device, mode="learned", rank=rank,
                    )

                    e3_models = [
                        ("P0_G3", "G3_whole_policy", sp_p0, st_p0, np_p0),
                        ("P0_CTRL_MLP", "MLP_whole_policy", sp_mlp, st_mlp, np_mlp),
                        ("P1_rule_mean", "G3_rule_mean", sp_p1, st_p1, np_p1),
                        ("P2_rule_set", "G3_bilinear_attn", sp_p2, st_p2, np_p2),
                        ("P2_uniform", "G3_uniform_rules", sp_p2u, st_p2u, np_p2u),
                        ("P3_factorized", "F3_scope_action", sp_f3, st_f3, np_f3),
                    ]
                    for cfg_id, sfam, sp, st, npar in e3_models:
                        mf, ms = eval_both_subsets_ql(sp, st, do_boot=(enc_mode == "independent" and h_key == "N0" and k_dim == 256))
                        for sub_name, mdict in [("full_eligible", mf), ("common_unambiguous", ms)]:
                            e3_rows.append({
                                "backbone": bkey, "dataset": dname, "regime": "regular", "enc_mode": enc_mode,
                                "layout": h_key, "k_dim": k_dim, "config": cfg_id, "score_family": sfam,
                                "panel": sub_name, "params": npar, **cov_info, **mdict,
                            })

                    # ---- E4: Detailed Binding/Action Diagnostics on N0 k=256 (independent) & N0 k=64 ----
                    if enc_mode == "independent" and h_key == "N0":
                        sp_f1, st_f1, np_f1, rel_f1, alp_f1 = train_eval_f3(
                            Htr, Str, Act_p[tr_i], Mask_all[tr_i], y_tr,
                            Hva, Sva, Act_p[va_i], Mask_all[va_i], y_va,
                            Hte, Ste, Act_p[te_i], Mask_all[te_i],
                            seeds, opt_cfg, device, mode="uniform", rank=rank,
                        )
                        sp_f2, st_f2, np_f2, rel_f2, alp_f2 = train_eval_f3(
                            Htr[:, :min(Htr.shape[1], Str.shape[2])], Str[:, :, :min(Htr.shape[1], Str.shape[2])], Act_p[tr_i], Mask_all[tr_i], y_tr,
                            Hva[:, :min(Htr.shape[1], Str.shape[2])], Sva[:, :, :min(Htr.shape[1], Str.shape[2])], Act_p[va_i], Mask_all[va_i], y_va,
                            Hte[:, :min(Htr.shape[1], Str.shape[2])], Ste[:, :, :min(Htr.shape[1], Str.shape[2])], Act_p[te_i], Mask_all[te_i],
                            seeds, opt_cfg, device, mode="cosine", rank=rank,
                        )
                        sp_f3d, st_f3d, np_f3d, rel_f3d, alp_f3d = train_eval_f3(
                            Htr, Str, Act_p[tr_i], Mask_all[tr_i], y_tr,
                            Hva, Sva, Act_p[va_i], Mask_all[va_i], y_va,
                            Hte, Ste, Act_p[te_i], Mask_all[te_i],
                            seeds, opt_cfg, device, mode="learned", rank=rank, direct_app_tr=Gapp_all[tr_i],
                        )
                        # F4: Learned relevance (F3 alphas) x trainable logistic rule-action classifier
                        act_pred_te, _ = fit_rule_action_classifier(Rtr, Act_g[tr_i], Mask_all[tr_i], Rva, Act_g[va_i], Mask_all[va_i], Rte, Mask_all[te_i], device)
                        sp_f4 = [np.clip(((alp * act_pred_te).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5) for alp in alp_f3]
                        st_f4 = [0.5 for _ in alp_f3]

                        # Separate Oracle Diagnostics (O1, O2, O3) — strictly isolated!
                        ga_te = Gapp_all[te_i]
                        ga_w = ga_te / np.maximum(1e-8, ga_te.sum(axis=1, keepdims=True))
                        # O1: Gold applicable rule x text-derived action
                        p_o1 = np.clip(((ga_w * Act_p[te_i]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
                        # O2: Learned relevance (F3) x gold policy-rule action annotation
                        sp_o2 = [np.clip(((alp * Act_g[te_i]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5) for alp in alp_f3]
                        # O3: Gold applicable rule x gold rule action (annotation consistency audit ONLY)
                        p_o3 = np.clip(((ga_w * Act_g[te_i]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)

                        def rel_sign_flip_stability(rel_list, alp_list):
                            if not rel_list:
                                return None, None
                            ch_m = te_lo != te_lr
                            un_m = te_lo == te_lr
                            # Same-scope sign-flip stability: L1 diff on gold-applicable rule weight between orig & reas
                            l1_diffs, irrel_dp = [], []
                            for alp in alp_list:
                                ao, ar = alp[:n_te_o], alp[n_te_o:]
                                gao, gar = ga_te[:n_te_o], ga_te[n_te_o:]
                                # Compare probability mass assigned to the gold applicable scope in orig vs reas on changed units
                                w_o = (ao * gao).sum(axis=1)
                                w_r = (ar * gar).sum(axis=1)
                                l1_diffs.append(float(np.mean(np.abs(w_o[ch_m] - w_r[ch_m]))))
                            return float(np.mean(l1_diffs)), float(np.mean(un_m))

                        e4_specs = [
                            ("F0_whole_policy_G3", False, sp_p0, st_p0, np_p0, None, None, Act_p[te_i]),
                            ("F1_uniform_x_text_act", False, sp_f1, st_f1, np_f1, rel_f1, alp_f1, Act_p[te_i]),
                            ("F2_cosine_x_text_act", False, sp_f2, st_f2, np_f2, rel_f2, alp_f2, Act_p[te_i]),
                            ("F3_learned_weak_x_text_act", False, sp_f3, st_f3, np_f3, rel_f3, alp_f3, Act_p[te_i]),
                            ("F3_direct_app_x_text_act", False, sp_f3d, st_f3d, np_f3d, rel_f3d, alp_f3d, Act_p[te_i]),
                            ("F4_learned_rel_x_learned_act", False, sp_f4, st_f4, np_f3 + Rtr.shape[2] + 1, rel_f3, alp_f3, act_pred_te),
                            ("O1_oracle_binding_x_text_act", True, [p_o1], [0.5], 0, ga_te, [ga_w], Act_p[te_i]),
                            ("O2_learned_rel_x_oracle_act", True, sp_o2, st_f3, np_f3, rel_f3, alp_f3, Act_g[te_i]),
                            ("O3_oracle_consistency_audit", True, [p_o3], [0.5], 0, ga_te, [ga_w], Act_g[te_i]),
                        ]
                        for arm, is_ora, sp, st, npar, rlist, alist, act_used in e4_specs:
                            mf, ms = eval_both_subsets_ql(sp, st, do_boot=(k_dim == 256 and not is_ora))
                            app_m = {}
                            ct_m = {}
                            sign_stab = None
                            if rlist is not None:
                                r_mean = np.mean(np.stack(rlist, axis=0), axis=0) if isinstance(rlist, list) else rlist
                                app_m = C19.compute_applicability_metrics(r_mean, Mask_all[te_i], ga_te)
                                ct_m = compute_2x2_error_crosstab(r_mean, Mask_all[te_i], ga_te, act_used, Act_g[te_i])
                            if alist is not None and len(alist) > 0:
                                sign_stab, _ = rel_sign_flip_stability([1], alist)
                            # Irrelevant rule change response: mean |p_orig - p_reas| on unchanged units
                            irrel_resp = float(np.mean([np.mean(np.abs(p[:n_te_o][te_lo == te_lr] - p[n_te_o:][te_lo == te_lr])) for p in sp]))
                            act_acc = compute_rule_action_accuracy(act_used, Act_g[te_i], Mask_all[te_i])
                            for sub_name, mdict in [("full_eligible", mf), ("common_unambiguous", ms)]:
                                e4_rows.append({
                                    "backbone": bkey, "dataset": dname, "layout": h_key, "k_dim": k_dim,
                                    "arm": arm, "is_oracle": is_ora, "panel": sub_name, "params": npar,
                                    "rule_action_acc": act_acc, "same_scope_flip_rel_l1_diff": sign_stab,
                                    "irrelevant_rule_abs_dp": irrel_resp,
                                    **app_m, **ct_m, **cov_info, **mdict,
                                })

                else:
                    # ---- Privasis 5-fold CV for E3 & E4 ----
                    oof = {k: [np.zeros(2 * n_u, dtype=np.float64) for _ in (seeds if k not in ("F1", "O1", "O3") else [seeds[0]])]
                           for k in ("P0", "P0_MLP", "P1", "P2", "P2_u", "F1", "F2", "F3", "F3d", "F4", "O1", "O2", "O3")}
                    thrs_d: dict[str, list[list[float]]] = {k: [[] for _ in oof[k]] for k in oof}
                    params_d: dict[str, int] = {}
                    oof_rel: dict[str, np.ndarray] = {k: np.zeros((2 * n_u, rt["M"]), dtype=np.float32) for k in ("P2", "F1", "F2", "F3", "F3d")}
                    oof_act_f4 = np.zeros((2 * n_u, rt["M"]), dtype=np.float32)
                    do_e4 = (enc_mode == "independent" and h_key == "N0")

                    for f in range(5):
                        va_f = (f + 1) % 5
                        te_m = folds_2 == f
                        va_m = folds_2 == va_f
                        tr_m = (~te_m) & (~va_m)
                        tri, vai, tei = idx_2arm[tr_m], idx_2arm[va_m], idx_2arm[te_m]
                        ytr_f, yva_f = y_2arm[tr_m], y_2arm[va_m]

                        ph = C19.FlexibleProjector("pca", k_dim, seed=19 + f).fit(H_all[tri])
                        pq0 = C19.FlexibleProjector("pca", k_dim, seed=19 + f).fit(Q_lay[q_idx[tri]], dedup=True)
                        pq1 = C19.FlexibleProjector("pca", k_dim, seed=19 + f).fit(Q_rmean[tri], dedup=True)
                        pr = C19.FlexibleProjector("pca", k_dim, seed=19 + f).fit(R_all[tri][Mask_all[tri]], dedup=True)
                        ps = C19.FlexibleProjector("pca", k_dim, seed=19 + f).fit(S_all[tri][Mask_all[tri]], dedup=True)

                        Htr, Hva, Hte = ph.transform(H_all[tri]), ph.transform(H_all[vai]), ph.transform(H_all[tei])
                        Q0tr, Q0va, Q0te = pq0.transform(Q_lay[q_idx[tri]]), pq0.transform(Q_lay[q_idx[vai]]), pq0.transform(Q_lay[q_idx[tei]])
                        Q1tr, Q1va, Q1te = pq1.transform(Q_rmean[tri]), pq1.transform(Q_rmean[vai]), pq1.transform(Q_rmean[tei])
                        Rtr, Rva, Rte = project_3d(pr, R_all[tri], Mask_all[tri]), project_3d(pr, R_all[vai], Mask_all[vai]), project_3d(pr, R_all[tei], Mask_all[tei])
                        Str, Sva, Ste = project_3d(ps, S_all[tri], Mask_all[tri]), project_3d(ps, S_all[vai], Mask_all[vai]), project_3d(ps, S_all[tei], Mask_all[tei])

                        km0 = min(Htr.shape[1], Q0tr.shape[1])
                        km1 = min(Htr.shape[1], Q1tr.shape[1])
                        sp0, st0, params_d["P0"] = E1.fit_eval_cand_fixed("G3", Htr[:, :km0], Q0tr[:, :km0], ytr_f, Hva[:, :km0], Q0va[:, :km0], yva_f, Hte[:, :km0], Q0te[:, :km0], seeds, opt_cfg, device, rank=rank)
                        spm, stm, params_d["P0_MLP"] = E1.fit_eval_cand_fixed("CTRL-MLP", Htr[:, :km0], Q0tr[:, :km0], ytr_f, Hva[:, :km0], Q0va[:, :km0], yva_f, Hte[:, :km0], Q0te[:, :km0], seeds, opt_cfg, device, hidden=128)
                        sp1, st1, params_d["P1"] = E1.fit_eval_cand_fixed("G3", Htr[:, :km1], Q1tr[:, :km1], ytr_f, Hva[:, :km1], Q1va[:, :km1], yva_f, Hte[:, :km1], Q1te[:, :km1], seeds, opt_cfg, device, rank=rank)
                        sp2, st2, params_d["P2"], rel2 = train_eval_p2(Htr, Rtr, Mask_all[tri], ytr_f, Hva, Rva, Mask_all[vai], yva_f, Hte, Rte, Mask_all[tei], seeds, opt_cfg, device, rank=rank, uniform=False)
                        sp2u, st2u, params_d["P2_u"], _ = train_eval_p2(Htr, Rtr, Mask_all[tri], ytr_f, Hva, Rva, Mask_all[vai], yva_f, Hte, Rte, Mask_all[tei], seeds, opt_cfg, device, rank=rank, uniform=True)
                        spf3, stf3, params_d["F3"], relf3, alpf3 = train_eval_f3(Htr, Str, Act_p[tri], Mask_all[tri], ytr_f, Hva, Sva, Act_p[vai], Mask_all[vai], yva_f, Hte, Ste, Act_p[tei], Mask_all[tei], seeds, opt_cfg, device, mode="learned", rank=rank)

                        for k, (sp, st) in [("P0", (sp0, st0)), ("P0_MLP", (spm, stm)), ("P1", (sp1, st1)), ("P2", (sp2, st2)), ("P2_u", (sp2u, st2u)), ("F3", (spf3, stf3))]:
                            for si in range(len(sp)):
                                oof[k][si][te_m] = sp[si]
                                thrs_d[k][si].append(st[si])
                        oof_rel["P2"][te_m] = np.mean(np.stack(rel2, axis=0), axis=0)
                        oof_rel["F3"][te_m] = np.mean(np.stack(relf3, axis=0), axis=0)

                        if do_e4:
                            spf1, stf1, params_d["F1"], relf1, _ = train_eval_f3(Htr, Str, Act_p[tri], Mask_all[tri], ytr_f, Hva, Sva, Act_p[vai], Mask_all[vai], yva_f, Hte, Ste, Act_p[tei], Mask_all[tei], seeds, opt_cfg, device, mode="uniform", rank=rank)
                            kms = min(Htr.shape[1], Str.shape[2])
                            spf2, stf2, params_d["F2"], relf2, _ = train_eval_f3(Htr[:, :kms], Str[:, :, :kms], Act_p[tri], Mask_all[tri], ytr_f, Hva[:, :kms], Sva[:, :, :kms], Act_p[vai], Mask_all[vai], yva_f, Hte[:, :kms], Ste[:, :, :kms], Act_p[tei], Mask_all[tei], seeds, opt_cfg, device, mode="cosine", rank=rank)
                            spf3d, stf3d, params_d["F3d"], relf3d, _ = train_eval_f3(Htr, Str, Act_p[tri], Mask_all[tri], ytr_f, Hva, Sva, Act_p[vai], Mask_all[vai], yva_f, Hte, Ste, Act_p[tei], Mask_all[tei], seeds, opt_cfg, device, mode="learned", rank=rank, direct_app_tr=Gapp_all[tri])
                            act_f4_f, _ = fit_rule_action_classifier(Rtr, Act_g[tri], Mask_all[tri], Rva, Act_g[vai], Mask_all[vai], Rte, Mask_all[tei], device)
                            oof_act_f4[te_m] = act_f4_f
                            spf4 = [np.clip(((alp * act_f4_f).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5) for alp in alpf3]
                            spo2 = [np.clip(((alp * Act_g[tei]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5) for alp in alpf3]
                            ga_f = Gapp_all[tei]
                            ga_wf = ga_f / np.maximum(1e-8, ga_f.sum(axis=1, keepdims=True))
                            po1 = [np.clip(((ga_wf * Act_p[tei]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)]
                            po3 = [np.clip(((ga_wf * Act_g[tei]).sum(axis=1) + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)]
                            params_d["F4"] = params_d["F3"] + Rtr.shape[2] + 1
                            params_d["O1"] = 0; params_d["O2"] = params_d["F3"]; params_d["O3"] = 0

                            for k, (sp, st) in [("F1", (spf1, stf1)), ("F2", (spf2, stf2)), ("F3d", (spf3d, stf3d)),
                                                ("F4", (spf4, [0.5]*len(spf4))), ("O1", (po1, [0.5])), ("O2", (spo2, stf3)), ("O3", (po3, [0.5]))]:
                                for si in range(len(sp)):
                                    oof[k][si][te_m] = sp[si]
                                    thrs_d[k][si].append(st[si])
                            oof_rel["F1"][te_m] = relf1[0]
                            oof_rel["F2"][te_m] = np.mean(np.stack(relf2, axis=0), axis=0)
                            oof_rel["F3d"][te_m] = np.mean(np.stack(relf3d, axis=0), axis=0)

                    def eval_both_subsets_pz(sp_list, thr_list, do_boot=False):
                        mf = E1.eval_privasis_probs(sp_list, thr_list, mb, do_boot=do_boot)
                        iu = np.where(te_unamb_u)[0]
                        if len(iu) >= 10:
                            sp_u = [np.concatenate([p[:n_u][iu], p[n_u:][iu]]) for p in sp_list]
                            ms = E1.eval_privasis_probs(sp_u, thr_list, [mb[i] for i in iu], do_boot=False)
                        else:
                            ms = {"n": int(len(iu)), "auroc": None, "macro_f1": None}
                        return mf, ms

                    for cfg_id, key, sfam in [
                        ("P0_G3", "P0", "G3_whole_policy"), ("P0_CTRL_MLP", "P0_MLP", "MLP_whole_policy"),
                        ("P1_rule_mean", "P1", "G3_rule_mean"), ("P2_rule_set", "P2", "G3_bilinear_attn"),
                        ("P2_uniform", "P2_u", "G3_uniform_rules"), ("P3_factorized", "F3", "F3_scope_action"),
                    ]:
                        med_t = [float(np.median(tl)) for tl in thrs_d[key]]
                        mf, ms = eval_both_subsets_pz(oof[key], med_t, do_boot=(enc_mode == "independent" and h_key == "N0" and k_dim == 256))
                        for sub_name, mdict in [("full_eligible", mf), ("common_unambiguous", ms)]:
                            e3_rows.append({
                                "backbone": bkey, "dataset": dname, "regime": "regular", "enc_mode": enc_mode,
                                "layout": h_key, "k_dim": k_dim, "config": cfg_id, "score_family": sfam,
                                "panel": sub_name, "params": params_d[key], **cov_info, **mdict,
                            })

                    if do_e4:
                        ga_base = Gapp_all[idx_b]
                        msk_base = Mask_all[idx_b]
                        actp_base = Act_p[idx_b]
                        actg_base = Act_g[idx_b]
                        for arm, key, is_ora, rel_k, act_u in [
                            ("F0_whole_policy_G3", "P0", False, None, actp_base),
                            ("F1_uniform_x_text_act", "F1", False, "F1", actp_base),
                            ("F2_cosine_x_text_act", "F2", False, "F2", actp_base),
                            ("F3_learned_weak_x_text_act", "F3", False, "F3", actp_base),
                            ("F3_direct_app_x_text_act", "F3d", False, "F3d", actp_base),
                            ("F4_learned_rel_x_learned_act", "F4", False, "F3", oof_act_f4[:n_u]),
                            ("O1_oracle_binding_x_text_act", "O1", True, "GOLD", actp_base),
                            ("O2_learned_rel_x_oracle_act", "O2", True, "F3", actg_base),
                            ("O3_oracle_consistency_audit", "O3", True, "GOLD", actg_base),
                        ]:
                            med_t = [float(np.median(tl)) for tl in thrs_d[key]]
                            mf, ms = eval_both_subsets_pz(oof[key], med_t, do_boot=(k_dim == 256 and not is_ora))
                            app_m, ct_m = {}, {}
                            if rel_k is not None:
                                r_arr = ga_base if rel_k == "GOLD" else oof_rel[rel_k][:n_u]
                                app_m = C19.compute_applicability_metrics(r_arr, msk_base, ga_base)
                                ct_m = compute_2x2_error_crosstab(r_arr, msk_base, ga_base, act_u, actg_base)
                            act_acc = compute_rule_action_accuracy(act_u, actg_base, msk_base)
                            for sub_name, mdict in [("full_eligible", mf), ("common_unambiguous", ms)]:
                                e4_rows.append({
                                    "backbone": bkey, "dataset": dname, "layout": h_key, "k_dim": k_dim,
                                    "arm": arm, "is_oracle": is_ora, "panel": sub_name, "params": params_d[key],
                                    "rule_action_acc": act_acc, **app_m, **ct_m, **cov_info, **mdict,
                                })

            # ---- E3 Unseen-Family Structured Comparison (independent, N0, k=256: P0 vs P1 vs P2 vs P3) ----
            if enc_mode == "independent":
                H_n0 = pt["N0"][:, k_ext, :].float().numpy()
                k_dim = 256
                if dname == "quasileak":
                    agg_m: dict[str, list[dict]] = collections.defaultdict(list)
                    for fi, held in enumerate(ql_unseen_folds):
                        hset = set(held)
                        m_tr = np.array([m["attr"] not in hset for m in tr_mo], dtype=bool)
                        m_va = np.array([m["attr"] not in hset for m in va_mo], dtype=bool)
                        m_te = np.array([m["attr"] in hset for m in te_mo], dtype=bool)
                        tri, vai, tei = np.concatenate([tr_o[m_tr], tr_r[m_tr]]), np.concatenate([va_o[m_va], va_r[m_va]]), np.concatenate([te_o[m_te], te_r[m_te]])
                        ytr_f = np.array([meta[i]["label"] for i in tri], dtype=int)
                        yva_f = np.array([meta[i]["label"] for i in vai], dtype=int)
                        te_mo_f = [te_mo[i] for i in np.where(m_te)[0]]
                        te_mr_f = [te_mr[i] for i in np.where(m_te)[0]]

                        ph = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(H_n0[tri])
                        pq0 = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(Q_lay[q_idx[tri]], dedup=True)
                        pr = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(R_all[tri][Mask_all[tri]], dedup=True)
                        ps = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(S_all[tri][Mask_all[tri]], dedup=True)
                        Htr, Hva, Hte = ph.transform(H_n0[tri]), ph.transform(H_n0[vai]), ph.transform(H_n0[tei])
                        Q0tr, Q0va, Q0te = pq0.transform(Q_lay[q_idx[tri]]), pq0.transform(Q_lay[q_idx[vai]]), pq0.transform(Q_lay[q_idx[tei]])
                        Rtr, Rva, Rte = project_3d(pr, R_all[tri], Mask_all[tri]), project_3d(pr, R_all[vai], Mask_all[vai]), project_3d(pr, R_all[tei], Mask_all[tei])
                        Str, Sva, Ste = project_3d(ps, S_all[tri], Mask_all[tri]), project_3d(ps, S_all[vai], Mask_all[vai]), project_3d(ps, S_all[tei], Mask_all[tei])
                        km0 = min(Htr.shape[1], Q0tr.shape[1])

                        sp0, st0, np0 = E1.fit_eval_cand_fixed("G3", Htr[:, :km0], Q0tr[:, :km0], ytr_f, Hva[:, :km0], Q0va[:, :km0], yva_f, Hte[:, :km0], Q0te[:, :km0], seeds, opt_cfg, device, rank=rank)
                        sp2, st2, np2, _ = train_eval_p2(Htr, Rtr, Mask_all[tri], ytr_f, Hva, Rva, Mask_all[vai], yva_f, Hte, Rte, Mask_all[tei], seeds, opt_cfg, device, rank=rank)
                        sp3, st3, np3, _, _ = train_eval_f3(Htr, Str, Act_p[tri], Mask_all[tri], ytr_f, Hva, Sva, Act_p[vai], Mask_all[vai], yva_f, Hte, Ste, Act_p[tei], Mask_all[tei], seeds, opt_cfg, device, mode="learned", rank=rank)
                        for cname, sp, st, npar in [("P0_G3", sp0, st0, np0), ("P2_rule_set", sp2, st2, np2), ("P3_factorized", sp3, st3, np3)]:
                            fm = E1.eval_quasileak_probs(sp, st, te_mo_f, te_mr_f, do_boot=False)
                            fm["params"] = npar
                            agg_m[cname].append(fm)
                    for cname, flist in agg_m.items():
                        row = {"backbone": bkey, "dataset": dname, "regime": "unseen_unit_label", "enc_mode": enc_mode,
                               "layout": "N0", "k_dim": k_dim, "config": cname, "panel": "full_eligible",
                               "params": flist[0]["params"], "n": int(sum(x["n"] for x in flist))}
                        for mk in ("auroc", "macro_f1", "within_policy_auroc", "paired_flip", "unaffected_both_correct"):
                            vs = [x[mk] for x in flist if x.get(mk) is not None]
                            row[mk] = float(np.mean(vs)) if vs else None
                            row[f"{mk}_sd"] = float(np.std(vs)) if len(vs) > 1 else 0.0
                        e3_rows.append(row)
                else:
                    agg_m = collections.defaultdict(list)
                    for fi, fam in enumerate(pz_fams):
                        excl = fam_docs[fam]
                        te_u = np.array([m["attr_family"] == fam for m in mb], dtype=bool)
                        non_ex = np.array([m["doc_id"] not in excl for m in mb], dtype=bool)
                        rem_d = sorted(set(mb[i]["doc_id"] for i in np.where(non_ex)[0]))
                        va_d = set(rem_d[::5])
                        tr_u = non_ex & np.array([m["doc_id"] not in va_d for m in mb], dtype=bool)
                        va_u = non_ex & np.array([m["doc_id"] in va_d for m in mb], dtype=bool)
                        tri, vai, tei = np.concatenate([idx_b[tr_u], idx_s[tr_u]]), np.concatenate([idx_b[va_u], idx_s[va_u]]), np.concatenate([idx_b[te_u], idx_s[te_u]])
                        ytr_f, yva_f = np.concatenate([y_u[tr_u], y_u[tr_u]]), np.concatenate([y_u[va_u], y_u[va_u]])
                        mb_f = [mb[i] for i in np.where(te_u)[0]]

                        ph = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(H_n0[tri])
                        pq0 = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(Q_lay[q_idx[tri]], dedup=True)
                        pr = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(R_all[tri][Mask_all[tri]], dedup=True)
                        ps = C19.FlexibleProjector("pca", k_dim, seed=19 + fi).fit(S_all[tri][Mask_all[tri]], dedup=True)
                        Htr, Hva, Hte = ph.transform(H_n0[tri]), ph.transform(H_n0[vai]), ph.transform(H_n0[tei])
                        Q0tr, Q0va, Q0te = pq0.transform(Q_lay[q_idx[tri]]), pq0.transform(Q_lay[q_idx[vai]]), pq0.transform(Q_lay[q_idx[tei]])
                        Rtr, Rva, Rte = project_3d(pr, R_all[tri], Mask_all[tri]), project_3d(pr, R_all[vai], Mask_all[vai]), project_3d(pr, R_all[tei], Mask_all[tei])
                        Str, Sva, Ste = project_3d(ps, S_all[tri], Mask_all[tri]), project_3d(ps, S_all[vai], Mask_all[vai]), project_3d(ps, S_all[tei], Mask_all[tei])
                        km0 = min(Htr.shape[1], Q0tr.shape[1])

                        sp0, st0, np0 = E1.fit_eval_cand_fixed("G3", Htr[:, :km0], Q0tr[:, :km0], ytr_f, Hva[:, :km0], Q0va[:, :km0], yva_f, Hte[:, :km0], Q0te[:, :km0], seeds, opt_cfg, device, rank=rank)
                        sp2, st2, np2, _ = train_eval_p2(Htr, Rtr, Mask_all[tri], ytr_f, Hva, Rva, Mask_all[vai], yva_f, Hte, Rte, Mask_all[tei], seeds, opt_cfg, device, rank=rank)
                        sp3, st3, np3, _, _ = train_eval_f3(Htr, Str, Act_p[tri], Mask_all[tri], ytr_f, Hva, Sva, Act_p[vai], Mask_all[vai], yva_f, Hte, Ste, Act_p[tei], Mask_all[tei], seeds, opt_cfg, device, mode="learned", rank=rank)
                        for cname, sp, st, npar in [("P0_G3", sp0, st0, np0), ("P2_rule_set", sp2, st2, np2), ("P3_factorized", sp3, st3, np3)]:
                            fm = E1.eval_privasis_probs(sp, st, mb_f, do_boot=False)
                            fm["params"] = npar
                            agg_m[cname].append(fm)
                    for cname, flist in agg_m.items():
                        row = {"backbone": bkey, "dataset": dname, "regime": "unseen_strict_doc_excl", "enc_mode": enc_mode,
                               "layout": "N0", "k_dim": k_dim, "config": cname, "panel": "full_eligible",
                               "params": flist[0]["params"], "n": int(sum(x["n"] for x in flist))}
                        for mk in ("auroc", "macro_f1", "within_policy_auroc", "paraphrase_flip", "paraphrase_both_correct"):
                            vs = [x[mk] for x in flist if x.get(mk) is not None]
                            row[mk] = float(np.mean(vs)) if vs else None
                            row[f"{mk}_sd"] = float(np.std(vs)) if len(vs) > 1 else 0.0
                        e3_rows.append(row)

        print(f"  [E3/E4/{bkey}/{dname}] done (E3={len(e3_rows)}, E4={len(e4_rows)})", flush=True)
    return e3_rows, e4_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w19_manifest.yaml"))
    ap.add_argument("--backbones", default="B1,B2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    t0 = time.time()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else (WS / manifest["repo_data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    bkeys = [b.strip() for b in args.backbones.split(",") if b.strip()]

    all_e3, all_e4 = [], []
    for bkey in bkeys:
        r3, r4 = run_e3_e4_for_backbone(bkey, manifest, WS, args.device)
        all_e3.extend(r3)
        all_e4.extend(r4)

    C19.write_csv(out_dir / "structured_policy_metrics.csv", all_e3)
    C19.write_csv(out_dir / "binding_action_metrics.csv", all_e4)
    print(f"[E3/E4] Finished {bkeys} in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

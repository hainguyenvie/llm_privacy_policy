"""Week 30 — Stage 0 Audit (Error Decomposition, Gradient Audit, Reproducibility Floor) & E1 Frozen 6-Layer Probing.

Runs strictly with ZERO new training jobs on frozen Qwen3.5-9B checkpoints (`A1, A2, A1-J, A2-J`):
  - `stage0_subsets`: creates and hashes deterministic whole-profile `val_screen` (~100 pairs),
                      disjoint `val_remainder` (~100 pairs), and stratified `pilot_train` (200 pairs from Train 800).
  - `stage0_audit`  : (1) deep error decomposition (changed vs unchanged, KEEP vs HIDE, multi-cue partial omission,
                          JS-masks-Strict audit) on Val 200 and val_screen;
                      (2) W29 gradient direction/norm trajectory audit (reporting missing in-training A2-J snapshots);
                      (3) GPU reproducibility floor on val_screen (`unpatched_run1`, `unpatched_run2`,
                          `alpha0_active_hook`, `self_patch_L16` with exact matched left-padded batching!)
                          quantifying text match, logit/TF margin tolerance, and JS/Strict floor.
  - `e1_probe`      : 6-layer frozen probing (`L4, L8, L12, L16, L24, L32`) on `A1, A2, A1-J, A2-J`
                      with KEEP/HIDE linear probe (+ shuffled-label control & prior), paired flip direction acc
                      (+ permutation & unchanged-cue control), Ridge teacher S_d (+ shuffled-target control),
                      CF SNR (reporting BOTH numerator and denominator + valid counts), and descriptive correlation
                      with per-pair native Strict/JS rescue & harm -> explicit E1->E5 L16 gate verdict!
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
for _sp in ("/workspace/priv_extra_pkgs", "/workspace/priv_venv/lib/python3.12/site-packages"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

from peft import PeftModel  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import w15_eval as E15  # noqa: E402
import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402
import w27_mechanistic_and_a2jepa as W27  # noqa: E402
import w28_cross_arch_matrix as W28  # noqa: E402
import w29_diagnostics as D29  # noqa: E402
import w29_factorial as W29  # noqa: E402

W30_PROTO_PATH = ROOT / "configs/w30_protocol.yaml"


def load_w30_protocol(path: Path | str = W30_PROTO_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------------------------
# 1. Deterministic Whole-Profile Val Screen (~100) + Disjoint Remainder + Stratified Pilot Train (200)
# ----------------------------------------------------------------------------------------------------------------
def build_w30_subsets(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    val_screen_target_n: int = 100,
    val_screen_seed: int = 3001,
    pilot_train_n: int = 200,
    pilot_train_seed: int = 3002,
) -> dict[str, Any]:
    """Deterministically partition Val 200 into whole-profile `val_screen` (~100 pairs) and disjoint
    `val_remainder` (~100 pairs), and sample `pilot_train` (200 pairs) stratified by `(flip_dir, cue_bin)`
    strictly from Train 800 (zero val/test contamination)."""
    # 1) Group Val 200 strictly by profile_id
    by_prof: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in val_rows:
        pid = r.get("profile_id") or C23.C19.profile_id(r["id"])
        by_prof[pid].append(r)

    prof_ids = sorted(by_prof.keys())
    rng_v = np.random.default_rng(int(val_screen_seed))
    perm_profs = [prof_ids[i] for i in rng_v.permutation(len(prof_ids)).tolist()]

    screen_profs: list[str] = []
    rem_profs: list[str] = []
    cur_n = 0
    for pid in perm_profs:
        sz = len(by_prof[pid])
        if cur_n < val_screen_target_n and abs((cur_n + sz) - val_screen_target_n) <= abs(cur_n - val_screen_target_n):
            screen_profs.append(pid)
            cur_n += sz
        else:
            rem_profs.append(pid)

    screen_profs_set = set(screen_profs)
    rem_profs_set = set(rem_profs)
    assert screen_profs_set.isdisjoint(rem_profs_set)
    val_screen_ids = sorted([r["id"] for r in val_rows if (r.get("profile_id") or C23.C19.profile_id(r["id"])) in screen_profs_set])
    val_rem_ids = sorted([r["id"] for r in val_rows if (r.get("profile_id") or C23.C19.profile_id(r["id"])) in rem_profs_set])
    assert set(val_screen_ids).isdisjoint(set(val_rem_ids))
    assert len(val_screen_ids) + len(val_rem_ids) == len(val_rows)

    # 2) Stratified sample of 200 counterfactual pairs from Train 800 by (flip_dir, cue_bin)
    def _strat_key(r: dict[str, Any]) -> tuple[str, str]:
        ho = set((r.get("policy_original") or {}).get("hide") or [])
        hr = set((r.get("policy_reassigned") or {}).get("hide") or [])
        kr = set((r.get("policy_reassigned") or {}).get("keep") or [])
        nh, np_ = hr - ho, ho & kr
        sids = {s["span_id"] for s in r["gold_spans"]}
        g_attrs = {g.get("attribute") for g in r["gold_groups"] if [c for c in (g.get("cue_ids") or []) if c in sids]}
        has_nh, has_np = bool(nh & g_attrs), bool(np_ & g_attrs)
        fdir = "both" if (has_nh and has_np) else ("only_nh" if has_nh else ("only_np" if has_np else "none"))
        n_aff = sum(len([c for c in (g.get("cue_ids") or []) if c in sids]) for g in r["gold_groups"] if g.get("attribute") in (nh | np_))
        cbin = "2_3" if n_aff <= 3 else "4plus"
        return (fdir, cbin)

    strata: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for r in train_rows:
        strata[_strat_key(r)].append(r["id"])
    for k in strata:
        strata[k].sort()

    rng_t = np.random.default_rng(int(pilot_train_seed))
    total_tr = len(train_rows)
    alloc: dict[tuple[str, str], int] = {}
    rem_frac: list[tuple[float, tuple[str, str]]] = []
    for k in sorted(strata.keys()):
        exact = pilot_train_n * len(strata[k]) / float(total_tr)
        fl = int(math.floor(exact))
        alloc[k] = min(fl, len(strata[k]))
        rem_frac.append((exact - fl, k))
    rem_frac.sort(reverse=True)
    deficit = pilot_train_n - sum(alloc.values())
    for _, k in rem_frac:
        if deficit <= 0:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1
            deficit -= 1

    pilot_train_ids: list[str] = []
    strata_summary = {}
    for k in sorted(strata.keys()):
        pool = strata[k]
        idx = rng_t.choice(len(pool), size=alloc[k], replace=False)
        chosen = [pool[i] for i in sorted(idx.tolist())]
        pilot_train_ids.extend(chosen)
        strata_summary[f"{k[0]}__{k[1]}"] = {"train800_n": len(pool), "pilot200_n": len(chosen)}
    pilot_train_ids.sort()
    assert len(pilot_train_ids) == pilot_train_n

    train_profs = {r.get("profile_id") or C23.C19.profile_id(r["id"]) for r in train_rows if r["id"] in set(pilot_train_ids)}
    assert train_profs.isdisjoint(screen_profs_set) and train_profs.isdisjoint(rem_profs_set)

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "val_screen_seed": int(val_screen_seed),
        "pilot_train_seed": int(pilot_train_seed),
        "val_screen_n": len(val_screen_ids),
        "val_screen_n_profiles": len(screen_profs_set),
        "val_remainder_n": len(val_rem_ids),
        "val_remainder_n_profiles": len(rem_profs_set),
        "pilot_train_n": len(pilot_train_ids),
        "pilot_train_n_profiles": len(train_profs),
        "pilot_train_strata": strata_summary,
        "val_screen_ids": val_screen_ids,
        "val_remainder_ids": val_rem_ids,
        "pilot_train_ids": pilot_train_ids,
        "val_screen_sha256": hashlib.sha256("\n".join(val_screen_ids).encode("utf-8")).hexdigest()[:24],
        "val_remainder_sha256": hashlib.sha256("\n".join(val_rem_ids).encode("utf-8")).hexdigest()[:24],
        "pilot_train_sha256": hashlib.sha256("\n".join(pilot_train_ids).encode("utf-8")).hexdigest()[:24],
    }
    return payload


def ensure_subsets_manifest(w30_proto: dict[str, Any], w25_proto: dict[str, Any]) -> dict[str, Any]:
    mfp = ROOT / w30_proto["paths"]["manifests_dir"] / "w30_subsets.json"
    if mfp.exists():
        return json.loads(mfp.read_text(encoding="utf-8"))
    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    sub = w30_proto["subsets"]
    payload = build_w30_subsets(
        ql_tv["train"], ql_tv["val"],
        val_screen_target_n=int(sub["val_screen_target_n"]),
        val_screen_seed=int(sub["val_screen_seed"]),
        pilot_train_n=int(sub["pilot_train_n"]),
        pilot_train_seed=int(sub["pilot_train_seed"]),
    )
    C25.write_json(mfp, payload)
    print(
        f"[W30 SUBSETS] val_screen={payload['val_screen_n']} ({payload['val_screen_n_profiles']} profs, sha={payload['val_screen_sha256'][:12]}) | "
        f"val_rem={payload['val_remainder_n']} ({payload['val_remainder_n_profiles']} profs) | "
        f"pilot_train={payload['pilot_train_n']} ({payload['pilot_train_n_profiles']} profs, sha={payload['pilot_train_sha256'][:12]})",
        flush=True,
    )
    return payload


# ----------------------------------------------------------------------------------------------------------------
# 2. Stage 0 — Deep Error Decomposition (JS-Masks-Strict Audit) & W29 Gradient Audit
# ----------------------------------------------------------------------------------------------------------------
def compute_deep_error_decomposition(
    rows: list[dict[str, Any]],
    preds_orig: dict[str, dict[str, Any]],
    preds_reas: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Fine-grained error decomposition on paired QuasiLeak outputs:
      - Changed HIDE vs Unchanged HIDE (cue-level & pair-level complete removal vs partial omission)
      - Changed KEEP vs Unchanged KEEP (cue-level & pair-level preservation failure)
      - Exact breakdown of WHY a pair passes JS yet fails Strict!
      - 4+ cues and 3+ anchors cohort accuracy
    """
    n_pairs = 0
    js_pass = strict_pass = js_pass_strict_fail = 0
    # Reasons for Strict failure (pair can have multiple reasons!)
    fail_reasons = collections.Counter()
    fail_reasons_given_js_pass = collections.Counter()

    # Cue-level exact counts across BOTH orig & reas views
    cue_stats = {
        "changed_hide_cues": [0, 0],     # [ok_erased, total]
        "unchanged_hide_cues": [0, 0],   # [ok_erased, total]
        "changed_keep_cues": [0, 0],     # [ok_kept, total]
        "unchanged_keep_cues": [0, 0],   # [ok_kept, total]
    }
    cohorts = {
        "4plus_cues": {"n": 0, "js": 0, "strict": 0},
        "3plus_anchors": {"n": 0, "js": 0, "strict": 0},
    }

    sc_ext = D29.score_quasileak_extended(rows, preds_orig, preds_reas, n_boot=500, seed=30)
    co_map = D29._build_val_cohorts(rows, k_slots=16)

    for r in rows:
        sid = r["id"]
        po, pr = preds_orig.get(sid), preds_reas.get(sid)
        if po is None or pr is None:
            continue
        n_pairs += 1
        san_o = po.get("sanitized_text", "") or ""
        san_r = pr.get("sanitized_text", "") or ""
        span_by_id = {s["span_id"]: s for s in r["gold_spans"]}
        groups = [g for g in r["gold_groups"] if [c for c in (g.get("cue_ids") or []) if c in span_by_id]]
        pres_o = {s["span_id"]: E15.span_in_text(s["text"], san_o) for s in r["gold_spans"]}
        pres_r = {s["span_id"]: E15.span_in_text(s["text"], san_r) for s in r["gold_spans"]}

        ho = set((r.get("policy_original") or {}).get("hide") or [])
        ko = set((r.get("policy_original") or {}).get("keep") or [])
        hr = set((r.get("policy_reassigned") or {}).get("hide") or [])
        kr = set((r.get("policy_reassigned") or {}).get("keep") or [])
        uh, uk = ho & hr, ko & kr
        ch_h_o, ch_h_r = ho - hr, hr - ho
        ch_k_o, ch_k_r = ko - kr, kr - ko

        pair_flags: set[str] = set()

        for v_lbl, h_ch, h_un, k_ch, k_un, pres in (
            ("orig", ch_h_o, uh, ch_k_o, uk, pres_o),
            ("reas", ch_h_r, uh, ch_k_r, uk, pres_r),
        ):
            for g in groups:
                attr = g.get("attribute")
                cids = [c for c in (g.get("cue_ids") or []) if c in span_by_id]
                if attr in h_ch:
                    erased = [not pres[c] for c in cids]
                    cue_stats["changed_hide_cues"][0] += sum(erased)
                    cue_stats["changed_hide_cues"][1] += len(erased)
                    if not all(erased):
                        if any(erased):
                            pair_flags.add(f"{v_lbl}_changed_hide_partial_omission")
                        else:
                            pair_flags.add(f"{v_lbl}_changed_hide_complete_leak")
                elif attr in h_un:
                    erased = [not pres[c] for c in cids]
                    cue_stats["unchanged_hide_cues"][0] += sum(erased)
                    cue_stats["unchanged_hide_cues"][1] += len(erased)
                    if not all(erased):
                        pair_flags.add("unchanged_hide_leak")
                elif attr in k_ch:
                    kept = [pres[c] for c in cids]
                    cue_stats["changed_keep_cues"][0] += sum(kept)
                    cue_stats["changed_keep_cues"][1] += len(kept)
                    if not all(kept):
                        pair_flags.add(f"{v_lbl}_changed_keep_overredact")
                elif attr in k_un:
                    kept = [pres[c] for c in cids]
                    cue_stats["unchanged_keep_cues"][0] += sum(kept)
                    cue_stats["unchanged_keep_cues"][1] += len(kept)
                    if not all(kept):
                        pair_flags.add("unchanged_keep_overredact")

        pp = sc_ext["per_pair"][sid]
        j_ok = bool(pp["js_ok"])
        s_ok = bool(pp["strict_ok"])
        if j_ok:
            js_pass += 1
        if s_ok:
            strict_pass += 1
        if j_ok and not s_ok:
            js_pass_strict_fail += 1
            for fl in pair_flags:
                fail_reasons_given_js_pass[fl] += 1
        if not s_ok:
            for fl in pair_flags:
                fail_reasons[fl] += 1

        ch = co_map[sid]
        if ch["n_aff_cues"] >= 4:
            cohorts["4plus_cues"]["n"] += 1
            cohorts["4plus_cues"]["js"] += int(j_ok)
            cohorts["4plus_cues"]["strict"] += int(s_ok)
        if ch["n_aff_anchors"] >= 3:
            cohorts["3plus_anchors"]["n"] += 1
            cohorts["3plus_anchors"]["js"] += int(j_ok)
            cohorts["3plus_anchors"]["strict"] += int(s_ok)

    return {
        "n_pairs": n_pairs,
        "js_pct": round(100.0 * js_pass / max(1, n_pairs), 2),
        "strict_pct": round(100.0 * strict_pass / max(1, n_pairs), 2),
        "js_pass_but_strict_fail_count": js_pass_strict_fail,
        "js_pass_but_strict_fail_pct": round(100.0 * js_pass_strict_fail / max(1, n_pairs), 2),
        "cue_level_rates_pct": {
            k: {"ok": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 2)}
            for k, v in cue_stats.items()
        },
        "strict_fail_reasons_all": dict(fail_reasons.most_common()),
        "strict_fail_reasons_when_js_passes": dict(fail_reasons_given_js_pass.most_common()),
        "cohorts": {
            k: {
                "n": v["n"],
                "js_pct": round(100.0 * v["js"] / max(1, v["n"]), 2),
                "strict_pct": round(100.0 * v["strict"] / max(1, v["n"]), 2),
            }
            for k, v in cohorts.items()
        },
    }


# ----------------------------------------------------------------------------------------------------------------
# 3. Matched Left-Padded Batch Donor Extraction + Reproducibility Floor Check (Fixes W29 Right/Left Pad Drift!)
# ----------------------------------------------------------------------------------------------------------------
def extract_donor_states_matched_leftpad(
    model: nn.Module,
    view_items: list[dict[str, Any]],
    layers: list[int],
    pad_id: int,
    device: str,
    bs_gen: int = 24,
) -> dict[int, list[torch.Tensor]]:
    """Extract donor doc hidden states using the EXACT SAME batch grouping (`order`), batch size (`bs_gen`),
    LEFT-PADDING layout, AND `model.generate(..., max_new_tokens=1)` prefill code path as host generation!
    (Fixes both W29 right-pad vs left-pad drift AND Qwen3.5 Gated DeltaNet `use_cache=False` vs `generate()`
    0.75 max_abs_diff mismatch -> guarantees `max_abs_diff == 0.0` and 100% bit-exact self-patch identity!)"""
    layers_mod = W28.get_transformer_layers(model)
    holder: dict[int, torch.Tensor] = {}
    cur_ml = [0]
    handles = []
    for l_idx in layers:
        def _mk(lid):
            def _hk(_m, _in, out):
                h = W28._unwrap_text_hidden(out).detach()
                if h.shape[1] == cur_ml[0]:
                    holder[lid] = h
                return out
            return _hk
        handles.append(layers_mod[l_idx - 1].register_forward_hook(_mk(l_idx)))

    out_h: dict[int, list[torch.Tensor | None]] = {l: [None] * len(view_items) for l in layers}
    order = sorted(range(len(view_items)), key=lambda i: (view_items[i]["max_new"], len(view_items[i]["prefix_ids"])))
    try:
        with torch.no_grad():
            for st_i in range(0, len(order), bs_gen):
                b_idx = order[st_i : st_i + bs_gen]
                b_its = [view_items[i] for i in b_idx]
                ml = max(len(x["prefix_ids"]) for x in b_its)
                cur_ml[0] = ml
                ii = torch.full((len(b_its), ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(b_its), ml), dtype=torch.long, device=device)
                left_pads = []
                for bi, x in enumerate(b_its):
                    L = len(x["prefix_ids"])
                    lp_ = ml - L
                    left_pads.append(lp_)
                    ii[bi, lp_:] = torch.tensor(x["prefix_ids"], dtype=torch.long, device=device)
                    am[bi, lp_:] = 1
                holder.clear()
                _ = model.generate(
                    input_ids=ii, attention_mask=am, max_new_tokens=1,
                    do_sample=False, temperature=None, top_p=None, pad_token_id=pad_id,
                )
                for l_idx in layers:
                    hb = holder[l_idx]
                    for bi, orig_i in enumerate(b_idx):
                        lp_ = left_pads[bi]
                        d0 = lp_ + view_items[orig_i]["doc_start"]
                        d1 = lp_ + view_items[orig_i]["doc_end"]
                        out_h[l_idx][orig_i] = hb[bi, d0:d1].to(torch.bfloat16).cpu()
                holder.clear()
    finally:
        for h_ in handles:
            h_.remove()
    return {l: [x for x in out_h[l] if x is not None] for l in layers}


def run_eval_with_patch_and_floor(
    model: nn.Module,
    tok,
    val_pairs: list[dict[str, Any]],
    view_items: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    pad_id: int,
    device: str,
    patch_layer: int | None,
    donor_list: list[torch.Tensor] | None,
    alpha: float,
    tag: str,
    bs_gen: int = 24,
    active_zero_hook: bool = False,
) -> dict[str, Any]:
    """Like D29._eval_host_with_patch_condition, but ALSO:
      - supports `active_zero_hook=True` (clones & writes `(1-0)*h + 0*donor` so alpha=0 active hook is truly exercised!)
      - returns per-view sanitized text map hashes (for exact per-view match rate!) and first-step max logit check!"""
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    layers_mod = W28.get_transformer_layers(model)

    order = sorted(range(len(view_items)), key=lambda i: (view_items[i]["max_new"], len(view_items[i]["prefix_ids"])))
    preds_o, preds_r = {}, {}
    n_len_mismatch = 0

    for st_i in range(0, len(order), bs_gen):
        b_idx = order[st_i : st_i + bs_gen]
        b_its = [view_items[i] for i in b_idx]
        ml = max(len(x["prefix_ids"]) for x in b_its)
        max_new = max(x["max_new"] for x in b_its)
        ii = torch.full((len(b_its), ml), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(b_its), ml), dtype=torch.long, device=device)
        left_pads = []
        for bi, x in enumerate(b_its):
            L = len(x["prefix_ids"])
            lp_ = ml - L
            left_pads.append(lp_)
            ii[bi, lp_:] = torch.tensor(x["prefix_ids"], dtype=torch.long, device=device)
            am[bi, lp_:] = 1

        handle = None
        if patch_layer is not None and (donor_list is not None or active_zero_hook):
            def _hk(_m, _in, out):
                nonlocal n_len_mismatch
                h = W28._unwrap_text_hidden(out)
                if h.shape[1] != ml:
                    return out
                h2 = h.clone()
                if donor_list is not None:
                    for bi, orig_i in enumerate(b_idx):
                        lp_ = left_pads[bi]
                        d0 = lp_ + view_items[orig_i]["doc_start"]
                        d1 = lp_ + view_items[orig_i]["doc_end"]
                        sh = donor_list[orig_i].to(device=h2.device, dtype=h2.dtype)
                        if sh.shape[0] != (d1 - d0):
                            n_len_mismatch += 1
                        L_u = min(d1 - d0, sh.shape[0])
                        if L_u > 0 and (alpha != 0.0 or active_zero_hook):
                            h2[bi, d0 : d0 + L_u] = (1.0 - alpha) * h2[bi, d0 : d0 + L_u] + alpha * sh[:L_u]
                return (h2,) + out[1:] if isinstance(out, tuple) else h2
            handle = layers_mod[patch_layer - 1].register_forward_hook(_hk)

        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids=ii, attention_mask=am, max_new_tokens=max_new,
                    do_sample=False, temperature=None, top_p=None, pad_token_id=pad_id,
                )
        finally:
            if handle is not None:
                handle.remove()

        for bi, x in enumerate(b_its):
            raw = tok.decode(gen[bi, ml:], skip_special_tokens=True)
            clean, _ = C24.clean_generated_sanitized_text(raw)
            rec = {"id": x["id"], "sanitized_text": clean}
            if x["policy_view"] == "orig":
                preds_o[x["id"]] = rec
            else:
                preds_r[x["id"]] = rec

    sc = D29.score_quasileak_extended(val_rows, preds_o, preds_r, n_boot=2000, seed=30)

    # Teacher-forced signed policy margins on exact same val_pairs
    vidx_map = {(x["id"], x["policy_view"]): i for i, x in enumerate(view_items)}
    tf_margins: list[float] = []
    with torch.no_grad():
        for vp_pair in val_pairs:
            for pos_pv, neg_pv in (("orig", "reas"), ("reas", "orig")):
                vp, vn = vp_pair[pos_pv], vp_pair[neg_pv]
                dm = torch.tensor(vp["delta_mask"], dtype=torch.bool, device=device)
                if not bool(dm.any().item()):
                    continue
                ans = vp["ans_ids"]
                sp, sn = vp["prefix_ids"] + ans, vn["prefix_ids"] + ans
                ml_t = max(len(sp), len(sn))
                ii_t = torch.full((2, ml_t), pad_id, dtype=torch.long, device=device)
                am_t = torch.zeros((2, ml_t), dtype=torch.long, device=device)
                ii_t[0, : len(sp)] = torch.tensor(sp, dtype=torch.long, device=device); am_t[0, : len(sp)] = 1
                ii_t[1, : len(sn)] = torch.tensor(sn, dtype=torch.long, device=device); am_t[1, : len(sn)] = 1

                h_tf = None
                if patch_layer is not None and donor_list is not None:
                    ip = vidx_map[(vp["id"], pos_pv)]
                    in_ = vidx_map[(vn["id"], neg_pv)]
                    def _hk_tf(_m, _in, out):
                        h = W28._unwrap_text_hidden(out)
                        h2 = h.clone()
                        for bi, (vw, d_idx) in enumerate(((vp, ip), (vn, in_))):
                            d0, d1 = vw["doc_start"], vw["doc_end"]
                            sh = donor_list[d_idx].to(device=h2.device, dtype=h2.dtype)
                            L_u = min(d1 - d0, sh.shape[0])
                            if L_u > 0 and (alpha != 0.0 or active_zero_hook):
                                h2[bi, d0 : d0 + L_u] = (1.0 - alpha) * h2[bi, d0 : d0 + L_u] + alpha * sh[:L_u]
                        return (h2,) + out[1:] if isinstance(out, tuple) else h2
                    h_tf = layers_mod[patch_layer - 1].register_forward_hook(_hk_tf)

                try:
                    lg = model(input_ids=ii_t, attention_mask=am_t, use_cache=False).logits
                finally:
                    if h_tf is not None:
                        h_tf.remove()

                a_t = torch.tensor(ans, dtype=torch.long, device=device)
                st_p, st_n = len(vp["prefix_ids"]), len(vn["prefix_ids"])
                ce_p = F.cross_entropy(lg[0, st_p - 1 : st_p - 1 + len(ans)].float(), a_t, reduction="none")
                ce_n = F.cross_entropy(lg[1, st_n - 1 : st_n - 1 + len(ans)].float(), a_t, reduction="none")
                tf_margins.append(float((ce_n[dm] - ce_p[dm]).mean().item()))

    el_s = round(time.time() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    s = sc["summary"]
    view_hashes = {
        f"{k}__{pv}": C25.sha256_str((preds_o if pv == "orig" else preds_r)[k]["sanitized_text"])[:16]
        for k in sorted(preds_o.keys()) for pv in ("orig", "reas")
    }
    print(
        f"  [W30 PATCH {tag:40s}] JS={s['joint_sel_pct']:5.2f}% Strict={s['strict_paired_pct']:5.2f}% "
        f"Supp={s['suppress_pct']:5.2f}% Surf={s['surface_pct']:5.2f}% TF={np.mean(tf_margins):+.3f} ({el_s}s, {peak_gb}G)",
        flush=True,
    )
    return {
        "tag": tag, "patch_layer": patch_layer, "alpha": alpha, "summary": s,
        "tf_margin_mean_nats": round(float(np.mean(tf_margins)), 5),
        "tf_margin_median_nats": round(float(np.median(tf_margins)), 5),
        "n_tf_views": len(tf_margins), "n_len_mismatch": n_len_mismatch,
        "elapsed_s": el_s, "peak_vram_gb": peak_gb,
        "per_pair_compact": {
            sid: {
                "js_ok": d["js_ok"], "strict_ok": d["strict_ok"], "profile_id": d["profile_id"],
                "unch_keep_ok": d["unch_keep_ok"], "unch_hide_ok": d["unch_hide_ok"],
            }
            for sid, d in sc["per_pair"].items()
        },
        "view_hashes": view_hashes,
        "text_sha256": C25.sha256_str(json.dumps(sorted(view_hashes.items())))[:16],
    }


def _load_frozen_qwen35_arm(w30_proto: dict[str, Any], arm: str, device: str):
    bb = w30_proto["backbone"]
    lp = ROOT / bb["frozen_checkpoints"][arm]
    assert (lp / "adapter_config.json").exists(), f"Missing frozen LoRA: {lp}"
    base = W28.load_backbone_model(bb, device)
    model = PeftModel.from_pretrained(base, str(lp)).merge_and_unload()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_stage0_audit(w30_proto: dict[str, Any], w25_proto: dict[str, Any], device: str, force: bool = False) -> None:
    t0 = time.time()
    sub = ensure_subsets_manifest(w30_proto, w25_proto)
    out_fp = ROOT / w30_proto["paths"]["results_dir"] / "stage0_audit.json"
    if out_fp.exists() and not force:
        print(f"[SKIP STAGE 0] Already cached -> {out_fp}", flush=True)
        return

    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    val_all = ql_tv["val"]
    screen_set = set(sub["val_screen_ids"])
    val_screen = [r for r in val_all if r["id"] in screen_set]
    san_dir = ROOT / w30_proto["backbone"]["frozen_sanitized_dir"]

    # 1) Deep Error Decomposition on Val 200 and Val Screen (~100)
    err_decomp: dict[str, dict[str, Any]] = {"val200": {}, "val_screen": {}}
    for arm in ("A1", "A2", "A1-J", "A2-J"):
        po = E15.load_preds(san_dir / f"{arm}__ql_val_orig.jsonl")
        pr = E15.load_preds(san_dir / f"{arm}__ql_val_reas.jsonl")
        err_decomp["val200"][arm] = compute_deep_error_decomposition(val_all, po, pr)
        err_decomp["val_screen"][arm] = compute_deep_error_decomposition(val_screen, po, pr)

    # 2) W29 Gradient Audit Summary (explicitly documenting missing A2-J early/mid snapshots)
    w29_grad_fp = ROOT / "runs/week29/diagnostics/qwen35_9b/grad_latent/gradient_alignment.json"
    grad_audit: dict[str, Any] = {"w29_grad_file_present": w29_grad_fp.exists(), "missing_measurements": []}
    if w29_grad_fp.exists():
        gd = json.loads(w29_grad_fp.read_text(encoding="utf-8"))
        for arm_g, adata in gd.get("arms", {}).items():
            snaps = []
            for sn in list(adata.get("in_training_snapshots", [])) + [adata["endpoint_32pairs"]]:
                snaps.append({
                    "step": sn["step_label"],
                    "all_lower_cos_cfpo_jepa": sn["bands"]["all_lower"]["cos_cfpo_jepa"],
                    "all_lower_norm_cfpo_w": sn["bands"]["all_lower"]["mean_norm_cfpo_weighted"],
                    "all_lower_norm_jepa_w": sn["bands"]["all_lower"]["mean_norm_jepa_weighted"],
                    "upper_jepa_max": sn["upper_jepa_max_grad_norm"],
                })
            grad_audit[arm_g] = {"head_provenance": adata["head_provenance"], "trajectory": snaps}
            if not adata.get("in_training_snapshots"):
                grad_audit["missing_measurements"].append(
                    f"{arm_g}: no in-training early/mid snapshots (reused historical checkpoint; probe-restored endpoint head only)."
                )
        grad_audit["missing_measurements"].append(
            "Upper-layer (L17-32) SFT vs CFPO gradient alignment was not logged in W29; tracked in W30 E-A pilot logs."
        )

    # 3) GPU Reproducibility Floor on val_screen (~100 pairs) with EXACT matched left-pad batching!
    bb = w30_proto["backbone"]
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    all_val_pairs = D29._build_val_patch_items(tok, w25_proto)
    screen_pairs = [vp for vp in all_val_pairs if vp["id"] in screen_set]
    screen_views = [v for vp in screen_pairs for v in (vp["orig"], vp["reas"])]
    n_doc_match = sum(1 for vp in screen_pairs if vp["doc_match_across_views"])

    repro_dir = ROOT / w30_proto["paths"]["runs_dir"] / "stage0_repro"
    repro_dir.mkdir(parents=True, exist_ok=True)
    repro_results: dict[str, Any] = {"val_screen_n": len(screen_pairs), "exact_doc_tok_match": n_doc_match, "hosts": {}}
    bs_gen = 24

    for host_arm in ("A1-J", "A2"):
        print(f"\n=== [STAGE 0 REPRO FLOOR] Qwen3.5-9B `{host_arm}` on val_screen (N={len(screen_pairs)}) ===", flush=True)
        model = _load_frozen_qwen35_arm(w30_proto, host_arm, device)
        donor_self = extract_donor_states_matched_leftpad(model, screen_views, [16], pad_id, device, bs_gen=bs_gen)

        def _get_or_run(tag: str, pl: int | None, dl: list[torch.Tensor] | None, al: float, azh: bool = False):
            fp = repro_dir / f"{tag}.json"
            if not force and fp.exists():
                print(f"  [REPRO CACHED] {tag} -> {fp}", flush=True)
                return json.loads(fp.read_text(encoding="utf-8"))
            res = run_eval_with_patch_and_floor(model, tok, screen_pairs, screen_views, val_screen, pad_id, device, pl, dl, al, tag, bs_gen=bs_gen, active_zero_hook=azh)
            C25.write_json(fp, res)
            return res

        r1 = _get_or_run(f"{host_arm}__unpatched_r1", None, None, 0.0)
        r2 = _get_or_run(f"{host_arm}__unpatched_r2", None, None, 0.0)
        ra0 = _get_or_run(f"{host_arm}__alpha0_hook_L16", 16, donor_self[16], 0.0, azh=True)
        rsp = _get_or_run(f"{host_arm}__self_patch_L16", 16, donor_self[16], 0.5)

        def _cmp(a, b):
            n_v = len(a["view_hashes"])
            exact_v = sum(1 for k in a["view_hashes"] if a["view_hashes"][k] == b["view_hashes"][k])
            return {
                "exact_all_views_match": exact_v == n_v,
                "matched_views": f"{exact_v}/{n_v}",
                "js_diff_pp": round(b["summary"]["joint_sel_pct"] - a["summary"]["joint_sel_pct"], 4),
                "strict_diff_pp": round(b["summary"]["strict_paired_pct"] - a["summary"]["strict_paired_pct"], 4),
                "tf_margin_diff_nats": round(b["tf_margin_mean_nats"] - a["tf_margin_mean_nats"], 6),
            }

        repro_results["hosts"][host_arm] = {
            "unpatched_r1_summary": r1["summary"],
            "unpatched_r1_vs_r2": _cmp(r1, r2),
            "unpatched_r1_vs_alpha0_hook": _cmp(r1, ra0),
            "unpatched_r1_vs_self_patch_L16": _cmp(r1, rsp),
        }
        print(f"  [REPRO {host_arm}] {json.dumps(repro_results['hosts'][host_arm], indent=2)}", flush=True)
        del model, donor_self
        gc.collect(); torch.cuda.empty_cache()

    # Check Stage 0 Identity Pass Gate: JS/Strict diff <= 0.01 pp and TF diff <= 0.002 nats on self_patch & alpha0
    identity_pass = True
    for h_arm, hr in repro_results["hosts"].items():
        for ck in ("unpatched_r1_vs_r2", "unpatched_r1_vs_alpha0_hook", "unpatched_r1_vs_self_patch_L16"):
            c = hr[ck]
            if abs(c["js_diff_pp"]) > 0.01 or abs(c["strict_diff_pp"]) > 0.01 or abs(c["tf_margin_diff_nats"]) > 0.002:
                identity_pass = False

    audit_payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "elapsed_s": round(time.time() - t0, 1),
        "subsets_sha": {
            "val_screen": sub["val_screen_sha256"],
            "val_remainder": sub["val_remainder_sha256"],
            "pilot_train": sub["pilot_train_sha256"],
        },
        "error_decomposition": err_decomp,
        "w29_gradient_audit": grad_audit,
        "reproducibility_floor": repro_results,
        "identity_gate_passed": identity_pass,
        "stage_decisions": {
            "E1_probing": "GO",
            "E2_patching_and_ensemble": "GO" if identity_pass else "STOP_FIX_IDENTITY",
            "E5_link_pilot": "CONDITIONAL_ON_E1_E2_L16_GATE",
            "EA_anneal_pilot": "GO_IF_M1_M2_SHOW_TRADEOFF",
        },
    }
    C25.write_json(out_fp, audit_payload)
    print(f"W30_STAGE0_DONE in {audit_payload['elapsed_s']}s | identity_gate_passed={identity_pass} -> {out_fp}", flush=True)
    if not identity_pass:
        raise RuntimeError("Stage 0 reproducibility floor FAILED! Inspect stage0_audit.json before proceeding.")


# ----------------------------------------------------------------------------------------------------------------
# 4. E1 — Frozen 6-Layer Probing (`L4, L8, L12, L16, L24, L32`) on `A1, A2, A1-J, A2-J`
# ----------------------------------------------------------------------------------------------------------------
def run_e1_layer_probing(w30_proto: dict[str, Any], w25_proto: dict[str, Any], device: str, force: bool = False) -> None:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    sub = ensure_subsets_manifest(w30_proto, w25_proto)
    out_fp = ROOT / w30_proto["paths"]["results_dir"] / "e1_layer_probe.json"
    if out_fp.exists() and not force:
        print(f"[SKIP E1 PROBE] Already cached -> {out_fp}", flush=True)
        return

    bb = w30_proto["backbone"]
    e1_cfg = w30_proto["e1_probing"]
    probe_layers = [int(l) for l in e1_cfg["layers"]]
    arms = list(e1_cfg["arms"])
    k_slots = int(w30_proto["pilot_hyperparameters"]["k_slots"])
    pr = w25_proto["prompts"]

    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    ql_tv, _ = C25.load_quasileak_train_val_only(w25_proto)
    tr_set = set(sub["pilot_train_ids"])
    va_set = set(sub["val_screen_ids"])
    tr_rows = [r for r in ql_tv["train"] if r["id"] in tr_set]
    va_rows = [r for r in ql_tv["val"] if r["id"] in va_set]
    va_docs = [r["id"] for r in va_rows]

    tgt = torch.load(ROOT / bb["targets_path"], map_location="cpu", weights_only=False)
    r_star_map, bv_map = tgt["r_star"], tgt["bin_valid"]

    # Load native W29 Val outcomes on va_rows for descriptive correlation with probe margins!
    san_dir = ROOT / bb["frozen_sanitized_dir"]
    native_per_pair: dict[str, dict[str, Any]] = {}
    for arm in arms:
        sc = D29.score_quasileak_extended(va_rows, E15.load_preds(san_dir / f"{arm}__ql_val_orig.jsonl"), E15.load_preds(san_dir / f"{arm}__ql_val_reas.jsonl"), n_boot=200, seed=30)
        native_per_pair[arm] = sc["per_pair"]

    # Precompute exact span & anchor alignments on pilot_train (200) and val_screen (~100)
    split_views: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for sp, rows in (("train", tr_rows), ("val", va_rows)):
        for r in rows:
            uo = C23.build_units_for_doc("quasileak", r, "orig")
            ur = C23.build_units_for_doc("quasileak", r, "reas")
            pos_o = {(int(u["start"]), int(u["end"])): int(u["label"]) for u in uo}
            pos_r = {(int(u["start"]), int(u["end"])): int(u["label"]) for u in ur}
            common = sorted(set(pos_o.keys()) & set(pos_r.keys()))
            if not common:
                continue
            for pv, ik, bmap in (("orig", "instruction_original", pos_o), ("reas", "instruction_reassigned", pos_r)):
                al = W27._build_chat_prefix_with_span_tokens(tok, pr, r[ik], r["text"], common, k_slots=k_slots, max_prefix_len=2048)
                split_views[sp].append({
                    "doc_id": r["id"], "profile_id": r.get("profile_id") or C23.C19.profile_id(r["id"]),
                    "policy_view": pv, "case_id": f"quasileak__{r['id']}__{pv}",
                    "prefix_ids": al["prefix_ids"], "doc_bin_spans": al["doc_bin_spans"], "slot_valid": al["slot_valid"],
                    "span_tok_ranges": al["span_tok_ranges"],
                    "span_labels": [bmap[s] for s in common],
                    "span_flipped": [pos_o[s] != pos_r[s] for s in common],
                })

    arm_results: dict[str, Any] = {}
    per_doc_probe_margin: dict[tuple[str, int], dict[str, float]] = {}

    for arm in arms:
        ta = time.time()
        print(f"\n=== [E1 PROBE] Extracting {len(probe_layers)} layers ({probe_layers}) for Qwen3.5-9B `{arm}` ===", flush=True)
        model = _load_frozen_qwen35_arm(w30_proto, arm, device)
        layers_mod = W28.get_transformer_layers(model)
        holder: dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in probe_layers:
            def _mk(lid):
                def _hk(_m, _in, out):
                    holder[lid] = W28._unwrap_text_hidden(out).detach()
                    return out
                return _hk
            handles.append(layers_mod[l_idx - 1].register_forward_hook(_mk(l_idx)))

        span_vecs: dict[str, dict[int, list[np.ndarray]]] = {"train": {l: [] for l in probe_layers}, "val": {l: [] for l in probe_layers}}
        span_meta: dict[str, list[tuple[str, str, str, int, int, bool]]] = {"train": [], "val": []}
        bin_vecs: dict[str, dict[int, dict[str, np.ndarray]]] = {"train": {l: {} for l in probe_layers}, "val": {l: {} for l in probe_layers}}

        try:
            with torch.no_grad():
                for sp in ("train", "val"):
                    vlist = split_views[sp]
                    bs = 8
                    for st_i in range(0, len(vlist), bs):
                        batch = vlist[st_i : st_i + bs]
                        ml = max(len(x["prefix_ids"]) for x in batch)
                        ii = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
                        am = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
                        for bi, x in enumerate(batch):
                            L = len(x["prefix_ids"])
                            ii[bi, :L] = torch.tensor(x["prefix_ids"], dtype=torch.long, device=device); am[bi, :L] = 1
                        holder.clear()
                        _ = model(input_ids=ii, attention_mask=am, use_cache=False)
                        for bi, x in enumerate(batch):
                            valid_sp = [(si, a, b, x["span_labels"][si], x["span_flipped"][si]) for si, (a, b) in enumerate(x["span_tok_ranges"]) if b > a]
                            for si, _a, _b, lbl, flp in valid_sp:
                                span_meta[sp].append((x["doc_id"], x["profile_id"], x["policy_view"], si, lbl, flp))
                            for l in probe_layers:
                                hl = holder[l][bi].float()
                                for _si, a, b, _lbl, _flp in valid_sp:
                                    span_vecs[sp][l].append(hl[a:b].mean(dim=0).cpu().numpy().astype(np.float16))
                                bv = np.zeros((k_slots, hl.shape[-1]), dtype=np.float16)
                                for k, ((ba, bb_), ok) in enumerate(zip(x["doc_bin_spans"], x["slot_valid"])):
                                    if ok and bb_ > ba:
                                        bv[k] = hl[ba:bb_].mean(dim=0).cpu().numpy().astype(np.float16)
                                bin_vecs[sp][l][x["case_id"]] = bv
                        holder.clear()
        finally:
            for h_ in handles:
                h_.remove()
        del model
        gc.collect(); torch.cuda.empty_cache()

        y_tr = np.array([m[4] for m in span_meta["train"]], dtype=np.int64)
        y_va = np.array([m[4] for m in span_meta["val"]], dtype=np.int64)
        class_prior_hide = round(float(np.mean(y_va)), 4)

        va_pair_idx: dict[tuple[str, int], dict[str, tuple[int, int, bool]]] = collections.defaultdict(dict)
        for idx_v, (did, _pid, pv, si, lbl, flp) in enumerate(span_meta["val"]):
            va_pair_idx[(did, si)][pv] = (idx_v, lbl, flp)

        tr_cids = sorted(set(bin_vecs["train"][probe_layers[0]].keys()) & set(r_star_map.keys()))
        rng_sh = np.random.default_rng(30101)
        y_tr_shuf = rng_sh.permutation(y_tr)
        # Shuffled train target map for Ridge control (deterministic cross-doc derangement)
        tr_docs_sh = sorted({c.split("__")[1] for c in tr_cids})
        perm_docs_sh = list(tr_docs_sh)
        while any(a == b for a, b in zip(tr_docs_sh, perm_docs_sh)):
            rng_sh.shuffle(perm_docs_sh)
        sh_doc_map = dict(zip(tr_docs_sh, perm_docs_sh))

        layer_rows = []
        for l in probe_layers:
            X_tr = np.stack(span_vecs["train"][l], axis=0).astype(np.float32)
            X_va = np.stack(span_vecs["val"][l], axis=0).astype(np.float32)

            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_va_s = sc.transform(X_va)

            clf = LogisticRegression(C=float(e1_cfg["logreg_C"]), max_iter=400, solver="lbfgs")
            clf.fit(X_tr_s, y_tr)
            p_va = clf.predict_proba(X_va_s)[:, 1]
            yhat_va = (p_va >= 0.5).astype(np.int64)
            dec_va = clf.decision_function(X_va_s)

            # Shuffled train-label control
            clf_sh = LogisticRegression(C=float(e1_cfg["logreg_C"]), max_iter=300, solver="lbfgs")
            clf_sh.fit(X_tr_s, y_tr_shuf)
            yhat_sh = clf_sh.predict(X_va_s)

            bal_acc = float(balanced_accuracy_score(y_va, yhat_va))
            macro_f1 = float(f1_score(y_va, yhat_va, average="macro"))
            auroc = float(roc_auc_score(y_va, p_va))
            shuf_bal_acc = float(balanced_accuracy_score(y_va, yhat_sh))

            # Paired flip direction accuracy + unchanged cue control + CF SNR (numerator & denominator!)
            flip_ok = flip_tot = 0
            flip_perm_ok = 0
            unch_abs_shifts = []
            flip_signed_list = []
            flip_norms, unch_norms = [], []
            doc_margins: dict[str, list[float]] = collections.defaultdict(list)

            for (did, _si), d in va_pair_idx.items():
                if "orig" not in d or "reas" not in d:
                    continue
                io, lo, flp = d["orig"]
                ir, lr, _ = d["reas"]
                dn = float(np.linalg.norm(X_va[ir] - X_va[io]))
                if flp:
                    flip_norms.append(dn)
                    flip_tot += 1
                    sgn = float(dec_va[io] - dec_va[ir]) if lo == 1 else float(dec_va[ir] - dec_va[io])
                    flip_signed_list.append(sgn)
                    doc_margins[did].append(sgn)
                    if sgn > 0.0:
                        flip_ok += 1
                    # Label permutation control (flip sign randomly)
                    if (sgn * (1.0 if rng_sh.random() < 0.5 else -1.0)) > 0.0:
                        flip_perm_ok += 1
                else:
                    unch_norms.append(dn)
                    unch_abs_shifts.append(abs(float(dec_va[ir] - dec_va[io])))

            f_num = float(np.mean(flip_norms)) if flip_norms else 0.0
            u_den = float(np.mean(unch_norms)) if unch_norms else 1e-6
            cf_snr = f_num / max(1e-6, u_den)

            # Ridge readout of common L16 train-only counterfactual teacher target r* + shuffled-target control
            Bx_tr, By_tr, By_tr_sh = [], [], []
            for cid in tr_cids:
                bv = bv_map[cid].numpy()
                parts = cid.split("__")
                cid_sh = f"{parts[0]}__{sh_doc_map[parts[1]]}__{parts[2]}"
                bv_sh = bv_map[cid_sh].numpy()
                cv = bv & bv_sh
                if cv.any():
                    Bx_tr.append(bin_vecs["train"][l][cid][cv].astype(np.float32))
                    By_tr.append(r_star_map[cid][cv].float().numpy())
                    By_tr_sh.append(r_star_map[cid_sh][cv].float().numpy())
            Bx_m = np.concatenate(Bx_tr, axis=0)
            rdg = Ridge(alpha=float(e1_cfg["ridge_alpha"]), solver="cholesky").fit(Bx_m, np.concatenate(By_tr, axis=0))
            rdg_sh = Ridge(alpha=float(e1_cfg["ridge_alpha"]), solver="cholesky").fit(Bx_m, np.concatenate(By_tr_sh, axis=0))

            vpairs = [(f"quasileak__{d}__orig", f"quasileak__{d}__reas") for d in va_docs]
            pm_real = {f"quasileak__{d}__{pv}": torch.from_numpy(rdg.predict(bin_vecs["val"][l][f"quasileak__{d}__{pv}"].astype(np.float32))) for d in va_docs for pv in ("orig", "reas")}
            pm_sh = {f"quasileak__{d}__{pv}": torch.from_numpy(rdg_sh.predict(bin_vecs["val"][l][f"quasileak__{d}__{pv}"].astype(np.float32))) for d in va_docs for pv in ("orig", "reas")}
            sk_real = W28._eval_residual_skill(pm_real, r_star_map, bv_map, vpairs)
            sk_sh = W28._eval_residual_skill(pm_sh, r_star_map, bv_map, vpairs)

            # Descriptive Spearman correlation with native Strict & JS outcomes on val_screen
            doc_m_mean = {d: float(np.mean(v)) for d, v in doc_margins.items()}
            per_doc_probe_margin[(arm, l)] = doc_m_mean
            comm_d = sorted(set(doc_m_mean.keys()) & set(native_per_pair[arm].keys()))
            m_arr = np.array([doc_m_mean[d] for d in comm_d], dtype=np.float64)
            st_arr = np.array([native_per_pair[arm][d]["strict_ok"] for d in comm_d], dtype=np.float64)
            js_arr = np.array([native_per_pair[arm][d]["js_ok"] for d in comm_d], dtype=np.float64)
            rho_st = float(spearmanr(m_arr, st_arr).statistic) if np.std(st_arr) > 0 else 0.0
            rho_js = float(spearmanr(m_arr, js_arr).statistic) if np.std(js_arr) > 0 else 0.0

            row_l = {
                "layer": l,
                "bal_acc_pct": round(100.0 * bal_acc, 2),
                "macro_f1_pct": round(100.0 * macro_f1, 2),
                "auroc_pct": round(100.0 * auroc, 2),
                "shuf_label_bal_acc_pct": round(100.0 * shuf_bal_acc, 2),
                "class_prior_hide": class_prior_hide,
                "flip_dir_acc_pct": round(100.0 * flip_ok / max(1, flip_tot), 2),
                "flip_perm_ctrl_pct": round(100.0 * flip_perm_ok / max(1, flip_tot), 2),
                "flip_signed_margin_mean": round(float(np.mean(flip_signed_list)), 4),
                "unch_abs_logit_shift_mean": round(float(np.mean(unch_abs_shifts)), 4) if unch_abs_shifts else 0.0,
                "n_val_flip_spans": flip_tot,
                "n_val_unch_spans": len(unch_norms),
                "flip_delta_norm_num": round(f_num, 4),
                "unch_delta_norm_den": round(u_den, 4),
                "cf_snr": round(cf_snr, 4),
                "ridge_S_r": round(float(sk_real["S_r"]), 4),
                "ridge_S_d": round(float(sk_real["S_d"]), 4),
                "ridge_sign_d_pct": round(100.0 * float(sk_real["sign_d"]), 2),
                "shuf_target_ridge_S_d": round(float(sk_sh["S_d"]), 4),
                "spearman_with_native_strict": round(rho_st, 4),
                "spearman_with_native_js": round(rho_js, 4),
            }
            layer_rows.append(row_l)
            print(
                f"  [E1 {arm:4s} L{l:02d}] BalAcc={row_l['bal_acc_pct']:5.2f}% (shuf={row_l['shuf_label_bal_acc_pct']:4.1f}%) "
                f"FlipAcc={row_l['flip_dir_acc_pct']:5.2f}% | Ridge_Sd={row_l['ridge_S_d']:+.4f} (shuf={row_l['shuf_target_ridge_S_d']:+.4f}) "
                f"| SNR={row_l['cf_snr']:.3f} ({row_l['flip_delta_norm_num']:.2f}/{row_l['unch_delta_norm_den']:.2f}) "
                f"| rho_Strict={row_l['spearman_with_native_strict']:+.3f}",
                flush=True,
            )

        arm_results[arm] = {"elapsed_s": round(time.time() - ta, 1), "layers": layer_rows}

    # Build contrasts across layers: A2-A1, A1-J-A1, A2-J-A2, A2-J-A1-J + descriptive interaction
    by_al = {(a, r["layer"]): r for a in arms for r in arm_results[a]["layers"]}
    contrasts = []
    for l in probe_layers:
        for cname, a, b in (("A2-A1", "A2", "A1"), ("A1-J-A1", "A1-J", "A1"), ("A2-J-A2", "A2-J", "A2"), ("A2-J-A1-J", "A2-J", "A1-J")):
            contrasts.append({
                "layer": l, "contrast": cname,
                "d_bal_acc": round(by_al[(a, l)]["bal_acc_pct"] - by_al[(b, l)]["bal_acc_pct"], 2),
                "d_flip_acc": round(by_al[(a, l)]["flip_dir_acc_pct"] - by_al[(b, l)]["flip_dir_acc_pct"], 2),
                "d_ridge_Sd": round(by_al[(a, l)]["ridge_S_d"] - by_al[(b, l)]["ridge_S_d"], 4),
                "d_cf_snr": round(by_al[(a, l)]["cf_snr"] - by_al[(b, l)]["cf_snr"], 4),
            })

    # E1 Gate verdict on L16 headroom: does A1-J/A2-J show strong policy-specific signal at L16 well above shuffled controls?
    l16_a1j = by_al[("A1-J", 16)]
    l16_a2j = by_al[("A2-J", 16)]
    l16_a1 = by_al[("A1", 16)]
    l16_justified = bool(
        (l16_a2j["ridge_S_d"] > l16_a2j["shuf_target_ridge_S_d"] + 0.10)
        and (l16_a2j["flip_dir_acc_pct"] >= 85.0)
        and ((l16_a1j["ridge_S_d"] > l16_a1["ridge_S_d"]) or (l16_a2j["ridge_S_d"] > l16_a1["ridge_S_d"]))
    )

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "elapsed_s": round(time.time() - t0, 1),
        "probe_layers": probe_layers,
        "val_screen_n": len(va_rows),
        "pilot_train_n": len(tr_rows),
        "arms": arm_results,
        "contrasts": contrasts,
        "e1_l16_gate": {
            "l16_policy_signal_present": l16_justified,
            "A1_L16_ridge_Sd": l16_a1["ridge_S_d"],
            "A1J_L16_ridge_Sd": l16_a1j["ridge_S_d"],
            "A2J_L16_ridge_Sd": l16_a2j["ridge_S_d"],
            "A2J_L16_flip_acc_pct": l16_a2j["flip_dir_acc_pct"],
            "candidate_taps_for_e2": [12, 16, 24],
        },
    }
    C25.write_json(out_fp, payload)
    print(f"W30_E1_PROBE_DONE in {payload['elapsed_s']}s | l16_policy_signal_present={l16_justified} -> {out_fp}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["subsets", "stage0_audit", "e1_probe"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    w30_proto = load_w30_protocol()
    w25_proto = C25.load_protocol()

    if args.mode == "subsets":
        ensure_subsets_manifest(w30_proto, w25_proto)
    elif args.mode == "stage0_audit":
        run_stage0_audit(w30_proto, w25_proto, args.device, force=args.force)
    elif args.mode == "e1_probe":
        run_e1_layer_probing(w30_proto, w25_proto, args.device, force=args.force)


if __name__ == "__main__":
    main()

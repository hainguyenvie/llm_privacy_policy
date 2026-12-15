"""Week 22 Optional E6 (P3) — Audited Residual Activation Patching for Scope-Applicability Localization.

Strictly frozen weights, eval(), torch.no_grad(), bfloat16 forward passes, zero generate().
Addresses W21 L23/L16 post-block capture audit explicitly:
  - Runs BOTH `pre_block` (`register_forward_pre_hook` on `layers[L-1]`, capturing `hidden_states[L-1]`)
    AND `post_block` (`register_forward_hook` on `layers[L-1]`, capturing `hidden_states[L]`).
  - Explicitly records `hook_mode`, `patch_layer`, `readout_layer`, `hidden_state_capture_idx`,
    `downstream_of_patch_for_prefix`, and labels `post_block` at `L == primary_layer` as
    `AT_OR_AFTER_READOUT_NO_DOWNSTREAM_ATTENTION`.
  - Runs a mandatory direct-readout unit test fixture (`post_block` `target_unit_patch` at `primary_layer`)
    verifying exact donor logit reproduction (`max_abs_err < 1e-4`).
  - Uses a fixed stratified subset of up to 50 exact-position-aligned documents per (backbone, dataset),
    stratified by attribute family (NOT selected by delta magnitude or model correctness).
  - Measures applicability readout recovery (M7_dpos, M5_dpos_s, M3_ctx_s) and decision readout change
    (N1_logreg_decision_ref) separately, with all required controls (no-op self patch, reverse patch,
    unaffected unit patch, equal-token-count unrelated doc positions for both unit and prefix coverage).

Usage:
  python -u scripts/w22_e6_patching.py --protocol configs/w22_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w22_e6_patching.py --protocol configs/w22_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w22_e6_patching.py --protocol configs/w22_protocol.yaml --merge
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C18  # noqa: E402
import w19_common as C19  # noqa: E402
import w22_common as C22  # noqa: E402


@torch.no_grad()
def _forward_capture_sites(model, inp_ids: torch.Tensor, capture_indices: list[int], prim_l: int) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Capture hidden_states[idx] for all needed capture indices (both L-1 for pre_block and L for post_block)."""
    out = model(input_ids=inp_ids, output_hidden_states=True, use_cache=False)
    acts = {idx: out.hidden_states[idx].detach().clone() for idx in capture_indices}
    prim_hs = out.hidden_states[prim_l][0].float().cpu()
    del out
    return acts, prim_hs


@torch.no_grad()
def _forward_with_audited_patch(
    model,
    inp_ids: torch.Tensor,
    patch_layer_1idx: int,
    hook_mode: str,
    patch_positions: list[int],
    src_act: torch.Tensor,
    prim_l: int,
) -> torch.Tensor:
    """Patch residual stream entering (`pre_block`) or leaving (`post_block`) decoder block `patch_layer_1idx`."""
    pos_idx = torch.tensor(patch_positions, dtype=torch.long, device=inp_ids.device)
    src_vals = src_act[:, pos_idx, :].to(inp_ids.device)
    layer_mod = model.model.layers[patch_layer_1idx - 1]

    if hook_mode == "pre_block":
        def _pre_hook(_mod, inputs):
            h = inputs[0].clone()
            h[:, pos_idx, :] = src_vals.to(h.dtype)
            return (h,) + inputs[1:]
        handle = layer_mod.register_forward_pre_hook(_pre_hook)
    elif hook_mode == "post_block":
        def _post_hook(_mod, _inp, output):
            if isinstance(output, tuple):
                h = output[0].clone()
                h[:, pos_idx, :] = src_vals.to(h.dtype)
                return (h,) + output[1:]
            h = output.clone()
            h[:, pos_idx, :] = src_vals.to(h.dtype)
            return h
        handle = layer_mod.register_forward_hook(_post_hook)
    else:
        raise ValueError(f"Unknown hook_mode: {hook_mode}")

    cap_prim: dict[str, torch.Tensor] = {}

    def _cap_prim_pre_hook(_mod, inputs):
        # Captures the exact residual stream leaving block `prim_l` (entering block `prim_l + 1`),
        # which runs strictly AFTER any user `post_block` forward hook on `layers[prim_l - 1]`
        # (avoiding transformers v5 OutputRecorder ordering where out.hidden_states[prim_l] is
        # recorded before user post-hooks on layers[prim_l - 1]).
        cap_prim["h"] = inputs[0][0].detach().float().cpu()

    cap_handle = model.model.layers[prim_l].register_forward_pre_hook(_cap_prim_pre_hook)
    try:
        out = model(input_ids=inp_ids, output_hidden_states=False, use_cache=False)
        del out
    finally:
        handle.remove()
        cap_handle.remove()
    return cap_prim["h"]


@torch.no_grad()
def _encode_scope_vec(model, tok, device: str, prim_l: int, scope_text: str) -> np.ndarray:
    enc = tok(scope_text, return_tensors="pt", truncation=True, max_length=128)
    ids = enc["input_ids"].to(device)
    out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[prim_l][0].float().mean(dim=0).cpu().numpy().astype(np.float64)
    del out
    return hs


def _select_stratified_aligned_docs(
    dname: str,
    canon_docs: list[dict],
    tok,
    nb: C22.ExactTokenLengthNeutralBuilder,
    max_seq_len: int,
    max_docs: int,
) -> list[dict[str, Any]]:
    """Select up to `max_docs` exact-position-aligned (doc, target_unit, unaffected_unit, applicable_scope) cases
    stratified round-robin across attribute families (NEVER selected by delta magnitude or model correctness)."""
    # Group candidate docs by target unit family
    prim_utype = "group" if dname == "quasileak" else "attribute_occurrence"
    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    for d in canon_docs:
        if dname == "quasileak" and d.get("split") != "test":
            continue
        arms = d.get("arms", {})
        if not arms:
            continue
        arm0 = next(iter(arms.values()))
        units = [u for u in arm0.get("units", []) if u.get("unit_type") == prim_utype]
        if len(units) < 2:
            continue
        # Find two units from distinct families in the same document
        fams_seen: dict[str, dict] = {}
        for u in units:
            fm = u.get("attr") if dname == "quasileak" else u.get("attr_family", "other")
            if fm and fm not in fams_seen and u.get("char_spans"):
                fams_seen[fm] = u
        if len(fams_seen) < 2:
            continue
        # Pick deterministic pair (uA, uB) and verified applicable action-free scope for uA
        fam_keys = sorted(fams_seen.keys())
        uA, uB = fams_seen[fam_keys[0]], fams_seen[fam_keys[1]]
        famA = fam_keys[0]
        scA = famA.replace("_", " ")
        if dname == "privasis":
            pol_txt = arm0.get("policy_text", "")
            parsed = C19.parse_privasis_policy_rules(pol_txt, is_bulleted=("\n" in pol_txt))
            for rl in parsed.get("rules", []):
                st = (rl.get("scope_text") or "").strip()
                if st and C22.scope_mentions_family(st, famA) and not C22.scope_mentions_family(st, fam_keys[1]):
                    scA = st
                    break
        by_fam[famA].append({"doc_id": d["doc_id"], "text": d["text"], "famA": famA, "famB": fam_keys[1], "uA": uA, "uB": uB, "scA": scA})

    # Round-robin stratified sampling across families
    fam_order = sorted(by_fam.keys())
    cursors = {f: 0 for f in fam_order}
    elig: list[dict[str, Any]] = []
    progressed = True
    while len(elig) < max_docs and progressed:
        progressed = False
        for fm in fam_order:
            if len(elig) >= max_docs:
                break
            lst = by_fam[fm]
            while cursors[fm] < len(lst):
                cand = lst[cursors[fm]]
                cursors[fm] += 1
                progressed = True
                scA = cand["scA"]
                txt = cand["text"]
                pl = nb.prefix_token_len(scA)
                neut, _, exact_ok = nb.get_neutral_for_target_prefix_len("v1", pl)
                if not exact_ok:
                    continue
                p_pos, _, _, dc0_p, dc1_p = C22.build_c2_prefix_prompt(scA, txt)
                p_ref, _, _, dc0_r, dc1_r = C22.build_c2_prefix_prompt(neut, txt)
                enc_p = tok(p_pos, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=max_seq_len)
                enc_r = tok(p_ref, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=max_seq_len)
                ids_p = enc_p["input_ids"][0].tolist()
                ids_r = enc_r["input_ids"][0].tolist()
                if len(ids_p) != len(ids_r) or len(ids_p) >= max_seq_len:
                    continue
                offs_p = enc_p["offset_mapping"][0].tolist()
                offs_r = enc_r["offset_mapping"][0].tolist()
                ta_p = C18.char_spans_to_token_indices(offs_p, dc0_p, dc1_p, cand["uA"]["char_spans"])
                tb_p = C18.char_spans_to_token_indices(offs_p, dc0_p, dc1_p, cand["uB"]["char_spans"])
                ta_r = C18.char_spans_to_token_indices(offs_r, dc0_r, dc1_r, cand["uA"]["char_spans"])
                tb_r = C18.char_spans_to_token_indices(offs_r, dc0_r, dc1_r, cand["uB"]["char_spans"])
                if not ta_p or not tb_p or ta_p != ta_r or tb_p != tb_r:
                    continue
                doc_t0_p, _ = C18.char_range_to_token_bounds(offs_p, dc0_p, dc1_p)
                doc_t0_r, _ = C18.char_range_to_token_bounds(offs_r, dc0_r, dc1_r)
                if doc_t0_p != doc_t0_r or doc_t0_p <= 1:
                    continue
                # Scope prefix tokens = tokens strictly before doc_t0 that differ or belong to prefix header
                diff_pref = [t for t in range(doc_t0_p) if ids_p[t] != ids_r[t]]
                pref_pos = list(range(0, doc_t0_p))
                if not diff_pref:
                    continue
                elig.append({
                    "doc_id": cand["doc_id"], "famA": famA, "famB": cand["famB"], "scA": scA,
                    "ids_pos": enc_p["input_ids"], "ids_ref": enc_r["input_ids"],
                    "ta": ta_p, "tb": tb_p, "pref_pos": pref_pos, "diff_pref": diff_pref,
                    "doc_t0": doc_t0_p, "seq_len": len(ids_p),
                })
                break
    return elig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w22_protocol.yaml"))
    ap.add_argument("--backbone", choices=["B1", "B2"], default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    shard_dir = WS / proto["runs_dir"] / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_dir = WS / proto["repo_data_dir"]
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    if args.merge:
        rows, fixtures = [], []
        for bk in ("B1", "B2"):
            sp = shard_dir / f"e6_{bk}.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                rows.extend(d.get("rows", []))
                fixtures.extend(d.get("fixture_checks", []))
        C22.write_csv(out_dir / "metrics/patching.csv", rows)
        C22.write_json(out_dir / "logs/e6_hook_audit.json", {"fixture_checks": fixtures})
        print(f"[W22 E6 Merge] Wrote patching.csv ({len(rows)} rows) and e6_hook_audit.json ({len(fixtures)} checks)", flush=True)
        return

    assert args.backbone in ("B1", "B2")
    t0 = time.time()
    bkey = args.backbone
    bcfg = proto["backbones"][bkey]
    prim_l = int(bcfg["primary_layer"])
    patch_layers = [int(x) for x in bcfg["patching_layers_1idx"]]
    max_seq_len = int(bcfg["max_seq_len"])
    max_docs = int(proto["e6_patching"]["n_groups_per_dataset"])
    hook_modes = list(proto["e6_patching"]["hook_modes"])

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    model_dir = WS / bcfg["local_dir"]
    print(f"[W22 E6/{bkey}] Loading frozen {bkey} on {args.device} | layers={patch_layers} hooks={hook_modes}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    nb = C22.ExactTokenLengthNeutralBuilder(tok, proto["prompt_templates"]["neutral_reference_pools"])
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(args.device)
    model.eval()

    canon_by_ds: dict[str, list[dict]] = collections.defaultdict(list)
    with (WS / "runs/w18/canonical_docs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["dataset"] in ("quasileak", "privasis"):
                canon_by_ds[r["dataset"]].append(r)

    fit_dir = WS / proto["runs_dir"] / "fitted_reg"
    all_rows: list[dict] = []
    fixture_checks: list[dict] = []
    n_fwd_tot = 0
    capture_indices = sorted(set([l - 1 for l in patch_layers] + patch_layers))

    for dname in ("quasileak", "privasis"):
        rmods = torch.load(fit_dir / f"{bkey}__{dname}__reg_models.pt", map_location="cpu", weights_only=False)
        w_m7 = rmods["M7_dpos"]["w_eff"].astype(np.float64); b_m7 = float(rmods["M7_dpos"]["b_eff"])
        w_m5 = rmods["M5_dpos_s"]["w_eff"].astype(np.float64); b_m5 = float(rmods["M5_dpos_s"]["b_eff"])
        w_m3 = rmods["M3_ctx_s"]["w_eff"].astype(np.float64); b_m3 = float(rmods["M3_ctx_s"]["b_eff"])
        w_n1 = rmods["N1_logreg_decision_ref"]["w_eff"].astype(np.float64); b_n1 = float(rmods["N1_logreg_decision_ref"]["b_eff"])

        elig = _select_stratified_aligned_docs(dname, canon_by_ds[dname], tok, nb, max_seq_len, max_docs)
        print(f"  [E6/{bkey}/{dname}] Stratified exact-aligned docs: {len(elig)}", flush=True)
        if not elig:
            all_rows.append({"backbone": bkey, "dataset": dname, "status": "UNSUPPORTED_ALIGNMENT", "n_docs": 0})
            continue

        # Cache standalone scope vectors s_A at primary layer
        scope_vecs: dict[str, np.ndarray] = {}
        for d in elig:
            if d["scA"] not in scope_vecs:
                scope_vecs[d["scA"]] = _encode_scope_vec(model, tok, args.device, prim_l, d["scA"])
                n_fwd_tot += 1

        def _score_unit(h_cur: np.ndarray, h_ref: np.ndarray, s_vec: np.ndarray) -> dict[str, float]:
            dpos = h_cur - h_ref
            return {
                "M7_dpos": float(np.dot(dpos, w_m7) + b_m7),
                "M5_dpos_s": float(np.dot(np.concatenate([dpos, s_vec]), w_m5) + b_m5),
                "M3_ctx_s": float(np.dot(np.concatenate([h_cur, s_vec]), w_m3) + b_m3),
                "N1_dec": float(np.dot(h_cur, w_n1) + b_n1),
            }

        acc: dict[tuple[int, str, str], dict[str, list[float]]] = {}
        fixture_errs_m7, fixture_errs_m3, fixture_errs_n1 = [], [], []
        rng = np.random.default_rng(22)

        for d in elig:
            ids_pos = d["ids_pos"].to(args.device)
            ids_ref = d["ids_ref"].to(args.device)
            s_vec = scope_vecs[d["scA"]]

            acts_pos, hs_pos = _forward_capture_sites(model, ids_pos, capture_indices, prim_l)
            acts_ref, hs_ref = _forward_capture_sites(model, ids_ref, capture_indices, prim_l)
            n_fwd_tot += 2

            hA_pos = hs_pos[d["ta"]].numpy().mean(axis=0).astype(np.float64)
            hA_ref = hs_ref[d["ta"]].numpy().mean(axis=0).astype(np.float64)
            hB_pos = hs_pos[d["tb"]].numpy().mean(axis=0).astype(np.float64)
            hB_ref = hs_ref[d["tb"]].numpy().mean(axis=0).astype(np.float64)

            scA_pos = _score_unit(hA_pos, hA_ref, s_vec)
            scA_ref = _score_unit(hA_ref, hA_ref, s_vec)
            scB_pos = _score_unit(hB_pos, hB_ref, s_vec)
            scB_ref = _score_unit(hB_ref, hB_ref, s_vec)

            excl = set(d["ta"]) | set(d["tb"])
            rand_pool = [t for t in range(d["doc_t0"], d["seq_len"]) if t not in excl]
            k_u = min(len(d["ta"]), len(rand_pool))
            k_p = min(len(d["pref_pos"]), len(rand_pool))
            rand_u = sorted(rng.choice(rand_pool, size=k_u, replace=False).tolist()) if k_u > 0 else d["ta"]
            rand_p = sorted(rng.choice(rand_pool, size=k_p, replace=False).tolist()) if k_p > 0 else d["pref_pos"]

            for lay in patch_layers:
                for hmode in hook_modes:
                    cap_idx = (lay - 1) if hmode == "pre_block" else lay
                    intervs = [
                        ("scope_prefix_patch", ids_ref, acts_pos[cap_idx], d["pref_pos"], False),
                        ("scope_diff_tok_patch", ids_ref, acts_pos[cap_idx], d["diff_pref"], False),
                        ("target_unit_patch", ids_ref, acts_pos[cap_idx], d["ta"], False),
                        ("unaffected_unit_patch", ids_ref, acts_pos[cap_idx], d["tb"], False),
                        ("random_unit_len_doc_patch", ids_ref, acts_pos[cap_idx], rand_u, False),
                        ("random_prefix_len_doc_patch", ids_ref, acts_pos[cap_idx], rand_p, False),
                        ("no_op_self_patch", ids_ref, acts_ref[cap_idx], d["pref_pos"], False),
                        ("reverse_scope_prefix_patch", ids_pos, acts_ref[cap_idx], d["pref_pos"], True),
                    ]
                    for iname, base_inp, src_act, pos_l, is_rev in intervs:
                        hs_pat = _forward_with_audited_patch(model, base_inp, lay, hmode, pos_l, src_act, prim_l)
                        n_fwd_tot += 1
                        hA_pat = hs_pat[d["ta"]].numpy().mean(axis=0).astype(np.float64)
                        hB_pat = hs_pat[d["tb"]].numpy().mean(axis=0).astype(np.float64)
                        scA_pat = _score_unit(hA_pat, hA_ref, s_vec)
                        scB_pat = _score_unit(hB_pat, hB_ref, s_vec)

                        # Direct-readout fixture check: post_block target_unit_patch at primary_layer MUST reproduce exact donor logits!
                        if lay == prim_l and hmode == "post_block" and iname == "target_unit_patch":
                            fixture_errs_m7.append(abs(scA_pat["M7_dpos"] - scA_pos["M7_dpos"]))
                            fixture_errs_m3.append(abs(scA_pat["M3_ctx_s"] - scA_pos["M3_ctx_s"]))
                            fixture_errs_n1.append(abs(scA_pat["N1_dec"] - scA_pos["N1_dec"]))

                        key = (lay, hmode, iname)
                        if key not in acc:
                            acc[key] = collections.defaultdict(list)
                        acc[key]["n_pos"].append(float(len(pos_l)))

                        # Base vs donor for forward (ref -> pos) vs reverse (pos -> ref)
                        bA = scA_pos if is_rev else scA_ref
                        dA = scA_ref if is_rev else scA_pos
                        bB = scB_pos if is_rev else scB_ref

                        for rk in ("M7_dpos", "M5_dpos_s", "M3_ctx_s", "N1_dec"):
                            gap = dA[rk] - bA[rk]
                            chg = scA_pat[rk] - bA[rk]
                            acc[key][f"tgt_dlogit_{rk}"].append(chg)
                            acc[key][f"tgt_abs_dlogit_{rk}"].append(abs(chg))
                            acc[key][f"unaff_abs_dlogit_{rk}"].append(abs(scB_pat[rk] - bB[rk]))
                            if abs(gap) > 0.1:
                                acc[key][f"tgt_recov_{rk}"].append(chg / gap)

        fix_max = max(fixture_errs_m7 + fixture_errs_m3 + fixture_errs_n1) if fixture_errs_m7 else 999.0
        fixture_checks.append({
            "backbone": bkey, "dataset": dname, "primary_layer": prim_l, "n_docs": len(elig),
            "fixture": "post_block_target_unit_patch_at_primary_layer_matches_donor",
            "readout_capture_hook": f"layers[{prim_l}].register_forward_pre_hook",
            "max_abs_err_M7_dpos": round(float(max(fixture_errs_m7)), 8) if fixture_errs_m7 else None,
            "max_abs_err_M3_ctx_s": round(float(max(fixture_errs_m3)), 8) if fixture_errs_m3 else None,
            "max_abs_err_N1_dec": round(float(max(fixture_errs_n1)), 8) if fixture_errs_n1 else None,
            "passed_tol_1e4": bool(fix_max < 1e-4),
        })
        print(f"  [E6/{bkey}/{dname}] Direct-readout fixture max_abs_err={fix_max:.2e} (passed={fix_max < 1e-4})", flush=True)

        for (lay, hmode, iname), d_acc in sorted(acc.items()):
            cap_idx = (lay - 1) if hmode == "pre_block" else lay
            is_prefix_int = iname in ("scope_prefix_patch", "scope_diff_tok_patch", "no_op_self_patch", "reverse_scope_prefix_patch", "random_prefix_len_doc_patch")
            downstream = (lay < prim_l) or (lay == prim_l and hmode == "pre_block")
            if is_prefix_int and not downstream:
                hook_status = "AT_OR_AFTER_READOUT_NO_DOWNSTREAM_ATTENTION"
            elif (not is_prefix_int) and lay == prim_l and hmode == "post_block":
                hook_status = "DIRECT_READOUT_SITE_REPLACEMENT"
            else:
                hook_status = "DOWNSTREAM_OF_PATCH"

            row: dict[str, Any] = {
                "backbone": bkey, "dataset": dname, "status": "COMPLETED",
                "readout_layer": prim_l, "patch_layer": lay, "hook_mode": hmode,
                "hidden_state_capture_idx": cap_idx, "downstream_of_patch": downstream,
                "hook_audit_label": hook_status, "intervention": iname,
                "n_docs": len(elig), "mean_patched_tokens": round(float(np.mean(d_acc["n_pos"])), 2),
            }
            for rk in ("M7_dpos", "M5_dpos_s", "M3_ctx_s", "N1_dec"):
                row[f"tgt_dlogit_{rk}_mean"] = round(float(np.mean(d_acc[f"tgt_dlogit_{rk}"])), 6)
                row[f"tgt_recov_{rk}_mean"] = round(float(np.mean(d_acc[f"tgt_recov_{rk}"])), 6) if d_acc[f"tgt_recov_{rk}"] else None
                row[f"tgt_recov_{rk}_p50"] = round(float(np.median(d_acc[f"tgt_recov_{rk}"])), 6) if d_acc[f"tgt_recov_{rk}"] else None
                row[f"n_recov_{rk}"] = len(d_acc[f"tgt_recov_{rk}"])
                row[f"unaff_abs_dlogit_{rk}_mean"] = round(float(np.mean(d_acc[f"unaff_abs_dlogit_{rk}"])), 6)
            all_rows.append(row)

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    C22.write_json(shard_dir / f"e6_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb,
        "n_fwd": n_fwd_tot, "rows": all_rows, "fixture_checks": fixture_checks,
    })
    print(f"[W22 E6/{bkey}] DONE in {elapsed}s | fwd={n_fwd_tot} | peak_mem={peak_gb} GB | rows={len(all_rows)}", flush=True)


if __name__ == "__main__":
    main()

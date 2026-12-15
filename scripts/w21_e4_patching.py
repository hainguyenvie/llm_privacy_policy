"""Week 21 Optional E4 — Native N1 Residual Activation Patching on Verified Equal-Token-Length Single-Rule Edits.

Strictly frozen weights, eval(), torch.no_grad(), bfloat16 forward passes, zero generate().
Patches residual-stream activations of frozen decoder layer L (output of model.model.layers[L-1])
on n<=50 equal-token-length single-rule flip documents per dataset (p_HH vs p_HK where only rule B flips).

Runs per-backbone in parallel (B1 on cuda:0, B2 on cuda:1), then --merge writes:
  - reports/week21_data/e4_patching_metrics.csv

Usage:
  python -u scripts/w21_e4_patching.py --protocol configs/w21_protocol.yaml --backbone B1 --device cuda:0
  python -u scripts/w21_e4_patching.py --protocol configs/w21_protocol.yaml --backbone B2 --device cuda:1
  python -u scripts/w21_e4_patching.py --protocol configs/w21_protocol.yaml --merge
"""
from __future__ import annotations

import argparse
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
import w18_extract as X18  # noqa: E402
import w18_native_geometry as N18  # noqa: E402
import w21_common as C21  # noqa: E402
import w21_e1_bottleneck as E1_21  # noqa: E402
import w21_e3_selectivity as E3_21  # noqa: E402


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


@torch.no_grad()
def _forward_capture_primary_and_site(model, inp_ids: torch.Tensor, site_layers: list[int], prim_l: int) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    out = model(input_ids=inp_ids, output_hidden_states=True, use_cache=False)
    site_acts = {li: out.hidden_states[li].detach().clone() for li in site_layers}
    prim_hs = out.hidden_states[prim_l][0].float().cpu()
    del out
    return site_acts, prim_hs


@torch.no_grad()
def _forward_with_residual_patch(model, inp_ids: torch.Tensor, patch_layer_1idx: int, patch_positions: list[int], src_act: torch.Tensor, prim_l: int) -> torch.Tensor:
    """Run frozen forward pass patching residual output of decoder block (patch_layer_1idx - 1) at patch_positions."""
    pos_idx = torch.tensor(patch_positions, dtype=torch.long, device=inp_ids.device)
    src_vals = src_act[:, pos_idx, :].to(inp_ids.device)

    def _hook(_mod, _inp, output):
        if isinstance(output, tuple):
            h = output[0].clone()
            h[:, pos_idx, :] = src_vals.to(h.dtype)
            return (h,) + output[1:]
        h = output.clone()
        h[:, pos_idx, :] = src_vals.to(h.dtype)
        return h

    handle = model.model.layers[patch_layer_1idx - 1].register_forward_hook(_hook)
    try:
        out = model(input_ids=inp_ids, output_hidden_states=True, use_cache=False)
        prim_hs = out.hidden_states[prim_l][0].float().cpu()
        del out
    finally:
        handle.remove()
    return prim_hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs/w21_protocol.yaml"))
    ap.add_argument("--backbone", choices=["B1", "B2"], default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    proto = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    shard_dir = WS / proto["runs_dir"] / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_dir = WS / proto["repo_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        rows = []
        for bkey in ("B1", "B2"):
            sp = shard_dir / f"e4_{bkey}.json"
            if sp.exists():
                rows.extend(json.loads(sp.read_text(encoding="utf-8")).get("rows", []))
        E1_21.write_csv_rows(out_dir / "e4_patching_metrics.csv", rows)
        print(f"[W21 E4 Merge] Wrote e4_patching_metrics.csv ({len(rows)} rows)", flush=True)
        return

    assert args.backbone in ("B1", "B2")
    t0 = time.time()
    bkey = args.backbone
    bcfg = proto["backbones"][bkey]
    prim_l = int(bcfg["primary_layer"])
    early_l = int(bcfg["compact_layers_1idx"][0])
    mid_minus4 = max(1, prim_l - 4)
    patch_layers = sorted(set([early_l, mid_minus4, prim_l]))
    max_seq_len = int(bcfg["max_seq_len"])
    max_docs = int(proto["e4_patching"]["n_docs_per_dataset"])
    c_grid = proto["e1_bottleneck"]["logreg_c_grid"]

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)

    model_dir = WS / bcfg["local_dir"]
    print(f"[W21 E4/{bkey}] Loading frozen model on {args.device} | patch_layers={patch_layers}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(args.device)
    model.eval()

    cf_all = C18.load_jsonl(WS / proto["repo_data_dir"] / "counterfactual_manifest.jsonl")
    all_rows: list[dict] = []
    n_fwd_tot = 0

    for dname in ("quasileak", "privasis"):
        # Fit frozen regular native N1 linear readout strictly on train/val
        w18 = torch.load(WS / proto["datasets"][dname]["w18_cache"].format(backbone=bkey), map_location="cpu", weights_only=False)
        k_ext = w18["extracted_layers"].index(prim_l)
        H_n1 = w18["N1"][:, k_ext, :].float().numpy()
        meta = w18["meta"]
        if dname == "quasileak":
            tr_o, tr_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "train")
            va_o, va_r, _, _ = N18.build_paired_index_map(meta, "group", "orig", "reas", lambda m: m["split"] == "val")
            tr_i, va_i = np.concatenate([tr_o, tr_r]), np.concatenate([va_o, va_r])
            y_tr = np.array([meta[i]["label"] for i in tr_i], dtype=int)
            y_va = np.array([meta[i]["label"] for i in va_i], dtype=int)
        else:
            idx_b, idx_s, mb, _ = N18.build_paired_index_map(meta, "attribute_occurrence", "base", "smoothed")
            y_u = np.array([m["label"] for m in mb], dtype=int)
            folds_u = np.array([m["fold"] for m in mb], dtype=int)
            tr_m, va_m = (folds_u != 0) & (folds_u != 1), (folds_u == 1)
            tr_i = np.concatenate([idx_b[tr_m], idx_s[tr_m]])
            va_i = np.concatenate([idx_b[va_m], idx_s[va_m]])
            y_tr = np.concatenate([y_u[tr_m], y_u[tr_m]])
            y_va = np.concatenate([y_u[va_m], y_u[va_m]])

        w_eff, b_eff, thr, _ = E3_21._fit_native_n1_linear_readout(H_n1[tr_i], y_tr, H_n1[va_i], y_va, c_grid, args.device)

        # Select deterministic equal-token-length verified docs
        recs = [r for r in cf_all if r["dataset"] == dname]
        elig_docs = []
        for r in recs:
            sc_a = r["unit_A"]["attr"].replace("_", " ")
            sc_b = r["unit_B"]["attr"].replace("_", " ")
            p_hh, p_hk, eq_ok = C21.build_equal_length_patch_policies(sc_a, sc_b, tok)
            if not eq_ok:
                continue
            enc_hh, pc0_h, pc1_h, dc0_h, dc1_h, tr_h = X18.safe_tokenize_doc_policy(tok, "N1", p_hh, r["text"], max_len=max_seq_len)
            enc_hk, pc0_k, pc1_k, dc0_k, dc1_k, tr_k = X18.safe_tokenize_doc_policy(tok, "N1", p_hk, r["text"], max_len=max_seq_len)
            if tr_h or tr_k:
                continue
            ids_hh = enc_hh["input_ids"][0].tolist()
            ids_hk = enc_hk["input_ids"][0].tolist()
            if len(ids_hh) != len(ids_hk):
                continue
            offs_h = enc_hh["offset_mapping"][0].tolist()
            offs_k = enc_hk["offset_mapping"][0].tolist()
            ta_h = C18.char_spans_to_token_indices(offs_h, dc0_h, dc1_h, r["unit_A"]["spans"])
            tb_h = C18.char_spans_to_token_indices(offs_h, dc0_h, dc1_h, r["unit_B"]["spans"])
            ta_k = C18.char_spans_to_token_indices(offs_k, dc0_k, dc1_k, r["unit_A"]["spans"])
            tb_k = C18.char_spans_to_token_indices(offs_k, dc0_k, dc1_k, r["unit_B"]["spans"])
            if not ta_h or not tb_h or ta_h != ta_k or tb_h != tb_k:
                continue
            p_t0, p_t1 = C18.char_range_to_token_bounds(offs_h, pc0_h, pc1_h)
            diff_pos = [t for t in range(len(ids_hh)) if ids_hh[t] != ids_hk[t]]
            if not diff_pos:
                continue
            elig_docs.append({
                "doc_id": r["source_doc_id"],
                "ids_hh": enc_hh["input_ids"].to(args.device),
                "ids_hk": enc_hk["input_ids"].to(args.device),
                "ta": ta_h, "tb": tb_h,
                "pol_pos": list(range(p_t0, p_t1)),
                "diff_pos": diff_pos,
                "seq_len": len(ids_hh), "doc_t0": p_t1,
            })
            if len(elig_docs) >= max_docs:
                break

        print(f"  [E4/{bkey}/{dname}] Eligible verified equal-length docs: {len(elig_docs)}/{len(recs)}", flush=True)
        if not elig_docs:
            all_rows.append({"backbone": bkey, "dataset": dname, "status": "UNSUPPORTED_ALIGNMENT", "n_docs": 0})
            continue

        # Accumulators per (layer, intervention)
        acc: dict[tuple[int, str], dict[str, list[float]]] = {}
        rng_pos = np.random.default_rng(21)

        def _score_hs(hs_cpu: torch.Tensor, ta: list[int], tb: list[int]) -> tuple[float, float]:
            ha = hs_cpu[ta].numpy().mean(axis=0).astype(np.float64)
            hb = hs_cpu[tb].numpy().mean(axis=0).astype(np.float64)
            return float(np.dot(ha, w_eff) + b_eff), float(np.dot(hb, w_eff) + b_eff)

        for di, d in enumerate(elig_docs):
            sa_hh, prim_hh = _forward_capture_primary_and_site(model, d["ids_hh"], patch_layers, prim_l)
            sa_hk, prim_hk = _forward_capture_primary_and_site(model, d["ids_hk"], patch_layers, prim_l)
            n_fwd_tot += 2
            la_hh, lb_hh = _score_hs(prim_hh, d["ta"], d["tb"])
            la_hk, lb_hk = _score_hs(prim_hk, d["ta"], d["tb"])

            # Candidate non-unit doc positions for random-position control (equal size to target unit B)
            excl = set(d["ta"]) | set(d["tb"])
            rand_pool = [t for t in range(d["doc_t0"], d["seq_len"]) if t not in excl]
            k_rand = min(len(d["tb"]), len(rand_pool))
            rand_pos = sorted(rng_pos.choice(rand_pool, size=k_rand, replace=False).tolist()) if k_rand > 0 else d["tb"]

            for lay in patch_layers:
                interventions = [
                    ("policy_tok_patch", d["ids_hh"], sa_hk[lay], d["pol_pos"], False),
                    ("action_diff_tok_patch", d["ids_hh"], sa_hk[lay], d["diff_pos"], False),
                    ("target_unit_patch", d["ids_hh"], sa_hk[lay], d["tb"], False),
                    ("unaffected_unit_patch", d["ids_hh"], sa_hk[lay], d["ta"], False),
                    ("random_position_patch", d["ids_hh"], sa_hk[lay], rand_pos, False),
                    ("no_op_self_patch", d["ids_hh"], sa_hh[lay], d["pol_pos"], False),
                    ("reverse_policy_patch", d["ids_hk"], sa_hh[lay], d["pol_pos"], True),
                ]
                for iname, base_inp, src_act, pos_list, is_rev in interventions:
                    prim_p = _forward_with_residual_patch(model, base_inp, lay, pos_list, src_act, prim_l)
                    n_fwd_tot += 1
                    la_p, lb_p = _score_hs(prim_p, d["ta"], d["tb"])

                    key = (lay, iname)
                    if key not in acc:
                        acc[key] = {k: [] for k in (
                            "n_pos", "lb_base", "lb_src", "lb_pat", "la_base", "la_pat",
                            "tgt_dlogit", "tgt_dprob", "unaff_abs_dlogit", "unaff_abs_dprob",
                            "tgt_recov", "tgt_flipped", "unaff_stable",
                        )}
                    lb_b = lb_hk if is_rev else lb_hh
                    lb_s = lb_hh if is_rev else lb_hk
                    la_b = la_hk if is_rev else la_hh
                    pb_b, pb_s, pb_p = float(_sigmoid(lb_b)), float(_sigmoid(lb_s)), float(_sigmoid(lb_p))
                    pa_b, pa_p = float(_sigmoid(la_b)), float(_sigmoid(la_p))

                    # Signed movement toward source direction
                    sgn = +1.0 if is_rev else -1.0  # forward HH->HK moves target B down (-); reverse HK->HH moves B up (+)
                    acc[key]["n_pos"].append(float(len(pos_list)))
                    acc[key]["lb_base"].append(lb_b); acc[key]["lb_src"].append(lb_s); acc[key]["lb_pat"].append(lb_p)
                    acc[key]["la_base"].append(la_b); acc[key]["la_pat"].append(la_p)
                    acc[key]["tgt_dlogit"].append(sgn * (lb_p - lb_b))
                    acc[key]["tgt_dprob"].append(sgn * (pb_p - pb_b))
                    acc[key]["unaff_abs_dlogit"].append(abs(la_p - la_b))
                    acc[key]["unaff_abs_dprob"].append(abs(pa_p - pa_b))
                    denom = lb_s - lb_b
                    if abs(denom) > 0.1:
                        acc[key]["tgt_recov"].append((lb_p - lb_b) / denom)
                    acc[key]["tgt_flipped"].append(float((pb_p >= thr) != (pb_b >= thr)))
                    acc[key]["unaff_stable"].append(float((pa_p >= thr) == (pa_b >= thr)))

        for (lay, iname), d_acc in sorted(acc.items()):
            all_rows.append({
                "backbone": bkey, "dataset": dname, "primary_layer": prim_l,
                "patch_layer": lay, "intervention": iname, "status": "COMPLETED",
                "n_docs": len(elig_docs), "n_recov_eligible": len(d_acc["tgt_recov"]),
                "mean_patched_tokens": round(float(np.mean(d_acc["n_pos"])), 2),
                "tgt_logit_base_mean": round(float(np.mean(d_acc["lb_base"])), 6),
                "tgt_logit_src_mean": round(float(np.mean(d_acc["lb_src"])), 6),
                "tgt_logit_patched_mean": round(float(np.mean(d_acc["lb_pat"])), 6),
                "tgt_aligned_delta_logit": round(float(np.mean(d_acc["tgt_dlogit"])), 6),
                "tgt_aligned_delta_prob": round(float(np.mean(d_acc["tgt_dprob"])), 6),
                "tgt_recovery_frac_mean": round(float(np.mean(d_acc["tgt_recov"])), 6) if d_acc["tgt_recov"] else None,
                "tgt_recovery_frac_p50": round(float(np.median(d_acc["tgt_recov"])), 6) if d_acc["tgt_recov"] else None,
                "tgt_flip_rate": round(float(np.mean(d_acc["tgt_flipped"])), 6),
                "unaff_abs_delta_logit": round(float(np.mean(d_acc["unaff_abs_dlogit"])), 6),
                "unaff_abs_delta_prob": round(float(np.mean(d_acc["unaff_abs_dprob"])), 6),
                "unaff_stability": round(float(np.mean(d_acc["unaff_stable"])), 6),
                "max_abs_tgt_dlogit": round(float(np.max(np.abs(d_acc["tgt_dlogit"]))), 8),
            })

    peak_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.time() - t0, 2)
    C21.write_json(shard_dir / f"e4_{bkey}.json", {
        "backbone": bkey, "elapsed_sec": elapsed, "peak_gpu_mem_gb": peak_gb, "n_fwd": n_fwd_tot, "rows": all_rows,
    })
    print(f"[W21 E4/{bkey}] DONE in {elapsed}s | fwd={n_fwd_tot} | peak_mem={peak_gb} GB | rows={len(all_rows)}", flush=True)


if __name__ == "__main__":
    main()

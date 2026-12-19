"""Week 25 Step E0 — Cache Frozen Shared-Anchor Source/Reference States & Live Prefix Features.

Runs strictly on QuasiLeak train (800 pairs = 1,600 views) and val (200 pairs = 400 views).
ZERO test target cache and ZERO test inference (500 test pairs remain locked).

Caches under runs/w25/targets/BB2/:
  - quasileak_raw_states.pt:
      * u_doc:       dict[doc_id -> Tensor[K, D] fp16]   frozen source-only shared-anchor states H0(x)
      * v_anchor:    dict[case_id -> Tensor[K, D] fp16]  frozen sentinel-aligned shared-anchor states Hy(y)
      * v_relpos:    dict[case_id -> Tensor[K, D] fp16]  frozen W24 independent relative-position states Hy(y_edit)
      * a_live:      dict[case_id -> Tensor[K, D] fp16]  frozen live chat-prefix source-bin states (for E0 probes)
      * p_live:      dict[case_id -> Tensor[D] fp16]     frozen live chat-prefix policy-mean states (for E0 probes)
      * p_end:       dict[case_id -> Tensor[D] fp16]     frozen live chat-prefix final-token states (for E0 probes)
      * meta:        exact per-case alignment, validity, edit masks, token-match & truncation audits
  - runs/w25/references/quasileak_train_val_refs.jsonl (restricted local references only)
  - reports/week25_data/manifests/{splits,references,alignments}.jsonl (pseudonymous manifests)
  - reports/week25_data/logs/e0_cache_audit.json
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import w24_cache_targets_and_context as W24C  # noqa: E402
import w24_common as C24  # noqa: E402
import w25_common as C25  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w25_protocol.yaml")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    proto = C25.load_protocol(args.protocol)
    bb = proto["backbone"]
    ds_cfg = proto["dataset"]
    pr_cfg = proto["prompts"]
    ap_cfg = proto["anchors_and_projection"]
    k_slots = int(ap_cfg["k_slots"])
    layer_idx = int(bb["primary_layer"])
    max_seq_len = int(bb["max_seq_len"])
    anchor_prefix = str(pr_cfg["anchor_encoding_prefix"])
    sys_prompt = str(pr_cfg["internal_system_prompt"])
    user_tmpl = str(pr_cfg["internal_user_template"])
    placeholder = str(pr_cfg["placeholder"])

    out_dir = ROOT / proto["runs_dir"] / "targets" / bb["id"]
    ref_dir = ROOT / proto["runs_dir"] / "references"
    man_dir = ROOT / proto["repo_data_dir"] / "manifests"
    log_dir = ROOT / proto["repo_data_dir"] / "logs"
    for d in (out_dir, ref_dir, man_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_cache_fp = out_dir / "quasileak_raw_states.pt"
    audit_fp = log_dir / "e0_cache_audit.json"
    if raw_cache_fp.exists() and audit_fp.exists() and not args.force:
        print(f"[SKIP] W25 raw anchor cache already exists: {raw_cache_fp}", flush=True)
        return

    # 1. Verify frozen file hashes & zero train/val/test contamination
    check_files = {
        "protocol_yaml": ROOT / args.protocol,
        "split_manifest": ROOT / ds_cfg["split_manifest"],
        "quasileak_test_locked": ROOT / ds_cfg["frozen_test_file"],
        "quasileak_raw_train": ROOT / ds_cfg["raw_train_file"],
        "w15_eval_py": ROOT / "scripts/w15_eval.py",
    }
    file_hashes = {}
    for k, p in check_files.items():
        assert p.exists(), f"Missing required asset: {p}"
        file_hashes[k] = {"path": str(p.relative_to(ROOT)), "sha256": C25.sha256_file(p), "bytes": p.stat().st_size}
    assert file_hashes["quasileak_test_locked"]["sha256"].startswith(ds_cfg["expected_test_sha256_prefix"])
    assert file_hashes["quasileak_raw_train"]["sha256"].startswith(ds_cfg["expected_raw_train_sha256_prefix"])
    assert file_hashes["split_manifest"]["sha256"].startswith(ds_cfg["expected_split_manifest_sha256_prefix"])

    ql_tv, test_audit = C25.load_quasileak_train_val_only(proto)
    tr_profs = {r["profile_id"] for r in ql_tv["train"]}
    va_profs = {r["profile_id"] for r in ql_tv["val"]}
    te_profs = test_audit["test_profile_ids"]
    tr_ids = {r["id"] for r in ql_tv["train"]}
    va_ids = {r["id"] for r in ql_tv["val"]}
    te_ids = test_audit["test_doc_ids"]
    tr_th = {C25.sha256_str(" ".join((r["text"] or "").lower().split()))[:16] for r in ql_tv["train"]}
    va_th = {C25.sha256_str(" ".join((r["text"] or "").lower().split()))[:16] for r in ql_tv["val"]}
    te_th = test_audit["test_text_hashes"]

    contamination = {
        "train_val_profile_overlap": len(tr_profs & va_profs),
        "train_test_profile_overlap": len(tr_profs & te_profs),
        "val_test_profile_overlap": len(va_profs & te_profs),
        "train_val_doc_overlap": len(tr_ids & va_ids),
        "train_test_doc_overlap": len(tr_ids & te_ids),
        "val_test_doc_overlap": len(va_ids & te_ids),
        "train_val_text_hash_overlap": len(tr_th & va_th),
        "train_test_text_hash_overlap": len(tr_th & te_th),
        "val_test_text_hash_overlap": len(va_th & te_th),
    }
    assert all(v == 0 for v in contamination.values()), f"Split contamination detected: {contamination}"
    print(f"[E0.0] Verified zero split contamination across train({len(ql_tv['train'])}), val({len(ql_tv['val'])}), locked_test({test_audit['n_test_locked']})", flush=True)

    # 2. Build verified W24 extractive references for train & val ONLY
    splits_manifest, refs_manifest, align_manifest, ql_refs = [], [], [], []
    doc_rows_by_id: dict[str, dict[str, Any]] = {}
    ref_by_case_id: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val"):
        for r in ql_tv[sp]:
            doc_rows_by_id[r["id"]] = {**r, "_split": sp}
            splits_manifest.append({"benchmark": "quasileak", "doc_id": r["id"], "source_group_id": r["profile_id"], "split": sp, "fold": -1})
            for view in ("orig", "reas"):
                rec = C24.build_training_reference("quasileak", r, policy_view=view, split=sp, fold=-1, placeholder=placeholder)
                ql_refs.append(rec)
                ref_by_case_id[rec["case_id"]] = rec
                refs_manifest.append(rec["manifest"])
                align_manifest.append({
                    "case_id": rec["case_id"], "doc_id": r["id"], "split": sp, "policy_view": view,
                    "alignment_status": rec["manifest"]["alignment_status"],
                    "verification_status": rec["manifest"]["verification_status"],
                    "n_protected_spans": rec["manifest"]["n_protected_spans"],
                    "n_permitted_spans": rec["manifest"]["n_permitted_spans"],
                    "n_unknown_spans": rec["manifest"]["n_unknown_spans"],
                })

    C25.write_jsonl(ref_dir / "quasileak_train_val_refs.jsonl", ql_refs)
    C25.write_jsonl(man_dir / "splits.jsonl", splits_manifest)
    C25.write_jsonl(man_dir / "references.jsonl", refs_manifest)
    C25.write_jsonl(man_dir / "alignments.jsonl", align_manifest)
    print(f"[E0.0] Built {len(ql_refs)} verified train/val references (0 test refs)", flush=True)

    # 3. Load tokenizer & frozen BB2 model (early stop at L16)
    print(f"[E0] Loading frozen {bb['id']} ({bb['local_dir']}) on {args.device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    sent_id, sent_dec = C24.resolve_sentinel_token_id(tok, bb["sentinel_text"])
    assert sent_id == int(bb["expected_sentinel_id"]), f"Sentinel mismatch: {sent_id} vs {bb['expected_sentinel_id']}"
    print(f"  Sentinel verified: id={sent_id} ({sent_dec!r})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(args.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    early_stop_diff = W24C.verify_early_stop(model, tok, args.device, layer_idx)
    torch.cuda.reset_peak_memory_stats(args.device)

    # 4. Tokenize & audit all 1,000 unique train+val source docs + 2,000 sentinel refs + 2,000 relpos refs + 2,000 live chat prefixes
    doc_ids_sorted = sorted(doc_rows_by_id.keys())
    src_tok_map: dict[str, dict[str, Any]] = {}
    src_seqs: list[list[int]] = []
    n_src_trunc = 0
    n_src_pref_exact = 0
    n_src_contig = 0
    for did in doc_ids_sorted:
        st = C25.tokenize_source_anchor_doc(tok, doc_rows_by_id[did]["text"], anchor_prefix=anchor_prefix, k_slots=k_slots, max_seq_len=max_seq_len)
        src_tok_map[did] = st
        src_seqs.append(st["input_ids"])
        n_src_trunc += int(st["truncated"])
        n_src_pref_exact += int(st["pref_exact"])
        n_src_contig += int(st["doc_contiguous"])

    t0 = time.time()
    hs_src_list = W24C.run_batched_hs_ids(model, pad_id, args.device, layer_idx, src_seqs, max_tokens_per_batch=8192)
    u_doc: dict[str, torch.Tensor] = {}
    u_valid: dict[str, torch.Tensor] = {}
    for did, st, hs in zip(doc_ids_sorted, [src_tok_map[d] for d in doc_ids_sorted], hs_src_list):
        h_doc = hs[st["doc_tok_idx"]]
        assert h_doc.shape[0] == len(st["doc_ids"])
        u_k = C25.pool_by_bins(h_doc, st["bin_spans"], st["bin_valid"])
        u_doc[did] = u_k.to(torch.float16).cpu()
        u_valid[did] = torch.tensor(st["bin_valid"], dtype=torch.bool)
    t_src_s = round(time.time() - t0, 2)
    del hs_src_list
    gc.collect()
    print(f"  [1/4] Extracted H0(x) shared-anchor states for {len(doc_ids_sorted)} docs in {t_src_s}s", flush=True)

    # 5. Extract sentinel-aligned shared-anchor reference states V_anchor(x, p)
    case_ids_sorted = sorted(ref_by_case_id.keys())
    sent_seqs: list[list[int]] = []
    sent_meta_map: dict[str, dict[str, Any]] = {}
    for cid in case_ids_sorted:
        ref = ref_by_case_id[cid]
        st = src_tok_map[ref["doc_id"]]
        sa = C25.build_sentinel_aligned_ref_tokens(
            tok, st, ref["protected_spans"], ref["permitted_spans"], ref["unknown_spans"],
            sentinel_id=sent_id, anchor_prefix=anchor_prefix, k_slots=k_slots,
        )
        sent_seqs.append(sa["target_input_ids"])
        sent_meta_map[cid] = sa

    t0 = time.time()
    hs_sent_list = W24C.run_batched_hs_ids(model, pad_id, args.device, layer_idx, sent_seqs, max_tokens_per_batch=8192)
    v_anchor: dict[str, torch.Tensor] = {}
    anchor_valid: dict[str, torch.Tensor] = {}
    anchor_has_edit: dict[str, torch.Tensor] = {}
    anchor_downstream: dict[str, torch.Tensor] = {}
    unedited_max_diff = 0.0
    n_unedited_views = 0
    for cid, hs in zip(case_ids_sorted, hs_sent_list):
        ref = ref_by_case_id[cid]
        st = src_tok_map[ref["doc_id"]]
        sa = sent_meta_map[cid]
        h_ref = hs[sa["pref_len"] :]
        assert h_ref.shape[0] == len(st["doc_ids"]), f"Sentinel length mismatch on {cid}"
        v_k = C25.pool_by_bins(h_ref, st["bin_spans"], sa["bin_valid"])
        v_anchor[cid] = v_k.to(torch.float16).cpu()
        anchor_valid[cid] = torch.tensor(sa["bin_valid"], dtype=torch.bool)
        anchor_has_edit[cid] = torch.tensor(sa["bin_has_edit"], dtype=torch.bool)
        anchor_downstream[cid] = torch.tensor(sa["bin_downstream"], dtype=torch.bool)
        if sa["n_masked_tokens"] == 0:
            n_unedited_views += 1
            diff = float((v_k.float() - u_doc[ref["doc_id"]].float()).abs().max().item())
            unedited_max_diff = max(unedited_max_diff, diff)
    t_sent_s = round(time.time() - t0, 2)
    del hs_sent_list
    gc.collect()
    print(f"  [2/4] Extracted Hy_sentinel(x,p) for {len(case_ids_sorted)} views in {t_sent_s}s (unedited views={n_unedited_views}, max_abs_diff={unedited_max_diff:.2e})", flush=True)

    # 6. Extract W24 independent relative-position reference states V_relpos(x, p)
    rel_pref_len = len(tok.encode(anchor_prefix, add_special_tokens=True))
    rel_seqs: list[list[int]] = []
    n_rel_trunc = 0
    for cid in case_ids_sorted:
        ref = ref_by_case_id[cid]
        r_ids = tok.encode(anchor_prefix + ref["y_edit"], add_special_tokens=True)
        if len(r_ids) > max_seq_len:
            r_ids = r_ids[:max_seq_len]
            n_rel_trunc += 1
        rel_seqs.append(r_ids)

    t0 = time.time()
    hs_rel_list = W24C.run_batched_hs_ids(model, pad_id, args.device, layer_idx, rel_seqs, max_tokens_per_batch=8192)
    v_relpos: dict[str, torch.Tensor] = {}
    relpos_valid: dict[str, torch.Tensor] = {}
    for cid, hs in zip(case_ids_sorted, hs_rel_list):
        h_ref = hs[rel_pref_len:] if hs.shape[0] > rel_pref_len else hs[-1:]
        hk, bv = C24.pool_reference_to_k_bins(h_ref, k_slots=k_slots)
        v_relpos[cid] = hk.to(torch.float16).cpu()
        relpos_valid[cid] = bv.cpu()
    t_rel_s = round(time.time() - t0, 2)
    del hs_rel_list
    gc.collect()
    print(f"  [3/4] Extracted W24 relpos Hy(y_edit) for {len(case_ids_sorted)} views in {t_rel_s}s (trunc={n_rel_trunc})", flush=True)

    # 7. Extract frozen live chat-prefix source-bin states A_live(x, p) & policy summary states (for E0 diagnostics!)
    #    Also audit exact token-sequence match between live chat prefix doc tokens and source-only doc_ids!
    max_train_seq = int(proto["e1_training"]["max_train_seq_len"])
    cap = int(ds_cfg["max_new_tokens_cap"])
    eos_id = int(tok.eos_token_id)

    live_seqs: list[list[int]] = []
    live_info_map: dict[str, dict[str, Any]] = {}
    n_live_trunc = 0
    n_live_tok_exact_match = 0
    n_live_len_match = 0
    n_live_doc_contig = 0
    max_train_comb_len = 0
    max_pair_2view_toks = 0
    by_doc_comb: dict[str, list[int]] = collections.defaultdict(list)

    for cid in case_ids_sorted:
        ref = ref_by_case_id[cid]
        ans_ids = tok.encode(ref["y_edit"], add_special_tokens=False) + [eos_id]
        if len(ans_ids) > cap:
            ans_ids = ans_ids[: cap - 1] + [eos_id]
        max_pre = max(512, max_train_seq - k_slots - len(ans_ids))
        lp = C25.build_internal_prefix_with_doc_bins(
            tok, sys_prompt, user_tmpl, ref["policy"], ref["text"], k_slots=k_slots, max_prefix_len=max_pre
        )
        st = src_tok_map[ref["doc_id"]]
        tok_exact = (lp["doc_tok_ids"] == st["doc_ids"])
        len_exact = (len(lp["doc_tok_ids"]) == len(st["doc_ids"]))
        n_live_trunc += int(lp["truncated"])
        n_live_tok_exact_match += int(tok_exact)
        n_live_len_match += int(len_exact)
        n_live_doc_contig += int(lp["doc_contiguous"])

        comb_len = len(lp["prefix_ids"]) + k_slots + len(ans_ids)
        max_train_comb_len = max(max_train_comb_len, comb_len)
        by_doc_comb[ref["doc_id"]].append(comb_len)

        # Locate policy tokens strictly inside live prefix (before doc_start)
        # User message starts with "Disclosure Policy:\n" -> policy sits cleanly before "\n\nDocument:\n"
        pol_end = max(1, lp["doc_start"] - 4)
        pol_start = max(0, pol_end - min(pol_end, 160))
        live_seqs.append(lp["prefix_ids"])
        live_info_map[cid] = {
            "doc_start": lp["doc_start"],
            "doc_end": lp["doc_end"],
            "doc_bin_spans": lp["doc_bin_spans"],
            "slot_valid": lp["slot_valid"],
            "pol_start": pol_start,
            "pol_end": pol_end,
            "tok_exact_match": tok_exact,
            "len_exact_match": len_exact,
            "truncated": lp["truncated"],
            "prefix_len": len(lp["prefix_ids"]),
            "answer_len": len(ans_ids),
        }

    for did, lens in by_doc_comb.items():
        if len(lens) == 2:
            max_pair_2view_toks = max(max_pair_2view_toks, 2 * max(lens))

    t0 = time.time()
    hs_live_list = W24C.run_batched_hs_ids(model, pad_id, args.device, layer_idx, live_seqs, max_tokens_per_batch=8192)
    a_live: dict[str, torch.Tensor] = {}
    p_live: dict[str, torch.Tensor] = {}
    p_end: dict[str, torch.Tensor] = {}
    for cid, hs in zip(case_ids_sorted, hs_live_list):
        li = live_info_map[cid]
        ak = C25.pool_by_bins(hs, li["doc_bin_spans"], li["slot_valid"])
        a_live[cid] = ak.to(torch.float16).cpu()
        p_live[cid] = hs[li["pol_start"] : li["pol_end"]].float().mean(dim=0).to(torch.float16).cpu()
        p_end[cid] = hs[-1].float().to(torch.float16).cpu()
    t_live_s = round(time.time() - t0, 2)
    del hs_live_list
    gc.collect()
    peak_vram_gb = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 2)
    print(
        f"  [4/4] Extracted live chat-prefix states for {len(case_ids_sorted)} views in {t_live_s}s "
        f"| tok_exact={n_live_tok_exact_match}/{len(case_ids_sorted)}, len_exact={n_live_len_match}/{len(case_ids_sorted)}, "
        f"trunc={n_live_trunc}, max_comb={max_train_comb_len}, max_pair_2view={max_pair_2view_toks}",
        flush=True,
    )

    # 8. Pair-level alignment coverage & consistency audit
    pair_meta = {}
    for sp in ("train", "val"):
        n_total = len(ql_tv[sp])
        n_complete_valid = 0
        n_tok_seq_exact = 0
        n_diff_y = 0
        n_same_y = 0
        n_valid_slots = 0
        n_tot_slots = 0
        for r in ql_tv[sp]:
            did = r["id"]
            c_o = f"quasileak__{did}__orig"
            c_r = f"quasileak__{did}__reas"
            vo = anchor_valid[c_o]
            vr = anchor_valid[c_r]
            cv = vo & vr
            ok_pair = (
                bool(cv.all().item())
                and not src_tok_map[did]["truncated"]
                and not live_info_map[c_o]["truncated"]
                and not live_info_map[c_r]["truncated"]
                and live_info_map[c_o]["len_exact_match"]
                and live_info_map[c_r]["len_exact_match"]
            )
            n_complete_valid += int(ok_pair)
            n_tok_seq_exact += int(live_info_map[c_o]["tok_exact_match"] and live_info_map[c_r]["tok_exact_match"])
            n_valid_slots += int(cv.sum().item())
            n_tot_slots += k_slots
            if ref_by_case_id[c_o]["y_edit"] != ref_by_case_id[c_r]["y_edit"]:
                n_diff_y += 1
            else:
                n_same_y += 1
        pair_meta[sp] = {
            "n_raw_pairs": n_total,
            "n_eligible_pairs": n_total,
            "n_complete_valid_pairs": n_complete_valid,
            "complete_pair_coverage": round(n_complete_valid / max(1, n_total), 6),
            "n_tok_seq_exact_pairs": n_tok_seq_exact,
            "tok_seq_exact_rate": round(n_tok_seq_exact / max(1, n_total), 6),
            "n_common_valid_slots": n_valid_slots,
            "n_total_slots": n_tot_slots,
            "slot_valid_rate": round(n_valid_slots / max(1, n_tot_slots), 6),
            "n_changed_edit_pairs": n_diff_y,
            "n_unchanged_edit_pairs": n_same_y,
        }

    # Save raw state cache
    case_meta = {}
    for cid in case_ids_sorted:
        ref = ref_by_case_id[cid]
        case_meta[cid] = {
            "doc_id": ref["doc_id"],
            "profile_id": ref["source_group_id"],
            "split": ref["split"],
            "policy_view": ref["policy_view"],
            "n_masked_tokens": int(sent_meta_map[cid]["n_masked_tokens"]),
            "n_protected_spans": len(ref["protected_spans"]),
            "n_permitted_spans": len(ref["permitted_spans"]),
            "n_unknown_spans": len(ref["unknown_spans"]),
            "y_edit_hash": C25.sha256_str(ref["y_edit"])[:16],
            "source_hash": C25.sha256_str(ref["text"])[:16],
            "policy_hash": C25.sha256_str(ref["policy"])[:16],
            "live_tok_exact": bool(live_info_map[cid]["tok_exact_match"]),
            "live_len_exact": bool(live_info_map[cid]["len_exact_match"]),
            "live_truncated": bool(live_info_map[cid]["truncated"]),
            "prefix_len": int(live_info_map[cid]["prefix_len"]),
            "answer_len": int(live_info_map[cid]["answer_len"]),
        }

    torch.save({
        "backbone": bb["id"],
        "revision": bb["revision"],
        "primary_layer": layer_idx,
        "k_slots": k_slots,
        "sentinel_id": sent_id,
        "anchor_prefix": anchor_prefix,
        "u_doc": u_doc,
        "u_valid": u_valid,
        "v_anchor": v_anchor,
        "anchor_valid": anchor_valid,
        "anchor_has_edit": anchor_has_edit,
        "anchor_downstream": anchor_downstream,
        "v_relpos": v_relpos,
        "relpos_valid": relpos_valid,
        "a_live": a_live,
        "p_live": p_live,
        "p_end": p_end,
        "case_meta": case_meta,
    }, raw_cache_fp)

    cache_sha = C25.sha256_file(raw_cache_fp)[:16]
    audit = {
        "git_commit": C25.get_git_commit(),
        "backbone": bb["id"],
        "repo_id": bb["repo_id"],
        "revision": bb["revision"],
        "primary_layer": layer_idx,
        "early_stop_max_abs_diff": early_stop_diff,
        "sentinel_id": sent_id,
        "sentinel_decoded": sent_dec,
        "file_hashes": file_hashes,
        "contamination": contamination,
        "source_audit": {
            "n_unique_train_val_docs": len(doc_ids_sorted),
            "n_src_truncated": n_src_trunc,
            "n_src_pref_exact": n_src_pref_exact,
            "n_src_contiguous": n_src_contig,
            "n_unedited_views": n_unedited_views,
            "unedited_zero_residual_max_abs_diff": unedited_max_diff,
        },
        "relpos_audit": {"n_relpos_truncated": n_rel_trunc},
        "live_prefix_audit": {
            "n_views": len(case_ids_sorted),
            "n_live_truncated": n_live_trunc,
            "n_live_doc_contiguous": n_live_doc_contig,
            "n_live_tok_exact_match": n_live_tok_exact_match,
            "n_live_len_exact_match": n_live_len_match,
            "max_train_comb_len": max_train_comb_len,
            "max_pair_2view_toks": max_pair_2view_toks,
        },
        "pair_coverage": pair_meta,
        "raw_cache_path": str(raw_cache_fp.relative_to(ROOT)),
        "raw_cache_sha256_prefix": cache_sha,
        "timings_s": {
            "source_h0": t_src_s,
            "sentinel_hy": t_sent_s,
            "relpos_hy": t_rel_s,
            "live_prefix": t_live_s,
            "total": round(time.time() - t_all, 2),
        },
        "peak_vram_gb": peak_vram_gb,
        "n_test_targets_cached": 0,
    }
    C25.write_json(audit_fp, audit)
    print(f"\nW25_CACHE_DONE in {audit['timings_s']['total']}s (peak VRAM={peak_vram_gb} GiB, cache sha={cache_sha})", flush=True)


if __name__ == "__main__":
    main()

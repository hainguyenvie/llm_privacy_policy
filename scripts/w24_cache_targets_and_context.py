"""Week 24 Frozen Context & Target Representation Caching (External E1 + Internal E2).

Runs frozen backbone (BB2 or BB1) with early-stop hook at primary_layer (no layers > l, no lm_head),
strictly eval() + torch.no_grad() + bfloat16, producing:
  1. External frozen context states (H_doc, H_pol) per split:
       runs/w24/targets/{bb}/ext_ctx_{bench}_{split}.pt
  2. External dense sentinel-aligned target latents Z_star (d=256 train-fitted PCA):
       runs/w24/targets/{bb}/ext_tgt_{bench}.pt
  3. Internal K=16 relative-position binned target latents Z_star_K (d=256 train-fitted PCA):
       runs/w24/targets/{bb}/int_tgt_{bench}.pt
  4. Audit & cache hash manifest:
       reports/week24_data/targets/{bb}_target_manifest.json

Zero test targets are ever encoded or used to fit PCA. For 5-fold OOF datasets (Privasis, RedacBench),
each outer fold f has its own PCA fitted strictly on inner-train folds (fold not in {f, (f+1)%5}).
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

import w23_common as C23  # noqa: E402
import w24_common as C24  # noqa: E402


class _EarlyStop(Exception):
    pass


@torch.no_grad()
def forward_layer_hs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, layer_idx: int) -> torch.Tensor:
    """Bit-for-bit identical to model(..., output_hidden_states=True).hidden_states[layer_idx] without computing > layer_idx."""
    cap: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        cap.append(h.detach())
        raise _EarlyStop()

    handle = model.model.layers[layer_idx - 1].register_forward_hook(_hook)
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _EarlyStop:
        pass
    finally:
        handle.remove()
    assert cap, f"Early-stop hook failed at layer {layer_idx}"
    return cap[0]


def verify_early_stop(model, tok, device: str, layer_idx: int) -> float:
    enc = tok(["Policy sanitization verification sentence."], return_tensors="pt", add_special_tokens=True)
    ids = enc["input_ids"].to(device)
    am = enc["attention_mask"].to(device)
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[layer_idx].float()
        got = forward_layer_hs(model, ids, am, layer_idx).float()
        diff = float((ref - got).abs().max().item())
    assert diff < 1e-4, f"Early-stop mismatch: {diff}"
    print(f"  [Verified early-stop L{layer_idx}] max_abs_diff={diff:.2e}", flush=True)
    return diff


@torch.no_grad()
def run_batched_hs_ids(
    model,
    pad_id: int,
    device: str,
    layer_idx: int,
    id_seqs: list[list[int]],
    max_tokens_per_batch: int = 8192,
) -> list[torch.Tensor]:
    """Length-sorted dynamic-batch extraction returning per-sequence CPU fp16 hidden states [L_i, D]."""
    n = len(id_seqs)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: len(id_seqs[i]))
    results: list[torch.Tensor | None] = [None] * n
    idx = 0
    while idx < n:
        cur_max = len(id_seqs[order[idx]])
        bs = max(1, min(16, max_tokens_per_batch // max(1, cur_max)))
        # Ensure max length in batch doesn't exceed budget
        batch_i = [order[idx]]
        idx += 1
        while idx < n and len(batch_i) < bs:
            cand_l = len(id_seqs[order[idx]])
            if cand_l * (len(batch_i) + 1) > max_tokens_per_batch:
                break
            batch_i.append(order[idx])
            idx += 1

        max_l = max(len(id_seqs[i]) for i in batch_i)
        ids_t = torch.full((len(batch_i), max_l), pad_id, dtype=torch.long, device=device)
        am_t = torch.zeros((len(batch_i), max_l), dtype=torch.long, device=device)
        for bi, orig_i in enumerate(batch_i):
            seq = id_seqs[orig_i]
            ids_t[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            am_t[bi, : len(seq)] = 1

        hs = forward_layer_hs(model, ids_t, am_t, layer_idx)  # [B, max_l, D] bf16
        for bi, orig_i in enumerate(batch_i):
            L = len(id_seqs[orig_i])
            results[orig_i] = hs[bi, :L].to(torch.float16).cpu()
        del ids_t, am_t, hs
    return results  # type: ignore


def build_benchmark_items(bench: str, proto: dict[str, Any], sm: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (all_eval_items_for_ctx, ref_map_by_case_id) across train/val/test without ever adding test refs."""
    ref_dir = ROOT / proto["runs_dir"] / "references"
    refs = C24.load_jsonl(ref_dir / f"{bench}_refs.jsonl")
    ref_map = {r["case_id"]: r for r in refs}

    items: list[dict[str, Any]] = []
    if bench == "quasileak":
        ql = C23.load_quasileak_records(ROOT, sm)
        for sp in ("train", "val", "test"):
            for r in ql[sp]:
                for view, ik in [("orig", "instruction_original"), ("reas", "instruction_reassigned")]:
                    cid = f"quasileak__{r['id']}__{view}"
                    items.append({
                        "case_id": cid, "doc_id": r["id"], "source_group_id": r["profile_id"],
                        "split": sp, "fold": -1, "policy_view": view,
                        "text": r["text"], "policy": r[ik],
                    })
    elif bench == "privasis":
        pz = C23.load_privasis_records(ROOT, sm)
        for r in pz:
            for view, ik in [("base", "base_instruction"), ("smoothed", "smoothed_instruction")]:
                cid = f"privasis__{r['id']}__{view}"
                items.append({
                    "case_id": cid, "doc_id": r["id"], "source_group_id": r["id"],
                    "split": "oof", "fold": int(r["fold"]), "policy_view": view,
                    "text": r["text"], "policy": r[ik],
                })
    elif bench == "redacbench":
        rb = C23.load_redacbench_records(ROOT, sm)
        for r in rb:
            cid = f"redacbench__{r['id']}__default"
            items.append({
                "case_id": cid, "doc_id": r["id"], "source_group_id": r["id"],
                "split": "oof", "fold": int(r["fold"]), "policy_view": "default",
                "text": r["text"], "policy": r["instruction"],
            })
    elif bench == "peep":
        peep = C23.load_peep_records(ROOT, sm)
        for sp in ("train", "val", "test"):
            for r in peep[sp]:
                cid = f"peep__{r['id']}__default"
                items.append({
                    "case_id": cid, "doc_id": r["id"], "source_group_id": r["id"],
                    "split": sp, "fold": -1, "policy_view": "default",
                    "text": r["text"], "policy": r["instruction"],
                })
    else:
        raise ValueError(bench)
    return items, ref_map


def cache_one_benchmark(
    bench: str,
    bb_name: str,
    model,
    tok,
    sentinel_id: int,
    device: str,
    proto: dict[str, Any],
    sm: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.time()
    bb = proto["backbones"][bb_name]
    layer_idx = int(bb["primary_layer"])
    max_seq_len = int(bb["max_seq_len"])
    max_pol_toks = int(proto["external_jepa"]["max_pol_tokens"])
    ref_prefix = proto["prompts"]["target_reference_template"]
    k_slots = int(proto["internal_jepa"]["num_query_slots"])
    latent_dim = int(proto["jepa_common"]["latent_dim"])
    pca_eps = float(proto["jepa_common"]["pca_eps"])
    pad_id = int(tok.pad_token_id)

    items, ref_map = build_benchmark_items(bench, proto, sm)
    print(f"\n=== [{bb_name} / {bench}] Caching {len(items)} context items & {len(ref_map)} train/val targets ===", flush=True)

    # Check if already cached
    split_names = sorted({it["split"] for it in items})
    ctx_files = {sp: out_dir / f"ext_ctx_{bench}_{sp}.pt" for sp in split_names}
    ext_tgt_fp = out_dir / f"ext_tgt_{bench}.pt"
    int_tgt_fp = out_dir / f"int_tgt_{bench}.pt"

    if all(fp.exists() for fp in ctx_files.values()) and ext_tgt_fp.exists() and int_tgt_fp.exists():
        print(f"  [{bb_name} / {bench}] Already cached -> skipping!", flush=True)
        return {"status": "CACHED_SKIP"}

    # 1. Tokenize all context items & extract frozen (H_doc, H_pol) per split
    by_split = collections.defaultdict(list)
    for it in items:
        by_split[it["split"]].append(it)

    # Keep tokenized train/val chunk doc_ids & labels for sentinel target encoding
    trainval_chunk_meta: list[dict[str, Any]] = []
    n_multi_chunk = 0
    n_pol_trunc = 0
    total_ctx_tokens = 0

    for sp in split_names:
        sp_items = by_split[sp]
        flat_seqs: list[list[int]] = []
        chunk_ptrs: list[tuple[int, int, dict[str, Any]]] = []
        tok_recs = []
        for idx_it, it in enumerate(sp_items):
            tk = C24.tokenize_external_pair(tok, it["policy"], it["text"], max_seq_len=max_seq_len, max_pol_tokens=max_pol_toks)
            if tk["n_chunks"] > 1:
                n_multi_chunk += 1
            if tk["policy_truncated"]:
                n_pol_trunc += 1
            tok_recs.append(tk)
            for ci, ch in enumerate(tk["chunks"]):
                flat_seqs.append(ch["input_ids"])
                total_ctx_tokens += len(ch["input_ids"])
                chunk_ptrs.append((idx_it, ci, ch))

        t_sp = time.time()
        hs_list = run_batched_hs_ids(model, pad_id, device, layer_idx, flat_seqs, max_tokens_per_batch=8192)
        print(f"  [{bench}:{sp}] Extracted {len(flat_seqs)} chunks ({len(sp_items)} items) in {time.time()-t_sp:.1f}s", flush=True)

        # Assemble per-item context records
        per_item_chunks: list[list[dict[str, Any]]] = [[] for _ in range(len(sp_items))]
        for (idx_it, ci, ch), h_seq in zip(chunk_ptrs, hs_list):
            it = sp_items[idx_it]
            h_pol = h_seq[ch["pol_tok_idx"]] if ch["pol_tok_idx"] else h_seq[:1]
            h_doc = h_seq[ch["doc_tok_idx"]]
            rec_c: dict[str, Any] = {
                "h_doc": h_doc,
                "h_pol": h_pol,
                "doc_offsets": ch["doc_offsets"],
                "char_start": ch["char_start"],
                "char_end": ch["char_end"],
            }
            # Attach training-only span alignments ONLY if case_id is in train/val ref_map (NEVER on heldout test!)
            ref = ref_map.get(it["case_id"])
            if ref is not None and sp != "test":
                al = C24.align_spans_to_doc_tokens(
                    ch["doc_offsets"], ref["protected_spans"], ref["permitted_spans"], ref["unknown_spans"], ref["cue_groups"]
                )
                rec_c["tok_label"] = torch.from_numpy(al["tok_label"].astype(np.int8))
                rec_c["tok_known"] = torch.from_numpy(al["tok_known"])
                rec_c["tok_cat"] = torch.from_numpy(al["tok_cat"].astype(np.int8))
                rec_c["aligned_groups"] = al["aligned_groups"]
                trainval_chunk_meta.append({
                    "case_id": it["case_id"],
                    "chunk_idx": ci,
                    "split": sp,
                    "fold": it["fold"],
                    "doc_ids": ch["doc_ids"],
                    "tok_label": al["tok_label"],
                    "tok_known": al["tok_known"],
                })
            per_item_chunks[idx_it].append(rec_c)

        saved_items = []
        for idx_it, it in enumerate(sp_items):
            saved_items.append({
                "case_id": it["case_id"],
                "doc_id": it["doc_id"],
                "source_group_id": it["source_group_id"],
                "split": sp,
                "fold": it["fold"],
                "policy_view": it["policy_view"],
                "chunks": per_item_chunks[idx_it],
            })
        torch.save(saved_items, ctx_files[sp])
        del hs_list, saved_items, per_item_chunks
        gc.collect()

    # 2. External Dense Sentinel-Aligned Target Encoding (E_target on sentinel-masked token IDs ONLY!)
    t_et = time.time()
    ext_tgt_seqs: list[list[int]] = []
    ext_pref_lens: list[int] = []
    for cm in trainval_chunk_meta:
        s_ids, p_len = C24.build_sentinel_target_sequence(tok, cm["doc_ids"], cm["tok_label"], sentinel_id, ref_prefix=ref_prefix)
        ext_tgt_seqs.append(s_ids)
        ext_pref_lens.append(p_len)

    hs_ext_tgt = run_batched_hs_ids(model, pad_id, device, layer_idx, ext_tgt_seqs, max_tokens_per_batch=8192)
    h_doc_tgts = [h[p_len:] for h, p_len in zip(hs_ext_tgt, ext_pref_lens)]
    for h_t, cm in zip(h_doc_tgts, trainval_chunk_meta):
        assert h_t.shape[0] == len(cm["doc_ids"]), f"Target len mismatch: {h_t.shape[0]} vs {len(cm['doc_ids'])}"
    print(f"  [{bench}] Encoded {len(h_doc_tgts)} external sentinel targets in {time.time()-t_et:.1f}s", flush=True)

    ext_stats: dict[str, Any] = {}
    if bench in ("quasileak", "peep"):
        # Fit PCA strictly on split == 'train'
        tr_vecs = [h[cm["tok_known"]].float() for h, cm in zip(h_doc_tgts, trainval_chunk_meta) if cm["split"] == "train" and cm["tok_known"].any()]
        tr_cat = torch.cat(tr_vecs, dim=0)
        pca = C24.TrainPCAProjector(out_dim=latent_dim, eps=pca_eps).fit(tr_cat)
        z_map = {}
        z_tr_sample = []
        for h, cm in zip(h_doc_tgts, trainval_chunk_meta):
            z = pca.transform(h).to(torch.float16).cpu()
            z_map[(cm["case_id"], cm["chunk_idx"])] = z
            if cm["split"] == "train" and len(z_tr_sample) < 128:
                z_tr_sample.append(z[cm["tok_known"]].float())
        z_samp = torch.cat(z_tr_sample, dim=0)
        if z_samp.shape[0] > 4096:
            z_samp = z_samp[:4096]
        pca_sd = pca.state_dict()
        pca_hash = C24.sha256_tensor_dict(pca_sd)[:16]
        ext_stats = {
            "pca_mode": "single_train_split",
            "pca_hash": pca_hash,
            "explained_var_ratio": round(pca.explained_var_ratio, 4),
            "target_mean_var": round(float(z_samp.var(dim=0).mean().item()), 4),
            "target_eff_rank": round(C24.compute_effective_rank(z_samp), 2),
        }
        torch.save({"mode": "projected", "pca": pca_sd, "pca_hash": pca_hash, "z_map": z_map, "stats": ext_stats}, ext_tgt_fp)
    else:
        # 5-fold OOF (Privasis, RedacBench): fit 5 fold-specific PCAs strictly on inner-train folds (fold not in {f, (f+1)%5})!
        h_map = {(cm["case_id"], cm["chunk_idx"]): h for h, cm in zip(h_doc_tgts, trainval_chunk_meta)}
        fold_pcas = {}
        fold_hashes = {}
        fold_evr = {}
        for f in range(5):
            val_f = (f + 1) % 5
            tr_vecs = [h[cm["tok_known"]].float() for h, cm in zip(h_doc_tgts, trainval_chunk_meta) if cm["fold"] not in (f, val_f) and cm["tok_known"].any()]
            tr_cat = torch.cat(tr_vecs, dim=0)
            pca_f = C24.TrainPCAProjector(out_dim=latent_dim, eps=pca_eps).fit(tr_cat)
            sd_f = pca_f.state_dict()
            fold_pcas[f] = sd_f
            fold_hashes[str(f)] = C24.sha256_tensor_dict(sd_f)[:16]
            fold_evr[str(f)] = round(pca_f.explained_var_ratio, 4)
        # Measure fold-0 inner-train target stats
        pca0 = C24.TrainPCAProjector.from_state_dict(fold_pcas[0])
        z_s = torch.cat([pca0.transform(h[cm["tok_known"]]).float() for h, cm in zip(h_doc_tgts, trainval_chunk_meta) if cm["fold"] not in (0, 1)][:64], dim=0)[:4096]
        ext_stats = {
            "pca_mode": "5fold_inner_train_only",
            "pca_hashes": fold_hashes,
            "explained_var_ratio": fold_evr,
            "target_mean_var_f0": round(float(z_s.var(dim=0).mean().item()), 4),
            "target_eff_rank_f0": round(C24.compute_effective_rank(z_s), 2),
        }
        torch.save({"mode": "raw_plus_fold_pcas", "fold_pcas": fold_pcas, "fold_hashes": fold_hashes, "h_map": h_map, "stats": ext_stats}, ext_tgt_fp)
    del hs_ext_tgt, h_doc_tgts
    gc.collect()

    # 3. Internal K=16 Reference-Only Target Encoding (E_target on rendered y_edit ONLY!)
    t_it = time.time()
    ref_list = sorted(ref_map.values(), key=lambda r: r["case_id"])
    int_seqs: list[list[int]] = []
    int_pref_len = len(tok.encode(ref_prefix, add_special_tokens=True))
    for r in ref_list:
        r_ids = tok.encode(ref_prefix + r["y_edit"], add_special_tokens=True)
        if len(r_ids) > max_seq_len:
            r_ids = r_ids[:max_seq_len]
        int_seqs.append(r_ids)

    hs_int_tgt = run_batched_hs_ids(model, pad_id, device, layer_idx, int_seqs, max_tokens_per_batch=8192)
    hk_list, bv_list = [], []
    for h_full in hs_int_tgt:
        h_ref = h_full[int_pref_len:] if h_full.shape[0] > int_pref_len else h_full[-1:]
        hk, bv = C24.pool_reference_to_k_bins(h_ref, k_slots=k_slots)
        hk_list.append(hk.to(torch.float16).cpu())
        bv_list.append(bv.cpu())
    print(f"  [{bench}] Encoded {len(ref_list)} internal K={k_slots} targets in {time.time()-t_it:.1f}s", flush=True)

    int_stats: dict[str, Any] = {}
    if bench in ("quasileak", "peep"):
        tr_vecs = [hk[bv].float() for r, hk, bv in zip(ref_list, hk_list, bv_list) if r["split"] == "train" and bv.any()]
        pca_i = C24.TrainPCAProjector(out_dim=latent_dim, eps=pca_eps).fit(torch.cat(tr_vecs, dim=0))
        zk_map = {}
        bv_map = {}
        z_s = []
        for r, hk, bv in zip(ref_list, hk_list, bv_list):
            zk = pca_i.transform(hk).to(torch.float16).cpu()
            zk[~bv] = 0.0
            zk_map[r["case_id"]] = zk
            bv_map[r["case_id"]] = bv
            if r["split"] == "train":
                z_s.append(zk[bv].float())
        z_cat = torch.cat(z_s, dim=0)[:4096]
        sd_i = pca_i.state_dict()
        ihash = C24.sha256_tensor_dict(sd_i)[:16]
        int_stats = {
            "pca_mode": "single_train_split",
            "pca_hash": ihash,
            "explained_var_ratio": round(pca_i.explained_var_ratio, 4),
            "target_mean_var": round(float(z_cat.var(dim=0).mean().item()), 4),
            "target_eff_rank": round(C24.compute_effective_rank(z_cat), 2),
            "empty_bin_frac": round(1.0 - float(torch.stack(bv_list).float().mean().item()), 6),
        }
        torch.save({"mode": "single", "pca": sd_i, "pca_hash": ihash, "z_k": zk_map, "bin_valid": bv_map, "stats": int_stats}, int_tgt_fp)
    else:
        fold_pcas_i = {}
        fold_hashes_i = {}
        fold_evr_i = {}
        zk_by_fold: dict[int, dict[str, torch.Tensor]] = {f: {} for f in range(5)}
        bv_map = {r["case_id"]: bv for r, bv in zip(ref_list, bv_list)}
        for f in range(5):
            val_f = (f + 1) % 5
            tr_vecs = [hk[bv].float() for r, hk, bv in zip(ref_list, hk_list, bv_list) if r["fold"] not in (f, val_f) and bv.any()]
            pca_f = C24.TrainPCAProjector(out_dim=latent_dim, eps=pca_eps).fit(torch.cat(tr_vecs, dim=0))
            sd_f = pca_f.state_dict()
            fold_pcas_i[f] = sd_f
            fold_hashes_i[str(f)] = C24.sha256_tensor_dict(sd_f)[:16]
            fold_evr_i[str(f)] = round(pca_f.explained_var_ratio, 4)
            for r, hk, bv in zip(ref_list, hk_list, bv_list):
                zk = pca_f.transform(hk).to(torch.float16).cpu()
                zk[~bv] = 0.0
                zk_by_fold[f][r["case_id"]] = zk
        z_cat = torch.cat([zk_by_fold[0][r["case_id"]][bv_map[r["case_id"]]].float() for r in ref_list if r["fold"] not in (0, 1)], dim=0)[:4096]
        int_stats = {
            "pca_mode": "5fold_inner_train_only",
            "pca_hashes": fold_hashes_i,
            "explained_var_ratio": fold_evr_i,
            "target_mean_var_f0": round(float(z_cat.var(dim=0).mean().item()), 4),
            "target_eff_rank_f0": round(C24.compute_effective_rank(z_cat), 2),
            "empty_bin_frac": round(1.0 - float(torch.stack(bv_list).float().mean().item()), 6),
        }
        torch.save({"mode": "5fold", "fold_pcas": fold_pcas_i, "fold_hashes": fold_hashes_i, "z_k_by_fold": zk_by_fold, "bin_valid": bv_map, "stats": int_stats}, int_tgt_fp)

    del hs_int_tgt, hk_list
    gc.collect()
    return {
        "status": "COMPLETED",
        "elapsed_s": round(time.time() - t0, 2),
        "n_ctx_items": len(items),
        "n_ref_items": len(ref_list),
        "n_multi_chunk_docs": n_multi_chunk,
        "n_pol_truncated_docs": n_pol_trunc,
        "total_ctx_tokens": total_ctx_tokens,
        "external_target": ext_stats,
        "internal_target": int_stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/w24_protocol.yaml")
    ap.add_argument("--backbone", default="BB2", choices=["BB1", "BB2"])
    ap.add_argument("--benchmarks", default="quasileak,privasis,redacbench,peep")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t_all = time.time()
    proto = C24.load_protocol(args.protocol)
    sm = json.loads((ROOT / "reports/week18_data/split_manifest.json").read_text(encoding="utf-8"))
    bb = proto["backbones"][args.backbone]

    out_dir = ROOT / proto["runs_dir"] / "targets" / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    man_dir = ROOT / proto["repo_data_dir"] / "targets"
    man_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading frozen {args.backbone} ({bb['local_dir']}) on {args.device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(bb["local_dir"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sent_id, sent_dec = C24.resolve_sentinel_token_id(tok, bb["sentinel_text"])
    print(f"  Sentinel: id={sent_id} ({sent_dec!r})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(bb["local_dir"], dtype=torch.bfloat16).to(args.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    verify_early_stop(model, tok, args.device, int(bb["primary_layer"]))

    summary = {
        "backbone": args.backbone,
        "repo_id": bb["repo_id"],
        "revision": bb["revision"],
        "primary_layer": bb["primary_layer"],
        "sentinel_id": sent_id,
        "sentinel_decoded": sent_dec,
        "benchmarks": {},
    }
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in benches:
        summary["benchmarks"][b] = cache_one_benchmark(b, args.backbone, model, tok, sent_id, args.device, proto, sm, out_dir)
        torch.cuda.empty_cache()

    summary["total_elapsed_s"] = round(time.time() - t_all, 2)
    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(args.device) / (1024 ** 3), 2)
    C24.write_json(man_dir / f"{args.backbone}_target_manifest.json", summary)
    print(f"\nW24_CACHE_DONE ({args.backbone}) in {summary['total_elapsed_s']}s, peak VRAM={summary['peak_vram_gb']} GiB", flush=True)


if __name__ == "__main__":
    main()

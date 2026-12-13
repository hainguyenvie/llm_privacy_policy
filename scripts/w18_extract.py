"""Week 18 Step E1a — Frozen Backbone Feature Extraction across Layouts N0, N1, N2, N3, and Standalone Policy Q.

Extracts strictly zero-decoding (eval mode, torch.no_grad(), deterministic forward passes) pooled unit features
across embedding layer 0 + 6 relative depths {25%, 50%, 65%, 75%, 85%, 100%} for frozen backbones B1 and B2.

Saves resumable per-(backbone, dataset) archives under runs/w18/features/<backbone>__<dataset>.pt
and updates reports/week18_data/feature_manifest.json.

Usage:
  python -u scripts/w18_extract.py --backbone B1 --device cuda:0 --datasets quasileak,privasis,peep,redacbench
  python -u scripts/w18_extract.py --backbone B2 --device cuda:1 --datasets quasileak,privasis,peep,redacbench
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

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WS = Path(os.environ.get("WS", str(ROOT)))
sys.path.insert(0, str(HERE))

import w18_common as C  # noqa: E402


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class MultiSpanPolicyToDocHeadExtractor:
    """Memory-safe O(N_pol * N_all) rectangular Policy-to-Doc attention head extractor
    supporting arbitrary multi-span unit token index sets (e.g., QuasiLeak groups, Privasis repeated attrs).
    """

    def __init__(self, model, probe_layers_1idx: list[int]):
        self.model = model
        self.layers = model.model.layers
        self.n_layers = len(self.layers)
        self.probe_layers_0idx = {l - 1 for l in probe_layers_1idx}
        self.probe_layers_order = [l - 1 for l in probe_layers_1idx]
        self.hooks = []

        self.pol_tok_start = 0
        self.doc_tok_start = 0
        self.doc_tok_end = 0
        self.unit_rel_toks: list[list[int]] = []

        self.head_scores: list[torch.Tensor | None] = [None] * self.n_layers
        self.pol_ctx: dict[int, torch.Tensor] = {}

        cfg = model.config
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads

    def register(self):
        self.remove()
        for l_idx, layer in enumerate(self.layers):
            h = layer.self_attn.register_forward_pre_hook(self._make_hook(l_idx), with_kwargs=True)
            self.hooks.append(h)

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def reset_pass(self, doc_t0: int, doc_t1: int, pol_t0: int, unit_tok_lists: list[list[int]]):
        self.doc_tok_start = doc_t0
        self.doc_tok_end = doc_t1
        self.pol_tok_start = pol_t0
        self.unit_rel_toks = [
            [t - doc_t0 for t in tlist if doc_t0 <= t < doc_t1]
            for tlist in unit_tok_lists
        ]
        self.head_scores = [None] * self.n_layers
        self.pol_ctx = {}

    def _pool_units(
        self,
        A_doc: torch.Tensor,          # [H, N_pol, N_doc] float32
        h_pol: torch.Tensor | None,   # [N_pol, D] float32
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        H, N_pol, N_doc = A_doc.shape
        U = len(self.unit_rel_toks)
        if U == 0:
            return (
                torch.empty((0, H, 3), dtype=torch.float16, device="cpu"),
                torch.empty((0, h_pol.shape[-1]), dtype=torch.float16, device="cpu") if h_pol is not None else None,
            )

        M = torch.zeros((N_doc, U), dtype=torch.float32, device=A_doc.device)
        inv_len = torch.ones((U,), dtype=torch.float32, device=A_doc.device)
        for ui, rtoks in enumerate(self.unit_rel_toks):
            if rtoks:
                M[rtoks, ui] = 1.0
                inv_len[ui] = 1.0 / float(len(rtoks))

        mass = torch.matmul(A_doc, M)  # [H, N_pol, U]
        max_pol_sum = mass.max(dim=1).values.transpose(0, 1)  # [U, H]
        last_tok_sum = mass[:, -1, :].transpose(0, 1)         # [U, H]
        mean_pol_mean = (mass.mean(dim=1).transpose(0, 1)) * inv_len[:, None]  # [U, H]
        scores = torch.stack([max_pol_sum, last_tok_sum, mean_pol_mean], dim=-1).to(torch.float16).cpu()

        pol_ctx = None
        if h_pol is not None:
            w = mass.mean(dim=0).transpose(0, 1)  # [U, N_pol]
            w_norm = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
            pol_ctx = torch.matmul(w_norm, h_pol).to(torch.float16).cpu()
        return scores, pol_ctx

    def _make_hook(self, l_idx: int):
        def pre_hook(module, args, kwargs):
            h_all = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", None)
            if h_all is None or pos_emb is None:
                return
            bsz, N, D = h_all.shape
            ps = self.pol_tok_start
            ds, de = self.doc_tok_start, self.doc_tok_end
            if ps >= N or de <= ds:
                return
            N_pol = N - ps
            h_pol_in = h_all[:, ps:, :]

            q = module.q_proj(h_pol_in).view(1, N_pol, self.n_heads, self.head_dim)
            if getattr(module, "q_norm", None) is not None:
                q = module.q_norm(q)
            q = q.transpose(1, 2)

            k = module.k_proj(h_all).view(1, N, self.n_kv_heads, self.head_dim)
            if getattr(module, "k_norm", None) is not None:
                k = module.k_norm(k)
            k = k.transpose(1, 2)

            cos, sin = pos_emb
            if cos.ndim == 2:
                cos = cos.unsqueeze(0)
                sin = sin.unsqueeze(0)
            cos_pol = cos[:, ps:, :].unsqueeze(1)
            sin_pol = sin[:, ps:, :].unsqueeze(1)
            q = (q * cos_pol) + (rotate_half(q) * sin_pol)
            k = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))

            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)

            scale = float(getattr(module, "scaling", 1.0 / math.sqrt(self.head_dim)))
            logits = torch.matmul(q[0].float(), k[0].float().transpose(-2, -1)) * scale
            q_pos = torch.arange(ps, N, device=logits.device)[:, None]
            k_pos = torch.arange(0, N, device=logits.device)[None, :]
            logits.masked_fill_((k_pos > q_pos).unsqueeze(0), -1e9)

            A = torch.softmax(logits, dim=-1)
            A_doc = A[:, :, ds:de]
            h_pol_ctx = h_pol_in[0].float() if l_idx in self.probe_layers_0idx else None
            sc, ctx = self._pool_units(A_doc, h_pol_ctx)
            self.head_scores[l_idx] = sc
            if l_idx in self.probe_layers_0idx:
                self.pol_ctx[l_idx] = ctx
            del logits, A, A_doc, q, k

        return pre_hook


def pool_unit_hidden(hs_stack: torch.Tensor, unit_tok_lists: list[list[int]]) -> tuple[torch.Tensor, list[bool]]:
    """hs_stack: [K, N, D] -> returns (pooled [U, K, D] FP16 CPU, valid_flags)."""
    K, N, D = hs_stack.shape
    U = len(unit_tok_lists)
    out = torch.zeros((U, K, D), dtype=torch.float16)
    valid = []
    for i, tlist in enumerate(unit_tok_lists):
        t_ok = [t for t in tlist if 0 <= t < N]
        if t_ok:
            out[i] = hs_stack[:, t_ok, :].float().mean(dim=1).to(torch.float16).cpu()
            valid.append(True)
        else:
            valid.append(False)
    return out, valid


def safe_tokenize_doc_policy(tok, layout: str, policy: str, text: str, max_len: int = 4096):
    """Trim document cleanly from the right if combined tokens > max_len so policy is NEVER truncated."""
    cur_text = text
    for _ in range(5):
        if layout == "N0":
            full, dc0, dc1 = C.build_layout_N0(cur_text)
            pc0, pc1 = 0, 0
        elif layout == "N1":
            full, pc0, pc1, dc0, dc1 = C.build_layout_N1(policy, cur_text)
        elif layout == "N2":
            full, dc0, dc1, pc0, pc1 = C.build_layout_N2(policy, cur_text)
        else:
            raise ValueError(layout)
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, return_tensors="pt")
        seq_len = int(enc["input_ids"].shape[1])
        if seq_len <= max_len:
            return enc, pc0, pc1, dc0, dc1, len(cur_text) < len(text)
        # Trim document chars proportionally
        over_ratio = max(0.05, (seq_len - max_len + 64) / max(1, seq_len))
        new_len = max(256, int(len(cur_text) * (1.0 - over_ratio * 1.15)))
        if new_len >= len(cur_text):
            new_len = max(256, len(cur_text) - 512)
        cur_text = cur_text[:new_len]

    # Final hard truncation safeguard
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc, pc0, pc1, dc0, dc1, True


def extract_dataset_for_backbone(
    bkey: str,
    dname: str,
    docs: list[dict],
    model,
    tok,
    device: torch.device,
    extracted_layers: list[int],  # [0, l25, l50, l65, l75, l85, l100]
    probe_layers_1idx: list[int],
    max_len: int,
    out_path: Path,
    save_n3_head_scores: bool = True,
) -> dict:
    t0 = time.time()
    n_layers_total = int(model.config.num_hidden_layers)
    D = int(model.config.hidden_size)
    K_all = len(extracted_layers)
    K_probe = len(probe_layers_1idx)

    # 1. Deduplicate and encode all unique standalone policy strings Q
    unique_policies: list[str] = []
    pol_to_idx: dict[str, int] = {}
    for doc in docs:
        for arm_name, arm_obj in doc["arms"].items():
            pstr = arm_obj["policy"]
            if pstr not in pol_to_idx:
                pol_to_idx[pstr] = len(unique_policies)
                unique_policies.append(pstr)

    q_vecs = torch.zeros((len(unique_policies), K_all, D), dtype=torch.float16)
    with torch.no_grad():
        for pi, pstr in enumerate(unique_policies):
            full_q, pc0, pc1 = C.build_layout_Q(pstr)
            enc_q = tok(full_q, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_len, return_tensors="pt")
            out_q = model(input_ids=enc_q["input_ids"].to(device), output_hidden_states=True)
            hs_q = torch.stack([out_q.hidden_states[li][0] for li in extracted_layers], dim=0)  # [K_all, N, D]
            off_q = enc_q["offset_mapping"][0].tolist()
            t0_q, t1_q = C.char_range_to_token_bounds(off_q, pc0, pc1)
            if t0_q < 0 or t1_q <= t0_q:
                # fallback: all non-special tokens
                t_ok = [i for i, (a, b) in enumerate(off_q) if b > a]
            else:
                t_ok = list(range(t0_q, t1_q))
            if not t_ok:
                t_ok = list(range(hs_q.shape[1]))
            q_vecs[pi] = hs_q[:, t_ok, :].float().mean(dim=1).to(torch.float16).cpu()
            del out_q, hs_q

    print(f"  [{bkey}/{dname}] Encoded {len(unique_policies)} unique policies Q in {time.time() - t0:.1f}s", flush=True)

    # 2. Extract N0 (doc-only), N1 ([Policy]+[Doc]), N2 ([Doc]+[Policy] residual) + N3 (routed policy ctx + head scores)
    head_ext = MultiSpanPolicyToDocHeadExtractor(model, probe_layers_1idx)
    meta_records: list[dict] = []
    h_N0_list: list[torch.Tensor] = []
    h_N1_list: list[torch.Tensor] = []
    h_N2_list: list[torch.Tensor] = []
    h_N3_ctx_list: list[torch.Tensor] = []
    n3_scores_list: list[torch.Tensor] = []
    q_idx_list: list[int] = []
    valid_flags: list[dict] = []

    trunc_docs = 0
    trunc_units = 0

    with torch.no_grad():
        for di, doc in enumerate(docs):
            text = doc["text"]
            arm_names = list(doc["arms"].keys())
            # Canonical unit list for N0 is identical across paired arms (same unit_ids and char_spans)
            first_units = doc["arms"][arm_names[0]]["units"]
            if not first_units:
                continue

            # --- N0 pass (once per document) ---
            enc0, _, _, dc0_0, dc1_0, tr0 = safe_tokenize_doc_policy(tok, "N0", "", text, max_len=max_len)
            off0 = enc0["offset_mapping"][0].tolist()
            u_toks_0 = [C.char_spans_to_token_indices(off0, dc0_0, dc1_0, u["char_spans"]) for u in first_units]
            out0 = model(input_ids=enc0["input_ids"].to(device), output_hidden_states=True)
            hs0 = torch.stack([out0.hidden_states[li][0] for li in extracted_layers], dim=0)
            pool0, val0 = pool_unit_hidden(hs0, u_toks_0)
            del out0, hs0
            # Map unit_id -> (row_idx in pool0, valid_N0)
            uid_to_n0 = {u["unit_id"]: (pool0[i], val0[i]) for i, u in enumerate(first_units)}

            # --- Per-arm N1 and N2+N3 passes ---
            for arm_name in arm_names:
                arm_obj = doc["arms"][arm_name]
                policy = arm_obj["policy"]
                units = arm_obj["units"]
                if not units:
                    continue
                p_idx = pol_to_idx[policy]

                # N1: [Policy] + [Doc]
                enc1, _, _, dc0_1, dc1_1, tr1 = safe_tokenize_doc_policy(tok, "N1", policy, text, max_len=max_len)
                off1 = enc1["offset_mapping"][0].tolist()
                u_toks_1 = [C.char_spans_to_token_indices(off1, dc0_1, dc1_1, u["char_spans"]) for u in units]
                out1 = model(input_ids=enc1["input_ids"].to(device), output_hidden_states=True)
                hs1 = torch.stack([out1.hidden_states[li][0] for li in extracted_layers], dim=0)
                pool1, val1 = pool_unit_hidden(hs1, u_toks_1)
                del out1, hs1

                # N2 + N3: [Doc] + [Policy] + Decision:
                enc2, pc0_2, pc1_2, dc0_2, dc1_2, tr2 = safe_tokenize_doc_policy(tok, "N2", policy, text, max_len=max_len)
                off2 = enc2["offset_mapping"][0].tolist()
                u_toks_2 = [C.char_spans_to_token_indices(off2, dc0_2, dc1_2, u["char_spans"]) for u in units]
                doc_t0, doc_t1 = C.char_range_to_token_bounds(off2, dc0_2, dc1_2)
                pol_t0, _ = C.char_range_to_token_bounds(off2, pc0_2, pc1_2)
                if doc_t0 < 0:
                    doc_t0, doc_t1 = 0, enc2["input_ids"].shape[1]
                if pol_t0 < 0:
                    pol_t0 = doc_t1

                head_ext.register()
                head_ext.reset_pass(doc_t0, doc_t1, pol_t0, u_toks_2)
                out2 = model(input_ids=enc2["input_ids"].to(device), output_hidden_states=True)
                head_ext.remove()

                hs2 = torch.stack([out2.hidden_states[li][0] for li in extracted_layers], dim=0)
                pool2, val2 = pool_unit_hidden(hs2, u_toks_2)
                del out2, hs2

                # Collect N3 routed policy ctx [U, K_probe, D] and head scores [U, L, H, 3]
                ctx_stack = torch.stack(
                    [head_ext.pol_ctx[l0] for l0 in head_ext.probe_layers_order],
                    dim=1,
                )  # [U, K_probe, D]
                if save_n3_head_scores:
                    sc_stack = torch.stack(
                        [head_ext.head_scores[l_i] for l_i in range(n_layers_total)],
                        dim=1,
                    )  # [U, L, H, 3]
                else:
                    sc_stack = None

                if tr0 or tr1 or tr2:
                    trunc_docs += 1

                # Append per-unit tensors & metadata
                n0_arm = torch.stack([uid_to_n0[u["unit_id"]][0] for u in units], dim=0)
                val0_arm = [uid_to_n0[u["unit_id"]][1] for u in units]
                for i, u in enumerate(units):
                    ok_all = bool(val0_arm[i] and val1[i] and val2[i])
                    if not ok_all:
                        trunc_units += 1
                    meta_records.append({
                        "dataset": u["dataset"],
                        "split": u["split"],
                        "doc_id": u["doc_id"],
                        "pair_id": u["pair_id"],
                        "unit_id": u["unit_id"],
                        "unit_type": u["unit_type"],
                        "group_id": u["group_id"],
                        "attr": u["attr"],
                        "attr_family": u.get("attr_family", u["attr"]),
                        "policy_arm": u["policy_arm"],
                        "policy_role": u["policy_role"],
                        "strict_hk": u.get("strict_hk", True),
                        "label": int(u["label"]),
                        "alignment_status": u["alignment_status"],
                        "pair_status": u["pair_status"],
                        "fold": int(u.get("fold", -1)),
                        "valid_all_layouts": ok_all,
                        "valid_N0": bool(val0_arm[i]),
                        "valid_N1": bool(val1[i]),
                        "valid_N2": bool(val2[i]),
                    })
                    q_idx_list.append(p_idx)

                h_N0_list.append(n0_arm)
                h_N1_list.append(pool1)
                h_N2_list.append(pool2)
                h_N3_ctx_list.append(ctx_stack)
                if sc_stack is not None:
                    n3_scores_list.append(sc_stack)

            if (di + 1) % 200 == 0 or (di + 1) == len(docs):
                print(
                    f"  [{bkey}/{dname}] {di + 1}/{len(docs)} docs ({len(meta_records)} unit-arms) "
                    f"elapsed={time.time() - t0:.1f}s trunc_units={trunc_units}",
                    flush=True,
                )

    payload = {
        "backbone": bkey,
        "dataset": dname,
        "extracted_layers": extracted_layers,
        "probe_layers_1idx": probe_layers_1idx,
        "hidden_size": D,
        "num_layers": n_layers_total,
        "num_heads": head_ext.n_heads,
        "meta": meta_records,
        "q_indices": torch.tensor(q_idx_list, dtype=torch.int32),
        "unique_policies": unique_policies,
        "Q": q_vecs,                                                  # [P, K_all, D] FP16
        "N0": torch.cat(h_N0_list, dim=0),                            # [U, K_all, D] FP16
        "N1": torch.cat(h_N1_list, dim=0),                            # [U, K_all, D] FP16
        "N2": torch.cat(h_N2_list, dim=0),                            # [U, K_all, D] FP16
        "N3_pol_ctx": torch.cat(h_N3_ctx_list, dim=0),                # [U, K_probe, D] FP16
        "N3_head_scores": torch.cat(n3_scores_list, dim=0) if n3_scores_list else None,  # [U, L, H, 3] FP16
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    elapsed = round(time.time() - t0, 2)
    fsize_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    summary = {
        "backbone": bkey,
        "dataset": dname,
        "path": str(out_path),
        "size_mb": fsize_mb,
        "n_docs": len(docs),
        "n_unit_arms": len(meta_records),
        "n_valid_all_layouts": sum(1 for m in meta_records if m["valid_all_layouts"]),
        "n_unique_policies": len(unique_policies),
        "trunc_doc_arms": trunc_docs,
        "trunc_units": trunc_units,
        "extracted_layers": extracted_layers,
        "elapsed_sec": elapsed,
    }
    print(f"  [{bkey}/{dname}] SAVED {out_path.name} ({fsize_mb} MB) in {elapsed}s", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "configs/w18_manifest.yaml"))
    ap.add_argument("--backbone", required=True, choices=["B1", "B2"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--datasets", default="quasileak,privasis,peep,redacbench")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    bcfg = manifest["backbones"][args.backbone]
    bdir = WS / bcfg["local_dir"]
    max_len = int(bcfg["max_seq_len"])
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]

    all_docs = C.load_jsonl(WS / "runs/w18/canonical_docs.jsonl")
    by_ds = collections.defaultdict(list)
    for d in all_docs:
        by_ds[d["dataset"]].append(d)

    feat_dir = WS / "runs/w18/features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    man_path = WS / "reports/week18_data/feature_manifest_" + args.backbone + ".json" if False else (WS / f"reports/week18_data/feature_manifest_{args.backbone}.json")

    device = torch.device(args.device)
    print(f"[E1a] Loading frozen {args.backbone} ({bdir}) on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(bdir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(bdir), dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = int(model.config.num_hidden_layers)
    probe_layers = C.relative_probe_layers(n_layers)
    extracted_layers = [0] + probe_layers

    summaries = {}
    for dname in ds_list:
        out_p = feat_dir / f"{args.backbone}__{dname}.pt"
        if out_p.exists() and not args.overwrite:
            print(f"  [{args.backbone}/{dname}] Already exists ({out_p}), skipping.", flush=True)
            continue
        # Save N3 head scores for all datasets (for primary datasets & secondary; keeps file size modest)
        # Note: for redacbench (5787 units) & peep (~5800 units), [5800, 36, 32, 3] FP16 is ~40 MB, very small!
        summaries[dname] = extract_dataset_for_backbone(
            bkey=args.backbone,
            dname=dname,
            docs=by_ds[dname],
            model=model,
            tok=tok,
            device=device,
            extracted_layers=extracted_layers,
            probe_layers_1idx=probe_layers,
            max_len=max_len,
            out_path=out_p,
            save_n3_head_scores=True,
        )

    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps({"backbone": args.backbone, "datasets": summaries}, indent=2), encoding="utf-8")
    print(f"[E1a] {args.backbone} COMPLETE -> {man_path}", flush=True)


if __name__ == "__main__":
    main()

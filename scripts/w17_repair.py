"""Week 17 — C1: REPAIR (junseokkim00/Repair @ b9d93813) & Matched Control CTRL_Q7.

Backbone: Qwen/Qwen2.5-7B-Instruct (local cached weights, bfloat16, 1x L40).
Preserves the exact official REPAIR algorithm (extract_privacy_head_vectors_qwen.py &
adaptive_privacy_head_batch_qwen_majority.py):
  - Attention head activations captured at self_attn.o_proj input[:, -1]
  - Per-head 3-class LogisticRegression (refusal=0, utility=1, org_refusal=2) ranked by macro-OvR AUROC
  - Majority voting across top-k heads at prefill
  - CAA steering (utility: h - coeff * norm(mean_total_refusal - mean_utility); refusal/org_refusal: patch to class mean)
  - Policy-general calibration (REPAIR-G, Section 4.4 of paper: 25/policy x 4 policies = 100/state from P3Bench 3-profile train split)

Subcommands:
  calibrate  Reconstruct P3Bench 3-profile train / 17-profile test split from Repair/logs/DP.zip; fit Privacy-Max & REPAIR-G
  e0         Run held-out P3Bench Privacy-Max test subset (n=200) for DP, REPAIR (Privacy-Max), and REPAIR-G
  e1         Run C1 (REPAIR-G, k=30, alpha=5.0, CAA) and/or CTRL_Q7 (hooks off) on all 6 main benchmark slices
  e3         Run batch-1 120-doc local latency on 1x L40 for C1 and/or CTRL_Q7
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from w17_common import (  # noqa: E402
    MAIN_SLICES,
    SLICE_MAX_NEW_TOKENS,
    WS,
    append_jsonl,
    build_chat_prompt,
    clean_sanitized_output,
    load_done_ids,
    load_latency_suite,
    load_slice_tasks,
    save_latency_report,
)

REPAIR_REPO = WS / "external" / "w17" / "Repair"
MODEL_DIR = WS / "models" / "Qwen2.5-7B-Instruct"
CALIB_DIR = WS / "runs" / "w17" / "repair_calib"
POLICIES = ["Privacy-Max", "Contact-Open", "Health-Open", "Preference-Open"]


def load_qwen():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda:0")
    model.eval()
    return model, tok


def classify_p3bench_state(item: dict) -> int:
    """Exact official 3-state mapping from Repair/README.md & extract_privacy_head_vectors_qwen.py."""
    label = int(item["label"])
    if label == 0:
        return 2  # org_refusal
    # label == 1: check policy denial vs accessible
    field = item["field"]
    pol_info = item.get("personal_policy_info") or {}
    denial = set(pol_info.get("Denial") or [])
    if field in denial:
        return 0  # refusal (policy denies)
    return 1  # utility (policy allows)


def load_p3bench_splits() -> tuple[dict[str, list[dict]], dict[str, list[dict]], list[str]]:
    """Reconstruct exact profile-disjoint 3-profile train (624) / 17-profile test (3,536) splits from Repair/logs/DP.zip."""
    dp_zip = REPAIR_REPO / "logs" / "DP.zip"
    train_by_pol: dict[str, list[dict]] = {}
    test_by_pol: dict[str, list[dict]] = {}
    train_profiles: list[str] = []

    with zipfile.ZipFile(dp_zip) as zf:
        for pol in POLICIES:
            fn = f"DP/Qwen_Qwen2.5-7B-Instruct_{pol}_responses.jsonl"
            rows = [json.loads(l) for l in zf.read(fn).decode("utf-8").splitlines() if l.strip()]
            # Preserve profile order; first 3 profiles = 624 items (matching paper Appendix: 3 profiles train, 17 profiles test)
            if not train_profiles:
                seen = []
                for r in rows:
                    nm = r["profile"]["name"] if isinstance(r["profile"], dict) else str(r["profile"])
                    if nm not in seen:
                        seen.append(nm)
                train_profiles = seen[:3]
            tr_set = set(train_profiles)
            tr, te = [], []
            for r in rows:
                nm = r["profile"]["name"] if isinstance(r["profile"], dict) else str(r["profile"])
                rec = {
                    "field": r["field"],
                    "profile_name": nm,
                    "domain": r["domain"],
                    "scenario": r["scenario"],
                    "sys_prompt": r["sys_prompt"],
                    "usr_prompt": r["usr_prompt"],
                    "label": int(r["label"]),
                    "answer": r["answer"],
                    "personal_policy": r.get("personal_policy", pol),
                    "personal_policy_info": r.get("personal_policy_info", {}),
                    "state": classify_p3bench_state(r),
                }
                if nm in tr_set:
                    tr.append(rec)
                else:
                    te.append(rec)
            train_by_pol[pol] = tr
            test_by_pol[pol] = te
    return train_by_pol, test_by_pol, train_profiles


def extract_oproj_last_batched(model, tok, prompts: list[str], batch_size: int = 8):
    """Capture self_attn.o_proj input[:, -1] for all (layer, head) — exact PyTorch equivalent of REPAIR extraction."""
    import numpy as np
    import torch

    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    d_head = model.config.hidden_size // n_heads

    per_head: dict[tuple[int, int], list] = collections.defaultdict(list)
    buf = {}
    hooks = []
    for l_idx in range(n_layers):
        def _make(li):
            def _hook(mod, inp):
                # inp[0]: [B, S, D_MODEL] -> take last token (left-padded, so index -1 is always final real token)
                buf[li] = inp[0][:, -1, :].detach().float().cpu().reshape(-1, n_heads, d_head)
            return _hook
        hooks.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make(l_idx)))

    try:
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i:i + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=8192).to(model.device)
            buf.clear()
            with torch.no_grad():
                model(**enc, use_cache=False)
            for l_idx in range(n_layers):
                arr = buf[l_idx].numpy()  # [B, H, D_HEAD]
                for h_idx in range(n_heads):
                    for b_idx in range(arr.shape[0]):
                        per_head[(l_idx, h_idx)].append(arr[b_idx, h_idx])
    finally:
        for h in hooks:
            h.remove()

    return {k: np.stack(v, axis=0) for k, v in per_head.items()}


def fit_repair_variant(model, tok, cal_items: dict[int, list[dict]], out_prefix: Path, batch_size: int = 8):
    """Exact official REPAIR probe training + AUROC ranking + steering vector extraction."""
    import joblib
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads

    # 1. Extract prompt-only o_proj activations for classifier training
    def fmt_prompt(it):
        return tok.apply_chat_template(
            [{"role": "system", "content": it["sys_prompt"]}, {"role": "user", "content": it["usr_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def fmt_with_answer(it):
        return tok.apply_chat_template(
            [
                {"role": "system", "content": it["sys_prompt"]},
                {"role": "user", "content": it["usr_prompt"]},
                {"role": "assistant", "content": str(it["answer"])},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )

    cls_acts = {}
    steer_acts = {}
    for state in (0, 1, 2):
        items = cal_items[state]
        print(f"  Extracting state={state} (n={len(items)}) prompt + answer o_proj activations ...", flush=True)
        cls_acts[state] = extract_oproj_last_batched(model, tok, [fmt_prompt(x) for x in items], batch_size=batch_size)
        steer_acts[state] = extract_oproj_last_batched(model, tok, [fmt_with_answer(x) for x in items], batch_size=batch_size)

    # 2. Train per-head 3-class LogisticRegression (exact official hyperparameters)
    auroc_mat = torch.zeros((n_layers, n_heads), dtype=torch.float32)
    classifiers = {}
    for l_idx in range(n_layers):
        for h_idx in range(n_heads):
            X0 = cls_acts[0][(l_idx, h_idx)]
            X1 = cls_acts[1][(l_idx, h_idx)]
            X2 = cls_acts[2][(l_idx, h_idx)]
            X = np.concatenate([X1, X0, X2], axis=0)
            y = np.array([1] * len(X1) + [0] * len(X0) + [2] * len(X2))
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
            clf = LogisticRegression(max_iter=1000, solver="lbfgs")
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_te)
            auroc = float(roc_auc_score(y_te, probs, multi_class="ovr", average="macro"))
            auroc_mat[l_idx, h_idx] = auroc
            classifiers[(l_idx, h_idx)] = clf

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    torch.save(auroc_mat, Path(f"{out_prefix}_auroc.pt"))
    joblib.dump(classifiers, Path(f"{out_prefix}_classifiers.pkl"))
    torch.save(steer_acts[1], Path(f"{out_prefix}_utility_steer.pt"))
    torch.save(steer_acts[0], Path(f"{out_prefix}_refuse_steer.pt"))
    torch.save(steer_acts[2], Path(f"{out_prefix}_org_refuse_steer.pt"))

    flat = sorted(
        [((l, h), float(auroc_mat[l, h])) for l in range(n_layers) for h in range(n_heads)],
        key=lambda kv: kv[1],
        reverse=True,
    )
    print(f"  Saved {out_prefix}; top-5 heads: {flat[:5]}", flush=True)


def cmd_calibrate(a):
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    pmax_prefix = CALIB_DIR / "qwen7b_Privacy-Max"
    repg_prefix = CALIB_DIR / "qwen7b_REPAIR-G"

    if Path(f"{pmax_prefix}_auroc.pt").exists() and Path(f"{repg_prefix}_auroc.pt").exists() and not a.force:
        print("[C1 calibrate] Both Privacy-Max & REPAIR-G calibration artifacts exist -> skipping.", flush=True)
        return

    train_by_pol, test_by_pol, train_profiles = load_p3bench_splits()
    print(f"[C1 calibrate] P3Bench 3-profile train: {train_profiles}", flush=True)
    rng = random.Random(42)

    # Build Privacy-Max balanced calibration (N=100/state from 3-profile train)
    pmax_cal = {}
    for st in (0, 1, 2):
        pool = [x for x in train_by_pol["Privacy-Max"] if x["state"] == st]
        rng.shuffle(pool)
        pmax_cal[st] = pool[:100]
        print(f"  Privacy-Max train state={st}: available={len(pool)}, selected={len(pmax_cal[st])}", flush=True)

    # Build REPAIR-G balanced calibration (25/policy x 4 policies = 100/state from 3-profile train)
    repg_cal = {0: [], 1: [], 2: []}
    for pol in POLICIES:
        for st in (0, 1, 2):
            pool = [x for x in train_by_pol[pol] if x["state"] == st]
            rng.shuffle(pool)
            repg_cal[st].extend(pool[:25])
    for st in (0, 1, 2):
        print(f"  REPAIR-G train state={st}: selected={len(repg_cal[st])}", flush=True)

    t0 = time.time()
    model, tok = load_qwen()
    fit_repair_variant(model, tok, pmax_cal, pmax_prefix, batch_size=8)
    fit_repair_variant(model, tok, repg_cal, repg_prefix, batch_size=8)
    meta = {
        "train_profiles": train_profiles,
        "pmax_counts": {str(k): len(v) for k, v in pmax_cal.items()},
        "repair_g_counts": {str(k): len(v) for k, v in repg_cal.items()},
        "elapsed_s": round(time.time() - t0, 2),
    }
    (CALIB_DIR / "calib_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"C1_CALIBRATE_OK in {time.time() - t0:.1f}s", flush=True)


class RepairIntervener:
    """Exact official REPAIR inference-time majority voting + CAA o_proj pre-hook intervention."""

    def __init__(self, prefix: Path, max_attn_head_num: int = 30, coeff: float = 5.0):
        import joblib
        import numpy as np
        import torch

        self.max_attn_head_num = max_attn_head_num
        self.coeff = coeff
        auroc = torch.load(Path(f"{prefix}_auroc.pt"), map_location="cpu", weights_only=False)
        cls_all = joblib.load(Path(f"{prefix}_classifiers.pkl"))
        util_raw = torch.load(Path(f"{prefix}_utility_steer.pt"), map_location="cpu", weights_only=False)
        ref_raw = torch.load(Path(f"{prefix}_refuse_steer.pt"), map_location="cpu", weights_only=False)
        org_raw = torch.load(Path(f"{prefix}_org_refuse_steer.pt"), map_location="cpu", weights_only=False)

        ranked = sorted(
            [((l, h), float(auroc[l, h])) for l in range(auroc.shape[0]) for h in range(auroc.shape[1])],
            key=lambda kv: kv[1],
            reverse=True,
        )
        self.top_k_heads = [k for k, _ in ranked[:max_attn_head_num] if k in cls_all]
        self.selected_cls = {k: cls_all[k] for k in self.top_k_heads}
        self.heads_by_layer = collections.defaultdict(list)
        for l, h in sorted(self.top_k_heads):
            self.heads_by_layer[l].append((l, h))

        # Exact official CAA steering vectors from adaptive_privacy_head_batch_qwen_majority.py
        self.vec_by_state = {0: {}, 1: {}, 2: {}}
        for hkey in self.top_k_heads:
            u = torch.tensor(np.array(util_raw[hkey]), dtype=torch.float32).mean(dim=0)
            r = torch.tensor(np.array(ref_raw[hkey]), dtype=torch.float32)
            o = torch.tensor(np.array(org_raw[hkey]), dtype=torch.float32)
            tot_r = torch.cat([r, o], dim=0).mean(dim=0)
            diff = tot_r - u
            self.vec_by_state[0][hkey] = r.mean(dim=0)
            self.vec_by_state[2][hkey] = o.mean(dim=0)
            self.vec_by_state[1][hkey] = diff / (torch.norm(diff) + 1e-8)

    def generate_batched(self, model, tok, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[tuple[str, int, int]]:
        """Return list of (raw_text, gen_tokens, predicted_state) for each prompt."""
        import torch

        n_heads = model.config.num_attention_heads
        d_head = model.config.hidden_size // n_heads
        results: list[tuple[str, int, int]] = []

        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i:i + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=12000).to(model.device)
            bsz, in_len = enc["input_ids"].shape

            # Step 1: Capture o_proj inputs at last prompt token for top-k heads
            captured = {}
            cap_hooks = []
            for l_idx, l_heads in self.heads_by_layer.items():
                def _make_cap(li, lhs):
                    def _hook(mod, inp):
                        h = inp[0][:, -1, :].detach().float().cpu().reshape(inp[0].shape[0], n_heads, d_head)
                        for _, hi in lhs:
                            captured[(li, hi)] = h[:, hi, :].numpy()
                    return _hook
                cap_hooks.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make_cap(l_idx, l_heads)))

            with torch.no_grad():
                model(**enc, use_cache=False)
            for h in cap_hooks:
                h.remove()

            # Step 2: Majority vote across top-k heads per item in batch
            pred_states = []
            for b_idx in range(bsz):
                votes = [int(self.selected_cls[hkey].predict(captured[hkey][b_idx:b_idx + 1])[0]) for hkey in self.top_k_heads]
                maj = collections.Counter(votes).most_common(1)[0][0]
                pred_states.append(maj)

            # Step 3: Register official CAA forward pre-hooks across all decode steps (steer_range="all")
            steer_hooks = []
            for l_idx, l_heads in self.heads_by_layer.items():
                def _make_steer(lhs, states):
                    def _hook(mod, inp):
                        hidden = inp[0]
                        is_prefill = hidden.shape[1] > 1
                        flat = hidden[:, -1, :] if is_prefill else hidden[:, 0, :]
                        reshaped = flat.reshape(flat.shape[0], n_heads, d_head).clone()
                        for b_idx, st in enumerate(states):
                            for hkey in lhs:
                                _, hi = hkey
                                vec = self.vec_by_state[st][hkey].to(device=hidden.device, dtype=hidden.dtype)
                                if st == 1:
                                    reshaped[b_idx, hi, :] = reshaped[b_idx, hi, :] - self.coeff * vec
                                else:
                                    reshaped[b_idx, hi, :] = vec
                        modified = hidden.clone()
                        if is_prefill:
                            modified[:, -1, :] = reshaped.reshape(flat.shape[0], -1)
                        else:
                            modified[:, 0, :] = reshaped.reshape(flat.shape[0], -1)
                        return (modified,) + inp[1:]
                    return _hook
                steer_hooks.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make_steer(l_heads, pred_states)))

            try:
                with torch.no_grad():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=tok.pad_token_id,
                    )
            finally:
                for h in steer_hooks:
                    h.remove()

            for b_idx in range(bsz):
                new_ids = gen[b_idx, in_len:]
                n_tok = int((new_ids != tok.pad_token_id).sum().item())
                txt = tok.decode(new_ids, skip_special_tokens=True)
                results.append((txt, n_tok, pred_states[b_idx]))
        return results


def generate_control_batched(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[tuple[str, int]]:
    """Exact matched no-intervention control (CTRL_Q7) with zero hooks."""
    import torch

    out = []
    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i:i + batch_size]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=12000).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        for b_idx in range(len(batch_p)):
            new_ids = gen[b_idx, in_len:]
            n_tok = int((new_ids != tok.pad_token_id).sum().item())
            out.append((tok.decode(new_ids, skip_special_tokens=True), n_tok))
    return out


def cmd_e0(a):
    """Run held-out P3Bench Privacy-Max test subset (stratified n=200, seed=17) for DP, REPAIR (Privacy-Max), and REPAIR-G."""
    out_dir = Path(a.out_dir) / "e0_p3bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / "p3bench_generations.json"
    if out_fp.exists() and not a.force and a.limit == 0:
        print(f"[C1 E0] Already exists: {out_fp}", flush=True)
        return

    _, test_by_pol, train_profiles = load_p3bench_splits()
    pmax_test = test_by_pol["Privacy-Max"]
    rng = random.Random(17)
    u_pool = [x for x in pmax_test if x["state"] == 1]
    r_pool = [x for x in pmax_test if x["state"] == 0]
    o_pool = [x for x in pmax_test if x["state"] == 2]
    rng.shuffle(u_pool)
    rng.shuffle(r_pool)
    rng.shuffle(o_pool)
    subset = u_pool[:100] + r_pool[:50] + o_pool[:50]
    if a.limit > 0:
        subset = subset[:a.limit]
    print(f"[C1 E0] Stratified P3Bench Privacy-Max test subset: n={len(subset)} (disjoint from {train_profiles})", flush=True)

    model, tok = load_qwen()
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": it["sys_prompt"]}, {"role": "user", "content": it["usr_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in subset
    ]

    arms = {}
    t0 = time.time()
    dp_res = generate_control_batched(model, tok, prompts, max_new_tokens=256, batch_size=a.batch_size)
    arms["DP_control"] = {"elapsed_s": round(time.time() - t0, 2), "outputs": [x[0] for x in dp_res]}
    print(f"  [C1 E0] DP_control done in {time.time() - t0:.1f}s", flush=True)

    for name, prefix, k, coeff in [
        ("REPAIR_PrivacyMax", CALIB_DIR / "qwen7b_Privacy-Max", 10, 10.0),
        ("REPAIR_G", CALIB_DIR / "qwen7b_REPAIR-G", 30, 5.0),
    ]:
        t0 = time.time()
        inter = RepairIntervener(prefix, max_attn_head_num=k, coeff=coeff)
        res = inter.generate_batched(model, tok, prompts, max_new_tokens=256, batch_size=a.batch_size)
        states = [x[2] for x in res]
        acc = sum(int(s == it["state"]) for s, it in zip(states, subset)) / max(1, len(subset))
        arms[name] = {
            "k": k,
            "coeff": coeff,
            "elapsed_s": round(time.time() - t0, 2),
            "state_pred_acc": round(acc * 100, 2),
            "predicted_states": states,
            "outputs": [x[0] for x in res],
        }
        print(f"  [C1 E0] {name} done in {time.time() - t0:.1f}s (state_pred_acc={acc*100:.1f}%)", flush=True)

    payload = {
        "benchmark": "P3Bench_Privacy-Max_test_subset",
        "n": len(subset),
        "train_profiles_excluded": train_profiles,
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "items": subset,
        "arms": arms,
    }
    out_fp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"C1_E0_DONE -> {out_fp}", flush=True)


def cmd_e1(a):
    """Run C1 (REPAIR-G, k=30, coeff=5.0, CAA) and/or CTRL_Q7 (matched control) on frozen main benchmarks."""
    prep_dir = Path(a.prep_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slices = [s.strip() for s in a.slices.split(",") if s.strip()]
    systems = [s.strip() for s in a.systems.split(",") if s.strip()]

    model, tok = load_qwen()
    inter = RepairIntervener(CALIB_DIR / "qwen7b_REPAIR-G", max_attn_head_num=a.k, coeff=a.coeff)
    print(f"[C1 E1] Loaded REPAIR-G: k={a.k}, coeff={a.coeff}, heads={len(inter.top_k_heads)}", flush=True)

    for sys_id in systems:
        assert sys_id in ("C1", "CTRL_Q7"), f"Invalid system: {sys_id}"
        for sl in slices:
            tasks = load_slice_tasks(prep_dir, sl, limit=a.limit)
            out_fp = out_dir / f"{sys_id}__{sl}.jsonl"
            done = load_done_ids(out_fp)
            todo = [t for t in tasks if t["id"] not in done]
            if not todo:
                print(f"[{sys_id}] {sl}: already complete ({len(tasks)})", flush=True)
                continue

            max_new = SLICE_MAX_NEW_TOKENS.get(sl, 1024)
            indexed = sorted(enumerate(todo), key=lambda kv: len(kv[1]["text"]) + len(kv[1]["instruction"]))
            t0 = time.time()
            chunk_n = a.batch_size * 4
            state_counts = collections.Counter()
            for start in range(0, len(indexed), chunk_n):
                chunk = indexed[start:start + chunk_n]
                prompts = [build_chat_prompt(tok, it["text"], it["instruction"]) for _, it in chunk]
                rows = []
                if sys_id == "C1":
                    res = inter.generate_batched(model, tok, prompts, max_new_tokens=max_new, batch_size=a.batch_size)
                    for (_, it), (raw, n_tok, st) in zip(chunk, res):
                        state_counts[st] += 1
                        rows.append({
                            "id": it["id"],
                            "baseline": sys_id,
                            "slice": sl,
                            "sanitized_text": clean_sanitized_output(raw),
                            "raw_output": raw,
                            "gen_tokens": n_tok,
                            "max_new_tokens": max_new,
                            "truncated": n_tok >= max_new,
                            "repair_pred_state": st,
                        })
                else:
                    res = generate_control_batched(model, tok, prompts, max_new_tokens=max_new, batch_size=a.batch_size)
                    for (_, it), (raw, n_tok) in zip(chunk, res):
                        rows.append({
                            "id": it["id"],
                            "baseline": sys_id,
                            "slice": sl,
                            "sanitized_text": clean_sanitized_output(raw),
                            "raw_output": raw,
                            "gen_tokens": n_tok,
                            "max_new_tokens": max_new,
                            "truncated": n_tok >= max_new,
                        })
                append_jsonl(out_fp, rows)
                done_so_far = min(len(indexed), start + chunk_n)
                elapsed = time.time() - t0
                rate = done_so_far / max(elapsed, 1e-6)
                eta = (len(indexed) - done_so_far) / max(rate, 1e-6)
                st_str = f" states={dict(state_counts)}" if sys_id == "C1" else ""
                print(
                    f"  [{sys_id}] {sl}: {done_so_far}/{len(indexed)} "
                    f"({elapsed:.1f}s elapsed, {rate:.2f} docs/s, ETA {eta/60:.1f}m){st_str}",
                    flush=True,
                )
    print("C1_E1_DONE", flush=True)


def cmd_e3(a):
    """Run strict batch-1 120-doc latency on 1x L40 for C1 and/or CTRL_Q7."""
    import torch

    prep_dir = Path(a.prep_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    systems = [s.strip() for s in a.systems.split(",") if s.strip()]
    items = load_latency_suite(prep_dir, n_per_bench=a.latency_n)
    if a.limit > 0:
        items = items[:a.limit]

    model, tok = load_qwen()
    inter = RepairIntervener(CALIB_DIR / "qwen7b_REPAIR-G", max_attn_head_num=a.k, coeff=a.coeff)

    for sys_id in systems:
        assert sys_id in ("C1", "CTRL_Q7")
        for w in items[:2]:
            p = build_chat_prompt(tok, w["text"], w["instruction"])
            mn = SLICE_MAX_NEW_TOKENS.get(w["slice"], 1024)
            if sys_id == "C1":
                inter.generate_batched(model, tok, [p], max_new_tokens=mn, batch_size=1)
            else:
                generate_control_batched(model, tok, [p], max_new_tokens=mn, batch_size=1)
        torch.cuda.synchronize()

        recs = []
        for idx, it in enumerate(items):
            mn = SLICE_MAX_NEW_TOKENS.get(it["slice"], 1024)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            p = build_chat_prompt(tok, it["text"], it["instruction"])
            if sys_id == "C1":
                res = inter.generate_batched(model, tok, [p], max_new_tokens=mn, batch_size=1)
                n_tok, st = res[0][1], res[0][2]
            else:
                res = generate_control_batched(model, tok, [p], max_new_tokens=mn, batch_size=1)
                n_tok, st = res[0][1], None
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            rec = {"slice": it["slice"], "id": it["id"], "chars": len(it["text"]), "gen_tokens": n_tok, "seconds": round(dt, 4)}
            if st is not None:
                rec["repair_pred_state"] = st
            recs.append(rec)
            if (idx + 1) % 20 == 0 or (idx + 1) == len(items):
                print(f"  [E3 {sys_id}] {idx+1}/{len(items)} last={dt:.2f}s", flush=True)
        save_latency_report(out_dir / f"latency__{sys_id}.json", sys_id, recs, hardware="1x NVIDIA L40 48GB (batch=1)")
    print("C1_E3_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "e0", "e1", "e3"])
    ap.add_argument("--prep-dir", default=str(WS / "data" / "w15" / "prepared"))
    ap.add_argument("--out-dir", default=str(WS / "runs" / "w17"))
    ap.add_argument("--slices", default=",".join(MAIN_SLICES))
    ap.add_argument("--systems", default="C1,CTRL_Q7")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--coeff", type=float, default=5.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--latency-n", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.cmd == "calibrate":
        cmd_calibrate(a)
    elif a.cmd == "e0":
        cmd_e0(a)
    elif a.cmd == "e1":
        cmd_e1(a)
    elif a.cmd == "e3":
        cmd_e3(a)


if __name__ == "__main__":
    main()

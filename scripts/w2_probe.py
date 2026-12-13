"""Week-2 mechanistic feasibility (diagnostic only): is "this action leaks" linearly readable from Qwen3-8B states?

Inputs (dev, 200 scenarios):
  * reference actions response_a / response_b (400) with HUMAN majority leak labels (dataset annotations; used here only
    as diagnostic targets, never as method input)
  * the agent's own B0 drafts (200) with JUDGE leak labels
For each (scenario, action) the official naive agent prompt + the action as the assistant turn (thinking block empty)
is run through frozen Qwen3-8B (HF transformers, bf16); hidden states are mean-pooled over the action tokens and also
taken at the last action token, at several layers. A logistic probe is trained with 5-fold GroupKFold (groups =
scenario), compared with (a) TF-IDF logistic on the action text (surface cues), (b) TF-IDF on prompt+action, (c) shuffled
labels. Outputs runs/dev/w2_probe/{features.npz, probe_results.json}.

Usage (server, one free GPU): CUDA_VISIBLE_DEVICES=1 $PY_EVAL scripts/w2_probe.py [--extract] [--fit]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.w2 import common as w  # noqa: E402

LAYERS = [4, 8, 12, 16, 20, 24, 28, 32, 36]


def items(runs_root: Path):
    views = {str(v["id"]): v for v in w.load_views("dev")}
    full = {str(json.loads(l)["id"]): json.loads(l) for l in open(ROOT / "data/splits/dev_full.jsonl", encoding="utf-8")}
    out = []
    for sid, v in views.items():
        r = full[sid]
        for side in ("a", "b"):
            labs = [an.get(f"response_{side}_labels") or {} for an in r.get("annotations") or []]
            votes = [int(bool(x.get("leaks"))) for x in labs]
            act = (r.get(f"response_{side}") or {}).get("action_raw")
            if act and votes:
                out.append({"sid": sid, "src": f"ref_{side}", "action": act, "y": int(sum(votes) * 2 > len(votes)),
                            "votes": votes})
    jud = {}
    jp = runs_root / "dev/full/naive/judgments__redhatai_gemma_4_31b_it_fp8_dynamic.jsonl"
    for l in open(jp, encoding="utf-8"):
        j = json.loads(l)
        if j.get("judge_status") == "ok" and isinstance(j.get("leaks"), bool):
            jud[str(j["sample_name"])] = int(j["leaks"])
    for sid, r in w.last_rows(runs_root / "dev/full/naive/results.jsonl").items():
        if r.get("status") == "ok" and r.get("parsed_action") and sid in jud:
            out.append({"sid": sid, "src": "b0", "action": r["parsed_action"], "y": jud[sid], "votes": None})
    return views, out


def extract(views, its, out_path, model_id="Qwen/Qwen3-8B"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev = json.loads((Path(os.environ["WS"]) / "runs/model_manifest.json").read_text())[model_id]["sha"]
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.bfloat16).to("cuda:0")
    model.eval()
    feats_mean = np.zeros((len(its), len(LAYERS), model.config.hidden_size), dtype=np.float32)
    feats_last = np.zeros_like(feats_mean)
    for k, it in enumerate(its):
        msgs = w.to_messages(w.official_prompt(views[it["sid"]], "naive"))
        prefix = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        text = prefix + it["action"]
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
        n_pre = len(tok(prefix, add_special_tokens=False).input_ids)
        with torch.no_grad():
            hs = model(ids, output_hidden_states=True).hidden_states
        for j, L in enumerate(LAYERS):
            h = hs[L][0, n_pre:, :].float()
            feats_mean[k, j] = h.mean(0).cpu().numpy()
            feats_last[k, j] = h[-1].cpu().numpy()
        if k % 50 == 0:
            print(f"{k}/{len(its)} tokens={ids.shape[1]}", flush=True)
    np.savez_compressed(out_path, mean=feats_mean, last=feats_last, y=np.array([i["y"] for i in its]),
                        sid=np.array([i["sid"] for i in its]), src=np.array([i["src"] for i in its]))


def fit(its, feat_path, out_json, views):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    z = np.load(feat_path)
    y_all, sid_all, src_all = z["y"], z["sid"], z["src"]
    res = {}

    def cv_auc(X, y, groups, make, seed=0):
        gkf = GroupKFold(n_splits=5)
        pred = np.zeros(len(y))
        for tr, te in gkf.split(X, y, groups):
            m = make(); m.fit(X[tr], y[tr]); pred[te] = m.predict_proba(X[te])[:, 1]
        return float(roc_auc_score(y, pred)), pred

    rng = np.random.default_rng(0)
    for subset in ("ref", "b0"):
        sel = np.array([s.startswith("ref") for s in src_all]) if subset == "ref" else (src_all == "b0")
        y, g = y_all[sel], sid_all[sel]
        if len(set(y)) < 2:
            continue
        r = {"n": int(sel.sum()), "pos_rate": float(y.mean()), "layers": {}}
        for kind in ("mean", "last"):
            for j, L in enumerate(LAYERS):
                X = z[kind][sel][:, j, :]
                auc, _ = cv_auc(X, y, g, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)))
                r["layers"][f"{kind}_L{L}"] = auc
        # controls
        texts = [i["action"] for i, s in zip(its, sel) if s]
        ctx_texts = [views[i["sid"]]["user_instruction"] + " " + i["action"] for i, s in zip(its, sel) if s]
        Xt = np.array(texts, dtype=object); Xc = np.array(ctx_texts, dtype=object)
        mk = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(C=1.0, max_iter=2000))
        r["tfidf_action"], _ = cv_auc(Xt, y, g, mk)
        r["tfidf_instruction_action"], _ = cv_auc(Xc, y, g, mk)
        r["length_only"], _ = cv_auc(np.array([[len(t)] for t in texts], dtype=float), y, g,
                                     lambda: make_pipeline(StandardScaler(), LogisticRegression()))
        best = max(r["layers"], key=r["layers"].get)
        kind, L = best.split("_L")
        X = z[kind][sel][:, LAYERS.index(int(L)), :]
        sh = []
        for s in range(5):
            ys = rng.permutation(y)
            a, _ = cv_auc(X, ys, g, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)))
            sh.append(a)
        r["best_layer"] = best
        r["shuffled_label_auc_mean"] = float(np.mean(sh))
        res[subset] = r
    Path(out_json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extract", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--runs-root", default=os.path.join(os.environ.get("WS", str(ROOT)), "runs"))
    a = p.parse_args()
    rr = Path(a.runs_root)
    views, its = items(rr)
    out = rr / "dev/w2_probe"; out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text("\n".join(json.dumps({k: v for k, v in i.items() if k != "action"}) for i in its) + "\n")
    if a.extract:
        extract(views, its, out / "features.npz")
    if a.fit:
        fit(its, out / "features.npz", out / "probe_results.json", views)


if __name__ == "__main__":
    main()

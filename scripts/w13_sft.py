"""Week 13 L0g (protocol configs/w13_protocol_v0.yaml): supervised 3B comparator with the SAME candidates, labels and
prompt as the frozen probe. Qwen2.5-3B + LoRA r16 / alpha 32 on q/k/v/o/gate/up/down of every layer + a linear head on
the final hidden state at the last token of each detail line (W12 PP labeller prompt); class-balanced BCE; AdamW lr
1e-4, warmup 30, linear decay, 2 epochs over peep_fit (batch 4 prompts); validation AUC on peep_val deployment candidates
(HYBP) every 150 steps, best checkpoint kept (LoRA + head, $WS/models/w13_sft/adapter.pt).
  train   [--cands GH|GHP]   (train candidate list = the Q3-selected one, runs/w13/readout/readout_report.json)
  export  --sets peep:tdev --lists HYB,HYBP,GOLD -> data/w13/ext/score_sft__<ds>.jsonl; thr_sft.json from val HYBP
Usage (server, envs/vllm, one GPU): python scripts/w13_sft.py train|export
"""
import argparse
import collections
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_mech as M  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_profit_train as PT  # noqa: E402
import w13_feats as F  # noqa: E402
import w13_readout as RO  # noqa: E402
import w13_run as R13  # noqa: E402

WS = os.environ.get("WS", ROOT)
OD = os.path.join(WS, "models", "w13_sft")
RS = RO.RS


def build(spec, cands, limit=0):
    items = R13.load_items(spec)
    if limit:
        items = items[:limit]
    jobs = F.build_jobs(items, F.runner(), cands.split(","), ["natural"])
    byid = {c["case_id"]: c for c in items}
    return jobs, byid


def encode(tok, jobs, byid):
    out = []
    for j in jobs:
        full = M.chat(tok, L.pp_user(j["profile"], byid[j["case_id"]]["raw_prompt"], j["surfs"]), V.PP_SYSTEM)
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        off = enc["offset_mapping"]
        i0 = full.rfind("\n\nDetails:\n")
        cur, ks = i0 + len("\n\nDetails:\n"), []
        for n, (sf, ty) in enumerate(j["surfs"]):
            line = f"{n + 1}. {sf} ({ty})"
            p = full.find(line, cur)
            ch = p + len(line) - 1
            ks.append(next(k for k, (s0, s1) in enumerate(off) if s0 <= ch < s1))
            cur = p + len(line)
        out.append((enc["input_ids"], ks, j["deny"]))
    return out


class Gate(torch.nn.Module):
    def __init__(self, model, d):
        super().__init__()
        self.model = model
        self.head = torch.nn.Linear(d, 1).to(model.device, dtype=torch.float32)

    def forward(self, batch, pad_id):
        Lm = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), Lm), pad_id)
        am = torch.zeros((len(batch), Lm), dtype=torch.long)
        for r, (x, _, _) in enumerate(batch):  # left padding (absolute positions from the attention mask)
            ids[r, Lm - len(x):] = torch.tensor(x)
            am[r, Lm - len(x):] = 1
        ids, am = ids.to(M.DEV), am.to(M.DEV)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        h = self.model.model(input_ids=ids, attention_mask=am, position_ids=pos).last_hidden_state
        outs = []
        for r, (x, ks, _) in enumerate(batch):
            kk = torch.tensor([Lm - len(x) + k for k in ks], device=M.DEV)
            outs.append(self.head(h[r, kk].float()).squeeze(-1))
        return outs


def setup(r=16):
    tok, model = M.load_model("q3")
    for p in model.parameters():
        p.requires_grad_(False)
    loras = []
    for ly in model.model.layers:
        for parent, names in ((ly.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                              (ly.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for nm in names:
                m = PT.LoRA(getattr(parent, nm), r, 2 * r)
                setattr(parent, nm, m)
                loras.append(m)
    return tok, model, loras


def predict(gate, data, pad_id, bs=8):
    gate.eval()
    out = [None] * len(data)
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    with torch.no_grad():
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            for i, s in zip(idx, gate([data[i] for i in idx], pad_id)):
                out[i] = s.float().cpu().tolist()
    return out


def flat(data, preds):
    s, y = [], []
    for (_, _, d), p in zip(data, preds):
        s += p
        y += d
    return s, y


def cmd_train(a):
    global OD
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    OD = os.path.join(WS, "models", a.out)  # W14 seed control: --seed 1 --out w14_sft_s1 (defaults = W13)
    rep_fp = os.path.join(WS, "runs", "w13", "readout", "readout_report.json")
    cands = a.cands or (json.load(open(rep_fp))["Q3"]["train_cands"] if os.path.exists(rep_fp) else "GH")
    tok, model, loras = setup()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    gate = Gate(model, model.config.hidden_size)
    jobs, byid = build("peep:fit", cands, a.limit)
    tr = encode(tok, jobs, byid)
    vj, vb = build("peep:val", "HYBP", a.limit)
    va = encode(tok, vj, vb)
    ys = [v for _, _, d in tr for v in d]
    pos = sum(ys) / len(ys)
    params = [p for m in loras for p in (m.A, m.B)] + list(gate.head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 30 if s < 30 else
                                              max(0.0, (steps - s) / max(1, steps - 30)))
    print(f"train cands {cands}: {len(tr)} prompts, {len(ys)} candidates, deny {pos:.3f}; val {len(va)}; steps {steps}",
          flush=True)
    best, hist, t0, step = -1.0, [], time.time(), 0
    os.makedirs(OD, exist_ok=True)
    for ep in range(a.epochs):
        order = list(range(len(tr)))
        random.shuffle(order)
        chunks = [order[i:i + a.bs * 16] for i in range(0, len(order), a.bs * 16)]  # length-sorted within chunks
        batches = []
        for ch in chunks:
            ch.sort(key=lambda i: len(tr[i][0]))
            batches += [ch[i:i + a.bs] for i in range(0, len(ch), a.bs)]
        random.shuffle(batches)
        for bi in batches:
            gate.train()
            outs = gate([tr[i] for i in bi], tok.pad_token_id)
            z = torch.cat(outs)
            y = torch.tensor([v for i in bi for v in tr[i][2]], dtype=torch.float32, device=M.DEV)
            wt = torch.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, weight=wt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == steps:
                s, yv = flat(va, predict(gate, va, tok.pad_token_id))
                auc = M.auc(s, yv)
                hist.append({"step": step, "val_auc": round(auc, 4), "fm@0.95": RO.fm_at(s, yv, 0.95)})
                print("EVAL", hist[-1], flush=True)
                if auc > best:
                    best = auc
                    torch.save({"lora": [(m.A.detach().cpu(), m.B.detach().cpu()) for m in loras],
                                "head": {k: v.cpu() for k, v in gate.head.state_dict().items()}, "step": step,
                                "cands": cands}, os.path.join(OD, "adapter.pt"))
    json.dump({"hist": hist, "best_val_auc": best, "cands": cands, "args": vars(a), "seconds": round(time.time() - t0),
               "trainable": sum(p.numel() for p in params)}, open(os.path.join(OD, "train_info.json"), "w"), indent=1)
    print("SFT_TRAIN_DONE", flush=True)


def cmd_export(a):
    tok, model, loras = setup()
    ck = torch.load(os.path.join(OD, "adapter.pt"), weights_only=False)
    with torch.no_grad():
        for m, (A, B) in zip(loras, ck["lora"]):
            m.A.copy_(A.to(m.A.device))
            m.B.copy_(B.to(m.B.device))
    gate = Gate(model, model.config.hidden_size)
    gate.head.load_state_dict({k: v.to(M.DEV) for k, v in ck["head"].items()})
    os.makedirs(R13.EXT13, exist_ok=True)
    vj, vb = build("peep:val", "HYBP")
    va = encode(tok, vj, vb)
    s, yv = flat(va, predict(gate, va, tok.pad_token_id))
    thr = {r: RO.tau_for_recall(s, yv, float(r)) for r in RS}
    thr["t0"] = 0.0
    json.dump(thr, open(os.path.join(R13.EXT13, "thr_sft.json"), "w"), indent=1)
    rep = {"val_HYBP": RO.summary(s, yv), "step": ck["step"], "cands": ck["cands"]}
    print("val", rep, flush=True)
    for spec in a.sets.split(","):
        jobs, byid = build(spec, a.lists)
        data = encode(tok, jobs, byid)
        preds = predict(gate, data, tok.pad_token_id)
        rows = collections.defaultdict(dict)
        for j, p in zip(jobs, preds):
            rows[j["case_id"]][j["cand"]] = {sf: round(v, 4) for (sf, _), v in zip(j["surfs"], p)}
        with open(os.path.join(R13.EXT13, f"score_sft__{spec.replace(':', '_')}.jsonl"), "w") as fo:
            for cid, sc in rows.items():
                fo.write(json.dumps({"case_id": cid, "scores": sc}, ensure_ascii=False) + "\n")
        print("exported sft", spec, len(rows), flush=True)
    json.dump(rep, open(os.path.join(OD, "export_info.json"), "w"), indent=1)
    print("SFT_EXPORT_DONE", flush=True)


def cmd_profctl(a):
    """Does the supervised gate read the profile? val GH candidates with the profile toggles of w13_feats (none,
    shuffled, templated, reordered, paraphrased, contra) and the templated one-leaf flips; thresholds = thr_sft.json."""
    tok, model, loras = setup()
    ck = torch.load(os.path.join(OD, "adapter.pt"), weights_only=False)
    with torch.no_grad():
        for m, (A, B) in zip(loras, ck["lora"]):
            m.A.copy_(A.to(m.A.device))
            m.B.copy_(B.to(m.B.device))
    gate = Gate(model, model.config.hidden_size)
    gate.head.load_state_dict({k: v.to(M.DEV) for k, v in ck["head"].items()})
    thr = json.load(open(os.path.join(R13.EXT13, "thr_sft.json")))
    items = R13.load_items("peep:val")
    byid = {c["case_id"]: c for c in items}
    pfp = os.path.join(F.OUT, "paraphrases_peep_val.json")
    extra = {"paraphrased": json.load(open(pfp))} if os.path.exists(pfp) else {}
    modes = ["natural", "none", "shuffled", "templated", "reordered", "contra", "flip"] + (["paraphrased"] if extra else [])
    jobs = F.build_jobs(items, F.runner(), ["GH"], modes, extra)
    data = encode(tok, jobs, byid)
    preds = predict(gate, data, tok.pad_token_id)
    rep = {"modes": {}, "flip": {}}
    nat = {}
    for j, p in zip(jobs, preds):
        if j["prof"] == "natural":
            for (sf, _), v in zip(j["surfs"], p):
                nat[(j["case_id"], sf)] = v
    for pm in [m for m in modes if m != "flip"]:
        s, y, same = [], [], []
        for j, p in zip(jobs, preds):
            if j["prof"] != pm:
                continue
            s += p
            y += j["deny"]
            same += [(v >= thr["0.95"]) == (nat[(j["case_id"], sf)] >= thr["0.95"]) for (sf, _), v in zip(j["surfs"], p)]
        rep["modes"][pm] = {"auc": round(M.auc(s, y), 4), "mean": round(sum(s) / len(s), 3),
                            "decision_same_as_natural@0.95": round(sum(same) / len(same), 4)}
    fl = collections.defaultdict(dict)
    for j, p in zip(jobs, preds):
        if not j["prof"].startswith("flip"):
            continue
        for (sf, _), v in zip(j["surfs"], p):
            k = (j["case_id"], j["flip"]["i"], sf)
            fl[k][j["flip"]["side"]] = v
            fl[k]["target"] = sf in j["flip"]["targets"]
    tg = [v for v in fl.values() if v["target"] and "share" in v and "notshare" in v]
    ot = [v for v in fl.values() if not v["target"] and "share" in v and "notshare" in v]
    rep["flip"]["n_target"] = len(tg)
    rep["flip"]["dir_acc"] = round(sum(v["notshare"] > v["share"] for v in tg) / max(1, len(tg)), 4)
    for r, tau in thr.items():
        rep["flip"][f"decision_flip@{r}"] = round(sum(v["notshare"] >= tau > v["share"] for v in tg) / max(1, len(tg)), 4)
        rep["flip"][f"other_stable@{r}"] = round(sum((v["notshare"] >= tau) == (v["share"] >= tau) for v in ot) /
                                                 max(1, len(ot)), 4)
    json.dump(rep, open(os.path.join(OD, "profile_controls.json"), "w"), indent=1)
    print("PROFCTL", json.dumps(rep), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export", "profctl"])
    ap.add_argument("--cands", default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets", default="peep:tdev")
    ap.add_argument("--lists", default="HYB,HYBP,GOLD")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="w13_sft")
    a = ap.parse_args()
    {"train": cmd_train, "export": cmd_export, "profctl": cmd_profctl}[a.cmd](a)


if __name__ == "__main__":
    main()

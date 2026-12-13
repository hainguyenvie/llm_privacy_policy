"""Week 14 stage C (protocol configs/w14_protocol_v0.yaml): J2 = the W13 SFT gate + a token head, trained jointly.
Same prompt (PP_SYSTEM + profile + request + numbered HYB/gold detail list), same LoRA r16 / alpha 32 on every linear
layer, same data (peep_fit, train candidates GH), batch 4 prompts, 2 epochs, lr 1e-4, seed 0.
  policy head : linear on the final state at each detail-line end (= SFT), class-balanced BCE on the gold deny label
  token head  : linear on the final state of every request token (causal: it sees the profile and the left context, not
                the detail list), class-balanced BCE on "token overlaps an occurrence of a gold NOT SHARE surface"
  loss        : lam_p * L_policy + lam_s * L_token  (joint: 1 / 1; span-only ablation: 0 / 1)
  gradient interference: every 25 steps the two loss gradients on the LoRA parameters are computed separately; cosine
  checkpoint  : val (peep_val, HYBP list) every 150 steps; joint = best (policy AUC + token AUC) / 2, span-only = best
                token AUC
  export      : policy scores on HYBP -> data/w14/ext/score_<name>__<ds>.jsonl + thr_<name>.json (val HYBP recall
                targets); token-tagger spans -> tag_<name>__<ds>.jsonl, keys c05 / c10 / c20 = the val threshold whose
                spans touch <= 5 / 10 / 20 % of gold SHARE occurrences (largest recall of HYBP-D0 NOT SHARE occurrences)
Usage (server, envs/vllm, one GPU): python scripts/w14_joint.py train --name j2|j2s [--lam-p 1|0] ; export --name ...
"""
import argparse
import collections
import json
import math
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
import w13_feats as F  # noqa: E402
import w13_readout as RO  # noqa: E402
import w13_run as R13  # noqa: E402
import w13_sft as S  # noqa: E402

WS = os.environ.get("WS", ROOT)
EXT14 = os.path.join(ROOT, "data", "w14", "ext")
CAPS = {"c05": 0.05, "c10": 0.10, "c20": 0.20}


def build(spec, cands, limit=0):
    items = R13.load_items(spec)
    if limit:
        items = items[:limit]
    jobs = F.build_jobs(items, F.runner(), cands.split(","), ["natural"])
    return jobs, {c["case_id"]: c for c in items}


def encode(tok, jobs, byid):
    """(ids, detail-line-end positions, deny labels, request token positions, token labels, token char spans)."""
    out = []
    for j in jobs:
        case = byid[j["case_id"]]
        raw = case["raw_prompt"]
        full = M.chat(tok, L.pp_user(j["profile"], raw, j["surfs"]), V.PP_SYSTEM)
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        off = enc["offset_mapping"]
        i0 = full.rfind("\n\nDetails:\n")
        cur, ks = i0 + len("\n\nDetails:\n"), []
        for n, (sf, ty) in enumerate(j["surfs"]):
            line = f"{n + 1}. {sf} ({ty})"
            p = full.find(line, cur)
            ks.append(next(k for k, (s0, s1) in enumerate(off) if s0 <= p + len(line) - 1 < s1))
            cur = p + len(line)
        ir = full.find("Request:\n" + raw) + len("Request:\n")
        deny, share = F.tok_labels(case, len(raw))
        rp, ry, rs, rc = [], [], [], []
        for k, (s0, s1) in enumerate(off):
            if s0 >= ir and s1 <= ir + len(raw) and s1 > s0:
                a, b = s0 - ir, s1 - ir
                rp.append(k)
                ry.append(int(any(deny[a:b])))
                rs.append(int(any(share[a:b])))
                rc.append((a, b))
        out.append({"ids": enc["input_ids"], "ks": ks, "deny": j["deny"], "rp": rp, "ry": ry, "rs": rs, "rc": rc,
                    "case_id": j["case_id"], "surfs": j["surfs"]})
    return out


class Joint(torch.nn.Module):
    def __init__(self, model, d):
        super().__init__()
        self.model = model
        self.head = torch.nn.Linear(d, 1).to(model.device, dtype=torch.float32)
        self.tag = torch.nn.Linear(d, 1).to(model.device, dtype=torch.float32)

    def forward(self, batch, pad_id):
        Lm = max(len(x["ids"]) for x in batch)
        ids = torch.full((len(batch), Lm), pad_id)
        am = torch.zeros((len(batch), Lm), dtype=torch.long)
        for r, x in enumerate(batch):
            ids[r, Lm - len(x["ids"]):] = torch.tensor(x["ids"])
            am[r, Lm - len(x["ids"]):] = 1
        ids, am = ids.to(M.DEV), am.to(M.DEV)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        hdn = self.model.model(input_ids=ids, attention_mask=am, position_ids=pos).last_hidden_state
        pol, tg = [], []
        for r, x in enumerate(batch):
            pad = Lm - len(x["ids"])
            pol.append(self.head(hdn[r, torch.tensor([pad + k for k in x["ks"]], device=M.DEV)].float()).squeeze(-1))
            tg.append(self.tag(hdn[r, torch.tensor([pad + k for k in x["rp"]], device=M.DEV)].float()).squeeze(-1)
                      if x["rp"] else torch.zeros(0, device=M.DEV))
        return pol, tg


def predict(net, data, pad_id, bs=8):
    net.eval()
    pol, tg = [None] * len(data), [None] * len(data)
    order = sorted(range(len(data)), key=lambda i: len(data[i]["ids"]))
    with torch.no_grad():
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            p, t = net([data[i] for i in idx], pad_id)
            for i, a, c in zip(idx, p, t):
                pol[i], tg[i] = a.float().cpu().tolist(), c.float().cpu().tolist()
    return pol, tg


def load_net(name):
    tok, model, loras = S.setup()
    ck = torch.load(os.path.join(WS, "models", f"w14_{name}", "adapter.pt"), weights_only=False)
    with torch.no_grad():
        for m, (A, B) in zip(loras, ck["lora"]):
            m.A.copy_(A.to(m.A.device))
            m.B.copy_(B.to(m.B.device))
    net = Joint(model, model.config.hidden_size)
    net.head.load_state_dict({k: v.to(M.DEV) for k, v in ck["head"].items()})
    net.tag.load_state_dict({k: v.to(M.DEV) for k, v in ck["tag"].items()})
    return tok, net, ck


def cmd_train(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    tok, model, loras = S.setup()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    net = Joint(model, model.config.hidden_size)
    jobs, byid = build("peep:fit", "GH", a.limit)
    tr = encode(tok, jobs, byid)
    vj, vb = build("peep:val", "HYBP", a.limit)
    va = encode(tok, vj, vb)
    ys = [v for x in tr for v in x["deny"]]
    ts = [v for x in tr for v in x["ry"]]
    pos_p, pos_t = sum(ys) / len(ys), sum(ts) / len(ts)
    lora_params = [p for m in loras for p in (m.A, m.B)]
    params = lora_params + list(net.head.parameters()) + list(net.tag.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 30 if s < 30 else
                                              max(0.0, (steps - s) / max(1, steps - 30)))
    print(f"{a.name}: {len(tr)} prompts, {len(ys)} cands (deny {pos_p:.3f}), {len(ts)} request tokens (deny "
          f"{pos_t:.4f}); val {len(va)}; steps {steps}; lam_p {a.lam_p} lam_s {a.lam_s}", flush=True)
    od = os.path.join(WS, "models", f"w14_{a.name}")
    os.makedirs(od, exist_ok=True)
    best, hist, cosines, t0, step = -1.0, [], [], time.time(), 0

    def losses(bi):
        pol, tg = net([tr[i] for i in bi], tok.pad_token_id)
        z = torch.cat(pol)
        y = torch.tensor([v for i in bi for v in tr[i]["deny"]], dtype=torch.float32, device=M.DEV)
        wt = torch.where(y > 0.5, 0.5 / pos_p, 0.5 / (1 - pos_p))
        lp = torch.nn.functional.binary_cross_entropy_with_logits(z, y, weight=wt)
        zt = torch.cat(tg)
        yt = torch.tensor([v for i in bi for v in tr[i]["ry"]], dtype=torch.float32, device=M.DEV)
        wtt = torch.where(yt > 0.5, 0.5 / pos_t, 0.5 / (1 - pos_t))
        ls = torch.nn.functional.binary_cross_entropy_with_logits(zt, yt, weight=wtt)
        return lp, ls
    for ep in range(a.epochs):
        order = list(range(len(tr)))
        random.shuffle(order)
        chunks = [order[i:i + a.bs * 16] for i in range(0, len(order), a.bs * 16)]
        batches = []
        for ch in chunks:
            ch.sort(key=lambda i: len(tr[i]["ids"]))
            batches += [ch[i:i + a.bs] for i in range(0, len(ch), a.bs)]
        random.shuffle(batches)
        for bi in batches:
            net.train()
            lp, ls = losses(bi)
            if step % 25 == 0 and a.lam_p > 0:
                gp = torch.autograd.grad(lp, lora_params, retain_graph=True, allow_unused=True)
                gs = torch.autograd.grad(ls, lora_params, retain_graph=True, allow_unused=True)
                fp_ = torch.cat([g.flatten() for g in gp if g is not None])
                fs_ = torch.cat([g.flatten() for g in gs if g is not None])
                cos = float(torch.nn.functional.cosine_similarity(fp_, fs_, dim=0))
                cosines.append({"step": step, "cos": round(cos, 4), "norm_p": round(float(fp_.norm()), 4),
                                "norm_s": round(float(fs_.norm()), 4)})
                del gp, gs, fp_, fs_
            (a.lam_p * lp + a.lam_s * ls).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                print(f"step {step}/{steps} lp {lp.item():.4f} ls {ls.item():.4f} "
                      f"{('cos ' + str(cosines[-1]['cos'])) if cosines else ''} {time.time() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == steps:
                pol, tg = predict(net, va, tok.pad_token_id)
                s = [v for p in pol for v in p]
                yv = [v for x in va for v in x["deny"]]
                st = [v for t in tg for v in t]
                yt = [v for x in va for v in x["ry"]]
                pa, ta = M.auc(s, yv), M.auc(st, yt)
                crit = ta if a.lam_p == 0 else (pa + ta) / 2
                hist.append({"step": step, "val_policy_auc": round(pa, 4), "val_token_auc": round(ta, 4),
                             "fm@0.95": RO.fm_at(s, yv, 0.95)})
                print("EVAL", hist[-1], flush=True)
                if crit > best:
                    best = crit
                    torch.save({"lora": [(m.A.detach().cpu(), m.B.detach().cpu()) for m in loras],
                                "head": {k: v.cpu() for k, v in net.head.state_dict().items()},
                                "tag": {k: v.cpu() for k, v in net.tag.state_dict().items()}, "step": step,
                                "lam_p": a.lam_p, "lam_s": a.lam_s}, os.path.join(od, "adapter.pt"))
    json.dump({"hist": hist, "cosines": cosines, "best_crit": best, "args": vars(a), "seconds": round(time.time() - t0),
               "trainable": sum(p.numel() for p in params)}, open(os.path.join(od, "train_info.json"), "w"), indent=1)
    print("JOINT_TRAIN_DONE", a.name, flush=True)


def tag_spans(x, probs, tau, raw):
    """contiguous request tokens with p >= tau (one-token gaps of whitespace / punctuation bridged), snapped to words."""
    spans, cur = [], None
    for (a, b), p in zip(x["rc"], probs):
        if p >= tau:
            if cur and a - cur[1] <= 1:
                cur[1] = b
            else:
                if cur:
                    spans.append(cur)
                cur = [a, b]
    if cur:
        spans.append(cur)
    out = []
    for a, b in spans:
        while a < b and not raw[a].isalnum():
            a += 1
        while b > a and not raw[b - 1].isalnum():
            b -= 1
        while a > 0 and raw[a - 1].isalnum():
            a -= 1
        while b < len(raw) and raw[b].isalnum():
            b += 1
        if b > a:
            out.append([a, b])
    return out


def occ_sets(case, hyb):
    """gold NOT SHARE occurrences split into HYBP-covered / D0, gold SHARE occurrences."""
    t = case["raw_prompt"]
    d0, ns, sh = [], [], []
    for g in case["gold_spans"]:
        for s, e in (W.find_all(t, g["surface"], ci=True) or [(g["start"], g["end"])]):
            if g["hard_deny"]:
                ns.append((s, e))
                if not any(h["start"] < e and s < h["end"] for h in hyb):
                    d0.append((s, e))
            else:
                sh.append((s, e))
    return d0, ns, sh


def cover(sp, s, e):
    return sum(max(0, min(e, b) - max(s, a)) for a, b in sp) >= 0.5 * (e - s)


def touch(sp, s, e):
    return any(a < e and s < b for a, b in sp)


def cmd_export(a):
    tok, net, ck = load_net(a.name)
    os.makedirs(EXT14, exist_ok=True)
    run = F.runner()
    taus = sorted({round(x, 3) for x in [i / 100 for i in range(5, 100, 5)] + [0.97, 0.98, 0.99, 0.995]})
    rep = {"step": ck["step"], "lam_p": ck["lam_p"]}
    cap_tau = None
    for spec in ["peep:val"] + [s for s in a.sets.split(",") if s and s != "peep:val"]:
        jobs, byid = build(spec, "HYBP")
        data = encode(tok, jobs, byid)
        pol, tg = predict(net, data, tok.pad_token_id)
        if spec == "peep:val":
            s = [v for p in pol for v in p]
            yv = [v for x in data for v in x["deny"]]
            thr = {r: RO.tau_for_recall(s, yv, float(r)) for r in RO.RS}
            thr["t0"] = 0.0
            json.dump(thr, open(os.path.join(EXT14, f"thr_{a.name}.json"), "w"), indent=1)
            rep["val_policy"] = RO.summary(s, yv)
            rep["val_token_auc"] = M.auc([v for t in tg for v in t], [v for x in data for v in x["ry"]])
            curve = []
            for tau in taus:
                lg = math.log(tau / (1 - tau))
                d0n = d0c = shn = sht = nsn = nsc = 0
                for x, t in zip(data, tg):
                    case = byid[x["case_id"]]
                    sp = tag_spans(x, [1 / (1 + math.exp(-v)) for v in t], tau, case["raw_prompt"])
                    d0, ns, sh = occ_sets(case, run.cands("HYBP", case))
                    d0n += len(d0)
                    d0c += sum(cover(sp, s_, e_) for s_, e_ in d0)
                    nsn += len(ns)
                    nsc += sum(cover(sp, s_, e_) for s_, e_ in ns)
                    shn += len(sh)
                    sht += sum(touch(sp, s_, e_) for s_, e_ in sh)
                curve.append({"tau": tau, "logit": round(lg, 3), "d0_recovered": round(d0c / max(1, d0n), 4),
                              "ns_covered": round(nsc / max(1, nsn), 4), "share_touched": round(sht / max(1, shn), 4)})
            rep["val_tag_curve"] = curve
            rep["val_d0_occurrences"] = d0n
            cap_tau = {}
            for k, cap in CAPS.items():
                ok = [c for c in curve if c["share_touched"] <= cap]
                cap_tau[k] = (max(ok, key=lambda c: (c["d0_recovered"], c["tau"]))["tau"] if ok else 0.999)
            rep["cap_tau"] = cap_tau
            print("VAL", json.dumps({k: rep[k] for k in ("val_policy", "val_token_auc", "cap_tau")}), flush=True)
            for k, tau in cap_tau.items():
                print("  ", k, next(c for c in curve if c["tau"] == tau) if tau in taus else tau, flush=True)
        rows = collections.defaultdict(lambda: {"scores": {}, "spans": {}})
        for x, p, t in zip(data, pol, tg):
            raw = byid[x["case_id"]]["raw_prompt"]
            r = rows[x["case_id"]]
            r["scores"]["HYBP"] = {sf: round(v, 4) for (sf, _), v in zip(x["surfs"], p)}
            pr = [1 / (1 + math.exp(-v)) for v in t]
            for k, tau in cap_tau.items():
                r["spans"][k] = tag_spans(x, pr, tau, raw)
        for cid in byid:  # cases without HYBP candidates: no score row needed, but a (possibly empty) tag row
            if cid not in rows:
                rows[cid]["spans"] = {k: [] for k in cap_tau}
        ds = spec.replace(":", "_")
        with open(os.path.join(EXT14, f"score_{a.name}__{ds}.jsonl"), "w") as fs, \
                open(os.path.join(EXT14, f"tag_{a.name}__{ds}.jsonl"), "w") as ft:
            for cid, r in rows.items():
                if r["scores"]:
                    fs.write(json.dumps({"case_id": cid, "scores": r["scores"]}, ensure_ascii=False) + "\n")
                ft.write(json.dumps({"case_id": cid, "spans": r["spans"]}) + "\n")
        print("exported", a.name, spec, len(rows), flush=True)
    json.dump(rep, open(os.path.join(WS, "models", f"w14_{a.name}", "export_info.json"), "w"), indent=1)
    print("JOINT_EXPORT_DONE", a.name, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--lam-p", type=float, default=1.0)
    ap.add_argument("--lam-s", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets", default="peep:tdev")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"train": cmd_train, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()

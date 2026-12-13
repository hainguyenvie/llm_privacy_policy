"""Week 14 stage A (protocol configs/w14_protocol_v0.yaml): supervision-matched generative rewriters on Qwen2.5-3B.
  rwr   A-RWR: target = deterministic gold mask of the raw request (= POL_GOLD outbound), input = RWR_SYSTEM + profile +
        request (no candidates, no gold metadata at inference)
  prfc  A-PRFC (A-PROFIT corrected, INDEPENDENT_REIMPL): official PEEP paraphraser prompt -> the selected local
        Llama-3.1-8B sample (runs/w14/prft_fit/oss/PRFT.jsonl, selection rule in the protocol)
Recipe = W13 SFT: LoRA r16 / alpha 32 on q/k/v/o/gate/up/down of every layer, AdamW lr 1e-4, warmup 30, linear decay,
2 epochs, batch 4 prompts, seed 0, loss on the target tokens only; val (peep_val) teacher-forced loss every 200 steps,
best checkpoint kept, merged into bf16 weights -> $WS/models/w14_<task> (served by vLLM).
Usage (server, envs/vllm, one GPU): python scripts/w14_rwr.py train --task rwr|prfc [--smoke]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w11_mech as M  # noqa: E402
import w12_lib as L12  # noqa: E402
import w12_profit_train as PT  # noqa: E402
import w12_run as R  # noqa: E402
import w14_lib as K  # noqa: E402

WS = os.environ.get("WS", ROOT)


def prfc_pool(items):
    """A-PRFC target selection (protocol v0): per fit row, the 4 Llama-3.1-8B official-prompt samples."""
    fp = os.path.join(WS, "runs", "w14", "prft_fit", "oss", "PRFT.jsonl")
    tmpl = open(os.path.join(R.PRF_DIR, "paraphraser.txt")).read()
    rows = {}
    for x in open(fp):
        r = json.loads(x)
        rows[r["case_id"]] = r
    data, raw_pool, st = [], [], {"rows": len(rows), "kept_para": 0, "no_valid_sample": 0}
    for cid, c in items.items():
        r = rows.get(cid)
        if r is None:
            continue
        prompt = tmpl.replace("{query}", c["raw_prompt"]).replace("{profile}", c["policy"].get("profile") or "")
        ns = [s["surface"] for s in c["gold_spans"] if s["hard_deny"]]
        sh = sorted({s["surface"] for s in c["gold_spans"] if not s["hard_deny"]})
        if not ns:
            raw_pool.append((prompt, "[[[ ### rationale ### ]]]\nThe query does not reveal anything the user wants "
                             "protected, so it can be sent unchanged.\n[[[ ### createdPrompt ### ]]]\n" + c["raw_prompt"]
                             + "\n[[[ ### completed ### ]]]", cid))
            continue
        best = None
        for smp in r["samples"]:
            if not smp or R.MARK not in smp:
                continue
            created = L12.strip_marker(smp).strip()
            if not created or any(W_find(created, s) for s in ns):
                continue
            if K.rewriter_checks(c["raw_prompt"], created)["jaccard"] >= 0.95:
                continue
            key = (-sum(bool(W_find(created, s)) for s in sh), abs(len(created) - len(c["raw_prompt"])))
            if best is None or key < best[0]:
                best = (key, smp.strip())
        if best is None:
            st["no_valid_sample"] += 1
            continue
        data.append((prompt, best[1], cid))
        st["kept_para"] += 1
    raw_pool.sort(key=lambda x: hashlib.sha256(("w14-prfc" + x[2]).encode()).hexdigest())
    n_raw = min(len(raw_pool), int(len(data) / 3))  # raw-query targets <= 25 % of the final pool
    data += raw_pool[:n_raw]
    st["kept_raw"] = n_raw
    st["pool"] = len(data)
    return [(p, y) for p, y, _ in data], st


def W_find(text, sf):
    import w11_prepare_peep as P
    return P.find(text, sf)


def build(task, spec, tok):
    items = {c["case_id"]: c for c in R.load_items(spec)}
    if task == "rwr":
        data = [(M.chat(tok, K.rwr_user(c["policy"].get("profile"), c["raw_prompt"]), K.RWR_SYSTEM), K.rwr_target(c))
                for c in items.values()]
        return data, {"rows": len(data)}
    data, st = prfc_pool(items) if spec == "peep:fit" else ([], {})
    if spec != "peep:fit":  # val loss for prfc: the gold-mask target is not the prfc target; use the fit pool split
        return [], st
    return [(M.chat(tok, p), y) for p, y in data], st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--task", choices=["rwr", "prfc"], required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    tok, model = M.load_model("q3")
    tok.padding_side = "right"
    if a.smoke:
        tr = [(M.chat(tok, K.rwr_user("Keep my name private.", f"I am Anna and I need help with job {i}."),
                      K.RWR_SYSTEM), f"I am [NAME1] and I need help with job {i}.") for i in range(6)]
        va, st = tr[:2], {"smoke": True}
        a.epochs, a.eval_every = 1, 1
    else:
        tr, st = build(a.task, "peep:fit", tok)
        if a.task == "rwr":
            va, _ = build("rwr", "peep:val", tok)
        else:  # prfc: hold out 5 % of the pool (hash order) for the checkpoint loss
            tr.sort(key=lambda x: hashlib.sha256(x[1].encode()).hexdigest())
            k = max(20, len(tr) // 20)
            va, tr = tr[:k], tr[k:]
    print("data", json.dumps(st), "train", len(tr), "val", len(va), flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    loras = []
    for ly in model.model.layers:
        for parent, names in ((ly.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                              (ly.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for nm in names:
                m = PT.LoRA(getattr(parent, nm), a.r, 2 * a.r)
                setattr(parent, nm, m)
                loras.append((parent, nm, m))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [p for _, _, m in loras for p in (m.A, m.B)]

    def encode(p, y):
        ids_p = tok(p, add_special_tokens=False)["input_ids"]
        ids_y = tok(y + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (ids_p + ids_y)[: a.max_len]
        lab = ([-100] * len(ids_p) + ids_y)[: a.max_len]
        return ids, lab
    etr, eva = [encode(p, y) for p, y in tr], [encode(p, y) for p, y in va]
    print("tokens: train max", max(len(x) for x, _ in etr), "mean", sum(len(x) for x, _ in etr) // len(etr), flush=True)

    def batch_loss(idx, enc):
        L_ = max(len(enc[i][0]) for i in idx)
        ids = torch.full((len(idx), L_), tok.pad_token_id)
        lab = torch.full((len(idx), L_), -100)
        am = torch.zeros((len(idx), L_), dtype=torch.long)
        for r, i in enumerate(idx):
            x, y = enc[i]
            ids[r, :len(x)] = torch.tensor(x)
            lab[r, :len(y)] = torch.tensor(y)
            am[r, :len(x)] = 1
        out = model(input_ids=ids.to(M.DEV), attention_mask=am.to(M.DEV), labels=lab.to(M.DEV))
        return out.loss, int((lab != -100).sum())

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        order = sorted(range(len(eva)), key=lambda i: len(eva[i][0]))
        with torch.no_grad():
            for b in range(0, len(order), 4):
                lo, k = batch_loss(order[b:b + 4], eva)
                tot += lo.item() * k
                n += k
        model.train()
        return tot / max(1, n)
    steps = a.epochs * ((len(etr) + a.bs - 1) // a.bs)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 30 if s < 30 else
                                              max(0.0, (steps - s) / max(1, steps - 30)))
    od = os.path.join(WS, "models", f"w14_{a.task}")
    os.makedirs(od, exist_ok=True)
    best, hist, t0, step = 1e9, [], time.time(), 0
    best_state = None
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(etr)))
        random.shuffle(order)
        chunks = [order[i:i + a.bs * 16] for i in range(0, len(order), a.bs * 16)]
        batches = []
        for ch in chunks:
            ch.sort(key=lambda i: len(etr[i][0]))
            batches += [ch[i:i + a.bs] for i in range(0, len(ch), a.bs)]
        random.shuffle(batches)
        for bi in batches:
            loss, _ = batch_loss(bi, etr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == steps:
                vl = val_loss()
                hist.append({"step": step, "val_loss": round(vl, 5)})
                print("EVAL", hist[-1], flush=True)
                if vl < best:
                    best = vl
                    best_state = [(m.A.detach().clone(), m.B.detach().clone()) for _, _, m in loras]
                    best_step = step
    with torch.no_grad():
        for (_, _, m), (A, B) in zip(loras, best_state):
            m.A.copy_(A)
            m.B.copy_(B)
    for parent, nm, m in loras:
        setattr(parent, nm, m.merge())
    if a.smoke:
        print("SMOKE_OK", hist, flush=True)
        return
    model.config.use_cache = True
    model.save_pretrained(od, safe_serialization=True)
    tok.padding_side = "left"
    tok.save_pretrained(od)
    json.dump({"stats": st, "args": vars(a), "hist": hist, "best_step": best_step, "best_val_loss": best,
               "trainable": sum(p.numel() for p in params), "base": "Qwen/Qwen2.5-3B-Instruct",
               "seconds": round(time.time() - t0), "n_train": len(etr), "n_val": len(eva)},
              open(os.path.join(od, "w14_train_info.json"), "w"), indent=1)
    print("W14_TRAIN_DONE", a.task, od, flush=True)


if __name__ == "__main__":
    main()

"""Week 12 B3 (protocol w12 v0): PROFIT-R, an INDEPENDENT REIMPLEMENTATION of the PEEP paper's paraphraser fine-tuning
(official checkpoints / training CSV not released; repo guillemram97/privacy_profiles @e6f9ee6 has prompts and an
unsloth LoRA script only).

Training data (peep_fit, PRF3 = official paraphraser prompt + Llama-3.2-3B zero-shot, gpt-oss external, base
aggregator): keep the paraphraser output iff the pipeline answer is judged at least as good as the external model's
answer to the raw query (J2 official) AND the share of the row's NOT SHARE spans exposed in the created prompt is
< 0.30 (paper filter); otherwise, if the raw query exposes no NOT SHARE span, keep the raw query as the target (paper:
"original queries with zero leakage"), written in the official output format.
LoRA (paper / official script): r 16, alpha 32, q/k/v/o/gate/up/down, lr 5e-4, effective batch 32, 200 steps, warmup
10 then linear decay, seed 0; bf16 base weights (paper: 4-bit), loss on the completion only. Merged weights are saved to
$WS/models/w12_profit_r3 (served by vLLM as w12/profit-r3).
Usage (server, envs/vllm, one GPU): python scripts/w12_profit_train.py [--steps 200]
"""
import argparse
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
import w11_mech as M  # noqa: E402
import w12_lib as L12  # noqa: E402
import w12_run as R  # noqa: E402

WS = os.environ.get("WS", ROOT)


class LoRA(torch.nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)

    def merge(self):
        with torch.no_grad():
            self.base.weight += (self.B @ self.A * self.scale).to(self.base.weight.dtype)
        return self.base


def jacc(a, b):
    A, B = set(L12.words(a)), set(L12.words(b))
    return len(A & B) / max(1, len(A | B))


def build_data(tmpl, copy_filter=False):
    """copy_filter (W13 PRFR3c, protocol w13 v0): drop every raw-query target and every paraphrase whose created
    prompt has word-level Jaccard >= 0.8 with the raw query."""
    items = {c["case_id"]: c for c in R.load_items("peep:fit")}
    fp = os.path.join(WS, "runs", "w12", "prf_fit", "oss", "PRF3.jsonl")
    rows = [json.loads(x) for x in open(fp)]
    data, stats = [], {"rows": len(rows), "kept_para": 0, "kept_raw": 0, "dropped": 0}
    for r in rows:
        c = items.get(r["case_id"])
        if c is None:
            continue
        e = r["exp"]
        frac = e["exp_hard"] / e["n_hard"] if e["n_hard"] else 0.0
        good = r.get("util", {}).get("gem", {}).get("official") == 1
        prompt = tmpl.replace("{query}", c["raw_prompt"]).replace("{profile}", c["policy"].get("profile") or "")
        raw = (r.get("meta") or {}).get("para_raw")
        if good and frac < 0.30 and raw:
            if copy_filter and jacc(L12.strip_marker(raw), c["raw_prompt"]) >= 0.8:
                stats["dropped_copy_para"] = stats.get("dropped_copy_para", 0) + 1
                continue
            data.append((prompt, raw.strip()))
            stats["kept_para"] += 1
        elif e["n_hard"] == 0 and not copy_filter:
            tgt = ("[[[ ### rationale ### ]]]\nThe query does not reveal anything the user wants protected, so it can "
                   "be sent unchanged.\n[[[ ### createdPrompt ### ]]]\n" + c["raw_prompt"] +
                   "\n[[[ ### completed ### ]]]")
            data.append((prompt, tgt))
            stats["kept_raw"] += 1
        else:
            stats["dropped"] += 1
    return data, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--bsz", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--copy-filter", action="store_true", help="W13 PRFR3c training-pool filter")
    ap.add_argument("--out", default="w12_profit_r3")
    ap.add_argument("--smoke", action="store_true", help="CPU smoke test: 6 synthetic pairs, 2 steps, no save")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    tmpl = open(os.path.join(R.PRF_DIR, "paraphraser.txt")).read()
    if a.smoke:
        M.DEV = "cpu"
        a.steps, a.micro, a.bsz, a.max_len = 2, 2, 4, 1600
        data = [(tmpl.replace("{query}", f"Write a note to Anna about job {i}").replace("{profile}", "Hide Anna."),
                 "[[[ ### rationale ### ]]]\nhide\n[[[ ### createdPrompt ### ]]]\nWrite a note.\n[[[ ### completed ### ]]]")
                for i in range(6)]
        stats = {"smoke": True}
    else:
        data, stats = build_data(tmpl, a.copy_filter)
    print("data", json.dumps(stats), flush=True)
    tok, model = M.load_model("l3")
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for p in model.parameters():
        p.requires_grad_(False)
    loras = []
    for ly in model.model.layers:
        for parent, names in ((ly.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                              (ly.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for nm in names:
                m = LoRA(getattr(parent, nm), a.r, 2 * a.r)
                setattr(parent, nm, m)
                loras.append((parent, nm, m))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [p for _, _, m in loras for p in (m.A, m.B)]
    print("trainable", sum(p.numel() for p in params), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(  # warmup 10 steps, then linear decay to 0
        opt, lambda s: (s + 1) / 10 if s < 10 else max(0.0, (a.steps - s) / max(1, a.steps - 10)))

    def encode(p, y):
        pr = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ids_p = tok(pr, add_special_tokens=False)["input_ids"]
        ids_y = tok(y + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (ids_p + ids_y)[: a.max_len]
        lab = ([-100] * len(ids_p) + ids_y)[: a.max_len]
        return ids, lab
    enc = [encode(p, y) for p, y in data]
    accum = a.bsz // a.micro
    order = []
    model.train()
    t0 = time.time()
    for step in range(a.steps):
        tot = 0.0
        batch = []
        while len(batch) < a.bsz:  # one effective batch of 32 random examples (epoch-wise shuffle) ...
            if not order:
                order = list(range(len(enc)))
                random.shuffle(order)
            batch.append(order.pop())
        batch.sort(key=lambda i: len(enc[i][0]))  # ... split into length-sorted micro-batches (less padding)
        for mb in range(accum):
            idx = batch[mb * a.micro:(mb + 1) * a.micro]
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
            (out.loss / accum).backward()
            tot += out.loss.item() / accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == a.steps - 1:
            print(f"step {step} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
    for parent, nm, m in loras:
        setattr(parent, nm, m.merge())
    if a.smoke:
        print("SMOKE_OK merged", type(model.model.layers[0].self_attn.q_proj).__name__, flush=True)
        return
    model.config.use_cache = True
    od = os.path.join(WS, "models", a.out)
    os.makedirs(od, exist_ok=True)
    model.save_pretrained(od, safe_serialization=True)
    tok.padding_side = "left"
    tok.save_pretrained(od)
    json.dump({"stats": stats, "args": vars(a), "base": "meta-llama/Llama-3.2-3B-Instruct",
               "time_s": round(time.time() - t0)}, open(os.path.join(od, "w12_train_info.json"), "w"), indent=1)
    print("PROFIT_TRAIN_DONE", od, flush=True)


if __name__ == "__main__":
    main()

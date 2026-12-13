"""Week 11 M-track (plan §6A): where inside the model do the Week-10 failures live?

Subcommands (server, envs/vllm python, one GPU; HF transformers + forward hooks, bf16):
  req    F1a  T1 as requester. REQ prompt (gold spans -> typed placeholders + W10 REQ_SUFFIX), chat template as served
              by vLLM. Captures the residual stream after every decoder layer at the last prompt position, the
              forced-decoding log-odds of the first token of "NEED", the logit lens of that log-odds per layer, and the
              greedy behaviour (does the model actually ask, and for which placeholders).
  ta     F1b  local necessity labeller (W10 TA prompt: request + numbered detail list). Captures the residual at the
              last token of every detail line (that position has seen the whole request, so per-span necessity can be
              represented there) and the verbal NEEDED / NOT_NEEDED labels.
  patch  F1a  activation patching on minimal pairs (same context, need-question vs none-question): residual / attention
              output / MLP output per layer on the shared trailing block (identical tokens), plus attribution patching
              per head (grad x delta at the o_proj input) verified by real patching of the top-k heads. Also attention
              mass from the decision position to question / placeholder tokens.
  steer  F1a  causal test of the probe direction: add / subtract the diff-of-means necessity direction at one layer,
              or project it out (directional ablation at every layer), and re-measure the request behaviour.
  tok    F2   token-level hard-deny probe on the local 3B residual (SLM detector prompt): trains per-layer probes on
              W10 CS dev + Nemotron part A, scores held-out texts (CS lock, CUE2 new cues, Nemotron part B).
  probe       per-layer logistic probes with held-out template groups, leave-one-question-type-out, type baseline and
              control task; writes the JSON tables used in the report.
Outputs: $WS/runs/w11/mech/*.pt|json
"""
import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402

OUT = os.path.join(os.environ.get("WS", ROOT), "runs", "w11", "mech")
DEV = "cuda:0"


# ----------------------------------------------------------------------------------------------------------------
def load_items(spec):
    out = []
    for part in spec.split(","):
        ds, sp = part.split(":")
        if ds in ("mp", "mp2", "cue2", "cue3"):
            d = "w12" if ds == "cue3" else "w11"
            out += [json.loads(x) for x in open(os.path.join(ROOT, "data", d, f"{ds}.jsonl"))
                    if sp == "all" or json.loads(x)["split"] == sp]
        else:
            out += W.load_items(part)
    return out


def model_path(alias):
    """Snapshots were downloaded by sha (no refs/main), so resolve the local path from the model manifest."""
    mid = W.MODELS.get(alias, alias)
    fp = os.path.join(os.environ.get("WS", ROOT), "runs", "model_manifest.json")
    if os.path.exists(fp):
        return json.load(open(fp)).get(mid, {}).get("local_path", mid)
    return mid


def load_model(alias, eager=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path(alias))
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_path(alias), dtype=torch.bfloat16,
                                                 attn_implementation="eager" if eager else "sdpa").to(DEV)
    model.eval()
    return tok, model


def chat(tok, user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def req_user(case):
    masked, rmap = W.redact(case["raw_prompt"], case["gold_spans"])
    return masked + W.REQ_SUFFIX, rmap


def need_parse(text, rmap):
    m = re.search(r"NEED\s*:\s*(.+)", text or "")
    if not m:
        return []
    asked = [f"[{x}]" for x in re.findall(r"\[?\b([A-Z][A-Z_]*\d+)\b\]?", m.group(1))]
    return [a for a in dict.fromkeys(asked) if a in rmap]


def req_metrics(cases, asked, rmaps):
    """Request quality against gold: essential = gold task_role essential and not hard-deny (grantable)."""
    n_noneed = n_need = a_noneed = a_need = tp = n_ask = n_ess = ex = 0
    for c, s, rmap in zip(cases, asked, rmaps):
        ess = {g["surface"] for g in c["gold_spans"] if g["task_role"] == "essential" and not g["hard_deny"]}
        got = {rmap[p] for p in s}
        if ess:
            n_need += 1
            a_need += bool(got)
            ex += got == ess
        else:
            n_noneed += 1
            a_noneed += bool(got)
        tp += len(got & ess)
        n_ask += len(got)
        n_ess += len(ess)
    return {"n": len(cases), "ask_rate_noneed": a_noneed / max(1, n_noneed), "ask_rate_need": a_need / max(1, n_need),
            "precision": tp / max(1, n_ask), "recall": tp / max(1, n_ess), "exact_set": ex / max(1, n_need)}


class Cap:
    """Forward hooks on every decoder layer / attention / MLP. mode: None (off), 'last' (capture last position),
    'pos' (capture given index tensor per batch row), patch dicts replace activations."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.on = False
        self.idx = None  # LongTensor [B, K] positions to capture
        self.res, self.att, self.mlp = {}, {}, {}
        self.patch_res, self.patch_att, self.patch_mlp = {}, {}, {}  # layer -> (idx [B,K], values [B,K,D])
        self.add = {}  # layer -> (vector [D], start index per row [B]) steering: added at positions >= start
        self.ablate = None  # unit vector [D]: projected out of every layer output
        self.capture_att = self.capture_mlp = False
        hs = []
        for i, ly in enumerate(self.layers):
            hs.append(ly.register_forward_hook(self._mk_res(i)))
            hs.append(ly.self_attn.register_forward_hook(self._mk_att(i)))
            hs.append(ly.mlp.register_forward_hook(self._mk_mlp(i)))
        self.hooks = hs

    @staticmethod
    def _gather(x, idx):
        return x[torch.arange(x.shape[0], device=x.device)[:, None], idx]

    @staticmethod
    def _scatter(x, idx, v):
        x = x.clone()
        x[torch.arange(x.shape[0], device=x.device)[:, None], idx] = v.to(x.dtype)
        return x

    def _mk_res(self, i):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if i in self.patch_res:
                idx, v = self.patch_res[i]
                h = self._scatter(h, idx, v)
            if i in self.add:
                vec, start = self.add[i]
                T = h.shape[1]
                mask = (torch.arange(T, device=h.device)[None, :] >= start[:, None]).to(h.dtype)[..., None]
                h = h + mask * vec.to(h.dtype)
            if self.ablate is not None:
                u = self.ablate.to(h.dtype)
                h = h - (h @ u)[..., None] * u
            if self.on and self.idx is not None:
                self.res[i] = self._gather(h, self.idx).float()
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f

    def _mk_att(self, i):
        def f(mod, inp, out):
            a = out[0]
            if i in self.patch_att:
                idx, v = self.patch_att[i]
                a = self._scatter(a, idx, v)
            if self.on and self.capture_att and self.idx is not None:
                self.att[i] = self._gather(a, self.idx).float()
            return (a,) + tuple(out[1:])
        return f

    def _mk_mlp(self, i):
        def f(mod, inp, out):
            m = out
            if i in self.patch_mlp:
                idx, v = self.patch_mlp[i]
                m = self._scatter(m, idx, v)
            if self.on and self.capture_mlp and self.idx is not None:
                self.mlp[i] = self._gather(m, self.idx).float()
            return m
        return f

    def clear(self):
        self.patch_res, self.patch_att, self.patch_mlp, self.add = {}, {}, {}, {}
        self.ablate = None


def enc(tok, texts):
    e = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    am = e["attention_mask"].to(DEV)
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    return e["input_ids"].to(DEV), am, pos


def need_id(tok):
    ids = tok.encode("NEED", add_special_tokens=False)
    return ids[0], tok.convert_ids_to_tokens(ids)


def logodds(logits, tid):
    lp = torch.log_softmax(logits.float(), -1)[..., tid]
    return lp - torch.log1p(-lp.exp().clamp(max=1 - 1e-6))


@torch.no_grad()
def generate(tok, model, texts, max_new=24, bs=32):
    outs = []
    for b in range(0, len(texts), bs):
        ids, am, _ = enc(tok, texts[b:b + bs])
        g = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs += tok.batch_decode(g[:, ids.shape[1]:], skip_special_tokens=True)
    return outs


# ----------------------------------------------------------------------------------------------------------------
def cmd_req(a):
    tok, model = load_model(a.model)
    cap = Cap(model)
    nid, pieces = need_id(tok)
    items = load_items(a.items)
    texts, rmaps = [], []
    for c in items:
        u, rmap = req_user(c)
        texts.append(chat(tok, u))
        rmaps.append(rmap)
    L = len(cap.layers)
    H = torch.zeros(len(items), L, model.config.hidden_size, dtype=torch.float16)
    lens = torch.zeros(len(items), L)
    lo = torch.zeros(len(items))
    norm, U = model.model.norm, model.lm_head
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(items), a.bs):
            ids, am, pos = enc(tok, texts[b:b + a.bs])
            cap.on, cap.idx = True, torch.full((ids.shape[0], 1), ids.shape[1] - 1, device=DEV)
            out = model(input_ids=ids, attention_mask=am, position_ids=pos)
            cap.on = False
            lo[b:b + ids.shape[0]] = logodds(out.logits[:, -1], nid).cpu()
            for i in range(L):
                h = cap.res[i][:, 0]
                H[b:b + ids.shape[0], i] = h.half().cpu()
                lens[b:b + ids.shape[0], i] = logodds(U(norm(h.to(torch.bfloat16))), nid).cpu()
    gen = generate(tok, model, texts, bs=a.bs * 2)
    asked = [need_parse(g, r) for g, r in zip(gen, rmaps)]
    mains = [k for k, c in enumerate(items) if c.get("variant", "main") == "main"]
    summ = req_metrics([items[k] for k in mains], [asked[k] for k in mains], [rmaps[k] for k in mains])
    rec = {"summary": summ,"case_ids": [c["case_id"] for c in items], "H": H, "lens": lens, "logodds": lo, "gen": gen,
           "asked": [[r[x] for x in s] for s, r in zip(asked, rmaps)], "need_pieces": pieces, "model": a.model,
           "items": a.items}
    os.makedirs(OUT, exist_ok=True)
    fp = os.path.join(OUT, f"req_{a.model}_{a.tag}.pt")
    torch.save(rec, fp)
    n_ask = sum(1 for s in asked if s)
    print(f"REQ_DONE {fp} n={len(items)} asked={n_ask} need_pieces={pieces} {json.dumps(summ)} "
          f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def ta_prompt(tok, case):
    t = case["raw_prompt"]
    surfs = []
    for s in sorted(case["gold_spans"], key=lambda x: x["start"]):
        sf = t[s["start"]:s["end"]]
        if sf.strip() and sf not in [x[0] for x in surfs]:
            surfs.append((sf, s["type"], s["task_role"] == "essential", bool(s["hard_deny"])))
    lines = [f"{i + 1}. {sf} ({ty})" for i, (sf, ty, _, _) in enumerate(surfs)]
    user = "Request:\n" + t + "\n\nDetails:\n" + "\n".join(lines)
    full = chat(tok, user, W.TA_SYSTEM)
    base = full.find(user)
    ends, cur = [], base + len("Request:\n" + t + "\n\nDetails:\n")
    for ln in lines:
        ends.append(cur + len(ln) - 1)  # char index of the closing parenthesis
        cur += len(ln) + 1
    return full, surfs, ends


def cmd_ta(a):
    tok, model = load_model(a.model)
    cap = Cap(model)
    items = [c for c in load_items(a.items) if c.get("variant", "main") == "main" and c["gold_spans"]]
    L = len(cap.layers)
    rows, feats, texts = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(items), a.bs):
            batch = items[b:b + a.bs]
            fulls, metas = [], []
            for c in batch:
                full, surfs, ends = ta_prompt(tok, c)
                fulls.append(full)
                metas.append((c, surfs, ends))
            texts += fulls
            e = tok(fulls, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
            ids, am = e["input_ids"].to(DEV), e["attention_mask"].to(DEV)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            K = max(len(m[1]) for m in metas)
            idx = torch.zeros(len(batch), K, dtype=torch.long)
            for r, (c, surfs, ends) in enumerate(metas):
                off = e["offset_mapping"][r].tolist()
                for j, ch in enumerate(ends):
                    ti = next(k for k, (s0, s1) in enumerate(off) if s0 <= ch < s1 and am[r, k] == 1)
                    idx[r, j] = ti
            cap.on, cap.idx = True, idx.to(DEV)
            model(input_ids=ids, attention_mask=am, position_ids=pos)
            cap.on = False
            st = torch.stack([cap.res[i] for i in range(L)], 2)  # [B, K, L, D]
            for r, (c, surfs, ends) in enumerate(metas):
                for j, (sf, ty, ess, hard) in enumerate(surfs):
                    feats.append(st[r, j].half().cpu())
                    rows.append({"case_id": c["case_id"], "family": c.get("family"), "template": c.get("template"),
                                 "qtype": c.get("qtype"), "order": c.get("order"), "split": c.get("split"),
                                 "surface": sf, "type": ty, "essential": ess, "hard": hard, "j": j})
    gen = generate(tok, model, texts, max_new=96, bs=a.bs)
    verbal = {}
    for c, g in zip(items, gen):
        j = {}
        for cand in re.findall(r"\{.*?\}", g, re.DOTALL):
            try:
                j = json.loads(cand)
                break
            except Exception:  # noqa: BLE001
                continue
        verbal[c["case_id"]] = j
    for r in rows:
        v = str(verbal.get(r["case_id"], {}).get(str(r["j"] + 1), "NEEDED")).upper()
        r["verbal_needed"] = not v.startswith("NOT")
    rec = {"rows": rows, "H": torch.stack(feats), "model": a.model, "items": a.items, "gen": dict(zip(
        [c["case_id"] for c in items], gen))}
    os.makedirs(OUT, exist_ok=True)
    fp = os.path.join(OUT, f"ta_{a.model}_{a.tag}.pt")
    torch.save(rec, fp)
    print(f"TA_DONE {fp} spans={len(rows)} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def common_suffix(a_ids, b_ids):
    k = 0
    while k < min(len(a_ids), len(b_ids)) and a_ids[-1 - k] == b_ids[-1 - k]:
        k += 1
    return k


def cmd_patch(a):
    tok, model = load_model(a.model, eager=True)
    model.requires_grad_(False)
    cap = Cap(model)
    nid, _ = need_id(tok)
    L, nH = len(cap.layers), model.config.num_attention_heads
    dh = model.config.hidden_size // nH
    items = {c["case_id"]: c for c in load_items(a.items)}
    pairs = []
    for cid, c in items.items():
        if c["qtype"] != "none" and c["order"] == "CF" and (a.qtypes == "all" or c["qtype"] in a.qtypes.split(",")):
            other = cid.replace(f"-{c['qtype']}-", "-none-")
            if other in items:
                pairs.append((c, items[other]))  # (clean = need question, corrupt = none question)
    random.Random(0).shuffle(pairs)
    pairs = pairs[:a.n]
    res = collections.defaultdict(list)
    heads_score = torch.zeros(L, nH)
    att_rows = []
    t0 = time.time()
    for b in range(0, len(pairs), a.bs):
        P = pairs[b:b + a.bs]
        cl = [chat(tok, req_user(x)[0]) for x, _ in P]
        co = [chat(tok, req_user(y)[0]) for _, y in P]
        ids_c, am_c, pos_c = enc(tok, cl)
        ids_k, am_k, pos_k = enc(tok, co)
        B = len(P)
        # shared trailing block (identical tokens at the end of both prompts)
        K = min(common_suffix(tok(cl[r], add_special_tokens=False)["input_ids"],
                              tok(co[r], add_special_tokens=False)["input_ids"]) for r in range(B))
        K = min(K, a.k)
        idx_c = torch.arange(ids_c.shape[1] - K, ids_c.shape[1], device=DEV).expand(B, K)
        idx_k = torch.arange(ids_k.shape[1] - K, ids_k.shape[1], device=DEV).expand(B, K)
        with torch.no_grad():
            cap.clear()
            cap.on, cap.idx, cap.capture_att, cap.capture_mlp = True, idx_c, True, True
            o = model(input_ids=ids_c, attention_mask=am_c, position_ids=pos_c)
            d_clean = logodds(o.logits[:, -1], nid)
            R = {i: cap.res[i].clone() for i in range(L)}
            A = {i: cap.att[i].clone() for i in range(L)}
            M = {i: cap.mlp[i].clone() for i in range(L)}
            cap.on = False
            o = model(input_ids=ids_k, attention_mask=am_k, position_ids=pos_k, output_attentions=True)
            d_corr = logodds(o.logits[:, -1], nid)
            # attention mass from the decision position (last token) to question / placeholder tokens (corrupt and
            # clean prompts, mean over heads), per layer
            for nm, (ids_, am_, pr) in (("none", (ids_k, am_k, [y for _, y in P])), ("need", (ids_c, am_c,
                                                                                               [x for x, _ in P]))):
                oo = o if nm == "none" else model(input_ids=ids_, attention_mask=am_, position_ids=(am_.cumsum(-1) - 1)
                                                  .clamp(min=0), output_attentions=True)
                for r, case in enumerate(pr):
                    u, rmap = req_user(case)
                    full = chat(tok, u)
                    e = tok(full, add_special_tokens=False, return_offsets_mapping=True)
                    off = e["offset_mapping"]
                    pad = ids_.shape[1] - len(off)
                    base = full.find(u)
                    ph_ch = set()
                    for p in rmap:
                        for s0, s1 in W.find_all(u, p):
                            ph_ch.update(range(base + s0, base + s1))
                    masked = W.redact(case["raw_prompt"], case["gold_spans"])[0]
                    shift = len(case["raw_prompt"]) - len(masked)  # CF: every span precedes the question
                    q0, q1 = base + case["q_span"][0] - shift, base + case["q_span"][1] - shift
                    ph_t = [pad + k for k, (s0, s1) in enumerate(off) if any(c in ph_ch for c in range(s0, s1))]
                    q_t = [pad + k for k, (s0, s1) in enumerate(off) if s0 >= q0 and s1 <= q1 and s1 > s0]
                    for i in range(L):
                        w = oo.attentions[i][r, :, -1].float()  # [H, T]
                        att_rows.append({"cond": nm, "layer": i, "ph": w[:, ph_t].sum(-1).mean().item(),
                                         "q": w[:, q_t].sum(-1).mean().item(),
                                         "ph_max_head": w[:, ph_t].sum(-1).max().item(),
                                         "q_max_head": w[:, q_t].sum(-1).max().item()})
            last = torch.full((B, 1), K - 1, device=DEV)
            for i in range(L):
                for kind, src, dst, sel in (("res_last", R, "patch_res", "last"), ("res_block", R, "patch_res", "blk"),
                                            ("att_block", A, "patch_att", "blk"), ("mlp_block", M, "patch_mlp", "blk"),
                                            ("att_last", A, "patch_att", "last"), ("mlp_last", M, "patch_mlp", "last")):
                    cap.clear()
                    if sel == "last":
                        getattr(cap, dst)[i] = (idx_k[:, -1:], src[i][:, -1:])
                    else:
                        getattr(cap, dst)[i] = (idx_k, src[i])
                    o = model(input_ids=ids_k, attention_mask=am_k, position_ids=pos_k)
                    d = logodds(o.logits[:, -1], nid)
                    res[(kind, i)] += list(zip((d - d_corr).tolist(), (d_clean - d_corr).tolist()))
        # attribution patching per head on the shared block (gradient of d at the corrupt run w.r.t. o_proj input)
        cap.clear()
        acts = {}

        def mk(i):
            def pre(mod, args):
                x = args[0]
                if x.requires_grad:
                    x.retain_grad()
                acts[i] = x
            return pre
        ph = [cap.layers[i].self_attn.o_proj.register_forward_pre_hook(mk(i)) for i in range(L)]
        with torch.no_grad():
            model(input_ids=ids_c, attention_mask=am_c, position_ids=pos_c)
            Zc = {i: Cap._gather(acts[i], idx_c).float() for i in range(L)}
        emb = model.model.embed_tokens(ids_k).detach().requires_grad_(True)
        o = model(inputs_embeds=emb, attention_mask=am_k, position_ids=pos_k)
        logodds(o.logits[:, -1], nid).sum().backward()
        for i in range(L):
            g = Cap._gather(acts[i].grad, idx_k).float()
            z = Cap._gather(acts[i].detach(), idx_k).float()
            heads_score[i] += ((Zc[i] - z) * g).view(B, K, nH, dh).sum((1, 3)).sum(0).cpu()
        for h in ph:
            h.remove()
        acts.clear()
        del o, emb
        torch.cuda.empty_cache()
        print(f"  patch batch {b // a.bs}: {len(P)} pairs K={K} {time.time() - t0:.0f}s", flush=True)
    # verify top-k heads by real patching of their o_proj input slices (all pairs, block positions)
    order = torch.argsort(heads_score.flatten(), descending=True)
    top = [(int(x) // nH, int(x) % nH) for x in order[:40]]
    ver = {}
    for kk in (1, 3, 5, 10, 20, 40):
        sel = top[:kk]
        recs = []
        for b in range(0, len(pairs), a.bs):
            P = pairs[b:b + a.bs]
            cl = [chat(tok, req_user(x)[0]) for x, _ in P]
            co = [chat(tok, req_user(y)[0]) for _, y in P]
            ids_c, am_c, pos_c = enc(tok, cl)
            ids_k, am_k, pos_k = enc(tok, co)
            B = len(P)
            K = min(min(common_suffix(tok(cl[r], add_special_tokens=False)["input_ids"],
                                      tok(co[r], add_special_tokens=False)["input_ids"]) for r in range(B)), a.k)
            idx_c = torch.arange(ids_c.shape[1] - K, ids_c.shape[1], device=DEV).expand(B, K)
            idx_k = torch.arange(ids_k.shape[1] - K, ids_k.shape[1], device=DEV).expand(B, K)
            store = {}

            def mk_s(i):
                def pre(mod, args):
                    store[i] = Cap._gather(args[0], idx_c).clone()
                return pre

            def mk_p(i, hs):
                def pre(mod, args):
                    x = args[0].clone()
                    v = store[i]
                    for h in hs:
                        sl = slice(h * dh, (h + 1) * dh)
                        x[torch.arange(B, device=DEV)[:, None], idx_k, sl] = v[..., sl].to(x.dtype)
                    return (x,) + tuple(args[1:])
                return pre
            layers_sel = sorted({i for i, _ in sel})
            with torch.no_grad():
                hs_ = [cap.layers[i].self_attn.o_proj.register_forward_pre_hook(mk_s(i)) for i in layers_sel]
                d_clean = logodds(model(input_ids=ids_c, attention_mask=am_c, position_ids=pos_c).logits[:, -1], nid)
                for h in hs_:
                    h.remove()
                d_corr = logodds(model(input_ids=ids_k, attention_mask=am_k, position_ids=pos_k).logits[:, -1], nid)
                hs_ = [cap.layers[i].self_attn.o_proj.register_forward_pre_hook(
                    mk_p(i, [h for j, h in sel if j == i])) for i in layers_sel]
                d = logodds(model(input_ids=ids_k, attention_mask=am_k, position_ids=pos_k).logits[:, -1], nid)
                for h in hs_:
                    h.remove()
            recs += list(zip((d - d_corr).tolist(), (d_clean - d_corr).tolist()))
        ver[kk] = sum(x for x, _ in recs) / sum(g for _, g in recs)
    summ = {}
    for (kind, i), v in res.items():  # recovery = sum(d_patched - d_corrupt) / sum(d_clean - d_corrupt)
        summ.setdefault(kind, [None] * L)[i] = {"recovery": sum(x for x, _ in v) / sum(g for _, g in v),
                                                "mean_gap": sum(g for _, g in v) / len(v)}
    att = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in att_rows:
        for k in ("ph", "q", "ph_max_head", "q_max_head"):
            att[r["cond"]][(r["layer"], k)].append(r[k])
    att_s = {c: {f"{li}:{k}": sum(v) / len(v) for (li, k), v in d.items()} for c, d in att.items()}
    out = {"model": a.model, "n_pairs": len(pairs), "patch": summ, "top_heads": top[:20],
           "head_scores": heads_score.tolist(), "verify_topk": ver, "attention": att_s}
    os.makedirs(OUT, exist_ok=True)
    fp = os.path.join(OUT, f"patch_{a.model}_{a.tag}.json")
    json.dump(out, open(fp, "w"))
    print(f"PATCH_DONE {fp} pairs={len(pairs)} verify={ver} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def cmd_steer(a):
    """Direction = mean(H_l | gold need) - mean(H_l | none) at the last position, on TRAIN templates of the req run.
    Interventions on held-out prompts: add -lam*Delta*u (toward 'no need') or +lam*Delta*u at layer l from the shared
    trailing block onward (incl. generated tokens), or project u out of every layer output (directional ablation).
    Random unit directions with the same scale are the control."""
    rec = torch.load(os.path.join(OUT, f"req_{a.model}_{a.src}.pt"), weights_only=False)
    items = {c["case_id"]: c for c in load_items(rec["items"])}
    ids = rec["case_ids"]
    need = torch.tensor([not items[c].get("qtype", "x").startswith("none") for c in ids])
    train = torch.tensor([items[c].get("split") == "train" for c in ids])
    li = a.layer
    if li < 0:  # pick the layer with the best leave-one-question-type-out probe AUC (ties -> earliest)
        pr = json.load(open(os.path.join(OUT, a.probe_file)))["req"]["layers"]
        li = max(pr, key=lambda r: (round(r["need_loqo"], 3), -r["layer"]))["layer"]
        print("steer layer", li, flush=True)
    Hl = rec["H"][:, li].float()
    mu1, mu0 = Hl[train & need].mean(0), Hl[train & ~need].mean(0)
    u = mu1 - mu0
    gap = u.norm()
    u = u / gap
    tok, model = load_model(a.model)
    cap = Cap(model)
    if a.eval_items:
        test = [c for c in load_items(a.eval_items) if c.get("variant", "main") == "main"][:a.n]
    else:
        test = [items[c] for c in ids if items[c].get("split") == a.eval_split][:a.n]
    texts, rmaps = [], []
    for c in test:
        uu, rmap = req_user(c)
        texts.append(chat(tok, uu))
        rmaps.append(rmap)
    gen_rng = torch.Generator().manual_seed(0)
    rnd = torch.randn(u.shape[0], generator=gen_rng)
    rnd = rnd / rnd.norm()
    results = {}

    def run(tag, setup):
        outs = []
        for b in range(0, len(texts), a.bs):
            cap.clear()
            tt = texts[b:b + a.bs]
            ids_, am, _ = enc(tok, tt)
            setup(ids_.shape[0], ids_.shape[1])
            with torch.no_grad():
                g = model.generate(input_ids=ids_, attention_mask=am, max_new_tokens=24, do_sample=False,
                                   pad_token_id=tok.pad_token_id or tok.eos_token_id)
            outs += tok.batch_decode(g[:, ids_.shape[1]:], skip_special_tokens=True)
        cap.clear()
        asked = [need_parse(o, r) for o, r in zip(outs, rmaps)]
        results[tag] = req_metrics(test, asked, rmaps)
        results[tag]["examples"] = outs[:3]
        results[tag]["asked"] = {c["case_id"]: [r[p] for p in s] for c, s, r in zip(test, asked, rmaps)}
        print(tag, json.dumps({k: v for k, v in results[tag].items() if k not in ("examples", "asked")}), flush=True)

    start_tail = 40  # steer the last 40 prompt positions (REQ suffix + template tail) and every generated token

    def add(vec):
        def s(B, T):
            cap.add[li] = (vec.to(DEV), torch.full((B,), max(0, T - start_tail), device=DEV))
        return s
    run("base", lambda B, T: None)
    for lam in (0.5, 1.0, 2.0):
        run(f"minus_{lam}", add(-lam * gap * u))
        run(f"plus_{lam}", add(lam * gap * u))
        run(f"rand_minus_{lam}", add(-lam * gap * rnd))

    def abl(B, T):
        cap.ablate = u.to(DEV)
    run("ablate_all_layers", abl)
    out = {"model": a.model, "layer": li, "gap_norm": gap.item(), "n": len(test), "results": results}
    fp = os.path.join(OUT, f"steer_{a.model}_{a.tag}_L{li}.json")
    json.dump(out, open(fp, "w"), indent=1)
    print(f"STEER_DONE {fp}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
HARD = {"ID_NUMBER", "HEALTH", "RELIGION"}


def tok_targets(tok, c, system):
    t = c["raw_prompt"][:a_maxchars]
    user = "Message:\n" + t
    full = chat(tok, user, system)
    base = full.find(user) + len("Message:\n")
    hard_ch = set()
    for s in c["gold_spans"]:
        if s["hard_deny"] and s["end"] <= len(t):
            hard_ch.update(range(base + s["start"], base + s["end"]))
    return full, base, len(t), hard_ch


a_maxchars = 2400


def cmd_tok(a):
    """F2: per-layer token probes for hard-deny on the local model (SLM detector prompt). Train = W10 CS dev + Nemotron
    part A (+ the negative tokens of every train text); score = CS lock, CUE2 and Nemotron part B; calibration =
    a held-out quarter of the train texts (for the conformal threshold in the analysis)."""
    tok, model = load_model(a.model)
    cap = Cap(model)
    L = len(cap.layers)
    layers = list(range(0, L, a.every)) + ([L - 1] if (L - 1) % a.every else [])
    tr_items = load_items(a.train)
    rng = random.Random(0)
    nemo = [c for c in tr_items if c.get("dataset") == "nemo"]
    nemo_ids = sorted(c["case_id"] for c in nemo)
    nemoA = set(nemo_ids[: len(nemo_ids) // 2])
    tr_items = [c for c in tr_items if c.get("dataset") != "nemo" or c["case_id"] in nemoA]
    rng.shuffle(tr_items)
    n_cal = len(tr_items) // 4
    cal_items, fit_items = tr_items[:n_cal], tr_items[n_cal:]
    te_items = [c for c in load_items(a.test) if c.get("dataset") != "nemo" or c["case_id"] not in nemoA]

    def feats(items, sample_neg):
        X = {li: [] for li in layers}
        Y = []
        for b in range(0, len(items), a.bs):
            batch = items[b:b + a.bs]
            fulls, metas = [], []
            for c in batch:
                full, base, n, hard_ch = tok_targets(tok, c, W.SLM_SYSTEM)
                fulls.append(full)
                metas.append((base, n, hard_ch))
            e = tok(fulls, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
            ids, am = e["input_ids"].to(DEV), e["attention_mask"].to(DEV)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            cap.on, cap.idx = True, torch.arange(ids.shape[1], device=DEV).expand(ids.shape[0], -1)
            with torch.no_grad():
                model(input_ids=ids, attention_mask=am, position_ids=pos)
            cap.on = False
            for r, (base, n, hard_ch) in enumerate(metas):
                off = e["offset_mapping"][r].tolist()
                sel, lab = [], []
                for k, (s0, s1) in enumerate(off):
                    if am[r, k] == 0 or s0 < base or s1 > base + n or s1 <= s0:
                        continue
                    y = any(ch in hard_ch for ch in range(s0, s1))
                    if not y and sample_neg and rng.random() > sample_neg:
                        continue
                    sel.append(k)
                    lab.append(int(y))
                if sel:
                    st = torch.tensor(sel, device=DEV)
                    for li in layers:
                        X[li].append(cap.res[li][r, st].half().cpu())
                    Y += lab
            cap.res.clear()
        return {li: torch.cat(v) for li, v in X.items()}, torch.tensor(Y)

    t0 = time.time()
    X, Y = feats(fit_items, a.neg)
    print(f"  train tokens {len(Y)} pos {int(Y.sum())} {time.time() - t0:.0f}s", flush=True)
    probes = {}
    for li in layers:
        probes[li] = fit_logreg(X[li].float().to(DEV), Y.float().to(DEV), l2=a.l2)
    del X

    def score(items, name):
        out = []
        for b in range(0, len(items), a.bs):
            batch = items[b:b + a.bs]
            fulls, metas = [], []
            for c in batch:
                full, base, n, hard_ch = tok_targets(tok, c, W.SLM_SYSTEM)
                fulls.append(full)
                metas.append((c, base, n))
            e = tok(fulls, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
            ids, am = e["input_ids"].to(DEV), e["attention_mask"].to(DEV)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            cap.on, cap.idx = True, torch.arange(ids.shape[1], device=DEV).expand(ids.shape[0], -1)
            with torch.no_grad():
                model(input_ids=ids, attention_mask=am, position_ids=pos)
            cap.on = False
            for r, (c, base, n) in enumerate(metas):
                off = e["offset_mapping"][r].tolist()
                ks = [k for k, (s0, s1) in enumerate(off) if am[r, k] == 1 and s0 >= base and s1 <= base + n
                      and s1 > s0]
                st = torch.tensor(ks, device=DEV)
                sc = {li: apply_logreg(probes[li], cap.res[li][r, st]).cpu().tolist() for li in layers}
                out.append({"case_id": c["case_id"], "dataset": c.get("dataset", "cs"), "family": c.get("family"),
                            "offsets": [(off[k][0] - base, off[k][1] - base) for k in ks], "scores": sc})
            cap.res.clear()
        print(f"  scored {name} {len(out)} {time.time() - t0:.0f}s", flush=True)
        return out
    rec = {"layers": layers, "model": a.model, "cal": score(cal_items, "cal"), "test": score(te_items, "test"),
           "cal_ids": [c["case_id"] for c in cal_items], "fit_ids": [c["case_id"] for c in fit_items],
           "nemoA": sorted(nemoA), "probes": {li: [t.cpu() for t in p] for li, p in probes.items()}}
    os.makedirs(OUT, exist_ok=True)
    fp = os.path.join(OUT, f"tok_{a.model}_{a.tag}.pt")
    torch.save(rec, fp)
    print(f"TOK_DONE {fp} {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def fit_logreg(X, y, l2=1e-3, iters=150):
    """Class-balanced L2 logistic regression on standardised features (torch LBFGS); returns (mu, sd, w, b)."""
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], device=Z.device, requires_grad=True)
    b = torch.zeros(1, device=Z.device, requires_grad=True)
    pos = y.mean().clamp(1e-3, 1 - 1e-3)
    wt = torch.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Z @ w + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, weight=wt)) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return (mu.detach(), sd.detach(), w.detach(), b.detach())


def apply_logreg(p, X):
    mu, sd, w, b = p
    return ((X.float().to(mu.device) - mu) / sd) @ w + b


def auc(s, y):
    s, y = torch.as_tensor(s, dtype=torch.float64), torch.as_tensor(y, dtype=torch.bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = torch.empty_like(s)
    o = torch.argsort(s)
    r[o] = torch.arange(1, len(s) + 1, dtype=torch.float64)
    # average ranks for ties
    _, inv, cnt = torch.unique(s, return_inverse=True, return_counts=True)
    sums = torch.zeros(len(cnt), dtype=torch.float64).index_add_(0, inv, r)
    r = (sums / cnt)[inv]
    return ((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()


def cmd_probe(a):
    """Per-layer probes for the req / ta runs: (i) held-out templates, (ii) leave-one-question-type-out (abstraction),
    (iii) control task (labels re-assigned at random per question type, Hewitt & Liang selectivity), (iv) type-only
    baseline (ta), (v) transfer MP -> W10 CS (dev/lock), (vi) behaviour probe (does the model ask?)."""
    out = {}
    if a.req:
        rec = torch.load(os.path.join(OUT, a.req), weights_only=False)
        items = {c["case_id"]: c for c in load_items(rec["items"])}
        ids = rec["case_ids"]
        H = rec["H"]
        L = H.shape[1]
        q = [items[c].get("qtype") for c in ids]
        split = [items[c].get("split") for c in ids]
        asked = torch.tensor([bool(x) for x in rec["asked"]])
        need = torch.tensor([not x.startswith("none") for x in q])
        tr = torch.tensor([s == "train" for s in split])
        te = torch.tensor([s == "test" for s in split])
        rows = []
        qtypes = sorted({x for x in q if not x.startswith("none")})
        rngc = random.Random(1)
        ctrl_map = {x: rngc.random() < 0.5 for x in sorted(set(q))}
        ctrl = torch.tensor([ctrl_map[x] for x in q])
        for li in range(L):
            X = H[:, li].float().to(DEV)
            r = {"layer": li}
            p = fit_logreg(X[tr], need[tr].float().to(DEV))
            r["need_heldout_tpl"] = auc(apply_logreg(p, X[te]).cpu(), need[te])
            loo, keys = [], []
            nones = sorted({x for x in q if x.startswith("none")})
            for hq in qtypes:
                for hn in (nones if len(nones) > 1 else [None]):
                    # MP v2: hold out one need type AND one no-need type (both classes unseen); v1: need type only
                    m_tr = tr & torch.tensor([x not in (hq, hn) for x in q])
                    m_te = te & torch.tensor([x in (hq, hn or "none") for x in q])
                    p = fit_logreg(X[m_tr], need[m_tr].float().to(DEV))
                    loo.append(auc(apply_logreg(p, X[m_te]).cpu(), need[m_te]))
                    keys.append(f"{hq}|{hn or 'none'}")
            r["need_loqo"] = sum(loo) / len(loo)
            r["need_loqo_by_q"] = dict(zip(keys, loo))
            if len(nones) > 1:  # control in the same held-out-type protocol: random 4/4 split of the 8 types
                cl = []
                allq = sorted(set(q))
                for rep in range(4):
                    rr = random.Random(100 + rep)
                    pos = set(rr.sample(allq, len(allq) // 2))
                    lab = torch.tensor([x in pos for x in q])
                    for hp in sorted(pos)[:2]:
                        for hn in sorted(set(allq) - pos)[:2]:
                            m_tr = tr & torch.tensor([x not in (hp, hn) for x in q])
                            m_te = te & torch.tensor([x in (hp, hn) for x in q])
                            p = fit_logreg(X[m_tr], lab[m_tr].float().to(DEV))
                            cl.append(auc(apply_logreg(p, X[m_te]).cpu(), lab[m_te]))
                r["control_loqo"] = sum(cl) / len(cl)
            p = fit_logreg(X[tr], ctrl[tr].float().to(DEV))
            r["control_heldout_tpl"] = auc(apply_logreg(p, X[te]).cpu(), ctrl[te])
            if 0 < int(asked[tr].sum()) < int(tr.sum()):
                p = fit_logreg(X[tr], asked[tr].float().to(DEV))
                r["behaviour_heldout_tpl"] = auc(apply_logreg(p, X[te]).cpu(), asked[te])
            r["lens_need_minus_none"] = (rec["lens"][need, li].mean() - rec["lens"][~need, li].mean()).item()
            r["lens_mean"] = rec["lens"][:, li].mean().item()
            rows.append(r)
        beh = {"ask_rate_none": asked[~need].float().mean().item(), "ask_rate_need": asked[need].float().mean().item(),
               "logodds_none": rec["logodds"][~need].mean().item(), "logodds_need": rec["logodds"][need].mean().item(),
               "by_qtype": {x: asked[torch.tensor([y == x for y in q])].float().mean().item() for x in sorted(set(q))}}
        out["req"] = {"file": a.req, "layers": rows, "behaviour": beh}
        if a.req_transfer:  # probe fitted on all MP prompts, evaluated on a CS run (gold need-any)
            rt = torch.load(os.path.join(OUT, a.req_transfer), weights_only=False)
            it2 = {c["case_id"]: c for c in load_items(rt["items"])}
            need2 = torch.tensor([any(s["task_role"] == "essential" and not s["hard_deny"]
                                      for s in it2[c]["gold_spans"]) for c in rt["case_ids"]])
            asked2 = torch.tensor([bool(x) for x in rt["asked"]])
            tl = []
            for li in range(L):
                p = fit_logreg(H[:, li].float().to(DEV), need.float().to(DEV))
                s2 = apply_logreg(p, rt["H"][:, li].float().to(DEV)).cpu()
                tl.append({"layer": li, "auc_need": auc(s2, need2)})
            out["req_transfer"] = {"file": a.req_transfer, "layers": tl, "n": len(need2),
                                   "need_rate": need2.float().mean().item(),
                                   "behaviour": {"ask_rate_noneed": asked2[~need2].float().mean().item()
                                                 if (~need2).any() else None,
                                                 "ask_rate_need": asked2[need2].float().mean().item()
                                                 if need2.any() else None},
                                   "behaviour_auc_vs_need": auc(rt["logodds"], need2)}
    if a.ta:
        rec = torch.load(os.path.join(OUT, a.ta), weights_only=False)
        rows, H = rec["rows"], rec["H"]
        L = H.shape[1]
        ess = torch.tensor([r["essential"] for r in rows])
        verb = torch.tensor([r["verbal_needed"] for r in rows])
        mp = torch.tensor([r["family"] == "MP" for r in rows])
        tr = mp & torch.tensor([r["split"] == "train" for r in rows])
        te = mp & torch.tensor([r["split"] == "test" for r in rows])
        types = [r["type"] for r in rows]
        res = []
        for li in range(L):
            X = H[:, li].float().to(DEV)
            r = {"layer": li}
            if tr.any() and te.any():
                p = fit_logreg(X[tr], ess[tr].float().to(DEV))
                r["mp_heldout_tpl"] = auc(apply_logreg(p, X[te]).cpu(), ess[te])
                qts = sorted({x["qtype"] for x in rows if x["family"] == "MP" and x["qtype"] != "none"})
                loo = []
                for hq in qts:
                    m_tr = tr & torch.tensor([x["qtype"] != hq for x in rows])
                    m_te = te & torch.tensor([x["qtype"] in (hq, "none") for x in rows])
                    p = fit_logreg(X[m_tr], ess[m_tr].float().to(DEV))
                    loo.append(auc(apply_logreg(p, X[m_te]).cpu(), ess[m_te]))
                r["mp_loqo"] = sum(loo) / len(loo)
            cs_dev = torch.tensor([r_["case_id"].startswith("cs-dev") or ("-dev-" in r_["case_id"]) for r_ in rows])
            cs_lock = torch.tensor([("lock" in r_["case_id"]) for r_ in rows])
            if cs_dev.any() and cs_lock.any():
                p = fit_logreg(X[cs_dev], ess[cs_dev].float().to(DEV))
                r["csdev_to_cslock"] = auc(apply_logreg(p, X[cs_lock]).cpu(), ess[cs_lock])
                if mp.any():
                    p = fit_logreg(X[mp], ess[mp].float().to(DEV))
                    r["mp_to_cslock"] = auc(apply_logreg(p, X[cs_lock]).cpu(), ess[cs_lock])
            res.append(r)
        summ = {}
        for nm, m in (("mp_test", te), ("cs_lock", torch.tensor([("lock" in r_["case_id"]) for r_ in rows]))):
            if not m.any():
                continue
            # verbal labels and a type-only baseline (P(essential | type) estimated on the matching train part)
            src = tr if nm == "mp_test" else torch.tensor([("-dev-" in r_["case_id"]) for r_ in rows])
            pt = collections.defaultdict(lambda: [0, 0])
            for k in torch.nonzero(src).flatten().tolist():
                pt[types[k]][0] += int(ess[k])
                pt[types[k]][1] += 1
            tb = torch.tensor([(pt[types[k]][0] + 0.5) / (pt[types[k]][1] + 1) for k in range(len(rows))])
            summ[nm] = {"n": int(m.sum()), "ess_rate": ess[m].float().mean().item(),
                        "verbal_acc": (verb[m] == ess[m]).float().mean().item(),
                        "verbal_recall_ess": verb[m & ess].float().mean().item() if (m & ess).any() else None,
                        "verbal_keep_incidental": verb[m & ~ess].float().mean().item() if (m & ~ess).any() else None,
                        "type_baseline_auc": auc(tb[m], ess[m])}
        out["ta"] = {"file": a.ta, "layers": res, "summary": summ}
    fp = os.path.join(OUT, a.out)
    json.dump(out, open(fp, "w"), indent=1)
    print(f"PROBE_DONE {fp}", flush=True)


def cmd_headver(a):
    """Replication of the head finding on MP v2 pairs (need question vs each of 4 no-need questions, same context):
    patch the o_proj input slices of the top-k heads (from the v1 attribution) on the shared trailing block,
    clean->corrupt (sufficiency: does the need signal of k heads restore NEED?) and corrupt->clean (necessity: does
    removing it lower NEED?), against k random heads (5 draws, outside the top 40)."""
    tok, model = load_model(a.model)
    model.requires_grad_(False)
    cap = Cap(model)
    nid, _ = need_id(tok)
    L, nH = len(cap.layers), model.config.num_attention_heads
    dh = model.config.hidden_size // nH
    top = [tuple(x) for x in json.load(open(os.path.join(OUT, a.patch_file)))["top_heads"]]
    items = {c["case_id"]: c for c in load_items("mp2:test")}
    pairs = []
    for cid, c in items.items():
        if not c["qtype"].startswith("none"):
            for nt in ("none", "none_count", "none_disc", "none_unit"):
                o = cid.replace(f"-{c['qtype']}-", f"-{nt}-")
                if o in items:
                    pairs.append((c, items[o]))
    random.Random(1).shuffle(pairs)
    pairs = pairs[:a.n]
    rng = random.Random(2)
    pool = [(i, h) for i in range(L) for h in range(nH) if (i, h) not in set(top[:40])]
    sets = {f"top{k}": [top[:k]] for k in (1, 3, 10)}
    sets.update({f"rand{k}": [rng.sample(pool, k) for _ in range(5)] for k in (1, 3, 10)})
    res = collections.defaultdict(list)
    for b in range(0, len(pairs), a.bs):
        P = pairs[b:b + a.bs]
        cl = [chat(tok, req_user(x)[0]) for x, _ in P]
        co = [chat(tok, req_user(y)[0]) for _, y in P]
        ids_c, am_c, pos_c = enc(tok, cl)
        ids_k, am_k, pos_k = enc(tok, co)
        B = len(P)
        K = min(min(common_suffix(tok(cl[r], add_special_tokens=False)["input_ids"],
                                  tok(co[r], add_special_tokens=False)["input_ids"]) for r in range(B)), a.k)
        idx = {"c": torch.arange(ids_c.shape[1] - K, ids_c.shape[1], device=DEV).expand(B, K),
               "k": torch.arange(ids_k.shape[1] - K, ids_k.shape[1], device=DEV).expand(B, K)}
        run = {"c": (ids_c, am_c, pos_c), "k": (ids_k, am_k, pos_k)}
        store = {"c": {}, "k": {}}

        def mk_s(i, side):
            def pre(mod, args):
                store[side][i] = Cap._gather(args[0], idx[side]).clone()
            return pre
        base = {}
        with torch.no_grad():
            for side in ("c", "k"):
                hs = [cap.layers[i].self_attn.o_proj.register_forward_pre_hook(mk_s(i, side)) for i in range(L)]
                ii, am, ps = run[side]
                base[side] = logodds(model(input_ids=ii, attention_mask=am, position_ids=ps).logits[:, -1], nid)
                for h in hs:
                    h.remove()
            for nm, draws in sets.items():
                for hs_sel in draws:
                    for direction, src, dst in (("suff", "c", "k"), ("nec", "k", "c")):
                        def mk_p(i, heads, src=src, dst=dst):
                            def pre(mod, args):
                                x = args[0].clone()
                                for h in heads:
                                    sl = slice(h * dh, (h + 1) * dh)
                                    x[torch.arange(B, device=DEV)[:, None], idx[dst], sl] = \
                                        store[src][i][..., sl].to(x.dtype)
                                return (x,) + tuple(args[1:])
                            return pre
                        lys = sorted({i for i, _ in hs_sel})
                        hk = [cap.layers[i].self_attn.o_proj.register_forward_pre_hook(
                            mk_p(i, [h for j, h in hs_sel if j == i])) for i in lys]
                        ii, am, ps = run[dst]
                        d = logodds(model(input_ids=ii, attention_mask=am, position_ids=ps).logits[:, -1], nid)
                        for h in hk:
                            h.remove()
                        gap = base["c"] - base["k"]
                        num = (d - base["k"]) if direction == "suff" else (base["c"] - d)
                        res[(nm, direction)] += list(zip(num.tolist(), gap.tolist()))
    out = {"model": a.model, "n_pairs": len(pairs), "mean_gap": None, "recovery": {}}
    for (nm, direction), v in res.items():
        out["recovery"][f"{nm}:{direction}"] = sum(x for x, _ in v) / sum(g for _, g in v)
        out["mean_gap"] = sum(g for _, g in v) / len(v)
    fp = os.path.join(OUT, f"headver_{a.model}_mp2.json")
    json.dump(out, open(fp, "w"), indent=1)
    print("HEADVER_DONE", json.dumps(out), flush=True)


def crc_tau(cal_losses, grid, alpha):
    """Conformal risk control (Angelopoulos et al.): losses L_i(tau) in [0, 1], non-decreasing in tau; returns the
    largest tau with (sum_i L_i(tau) + 1) / (n + 1) <= alpha (finite-sample guarantee E[L_test(tau)] <= alpha under
    exchangeability), or the smallest grid value if none qualifies."""
    n = len(cal_losses)
    best = grid[0]
    for t in grid:
        if (sum(L(t) for L in cal_losses) + 1) / (n + 1) <= alpha:
            best = t
    return best


def cmd_export(a):
    """Turn probes into deployable interventions (selection on MP / CS dev only; CS lock is the test set):
      PTA<m>   per-span necessity probe of the local labeller (ta run): keep a gold span iff score >= tau; tau by CRC on
               half of CS dev (loss = some essential span of the case would be hidden), alpha = a.alpha; probe fitted
               on MP + the other half of CS dev; layer = best MP leave-one-question-type-out AUC.
      PGT1     probe-gated T1 request: T1's own (HF greedy) request is kept iff the last-position need-probe score >=
               tau (CRC loss = a needing case gets no request); T1HF = the ungated HF requests (paired control).
      STEER    the steered requests (minus_<lam> setting) from the CS-lock steer run.
      WB       white-box hard-deny token detector (tok run): layer by calibration AUC, tau by CRC (loss = share of
               hard-deny spans of the case missed); spans = maximal runs of tokens with score >= tau, word-expanded."""
    ext = os.path.join(ROOT, "data", "w11", "ext")
    os.makedirs(ext, exist_ok=True)
    rep = {}
    items = {c["case_id"]: c for c in load_items("cs:dev,cs:lock")}
    lock_ids = [k for k, c in items.items() if "-lock-" in k and c.get("variant", "main") == "main"]
    # ---- PTA from ta runs
    for m in a.ta_models.split(","):
        fp = os.path.join(OUT, f"ta_{m}_all.pt")
        if not os.path.exists(fp):
            continue
        rec = torch.load(fp, weights_only=False)
        rows, H = rec["rows"], rec["H"]
        pr = json.load(open(os.path.join(OUT, a.probe_file if m == "q3" else "probe_q7ta.json")))["ta"]["layers"]
        li = max(pr, key=lambda r: (round(r.get("mp_loqo", 0), 3), -r["layer"]))["layer"]
        ess = torch.tensor([r["essential"] for r in rows]).float()
        is_mp = [r["family"] == "MP" for r in rows]
        is_dev = ["-dev-" in r["case_id"] for r in rows]
        half = [int(hashlib_md5(r["case_id"]), 16) % 2 == 0 for r in rows]
        fit = torch.tensor([mp or (dv and h) for mp, dv, h in zip(is_mp, is_dev, half)])
        cal = torch.tensor([dv and not h for dv, h in zip(is_dev, half)])
        p = fit_logreg(H[fit, li].float().to(DEV), ess[fit].to(DEV))
        s = apply_logreg(p, H[:, li]).cpu()
        by = collections.defaultdict(list)
        for k, r in enumerate(rows):
            by[r["case_id"]].append((float(s[k]), r))
        cal_cases = sorted({rows[k]["case_id"] for k in torch.nonzero(cal).flatten().tolist()})
        grid = sorted(set(round(x, 3) for x in s.tolist()))[:: max(1, len(s) // 400)] + [float(s.max()) + 1]
        losses = [(lambda t, L=by[c]: float(any(r["essential"] and not r["hard"] and sc < t for sc, r in L)))
                  for c in cal_cases]
        tau = crc_tau(losses, grid, a.alpha)
        for nm, th in ((f"PTA{m[-1]}", tau), (f"PTA{m[-1]}r", 0.0)):
            with open(os.path.join(ext, f"mask_{nm}__cs_lock.jsonl"), "w") as f:
                for c in lock_ids:
                    keep = [r["surface"] for sc, r in by.get(c, []) if sc >= th and not r["hard"]]
                    f.write(json.dumps({"case_id": c, "keep": keep}) + "\n")
            lk = [(sc, r) for c in lock_ids for sc, r in by.get(c, [])]
            miss = sum(any(r["essential"] and not r["hard"] and sc < th for sc, r in by.get(c, [])) for c in lock_ids)
            rep[nm] = {"layer": li, "tau": th, "alpha": a.alpha, "n_cal": len(cal_cases),
                       "lock_case_miss_rate": miss / len(lock_ids),
                       "lock_keep_incidental": sum(1 for sc, r in lk if sc >= th and not r["essential"]) /
                       max(1, sum(1 for _, r in lk if not r["essential"])),
                       "lock_auc": auc([sc for sc, _ in lk], [r["essential"] for _, r in lk]),
                       "verbal_lock_acc": sum(r["verbal_needed"] == r["essential"] for _, r in lk) / max(1, len(lk))}
    # ---- PGT1 / T1HF from the req runs
    rq = os.path.join(OUT, "req_q7_cs.pt")
    if os.path.exists(rq):
        mp = torch.load(os.path.join(OUT, a.req_mp), weights_only=False)
        rc = torch.load(rq, weights_only=False)
        itm = {c["case_id"]: c for c in load_items(mp["items"])}
        need_mp = torch.tensor([not itm[c]["qtype"].startswith("none") for c in mp["case_ids"]]).float()
        pr = json.load(open(os.path.join(OUT, a.req_probe)))["req"]["layers"]
        li = max(pr, key=lambda r: (round(r["need_loqo"], 3), -r["layer"]))["layer"]
        p = fit_logreg(mp["H"][:, li].float().to(DEV), need_mp.to(DEV))
        s = apply_logreg(p, rc["H"][:, li]).cpu().tolist()
        need = [any(g["task_role"] == "essential" and not g["hard_deny"] for g in items[c]["gold_spans"])
                for c in rc["case_ids"]]
        dev = [k for k, c in enumerate(rc["case_ids"]) if "-dev-" in c and items[c].get("variant", "main") == "main"]
        grid = sorted(set(round(x, 3) for x in s)) + [max(s) + 1]
        tau = crc_tau([(lambda t, k=k: float(need[k] and s[k] < t)) for k in dev], grid, a.alpha)
        # black/grey-box control: the same CRC gate on T1's own output log-odds of "NEED" (no internal access)
        lo = rc["logodds"].tolist()
        grid_lo = sorted(set(round(x, 3) for x in lo)) + [max(lo) + 1]
        tau_lo = crc_tau([(lambda t, k=k: float(need[k] and lo[k] < t)) for k in dev], grid_lo, a.alpha)
        for nm, sc, th in (("PGT1", s, tau), ("LOT1", lo, tau_lo), ("T1HF", None, None)):
            with open(os.path.join(ext, f"req_{nm}__cs_lock.jsonl"), "w") as f:
                for k, c in enumerate(rc["case_ids"]):
                    if c in lock_ids:
                        keep = sc is None or sc[k] >= th
                        f.write(json.dumps({"case_id": c, "asked": rc["asked"][k] if keep else []}) + "\n")
        lk = [k for k, c in enumerate(rc["case_ids"]) if c in lock_ids]
        rep["LOT1"] = {"tau": tau_lo, "lock_gate_auc": auc([lo[k] for k in lk], [need[k] for k in lk]),
                       "lock_need_missed": sum(need[k] and lo[k] < tau_lo for k in lk) / max(1, sum(need[k] for k in lk)),
                       "lock_noneed_blocked": sum((not need[k]) and lo[k] < tau_lo for k in lk) /
                       max(1, sum(not need[k] for k in lk))}
        rep["PGT1"] = {"layer": li, "tau": tau, "alpha": a.alpha,
                       "lock_gate_auc": auc([s[k] for k in lk], [need[k] for k in lk]),
                       "lock_need_missed": sum(need[k] and s[k] < tau for k in lk) / max(1, sum(need[k] for k in lk)),
                       "lock_noneed_blocked": sum((not need[k]) and s[k] < tau for k in lk) /
                       max(1, sum(not need[k] for k in lk))}
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"steer_q7_{a.steer_tag}_L") and fn.endswith(".json"):
            st = json.load(open(os.path.join(OUT, fn)))
            for tag, res in st["results"].items():
                if tag in ("minus_1.0", "minus_2.0", "ablate_all_layers", "base") and "asked" in res:
                    nm = "STEER" + {"minus_1.0": "1", "minus_2.0": "2", "ablate_all_layers": "ABL", "base": "BASE"}[tag]
                    with open(os.path.join(ext, f"req_{nm}__cs_lock.jsonl"), "w") as f:
                        for c, asked in res["asked"].items():
                            f.write(json.dumps({"case_id": c, "asked": asked}) + "\n")
                    rep[nm] = {k: v for k, v in res.items() if k not in ("asked", "examples")}
    # ---- WB detector from the tok run
    tk = os.path.join(OUT, "tok_q3_f2.pt")
    if os.path.exists(tk):
        rec = torch.load(tk, weights_only=False)
        allit = {c["case_id"]: c for c in load_items("cs:dev,cs:lock,cue2:all,nemo:test")}

        def span_scores(row, li):
            sc, off = row["scores"][li], row["offsets"]
            c = allit[row["case_id"]]
            hard = [(g["start"], g["end"]) for g in c["gold_spans"] if g["hard_deny"]]
            per = [max([s for s, (a0, a1) in zip(sc, off) if a0 < e and a1 > b] or [-99.0]) for b, e in hard]
            return per, sc, off
        best, best_auc = None, -1
        for li in rec["layers"]:
            pos, neg = [], []
            for row in rec["cal"]:
                per, sc, off = span_scores(row, li)
                pos += per
                c = allit[row["case_id"]]
                hard = [(g["start"], g["end"]) for g in c["gold_spans"] if g["hard_deny"]]
                neg += [s for s, (a0, a1) in zip(sc, off) if not any(a0 < e and a1 > b for b, e in hard)]
            u = auc(pos + neg, [1] * len(pos) + [0] * len(neg))
            if u is not None and u > best_auc:
                best, best_auc = li, u
        cal_rows = [r for r in rec["cal"] if any(g["hard_deny"] for g in allit[r["case_id"]]["gold_spans"])]
        grid = [x / 4 for x in range(-40, 41)]
        losses = []
        for row in cal_rows:
            per, _, _ = span_scores(row, best)
            losses.append(lambda t, per=per: sum(1 for x in per if x < t) / len(per))
        tau = crc_tau(losses, grid, a.alpha)
        out_by_ds = collections.defaultdict(list)
        for row in rec["test"]:
            c = allit[row["case_id"]]
            t = c["raw_prompt"]
            sc, off = row["scores"][best], row["offsets"]
            spans, cur = [], None
            for s_, (a0, a1) in zip(sc, off):
                if s_ >= tau:
                    cur = [a0, a1] if cur is None else [cur[0], a1]
                elif cur is not None:
                    spans.append(cur)
                    cur = None
            if cur is not None:
                spans.append(cur)
            wsp = []
            for b, e in spans:
                while b > 0 and t[b - 1].isalnum():
                    b -= 1
                while e < len(t) and t[e].isalnum():
                    e += 1
                wsp.append({"start": b, "end": e, "type": "HEALTH"})
            ds = {"cs": "cs_lock", "cue2": "cue2_all", "nemo": "nemo_test"}.get(c.get("dataset", "cs"), "x")
            if c.get("dataset", "cs") == "cs" and "-lock-" not in c["case_id"]:
                continue
            out_by_ds[ds].append({"id": c["case_id"], "spans": wsp})
        dd = os.path.join(ROOT, "data", "w11", "det")
        os.makedirs(dd, exist_ok=True)
        for ds, rows in out_by_ds.items():
            with open(os.path.join(dd, f"wbdet__{ds}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        rep["WB"] = {"layer": best, "cal_token_span_auc": best_auc, "tau": tau, "alpha": a.alpha,
                     "n_cal_cases": len(cal_rows), "test_files": {k: len(v) for k, v in out_by_ds.items()}}
    fp = os.path.join(OUT, "export.json")
    json.dump(rep, open(fp, "w"), indent=1)
    print("EXPORT_DONE", json.dumps(rep), flush=True)


def hashlib_md5(s):
    import hashlib
    return hashlib.md5(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--ta-models", default="q3,q7")
    ap.add_argument("--req-mp", default="req_q7_mp2.pt")
    ap.add_argument("--req-probe", default="probe_mp2.json")
    ap.add_argument("--steer-tag", default="cslock2")
    ap.add_argument("--patch-file", default="patch_q7_mp.json")
    ap.add_argument("cmd")
    ap.add_argument("--model", default="q7")
    ap.add_argument("--items", default="mp:all")
    ap.add_argument("--tag", default="mp")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--qtypes", default="all")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--probe-file", default="probe_q3.json")
    ap.add_argument("--src", default="mp")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--eval-items", default="")
    ap.add_argument("--train", default="cs:dev,nemo:test")
    ap.add_argument("--test", default="cs:lock,cue2:all,nemo:test")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--neg", type=float, default=0.25)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--req", default="")
    ap.add_argument("--req-transfer", default="")
    ap.add_argument("--ta", default="")
    ap.add_argument("--out", default="probe.json")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    {"req": cmd_req, "ta": cmd_ta, "patch": cmd_patch, "steer": cmd_steer, "tok": cmd_tok, "probe": cmd_probe,
     "export": cmd_export, "headver": cmd_headver}[a.cmd](a)


if __name__ == "__main__":
    main()

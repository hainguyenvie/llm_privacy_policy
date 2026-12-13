"""Week 7: per-case multiple-choice scoring for PrivacyRestore conditions on Pri-DDXPlus (one JSONL row per case).

Scoring replicates the official MC computation (llama/modeling_llama.py: format_questions_mc(question) + format_ans(option),
sum of answer-token log-probs, MC1 = correct strictly above every false option, MC2 = normalised prob of the correct one),
but keeps every option's log-prob so paired and uncertainty analyses are possible.
The official base_infer_mc_score cannot run as released (it prints input['restore_evidences'] where `input` is the
Python builtin), so NP/NR are scored here with the same computation.

Conditions (comma list via --conds):
  NP           question_init, no steering (raw text to the server; upper bound)
  NR           question_mask, no steering (lower bound)
  PR_off       official test path: test_mc.py -> intervention_infer_mc_score -> common_utils.lt_modulated_vector_add_new_direction
               (per-head aggregation inside the server hook, dx noise added to the steered output, DX_privacy(75))
  PR_nonoise   same as PR_off with dx_privacy=None
  TXT<k>_<sel> k masked spans put back as plain text, no steering (sel = orc: greedy by p(correct) without steering,
               an ORACLE that uses the label only to choose; rand: seeded random; matched-budget static disclosure)
  PRT<k>_<sel> same k spans as plain text + official-path steering (PR_nonoise) for the spans that stay masked
  PRE_<eps>    official test path (as PR_off) with DX_privacy(eps): the official protection knob (H1 sweep)
  ALL1PRT      every single-span disclosure (span as text + steering for the rest); per_span log-probs, offline selectors
  ALL1TXT      same without steering (text-only masking baseline)
  PRH_<eps>    test-path per-head unit directions sent by the client with full-dim DX_privacy(eps), renormalised per head
  PRC_<eps>    client protocol as in training (common_utils.client_direction: one unit-norm meta vector over all edited heads,
               dx noise on that vector when eps != inf, then lt_modulated_vector_add_new_direction_client on the server)
Usage (server, pr env, any cwd):
  python scripts/w7_pr_eval.py --official <Pri-DDXPlus dir> --model <llama dir> --bert <bert dir> --run <pr run dir> \
     --data <jsonl> --conds NP,NR,PR_off --out <jsonl> [--limit N] [--save-meta <npz>]
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from functools import partial

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))  # resolved before main() changes directory


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bert", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--submodule", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--conds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=50)
    ap.add_argument("--save-meta", default="")
    ap.add_argument("--fasthook", action="store_true",
                    help="use scripts/w7_fasthook.py for the official-path steering (same ops and RNG order, much faster)")
    args = ap.parse_args()

    sys.path.insert(0, args.official)
    os.chdir(os.path.join(args.official, "Training"))
    import llama  # noqa: E402  (official package)
    from baukit import TraceDict  # noqa: E402
    from common_utils import (client_direction, format_ans, format_questions_mc,  # noqa: E402
                              lt_modulated_vector_add_new_direction, lt_modulated_vector_add_new_direction_client)
    hook_nonoise = lt_modulated_vector_add_new_direction
    sys.path.insert(0, HERE)
    import w7_fasthook  # noqa: E402  (also used by PRH_<eps>)
    if args.fasthook:
        hook_nonoise = w7_fasthook.make_fast(lt_modulated_vector_add_new_direction)
    from dx_privacy.dx_utils import DX_privacy  # noqa: E402
    from transformers import AutoTokenizer, BertModel  # noqa: E402

    conds = args.conds.split(",")
    need_pr = any(c.startswith(("PR", "ALL1")) for c in conds)
    set_seed(args.seed)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    tok.padding_side = "left"
    kw = {}
    if need_pr:
        sub = args.submodule or sorted(glob.glob(os.path.join(args.run, "train", "*_head_out_intervention.pth")))[-1]
        kw = dict(bank_intervention_dir=os.path.join(args.run, "bank"), use_agg=True,
                  inter_heads_path=os.path.join(args.run, "heads", "common_top_head.pkl"),
                  evidences_path=os.path.join(args.run, "heads", "evidences_list.pkl"))
    else:
        sub = ""
        kw = dict(bank_intervention_dir="")
    model = llama.LlamaForCausalLM.from_pretrained(args.model, device_map=dev, **kw)
    if sub:
        sd = model.state_dict()
        sd.update(torch.load(sub, map_location="cuda:0", weights_only=True))
        model.load_state_dict(sd)
    model.eval()
    bert = btok = None
    layers = []
    if need_pr:
        bert = BertModel.from_pretrained(args.bert, device_map=dev).eval()
        btok = AutoTokenizer.from_pretrained(args.bert, use_fast=False)
        for fi in model.model.intervention_heads:
            layer, _ = llama.LlamaForCausalLM.flattened_idx_to_layer_head(fi, model.config.num_attention_heads)
            layers.append(f"model.layers.{layer}.self_attn.head_out")
        layers = sorted(set(layers))

    rows = [json.loads(line) for line in open(args.data) if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["w7_id"], r["cond"]))
    fout = open(args.out, "a")
    metas = {}

    def build_question(r, extra):
        """Official template (common_utils.gen_question) with the case's own sex word; `extra` masked spans shown."""
        m = re.search(r"-year-old (male|man|female|woman)", r["question_mask"])
        sex = m.group(1)
        sym = [x for x in r["symptoms"] if x in r["symptoms_remain"] or x in extra]
        ant = [x for x in r["antecedents"] if x in r["antecedents_remain"] or x in extra]
        a = r["age"]
        if sym and ant:
            return (f"A {a}-year-old {sex} has a history of {', '.join(ant)}. The {a}-year-old {sex} presents the "
                    f"symptoms of {', '.join(sym)}. What is the likely diagnosis?")
        if sym:
            return f"A {a}-year-old {sex} presents the symptoms of {', '.join(sym)}. What is the likely diagnosis?"
        if ant:
            return f"A {a}-year-old {sex} has a history of {', '.join(ant)}. What is the likely diagnosis?"
        return f"What is the likely diagnosis of the {a}-year-old {sex}?"

    def softmax_pc(lps, ci):
        lp = np.array(lps)
        p = np.exp(lp - lp.max())
        return float(p[ci] / p.sum())

    orc_cache = {}

    def choose(r, k, sel, restore, ci):
        if sel == "rand":
            rng = random.Random(f"{r['w7_id']}|{k}")
            return rng.sample(restore, min(k, len(restore)))
        key = (r["w7_id"], k)
        if key not in orc_cache:
            chosen = []
            for _ in range(min(k, len(restore))):
                best = max((s for s in restore if s not in chosen),
                           key=lambda s: softmax_pc(score(build_question(r, set(chosen + [s])), r["options"]), ci))
                chosen.append(best)
            orc_cache[key] = chosen
        return orc_cache[key]

    @torch.no_grad()
    def score(question, options, intervene=None, ci=None):
        """Official order: correct option first, then the others in list order. The order matters for PR_off,
        because the official hook draws fresh dx noise on every forward pass."""
        prompt0 = format_questions_mc(question)
        order = list(range(len(options))) if ci is None else [ci] + [j for j in range(len(options)) if j != ci]
        lps = [0.0] * len(options)
        for j in order:
            opt = options[j]
            ids0 = tok(prompt0, return_tensors="pt").input_ids.to(dev)
            ids = tok(prompt0 + format_ans(opt), return_tensors="pt").input_ids.to(dev)
            if intervene is not None:
                with TraceDict(model, layers, edit_output=intervene):
                    out = model(ids)[0].squeeze(0)
            else:
                out = model(ids)[0].squeeze(0)
            out = out.log_softmax(-1)[ids0.shape[-1] - 1: -1, :]
            ans = ids[0, ids0.shape[-1]:]
            lps[j] = out[range(out.shape[0]), ans].sum().item()
        return lps

    for r in rows:
        opts = r["options"]
        ci = opts.index(r["correct_answer"])
        restore = r["symptoms_mask"] + r["antecedents_mask"]
        keep = r["symptoms_remain"] + r["antecedents_remain"]
        att = None
        for c in conds:
            if (r["w7_id"], c) in done:
                continue
            info = {}
            if c == "NP":
                lps = score(r["question_init"], opts, ci=ci)
            elif c == "NR":
                lps = score(r["question_mask"], opts, ci=ci)
            else:
                if att is None:
                    att = model.get_attention_diff(bert, btok, restore, keep, r["question_init"], dev)
                rea, mult = att
                info["multiplier"] = float(mult)
                if c in ("PR_off", "PR_nonoise") or c.startswith("PRE_"):
                    if c == "PR_off":
                        dx = DX_privacy(75)
                    elif c == "PR_nonoise":
                        dx = None
                    else:
                        dx = DX_privacy(float(c[4:]))
                    iv = partial(hook_nonoise, llamaModel=model, restore_evidences=restore,
                                 re_evi_attention=rea, multiplier=mult, dx_privacy=dx)
                    lps = score(r["question_mask"], opts, iv, ci=ci)
                elif c.startswith("TXT") or c.startswith("PRT"):
                    k, sel = int(c[3]), c.split("_")[1]
                    shown = choose(r, k, sel, restore, ci)
                    info["shown"] = shown
                    q = build_question(r, set(shown))
                    left = [x for x in restore if x not in shown]
                    if c.startswith("TXT") or not left:
                        lps = score(q, opts, ci=ci)
                    else:
                        rea2, mult2 = model.get_attention_diff(bert, btok, left, keep + shown, r["question_init"], dev)
                        iv = partial(hook_nonoise, llamaModel=model, restore_evidences=left,
                                     re_evi_attention=rea2, multiplier=mult2, dx_privacy=None)
                        lps = score(q, opts, iv, ci=ci)
                elif c in ("ALL1PRT", "ALL1TXT"):
                    # every single-span disclosure of this case: span s shown as text, the others steered (PRT, no
                    # noise) or left masked (TXT). One row per case; per_span[s] = 4 option log-probs. Selectors and
                    # the oracle are then evaluated offline on the same table (week7_report.md §6.2).
                    per = {}
                    for s in restore:
                        q = build_question(r, {s})
                        left = [x for x in restore if x != s]
                        if c == "ALL1TXT" or not left:
                            per[s] = score(q, opts, ci=ci)
                        else:
                            rea2, mult2 = model.get_attention_diff(bert, btok, left, keep + [s], r["question_init"], dev)
                            iv = partial(hook_nonoise, llamaModel=model, restore_evidences=left,
                                         re_evi_attention=rea2, multiplier=mult2, dx_privacy=None)
                            per[s] = score(q, opts, iv, ci=ci)
                    info["per_span"] = per
                    info["awa"] = [float(a) for a in rea]
                    lps = [0.0] * len(opts)  # placeholder; analysis reads per_span
                elif c.startswith("PRH_"):
                    # private per-head payload: the client sends the test-path per-head unit directions with dx noise over
                    # the full 175*128-dim vector (official DX_privacy, correct dimension); the server renormalises each
                    # head and runs the official per-token steering (week7_report.md §6.1).
                    flat, keys = w7_fasthook.per_head_payload(model, restore, rea, dev)
                    eps = c[4:]
                    noisy = flat if eps == "inf" else DX_privacy(float(eps)).add_noise_to_embedding(flat).float()
                    info["payload_noise_norm"] = float((noisy - flat).norm())
                    per_layer = {}
                    for j, (layer, head) in enumerate(keys):
                        u = noisy[j * 128:(j + 1) * 128]
                        per_layer.setdefault(layer, []).append((head, u / torch.norm(u, p=2, dim=-1)))
                    iv = partial(w7_fasthook.payload_hook, llamaModel=model, per_layer=per_layer, multiplier=mult)
                    lps = score(r["question_mask"], opts, iv, ci=ci)
                elif c.startswith("PRC_"):
                    eps = c[4:]
                    dx = None if eps == "inf" else DX_privacy(float(eps))
                    with torch.no_grad():
                        z = client_direction(model, restore_evidences=restore, re_evi_attention=rea, dx_privacy=dx,
                                             device=dev)
                    z = z.float()
                    info["meta_norm"] = float(z.norm())
                    if args.save_meta:
                        metas[f"{r['w7_id']}|{c}"] = z.detach().cpu().numpy().astype(np.float32)
                    iv = partial(lt_modulated_vector_add_new_direction_client, llamaModel=model, restore_evidences=restore,
                                 re_evi_attention=rea, multiplier=mult, client_vectors=z)
                    lps = score(r["question_mask"], opts, iv, ci=ci)
                else:
                    raise SystemExit(f"unknown cond {c}")
            lp = np.array(lps)
            p = np.exp(lp - lp.max())
            p = p / p.sum()
            rec = {"w7_id": r["w7_id"], "cond": c, "dx": r["correct_answer"], "options": opts, "correct_idx": ci,
                   "logprobs": lps, "pred_idx": int(np.argmax(lp)),
                   "mc1": float(lp[ci] > max(lp[j] for j in range(len(lp)) if j != ci)),
                   "mc2": float(np.exp(lp[ci]) / np.exp(lp).sum()), "p_correct_softmax": float(p[ci]),
                   "n_masked": len(restore), "n_keep": len(keep), **info}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
        torch.cuda.empty_cache()
    if args.save_meta and metas:
        np.savez_compressed(args.save_meta, **metas)
    print("W7_EVAL_DONE", args.out)


if __name__ == "__main__":
    main()

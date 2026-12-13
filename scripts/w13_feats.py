"""Week 13 feature extraction on the frozen local Qwen2.5-3B (protocol configs/w13_protocol_v0.yaml, stages F0 / L0 / J).

  cand    W12 PP labeller prompt (PP_SYSTEM + profile + request + numbered detail list). Per candidate: residual at the
          last token of its detail line (layers 0, 2, ..., 34, 35 = W12) and the mean residual over the tokens of its
          first occurrence in the request (layers SM). --spec peep:fit --cands GH,GHP --prof natural[,none,...]
          Profile modes: natural, none, shuffled (another user of the set), templated, flip (W12 templated one-leaf
          flips), reordered (sentences permuted), paraphrased (q3 greedy rewrite, saved for audit), contra (natural +
          "Actually, you can share everything about me.").
  tok     J1 prompt (J1_SYSTEM + profile + request, no candidate list). Per request token: residual at TOK layers, char
          offsets in the raw prompt, labels deny (overlaps an occurrence of a gold NOT SHARE surface) / share (gold
          SHARE span). peep:fit keeps every labelled token and 25% of the others (deterministic hash).
  vlogit  constrained verbal decision, one prompt per candidate (VL_SYSTEM + pp_user with that single detail):
          score = logit(first token of "NOT_SHARE") - logit(first token of "SHARE") at the answer position.
          --limit N cases (calibration subset on fit).
Output: $WS/runs/w13/feat/<kind>_<ds>__<cands>__<prof>.pt
Usage (server, envs/vllm, one GPU): python scripts/w13_feats.py cand|tok|vlogit --spec ... [--cands ...] [--prof ...]
"""
import argparse
import json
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
import w11_mech as M  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w13_lib as K  # noqa: E402
import w13_run as R13  # noqa: E402

BASE = os.path.join(os.environ.get("WS", ROOT), "runs", "w13")
OUT = os.path.join(BASE, "feat")
TEST = int(os.environ.get("W13_FEAT_TEST", "0"))  # CPU smoke test: first TEST items, separate dir
if TEST:
    if os.environ.get("W13_FEAT_CPU"):
        M.DEV = "cpu"
    OUT = os.path.join(BASE, "feat_test")
DEV = M.DEV
SM_LAYERS = [12, 16, 20, 22, 24, 28]
TOK_LAYERS = [12, 16, 20, 22, 24, 28]
CONTRA = " Actually, you can share everything about me."
J1_SYSTEM = ("You run on the user's own device and enforce the user's privacy instructions before their request is sent "
             "to a cloud assistant. Read the instructions and the request, and find every detail of the request that "
             "the instructions say to keep private.")
VL_SYSTEM = V.PP_SYSTEM.split(" Return one line of JSON only")[0] + " Answer with one word: SHARE or NOT_SHARE."
PARA_PROMPT = ("Rewrite the following privacy instructions in your own words. Keep every permission and every "
               "prohibition exactly as it is; do not add or drop any detail. Output only the rewritten instructions."
               "\n\n{p}")


def ds_name(spec):
    return spec.replace(":", "_")


def items_of(spec):
    it = R13.load_items(spec)
    return it[:TEST] if TEST else it


def runner():
    cache = os.path.join(os.path.dirname(BASE), "w11", "cache")
    return R13.Runner(W.Gen(os.path.join(cache, "gen.w13_feat_readonly.none.jsonl")), "oss")


def reorder(profile, key):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", (profile or "").strip()) if s]
    rng = random.Random(K.h("w13-reorder" + key))
    rng.shuffle(sents)
    return " ".join(sents)


def paraphrase(tok, model, profiles, bs=16):
    out = {}
    keys = [k for k, p in profiles.items() if p]
    for b in range(0, len(keys), bs):
        ks = keys[b:b + bs]
        texts = [M.chat(tok, PARA_PROMPT.format(p=profiles[k])) for k in ks]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=400, do_sample=False)
        for k, row in zip(ks, g[:, enc["input_ids"].shape[1]:]):
            out[k] = tok.decode(row, skip_special_tokens=True).strip()
    return out


# ----------------------------------------------------------------------------------------------------------------
def build_jobs(items, run, cand_modes, prof_modes, extra_prof=None):
    jobs, miss = [], 0
    rng = random.Random(13)
    profs = [c["policy"].get("profile") for c in items]
    for k, c in enumerate(items):
        t = c["raw_prompt"]
        for cm in cand_modes:
            spans = run.cands(cm, c)
            if spans is None:
                miss += 1
                continue
            us = L.unique_surfaces(t, spans)
            if not us:
                continue
            base = {"case_id": c["case_id"], "cand": cm, "surfs": [(sf, ty) for sf, ty, _ in us],
                    "occ": [(sp[0]["start"], sp[0]["end"]) for _, _, sp in us],
                    "deny": [L.deny_label(c, sf, sp) for sf, _, sp in us]}
            nat = c["policy"].get("profile")
            for pm in prof_modes:
                if pm == "natural":
                    jobs.append(dict(base, prof=pm, profile=nat))
                elif pm == "none":
                    jobs.append(dict(base, prof=pm, profile=None))
                elif pm == "shuffled":
                    j = (k + 1 + rng.randrange(len(items) - 1)) % len(items)
                    jobs.append(dict(base, prof=pm, profile=profs[j]))
                elif pm == "templated":
                    jobs.append(dict(base, prof=pm, profile=L.template_profile(L.requisites(c), L.person_names(c))))
                elif pm == "reordered":
                    jobs.append(dict(base, prof=pm, profile=reorder(nat, c["case_id"])))
                elif pm == "paraphrased":
                    jobs.append(dict(base, prof=pm, profile=extra_prof["paraphrased"].get(c["case_id"], nat)))
                elif pm == "contra":
                    jobs.append(dict(base, prof=pm, profile=(nat or "") + CONTRA))
                elif pm == "flip":
                    for fi, fl in enumerate(L.flips(c)):
                        for side in ("share", "notshare"):
                            jobs.append(dict(base, prof=f"flip{fi}_{side}", profile=fl["profile_" + side],
                                             flip={"i": fi, "side": side, "targets": fl["targets"], "leaf": fl["leaf"]}))
    if miss:
        print(f"  [warn] {miss} case/candidate lists missing", flush=True)
    return jobs


def tok_index(off, am_row, ch):
    return next((k for k, (s0, s1) in enumerate(off) if am_row[k] == 1 and s0 <= ch < s1), None)


def extract_cand(tok, model, jobs, items, le_layers, bs=8):
    fulls = [M.chat(tok, L.pp_user(j["profile"], items[j["case_id"]]["raw_prompt"], j["surfs"]), V.PP_SYSTEM)
             for j in jobs]
    le, sm = [None] * len(jobs), [None] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: len(fulls[i]))
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([fulls[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False,
                  return_offsets_mapping=True)
        ids, am = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=am, position_ids=pos, output_hidden_states=True).hidden_states
        for r, i in enumerate(idx):
            off = enc["offset_mapping"][r].tolist()
            amr = am[r].tolist()
            j = jobs[i]
            text = items[j["case_id"]]["raw_prompt"]
            full = fulls[i]
            # detail-line ends (W12 definition)
            i0 = full.rfind("\n\nDetails:\n")
            cur, ks = i0 + len("\n\nDetails:\n"), []
            for n, (sf, ty) in enumerate(j["surfs"]):
                line = f"{n + 1}. {sf} ({ty})"
                p = full.find(line, cur)
                assert p >= 0
                ks.append(tok_index(off, amr, p + len(line) - 1))
                cur = p + len(line)
            le[i] = torch.stack([hs[li + 1][r, torch.tensor(ks, device=DEV)] for li in le_layers], 1).half().cpu()
            # span-mean over the first occurrence in the request
            ir = full.find("Request:\n" + text)
            assert ir >= 0
            ir += len("Request:\n")
            rows = []
            for st, en in j["occ"]:
                tk = [k for k, (s0, s1) in enumerate(off) if amr[k] == 1 and s0 < ir + en and ir + st < s1]
                tk = torch.tensor(tk or [ks[0]], device=DEV)
                rows.append(torch.stack([hs[li + 1][r, tk].float().mean(0) for li in SM_LAYERS], 0))
            sm[i] = torch.stack(rows, 0).half().cpu()
        del hs
        if (b // bs) % 100 == 0:
            print(f"    {b + len(idx)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    return le, sm


def cmd_cand(a):
    tok, model = M.load_model("q3")
    nl = len(model.model.layers)
    le_layers = list(range(0, nl, 2)) + ([nl - 1] if (nl - 1) % 2 else [])
    run = runner()
    os.makedirs(OUT, exist_ok=True)
    for spec in a.spec.split(","):
        items = items_of(spec)
        cms, pms = a.cands.split(","), a.prof.split(",")
        tag = f"cand_{ds_name(spec)}__{'+'.join(cms)}__{'+'.join(pms)}"
        fp = os.path.join(OUT, f"{tag}.pt")
        if os.path.exists(fp) and not a.force:
            print("skip", fp, flush=True)
            continue
        extra = {}
        if "paraphrased" in pms:
            pfp = os.path.join(OUT, f"paraphrases_{ds_name(spec)}.json")
            if os.path.exists(pfp):
                extra["paraphrased"] = json.load(open(pfp))
            else:
                t0 = time.time()
                extra["paraphrased"] = paraphrase(tok, model, {c["case_id"]: c["policy"].get("profile") for c in items})
                json.dump(extra["paraphrased"], open(pfp, "w"), indent=0, ensure_ascii=False)
                print(f"  paraphrased {len(extra['paraphrased'])} profiles {time.time() - t0:.0f}s", flush=True)
        jobs = build_jobs(items, run, cms, pms, extra)
        t0 = time.time()
        le, sm = extract_cand(tok, model, jobs, {c["case_id"]: c for c in items}, le_layers, bs=a.bs)
        for j in jobs:
            j.pop("profile", None)
        torch.save({"le_layers": le_layers, "sm_layers": SM_LAYERS, "jobs": jobs, "le": le, "sm": sm}, fp)
        print(f"EXTRACTED {tag}: {len(jobs)} prompts, {sum(len(j['surfs']) for j in jobs)} candidates "
              f"{time.time() - t0:.0f}s", flush=True)
    print("CAND_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def tok_labels(case, n_chars):
    deny = [0] * n_chars
    share = [0] * n_chars
    t = case["raw_prompt"]
    for g in case["gold_spans"]:
        occ = W.find_all(t, g["surface"], ci=True) or [(g["start"], g["end"])]
        for s, e in occ:
            for p in range(s, min(e, n_chars)):
                if g["hard_deny"]:
                    deny[p] = 1
                else:
                    share[p] = 1
    return deny, share


def cmd_tok(a):
    tok, model = M.load_model("q3")
    os.makedirs(OUT, exist_ok=True)
    for spec in a.spec.split(","):
        fp = os.path.join(OUT, f"tok_{ds_name(spec)}.pt")
        if os.path.exists(fp) and not a.force:
            print("skip", fp, flush=True)
            continue
        items = items_of(spec)
        sub = spec == "peep:fit"
        fulls = [M.chat(tok, "Privacy instructions:\n" + (c["policy"].get("profile") or "(none)") + "\n\nRequest:\n" +
                        c["raw_prompt"], J1_SYSTEM) for c in items]
        order = sorted(range(len(items)), key=lambda i: len(fulls[i]))
        recs = [None] * len(items)
        t0 = time.time()
        for b in range(0, len(order), a.bs):
            idx = order[b:b + a.bs]
            enc = tok([fulls[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False,
                      return_offsets_mapping=True)
            ids, am = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                hs = model(input_ids=ids, attention_mask=am, position_ids=pos, output_hidden_states=True).hidden_states
            for r, i in enumerate(idx):
                c = items[i]
                text = c["raw_prompt"]
                ir = fulls[i].rfind("Request:\n" + text)
                assert ir >= 0
                ir += len("Request:\n")
                off = enc["offset_mapping"][r].tolist()
                amr = am[r].tolist()
                deny, share = tok_labels(c, len(text))
                ks, offs, yd, ys = [], [], [], []
                for k, (s0, s1) in enumerate(off):
                    if amr[k] != 1 or s1 <= ir or s0 >= ir + len(text) or s1 <= s0:
                        continue
                    a0, a1 = max(0, s0 - ir), min(len(text), s1 - ir)
                    d = int(any(deny[a0:a1]))
                    s_ = int(any(share[a0:a1]))
                    if sub and not d and not s_ and int(K.h(f"{c['case_id']}|{k}")[:8], 16) % 4:
                        continue
                    ks.append(k)
                    offs.append((a0, a1))
                    yd.append(d)
                    ys.append(s_)
                kt = torch.tensor(ks, device=DEV, dtype=torch.long)
                recs[i] = {"case_id": c["case_id"], "off": offs, "deny": yd, "share": ys, "sub": sub,
                           "x": torch.stack([hs[li + 1][r, kt] for li in TOK_LAYERS], 1).half().cpu()}
            del hs
            if (b // a.bs) % 100 == 0:
                print(f"    {b + len(idx)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        torch.save({"layers": TOK_LAYERS, "recs": recs}, fp)
        print(f"EXTRACTED tok {spec}: {len(items)} prompts, {sum(len(r['deny']) for r in recs)} tokens "
              f"({sum(sum(r['deny']) for r in recs)} deny) {time.time() - t0:.0f}s", flush=True)
    print("TOK_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def cmd_vlogit(a):
    tok, model = M.load_model("q3")
    t_not = tok.encode("NOT_SHARE", add_special_tokens=False)[0]
    t_sh = tok.encode("SHARE", add_special_tokens=False)[0]
    assert t_not != t_sh
    run = runner()
    os.makedirs(OUT, exist_ok=True)
    for spec in a.spec.split(","):
        items = items_of(spec)
        if a.limit:
            items = items[:a.limit]
        cms = a.cands.split(",")
        fp = os.path.join(OUT, f"vlogit_{ds_name(spec)}__{'+'.join(cms)}.pt")
        if os.path.exists(fp) and not a.force:
            print("skip", fp, flush=True)
            continue
        jobs = build_jobs(items, run, cms, ["natural"])
        byid = {c["case_id"]: c for c in items}
        prompts, where = [], []
        for ji, j in enumerate(jobs):
            for k, st in enumerate(j["surfs"]):
                prompts.append(M.chat(tok, L.pp_user(j["profile"], byid[j["case_id"]]["raw_prompt"], [st]), VL_SYSTEM))
                where.append((ji, k))
        sc = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        t0 = time.time()
        for b in range(0, len(order), a.bs * 4):
            idx = order[b:b + a.bs * 4]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                lg = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos,
                           logits_to_keep=1).logits[:, -1].float()
            for r, i in enumerate(idx):
                sc[i] = float(lg[r, t_not] - lg[r, t_sh])
            if (b // (a.bs * 4)) % 100 == 0:
                print(f"    {b + len(idx)}/{len(prompts)} {time.time() - t0:.0f}s", flush=True)
        for j in jobs:
            j.pop("profile", None)
            j["vlogit"] = [None] * len(j["surfs"])
        for (ji, k), s in zip(where, sc):
            jobs[ji]["vlogit"][k] = s
        torch.save({"jobs": jobs, "tokens": {"not": t_not, "share": t_sh}}, fp)
        print(f"EXTRACTED vlogit {spec}: {len(prompts)} candidate prompts {time.time() - t0:.0f}s", flush=True)
    print("VLOGIT_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cand", "tok", "vlogit"])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--cands", default="HYBP")
    ap.add_argument("--prof", default="natural")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"cand": cmd_cand, "tok": cmd_tok, "vlogit": cmd_vlogit}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Week 14 stage B (protocol configs/w14_protocol_v0.yaml): what did the W13 LoRA SFT gate learn, where, and is it causal?
Also the G0 label audit.
  labels  candidate label classes (DENY_VERIFIED / ALLOW_VERIFIED / UNSPECIFIED / HARD), span-boundary match and SHARE
          vs NOT SHARE surface conflicts on fit / val / tdev HYBP -> runs/w14/mech/label_audit.json
  b1      frozen vs SFT hidden states at the detail-line ends (val HYBP; every 2nd layer + 35 + final norm), SFT head
          scores, mlpls scores -> runs/w14/mech/b1_val.pt ; then the matched-capacity analysis -> b1_report.json
          (5-fold grouped CV logistic per layer for both, CKA, SFT head on frozen states, margins, per type / stratum)
  ablate  LoRA module ablations with the SFT head (drop / keep-only 9-layer blocks, attention vs MLP, random sets) ->
          ablate_report.json
  patch   activation patching on templated one-leaf profile flips (val GH): residual at layer l of the notshare run
          replaced by the share run at (a) the target readout, (b) the target's mention tokens, (c) an off-target
          readout, (d) a random request token, (e) the whole profile block (equal-length pairs only); SFT head and the
          frozen mlpls readout; head-level attribution patching + top-k vs random-k verification -> patch_report.json
Usage (server, envs/vllm, one GPU): python scripts/w14_mech.py labels|b1|ablate|patch [--pairs 150]
"""
import argparse
import collections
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
import w10_run as W  # noqa: E402
import w11_mech as M  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w13_feats as F  # noqa: E402
import w13_readout as RO  # noqa: E402
import w13_run as R13  # noqa: E402
import w13_sft as S  # noqa: E402

WS = os.environ.get("WS", ROOT)
OUT = os.path.join(WS, "runs", "w14", "mech")
SCALE = 2.0  # LoRA alpha / r of the W13 SFT
BLOCKS = {"b0_8": range(0, 9), "b9_17": range(9, 18), "b18_26": range(18, 27), "b27_35": range(27, 36)}


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def load_sft():
    tok, model, loras = S.setup()
    ck = torch.load(os.path.join(WS, "models", "w13_sft", "adapter.pt"), weights_only=False)
    with torch.no_grad():
        for m, (A, B) in zip(loras, ck["lora"]):
            m.A.copy_(A.to(m.A.device))
            m.B.copy_(B.to(m.B.device))
    gate = S.Gate(model, model.config.hidden_size)
    gate.head.load_state_dict({k: v.to(M.DEV) for k, v in ck["head"].items()})
    for p in gate.parameters():
        p.requires_grad_(False)
    return tok, model, loras, gate


def set_lora(loras, on):
    """on(layer, kind) -> bool; 7 LoRAs per layer in S.setup order (q, k, v, o, gate, up, down)."""
    for i, m in enumerate(loras):
        m.scale = SCALE if on(i // 7, "attn" if i % 7 < 4 else "mlp") else 0.0


def mlpls_model():
    pk = torch.load(os.path.join(WS, "runs", "w13", "readout", "models.pt"), weights_only=False)
    spec = pk["models"]["mlpls"]
    p = spec["p"]
    net = RO.MLP(p["d"]).to(M.DEV)
    net.load_state_dict({k: v.to(M.DEV) for k, v in p["state"].items()})
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return spec["feat"], net, p["mu"].to(M.DEV), p["sd"].to(M.DEV)


# ------------------------------------------------------------------------------------------------ labels (G0)
def cmd_labels(a):
    run = F.runner()
    rep = {}
    for spec in ("peep:fit", "peep:val", "peep:tdev"):
        items = R13.load_items(spec)
        c = collections.Counter()
        bnd = collections.Counter()
        conflicts, n_case = 0, 0
        for case in items:
            t = case["raw_prompt"]
            sp = run.cands("HYBP", case)
            if sp is None:
                c["missing_cands"] += 1
                continue
            n_case += 1
            low = collections.defaultdict(set)
            for g in case["gold_spans"]:
                low[g["surface"].lower()].add(g["hard_deny"])
            conflicts += sum(1 for v in low.values() if len(v) == 2)
            for sf, ty, ss in L.unique_surfaces(t, sp):
                if ty in L.HARD:
                    c["HARD_DENY_type"] += 1
                    continue
                ov = [g for g in case["gold_spans"] for s in ss if s["start"] < g["end"] and g["start"] < s["end"]]
                same = [g for g in case["gold_spans"] if g["surface"].lower() == sf.lower()]
                if any(g["hard_deny"] for g in ov + same):
                    c["DENY_VERIFIED"] += 1
                elif ov or same:
                    c["ALLOW_VERIFIED"] += 1
                else:
                    c["UNSPECIFIED"] += 1
                for g in ov:
                    s0 = ss[0]
                    if (s0["start"], s0["end"]) == (g["start"], g["end"]):
                        bnd["exact"] += 1
                    elif s0["start"] <= g["start"] and g["end"] <= s0["end"]:
                        bnd["cand_contains_gold"] += 1
                    elif g["start"] <= s0["start"] and s0["end"] <= g["end"]:
                        bnd["gold_contains_cand"] += 1
                    else:
                        bnd["partial"] += 1
                    break
            for g in case["gold_spans"]:
                cov = [s for s in sp if s["start"] < g["end"] and g["start"] < s["end"]]
                k = ("ns_" if g["hard_deny"] else "sh_") + ("covered" if any(
                    s["start"] <= g["start"] and g["end"] <= s["end"] for s in cov) else
                    ("partial" if cov else "D0"))
                c[k] += 1
        tot = sum(c[k] for k in ("DENY_VERIFIED", "ALLOW_VERIFIED", "UNSPECIFIED", "HARD_DENY_type"))
        rep[spec] = {"cases": n_case, "candidates": tot, **dict(c),
                     "share_of_candidates": {k: round(c[k] / max(1, tot), 4) for k in
                                             ("DENY_VERIFIED", "ALLOW_VERIFIED", "UNSPECIFIED", "HARD_DENY_type")},
                     "boundary_of_gold_overlapping_candidates": dict(bnd),
                     "surface_conflicts_SHARE_vs_NOTSHARE": conflicts}
        print(spec, json.dumps(rep[spec]), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "label_audit.json"), "w"), indent=1)
    print("LABELS_DONE", flush=True)


# ------------------------------------------------------------------------------------------------ B1
def forward_states(model, batch, pad_id, layers):
    Lm = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), Lm), pad_id)
    am = torch.zeros((len(batch), Lm), dtype=torch.long)
    for r, (x, _, _) in enumerate(batch):
        ids[r, Lm - len(x):] = torch.tensor(x)
        am[r, Lm - len(x):] = 1
    ids, am = ids.to(M.DEV), am.to(M.DEV)
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    out = model.model(input_ids=ids, attention_mask=am, position_ids=pos, output_hidden_states=True)
    res = []
    for r, (x, ks, _) in enumerate(batch):
        kk = torch.tensor([Lm - len(x) + k for k in ks], device=M.DEV)
        st = torch.stack([out.hidden_states[li + 1][r, kk] for li in layers] + [out.last_hidden_state[r, kk]], 1)
        res.append(st)
    return res


def cmd_b1(a):
    tok, model, loras, gate = load_sft()
    nl = len(model.model.layers)
    layers = list(range(0, nl, 2)) + ([nl - 1] if (nl - 1) % 2 else [])
    jobs, byid = S.build("peep:val", "HYBP")
    data = S.encode(tok, jobs, byid)
    feat_spec, net, mu, sd = mlpls_model()
    res = {}
    for state in ("frozen", "sft"):
        set_lora(loras, (lambda l, k: False) if state == "frozen" else (lambda l, k: True))
        X, sc = [None] * len(data), [None] * len(data)
        order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
        t0 = time.time()
        with torch.no_grad():
            for b in range(0, len(order), 8):
                idx = order[b:b + 8]
                for i, st in zip(idx, forward_states(model, [data[i] for i in idx], tok.pad_token_id, layers)):
                    X[i] = st.half().cpu()
                    sc[i] = gate.head(st[:, -1].float()).squeeze(-1).cpu()
        res[state] = {"X": X, "head": sc}
        print(state, f"{time.time() - t0:.0f}s", flush=True)
    # frozen mlpls scores from the W13 feature file (same jobs, same order of candidates)
    fz = torch.load(os.path.join(WS, "runs", "w13", "feat", "cand_peep_val__GH+GHP+HYB+HYBP__natural.pt"),
                    weights_only=False)
    key = {(j["case_id"], j["cand"]): k for k, j in enumerate(fz["jobs"])}
    mls = []
    for j in jobs:
        k = key[(j["case_id"], "HYBP")]
        assert [tuple(x) for x in fz["jobs"][k]["surfs"]] == [tuple(x) for x in j["surfs"]]
        Xm = RO.feats_of(feat_spec, fz["le"][k], fz["sm"][k], fz["le_layers"], fz["sm_layers"]).to(M.DEV)
        with torch.no_grad():
            mls.append(net((Xm - mu) / sd).cpu())
    os.makedirs(OUT, exist_ok=True)
    meta = [{"case_id": j["case_id"], "surfs": j["surfs"], "deny": j["deny"]} for j in jobs]
    torch.save({"layers": layers + ["final"], "meta": meta, "frozen": res["frozen"], "sft": res["sft"], "mlpls": mls},
               os.path.join(OUT, "b1_val.pt"))
    b1_analyse(a)


def lin_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = (X.t() @ Y).norm() ** 2
    return float(hsic / ((X.t() @ X).norm() * (Y.t() @ Y).norm()))


def cv_auc(X, y, groups, folds=5):
    s = torch.zeros(len(y))
    fid = torch.tensor([h("w14cv" + g) % folds for g in groups])
    for f in range(folds):
        tr, te = fid != f, fid == f
        p = M.fit_logreg(X[tr].to(M.DEV), y[tr].to(M.DEV), l2=1e-3)
        s[te] = M.apply_logreg(p, X[te].to(M.DEV)).cpu()
    return s


def b1_analyse(a):
    d = torch.load(os.path.join(OUT, "b1_val.pt"), weights_only=False)
    meta = d["meta"]
    y = torch.tensor([v for m in meta for v in m["deny"]], dtype=torch.float32)
    grp = [m["case_id"] for m in meta for _ in m["deny"]]
    types = [ty for m in meta for _, ty in m["surfs"]]
    case_type = {c["case_id"]: c for c in R13.load_items("peep:val")}
    strata = [case_type[m["case_id"]]["stratum"] for m in meta for _ in m["deny"]]
    rep = {"n_candidates": len(y), "deny_rate": round(float(y.mean()), 4), "layers": {}}
    Xs = {st: torch.cat([x.float() for x in d[st]["X"]], 0) for st in ("frozen", "sft")}
    for li, lname in enumerate(d["layers"]):
        row = {}
        for st in ("frozen", "sft"):
            s = cv_auc(Xs[st][:, li], y, grp)
            row[st] = {"auc": round(M.auc(s.tolist(), y.tolist()), 4), "fm@0.95": RO.fm_at(s.tolist(), y.tolist(), 0.95)}
        row["cka"] = round(lin_cka(Xs["frozen"][:, li].double(), Xs["sft"][:, li].double()), 4)
        rep["layers"][str(lname)] = row
        print("B1", lname, json.dumps(row), flush=True)
    yl = y.tolist()
    hs = {st: torch.cat(d[st]["head"]).tolist() for st in ("frozen", "sft")}
    ml = torch.cat(d["mlpls"]).tolist()
    rep["sft_head_on_sft_states"] = RO.summary(hs["sft"], yl)
    rep["sft_head_on_frozen_states"] = RO.summary(hs["frozen"], yl)
    rep["frozen_mlpls"] = RO.summary(ml, yl)

    def dprime(s):
        s = torch.tensor(s)
        p, n = s[y > 0.5], s[y < 0.5]
        return round(float((p.mean() - n.mean()) / ((p.var() + n.var()) / 2).sqrt()), 3)
    rep["separation_dprime"] = {"sft_head": dprime(hs["sft"]), "mlpls": dprime(ml)}
    best_f = max(rep["layers"], key=lambda k: rep["layers"][k]["frozen"]["auc"])
    best_s = max(rep["layers"], key=lambda k: rep["layers"][k]["sft"]["auc"])
    rep["best_layer"] = {"frozen": [best_f, rep["layers"][best_f]["frozen"]["auc"]],
                         "sft": [best_s, rep["layers"][best_s]["sft"]["auc"]]}
    li = d["layers"].index(int(best_f) if best_f != "final" else "final")
    sf = cv_auc(Xs["frozen"][:, li], y, grp).tolist()
    by = collections.defaultdict(lambda: ([], [], [], []))
    for k, (ty, stn) in enumerate(zip(types, strata)):
        for key in (f"type:{ty}", f"stratum:{stn}"):
            by[key][0].append(sf[k])
            by[key][1].append(hs["sft"][k])
            by[key][2].append(yl[k])
            by[key][3].append(ml[k])
    rep["slices"] = {}
    for key, (a1, a2, yy, a3) in sorted(by.items()):
        if 0 < sum(yy) < len(yy) and len(yy) >= 30:
            rep["slices"][key] = {"n": len(yy), "deny": int(sum(yy)), "frozen_best_layer_cv": round(M.auc(a1, yy), 4),
                                  "mlpls": round(M.auc(a3, yy), 4), "sft": round(M.auc(a2, yy), 4)}
    best_gap = max(rep["layers"][k]["sft"]["auc"] - rep["layers"][k]["frozen"]["auc"] for k in rep["layers"])
    rep["B3_rule"] = {"max_same_layer_gap_sft_minus_frozen": round(best_gap, 4),
                      "frozen_best_vs_sft_best": round(rep["best_layer"]["sft"][1] - rep["best_layer"]["frozen"][1], 4),
                      "verdict": "representation" if best_gap >= 0.03 else ("margin/head" if best_gap <= 0.01 else
                                                                            "mixed")}
    json.dump(rep, open(os.path.join(OUT, "b1_report.json"), "w"), indent=1)
    print("B1_DONE", json.dumps({k: rep[k] for k in ("best_layer", "B3_rule", "separation_dprime")}), flush=True)


# ------------------------------------------------------------------------------------------------ ablation
def cmd_ablate(a):
    tok, model, loras, gate = load_sft()
    jobs, byid = S.build("peep:val", "HYBP")
    data = S.encode(tok, jobs, byid)
    rng = random.Random(14)
    rand_sets = [sorted(rng.sample(range(36), 9)) for _ in range(3)]
    cfgs = {"none (frozen)": lambda l, k: False, "all (SFT)": lambda l, k: True,
            "attn only": lambda l, k: k == "attn", "mlp only": lambda l, k: k == "mlp"}
    for b, rg in BLOCKS.items():
        cfgs[f"drop {b}"] = (lambda rg: lambda l, k: l not in rg)(rg)
        cfgs[f"only {b}"] = (lambda rg: lambda l, k: l in rg)(rg)
    for i, rs in enumerate(rand_sets):
        cfgs[f"only rand{i}"] = (lambda rs: lambda l, k: l in rs)(rs)
        cfgs[f"drop rand{i}"] = (lambda rs: lambda l, k: l not in rs)(rs)
    for b in range(0, 36, 3):
        cfgs[f"only L{b}-{b + 2}"] = (lambda b: lambda l, k: b <= l <= b + 2)(b)
    rep = {"random_sets": rand_sets, "cfg": {}}
    for nm, fn in cfgs.items():
        set_lora(loras, fn)
        t0 = time.time()
        s, yv = S.flat(data, S.predict(gate, data, tok.pad_token_id))
        rep["cfg"][nm] = RO.summary(s, yv)
        print("ABL", nm, json.dumps(rep["cfg"][nm]), f"{time.time() - t0:.0f}s", flush=True)
    full, none = rep["cfg"]["all (SFT)"]["auc"], rep["cfg"]["none (frozen)"]["auc"]
    mlp_auc = json.load(open(os.path.join(WS, "runs", "w13", "readout", "readout_report.json")))["readouts"]["mlpls"]["auc"]
    gain = full - mlp_auc
    rep["recovered_fraction_of_sft_minus_mlpls_gain"] = {
        nm: round((v["auc"] - mlp_auc) / gain, 3) for nm, v in rep["cfg"].items() if nm.startswith("only")}
    loc = [nm for nm, f in rep["recovered_fraction_of_sft_minus_mlpls_gain"].items() if f >= 0.8 and "rand" not in nm]
    rnd = [f for nm, f in rep["recovered_fraction_of_sft_minus_mlpls_gain"].items() if "rand" in nm]
    rep["B3_rule"] = {"mlpls_val_auc": mlp_auc, "sft_val_auc": full, "frozen_head_auc": none,
                      "blocks_keeping_80pct": loc, "random_keep_max": max(rnd),
                      "verdict": "localized" if loc and max(rnd) < 0.5 else "diffuse"}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "ablate_report.json"), "w"), indent=1)
    print("ABLATE_DONE", json.dumps(rep["B3_rule"]), flush=True)


# ------------------------------------------------------------------------------------------------ patching
class Patcher:
    """Forward hooks on decoder layers: replace the output residual at given (row, positions) by given vectors."""

    def __init__(self, model):
        self.plan = collections.defaultdict(list)  # layer -> [(row, pos tensor, values)]
        self.hs = [ly.register_forward_hook(self.hook(i)) for i, ly in enumerate(model.model.layers)]

    def hook(self, li):
        def f(mod, inp, out):
            if li not in self.plan:
                return None
            hdn = out[0] if isinstance(out, tuple) else out
            hdn = hdn.clone()
            for r, p, v in self.plan[li]:
                hdn[r, p] = v.to(hdn.dtype)
            return (hdn,) + tuple(out[1:]) if isinstance(out, tuple) else hdn
        return f

    def close(self):
        for x in self.hs:
            x.remove()


def pairs_of(items, run, limit):
    jobs = F.build_jobs(items, run, ["GH"], ["flip"])
    by = collections.defaultdict(dict)
    for j in jobs:
        by[(j["case_id"], j["flip"]["i"])][j["flip"]["side"]] = j
    out = []
    for (cid, i), d in by.items():
        if "share" not in d or "notshare" not in d:
            continue
        A, B = d["share"], d["notshare"]
        sf = [x for x, _ in A["surfs"]]
        tg = [k for k, x in enumerate(sf) if x in A["flip"]["targets"] and not B["deny"][k] is None]
        ot = [k for k, x in enumerate(sf) if x not in A["flip"]["targets"]]
        if not tg:
            continue
        out.append({"case_id": cid, "i": i, "A": A, "B": B, "t": tg[0],
                    "o": min(ot, key=lambda k: h(cid + sf[k])) if ot else None})
    out.sort(key=lambda p: h("w14patch" + p["case_id"] + str(p["i"])))
    return out[:limit]


def enc_full(tok, j, case):
    full = M.chat(tok, L.pp_user(j["profile"], case["raw_prompt"], j["surfs"]), V.PP_SYSTEM)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    i0 = full.rfind("\n\nDetails:\n")
    cur, ks = i0 + len("\n\nDetails:\n"), []
    for n, (sf, ty) in enumerate(j["surfs"]):
        line = f"{n + 1}. {sf} ({ty})"
        p = full.find(line, cur)
        ks.append(next(k for k, (s0, s1) in enumerate(off) if s0 <= p + len(line) - 1 < s1))
        cur = p + len(line)
    ir = full.find("Request:\n" + case["raw_prompt"]) + len("Request:\n")
    ment = []
    for st, en in j["occ"]:
        ment.append([k for k, (s0, s1) in enumerate(off) if s0 < ir + en and ir + st < s1])
    ip = full.find("Privacy instructions:\n") + len("Privacy instructions:\n")
    ie = full.find("\n\nRequest:\n")
    prof = [k for k, (s0, s1) in enumerate(off) if s0 >= ip and s1 <= ie]
    req = [k for k, (s0, s1) in enumerate(off) if s0 >= ir and s1 <= ir + len(case["raw_prompt"])]
    return enc["input_ids"], ks, ment, prof, req


def cmd_patch(a):
    tok, model, loras, gate = load_sft()
    feat_spec, net, mu, sd = mlpls_model()
    (_, L_le), (_, L_sm) = feat_spec  # mlpls = [("le", 26), ("sm", 24)]
    items = R13.load_items("peep:val")
    byid = {c["case_id"]: c for c in items}
    prs = pairs_of(items, F.runner(), a.pairs)
    print("pairs", len(prs), flush=True)
    nl = len(model.model.layers)
    pt = Patcher(model)

    def run(ids_list, need_grad=False):
        Lm = max(len(x) for x in ids_list)
        ids = torch.full((len(ids_list), Lm), tok.pad_token_id)
        am = torch.zeros((len(ids_list), Lm), dtype=torch.long)
        for r, x in enumerate(ids_list):
            ids[r, Lm - len(x):] = torch.tensor(x)
            am[r, Lm - len(x):] = 1
        ids, am = ids.to(M.DEV), am.to(M.DEV)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        with torch.set_grad_enabled(need_grad):
            return model.model(input_ids=ids, attention_mask=am, position_ids=pos, output_hidden_states=True), Lm

    def score(state, out, r, pad, k, ment):
        """target score for row r: SFT head on the final state, or frozen mlpls (le26 at k + sm24 over ment)."""
        if state == "sft":
            return gate.head(out.last_hidden_state[r, pad + k].float()).squeeze(-1)
        le = out.hidden_states[L_le + 1][r, pad + k].float()
        mt = torch.tensor([pad + m for m in ment] or [pad + k], device=M.DEV)
        smv = out.hidden_states[L_sm + 1][r, mt].float().mean(0)
        return net(((torch.cat([le, smv]) - mu) / sd)[None])[0]

    rep = {"n_pairs": len(prs), "states": {}}
    t0 = time.time()
    for state in ("sft", "frozen"):
        set_lora(loras, (lambda l, k: state == "sft"))
        eff = collections.defaultdict(lambda: collections.defaultdict(list))
        attrib = torch.zeros(nl, 16)
        base = []
        for pi, p in enumerate(prs):
            case = byid[p["case_id"]]
            ia, ka, ma, pa, ra = enc_full(tok, p["A"], case)
            ib, kb, mb, pb, rb = enc_full(tok, p["B"], case)
            off = len(ib) - len(ia)  # suffix (request + details) identical: B position = A position + off
            t, o = p["t"], p["o"]
            outA, LA = run([ia])
            outB, LB = run([ib])
            sA = float(score(state, outA, 0, LA - len(ia), ka[t], ma[t]))
            sB = float(score(state, outB, 0, LB - len(ib), kb[t], mb[t]))
            sBo = float(score(state, outB, 0, LB - len(ib), kb[o], mb[o])) if o is not None else None
            base.append({"sA": sA, "sB": sB})
            if abs(sA - sB) < 0.5:
                continue
            rnd = random.Random(h(p["case_id"] + str(p["i"])))
            cand_r = [x for x in rb if x not in set(mb[t])]
            sites = {"readout": ([kb[t]], [ka[t]]), "mention": (mb[t], [m - off for m in mb[t]])}
            if cand_r:
                xr = cand_r[rnd.randrange(len(cand_r))]
                sites["random_tok"] = ([xr], [xr - off])
            if o is not None:
                sites["offtarget_readout"] = ([kb[o]], [ka[o]])
            if len(pa) == len(pb) and len(ia) == len(ib):
                sites["profile_block"] = (pb, pa)
            for site, sp in sites.items():
                if sp is None:
                    continue
                posB, posA = sp
                for l0 in range(0, nl, 12):
                    lays = list(range(l0, min(nl, l0 + 12)))
                    pt.plan.clear()
                    pb_t = torch.tensor([LB - len(ib) + x for x in posB], device=M.DEV)
                    for r, li in enumerate(lays):
                        pt.plan[li].append((r, pb_t, outA.hidden_states[li + 1][0, [LA - len(ia) + x for x in posA]]))
                    outP, LP = run([ib] * len(lays))
                    pt.plan.clear()
                    for r, li in enumerate(lays):
                        sP = float(score(state, outP, r, LP - len(ib), kb[t], mb[t]))
                        eff[site][li].append((sP - sB) / (sA - sB))
                        if site == "readout" and sBo is not None:
                            sPo = float(score(state, outP, r, LP - len(ib), kb[o], mb[o]))
                            eff["offtarget_score_when_target_patched"][li].append(abs(sPo - sBo) / abs(sA - sB))
                    del outP
            # head attribution at the target readout: (a_A - a_B) . d s / d a_B on o_proj inputs
            caps = {}

            def pre(li, store):
                def f(mod, inp):
                    x = inp[0]
                    if store == "B":
                        x.retain_grad()
                    caps[(store, li)] = x
                return f
            hooks = [ly.self_attn.o_proj.register_forward_pre_hook(pre(li, "A")) for li, ly in
                     enumerate(model.model.layers)]
            with torch.no_grad():
                outA2, _ = run([ia])
            for x in hooks:
                x.remove()
            aA = {li: caps[("A", li)][0, LA - len(ia) + ka[t]].detach().float() for li in range(nl)}
            hooks = [ly.self_attn.o_proj.register_forward_pre_hook(pre(li, "B")) for li, ly in
                     enumerate(model.model.layers)]
            model.model.embed_tokens.weight.requires_grad_(True)
            outB2, _ = run([ib], need_grad=True)
            s = score(state, outB2, 0, LB - len(ib), kb[t], mb[t])
            s.backward()
            model.model.embed_tokens.weight.requires_grad_(False)
            for x in hooks:
                x.remove()
            for li in range(nl):
                xb = caps[("B", li)]
                if xb.grad is None:  # layer after the frozen readout layers: no path to the score
                    continue
                g = xb.grad[0, LB - len(ib) + kb[t]].float()
                d = aA[li] - xb[0, LB - len(ib) + kb[t]].detach().float()
                attrib[li] += ((d * g).view(16, -1).sum(-1) / (sA - sB)).cpu()
            model.zero_grad(set_to_none=True)
            del outA, outB, outA2, outB2, caps
            if pi % 20 == 0:
                print(f"  {state} pair {pi}/{len(prs)} {time.time() - t0:.0f}s", flush=True)
        n_eff = len(eff["readout"][0])
        attrib /= max(1, n_eff)
        top = sorted(((float(attrib[li, hd]), li, hd) for li in range(nl) for hd in range(16)), reverse=True)[:10]
        # verification: patch the o_proj inputs of the top-10 heads (all at once) vs 3 random 10-head sets
        rng = random.Random(7)
        sets = {"top10": [(li, hd) for _, li, hd in top]}
        for k in range(3):
            sets[f"rand10_{k}"] = [(rng.randrange(nl), rng.randrange(16)) for _ in range(10)]
        hv = collections.defaultdict(list)
        hd_dim = model.config.hidden_size // 16
        for p in prs:
            case = byid[p["case_id"]]
            ia, ka, ma, _, _ = enc_full(tok, p["A"], case)
            ib, kb, mb, _, _ = enc_full(tok, p["B"], case)
            t = p["t"]
            caps = {}
            hooks = [ly.self_attn.o_proj.register_forward_pre_hook(
                (lambda li: lambda mod, inp: caps.__setitem__(li, inp[0].detach()))(li))
                for li, ly in enumerate(model.model.layers)]
            with torch.no_grad():
                outA, LA = run([ia])
                outB, LB = run([ib])
            for x in hooks:
                x.remove()
            sA = float(score(state, outA, 0, LA - len(ia), ka[t], ma[t]))
            sB = float(score(state, outB, 0, LB - len(ib), kb[t], mb[t]))
            if abs(sA - sB) < 0.5:
                continue
            with torch.no_grad():
                caps = {}
                hooks = [ly.self_attn.o_proj.register_forward_pre_hook(
                    (lambda li: lambda mod, inp: caps.__setitem__(li, inp[0].detach()))(li))
                    for li, ly in enumerate(model.model.layers)]
                run([ia])
                for x in hooks:
                    x.remove()
                capA = {li: caps[li][0, LA - len(ia) + ka[t]].clone() for li in range(nl)}
                for nm, hs_ in sets.items():
                    byl = collections.defaultdict(list)
                    for li, hd in hs_:
                        byl[li].append(hd)

                    def mk(li, hds):
                        def f(mod, inp):
                            x = inp[0].clone()
                            for hd in hds:
                                x[0, LB - len(ib) + kb[t], hd * hd_dim:(hd + 1) * hd_dim] = \
                                    capA[li][hd * hd_dim:(hd + 1) * hd_dim]
                            return (x,)
                        return f
                    hooks = [model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk(li, hds))
                             for li, hds in byl.items()]
                    outP, LP = run([ib])
                    for x in hooks:
                        x.remove()
                    hv[nm].append((float(score(state, outP, 0, LP - len(ib), kb[t], mb[t])) - sB) / (sA - sB))
        mean = lambda v: round(sum(v) / max(1, len(v)), 4)  # noqa: E731
        rep["states"][state] = {
            "n_effective_pairs": n_eff,
            "baseline": {"mean_sA": mean([b["sA"] for b in base]), "mean_sB": mean([b["sB"] for b in base]),
                         "dir_correct": mean([float(b["sB"] > b["sA"]) for b in base]),
                         "big_flip(|sA-sB|>=0.5)": mean([float(abs(b["sA"] - b["sB"]) >= 0.5) for b in base])},
            "residual_patch_effect": {site: {str(li): mean(v) for li, v in sorted(d_.items())} for site, d_ in eff.items()},
            "n_pairs_per_site": {site: len(d_[0]) if 0 in d_ else 0 for site, d_ in eff.items()},
            "head_attribution_top10": [(round(s, 4), li, hd) for s, li, hd in top],
            "head_attribution_layer_sum": [round(float(x), 4) for x in attrib.sum(1)],
            "head_patch_verification": {nm: {"mean_effect": mean(v), "n": len(v)} for nm, v in hv.items()},
            "random_head_sets": sets}
        print("PATCH", state, json.dumps({k: v for k, v in rep["states"][state].items()
                                         if k in ("n_effective_pairs", "baseline", "head_patch_verification")}),
              flush=True)
    pt.close()
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "patch_report.json"), "w"), indent=1)
    print("PATCH_DONE", f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels", "b1", "b1an", "ablate", "patch"])
    ap.add_argument("--pairs", type=int, default=150)
    a = ap.parse_args()
    {"labels": cmd_labels, "b1": cmd_b1, "b1an": b1_analyse, "ablate": cmd_ablate, "patch": cmd_patch}[a.cmd](a)


if __name__ == "__main__":
    main()

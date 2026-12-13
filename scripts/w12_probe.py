"""Week 12 Workstream B (plan §4, protocol w12 v0): white-box profile-conditioned deny probe on PEEP.

  extract  local 3B (q3), the W11 PP labeller prompt (PP_SYSTEM + profile + request + numbered detail list); residual
           after layers 0, 2, ..., 34, 35 at the last token of every detail line. Candidate lists: GH (gold U HYB; fit,
           val), HYB and GOLD (val, E2E sets). Profile modes on val: natural, none, shuffled (another val user's
           profile), templated T(R) and the flip pairs (w12_lib.flips).
  train    per-layer class-balanced logistic probe on peep_fit (GH); layer = argmax peep_val GH AUC (ties -> earliest);
           tau95 = largest threshold with val deny recall >= 0.95 on HYB candidates; tau0 = 0. Baselines on the same
           candidates: type prior, TF-IDF text-only logistic (profile sentences mentioning the surface / a surface
           token / the type keyword + type token), verbal 3B / 7B (runs/w12/lab_val). Controls: label-shuffled probe,
           profile none / shuffled, profile flips. Writes runs/w12/probe/probe_report.json and probe_q3.pt.
  export   labels for E2E sets -> data/w12/ext/lab_{PPW,PPWr,TXT}__<ds>.jsonl ({case_id, labels: {HYB|GOLD:
           {surface: share?}}, scores}).
Usage (server, envs/vllm, one GPU): python scripts/w12_probe.py extract|train|export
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
import w11_mech as M  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_run as R  # noqa: E402

BASE = os.path.join(os.environ.get("WS", ROOT), "runs", "w12")
OUT = os.path.join(BASE, "probe")
TEST = int(os.environ.get("W12_PROBE_TEST", "0"))  # CPU smoke test: first TEST items per set, separate output dir
if TEST:
    M.DEV = "cpu"
    OUT = os.path.join(BASE, "probe_test")
DEV = M.DEV
E2E_SETS = ["peep:tdev", "peep:fresh", "peep:dev", "peep:lock"]
TYPE_KW = {"NAME": "name", "GEO": "location", "NATIONALITY": "nationality", "OCCUPATION": "occupation",
           "EMAIL": "email", "PHONE": "phone", "EDUCATION": "education", "MARITAL": "marital", "GENDER": "gender",
           "HEALTH": "health", "ORG": "work", "URL": "link", "AGE": "age", "ID_NUMBER": "id", "RELIGION": "religion",
           "ADDRESS": "address", "SEXUAL_ORIENTATION": "sexual", "ETHNICITY": "ethnicity", "USERNAME": "username",
           "DOB": "birth", "POLITICS": "political", "MONEY": "income", "DATE": "date", "OTHER": "other"}


def rr(x, n=4):
    return None if x is None else round(float(x), n)


def items_of(spec):
    """Items of a set; in the CPU smoke test fit / val are replaced by the (already detected) W11 dev / lock."""
    if TEST:
        return R.load_items({"peep:fit": "peep:dev", "peep:val": "peep:lock"}.get(spec, spec))[:TEST]
    return R.load_items(spec)


def ds_name(spec):
    return spec.replace(":", "_")


def det_runner():
    cache = os.path.join(os.path.dirname(BASE), "w11", "cache")
    gen = W.Gen(os.path.join(cache, "gen.w12_probe_readonly.none.jsonl"))
    return R.Runner(gen, "oss")


# ----------------------------------------------------------------------------------------------------------------
def build_jobs(items, runner, cand_modes, prof_modes, val_profiles=None):
    """-> list of prompts {case_id, cand, prof, flip, surfs[(sf, ty)], deny[0/1], profile}"""
    jobs, miss = [], 0
    rng = random.Random(12)
    for k, c in enumerate(items):
        t = c["raw_prompt"]
        for cm in cand_modes:
            spans = runner.cands(cm, c)
            if spans is None:
                miss += 1
                continue
            us = L.unique_surfaces(t, spans)
            if not us:
                continue
            surfs = [(sf, ty) for sf, ty, _ in us]
            deny = [L.deny_label(c, sf, sp) for sf, _, sp in us]
            base = {"case_id": c["case_id"], "cand": cm, "surfs": surfs, "deny": deny}
            for pm in prof_modes:
                if pm == "natural":
                    jobs.append(dict(base, prof="natural", profile=c["policy"].get("profile")))
                elif pm == "none":
                    jobs.append(dict(base, prof="none", profile=None))
                elif pm == "shuffled":
                    j = (k + 1 + rng.randrange(len(val_profiles) - 1)) % len(val_profiles)
                    jobs.append(dict(base, prof="shuffled", profile=val_profiles[j]))
                elif pm == "templated":
                    jobs.append(dict(base, prof="templated", profile=L.template_profile(L.requisites(c), L.person_names(c))))
                elif pm == "flip":
                    for fi, fl in enumerate(L.flips(c)):
                        for side in ("share", "notshare"):
                            jobs.append(dict(base, prof=f"flip{fi}_{side}", profile=fl["profile_" + side],
                                             flip={"i": fi, "side": side, "targets": fl["targets"],
                                                   "leaf": fl["leaf"]}))
    if miss:
        print(f"  [warn] {miss} case/candidate lists missing (detector / SLM3 not cached)", flush=True)
    return jobs


def line_end_chars(full, surfs):
    """Character index of the last character of every detail line in the full chat string."""
    i0 = full.rfind("\n\nDetails:\n")
    assert i0 >= 0
    pos, cur = [], i0 + len("\n\nDetails:\n")
    for i, (sf, ty) in enumerate(surfs):
        line = f"{i + 1}. {sf} ({ty})"
        j = full.find(line, cur)
        assert j >= 0, (line, full[cur:cur + 200])
        pos.append(j + len(line) - 1)
        cur = j + len(line)
    return pos


def extract(tok, model, jobs, layers, bs=8, max_tok=6000):
    feats = [None] * len(jobs)
    items = extract.items
    fulls = [M.chat(tok, L.pp_user(j["profile"], items[j["case_id"]]["raw_prompt"], j["surfs"]), V.PP_SYSTEM)
             for j in jobs]
    order = sorted(range(len(jobs)), key=lambda i: len(fulls[i]))
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([fulls[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False,
                  return_offsets_mapping=True, truncation=True, max_length=max_tok)
        ids, am = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=am, position_ids=pos, output_hidden_states=True)
        hs = out.hidden_states
        for r, i in enumerate(idx):
            off = enc["offset_mapping"][r].tolist()
            chars = line_end_chars(fulls[i], jobs[i]["surfs"])
            ks = []
            for ch in chars:
                k = next((k for k, (s0, s1) in enumerate(off) if am[r, k] == 1 and s0 <= ch < s1), None)
                if k is None:  # truncated
                    k = int(am[r].nonzero()[-1])
                ks.append(k)
            kt = torch.tensor(ks, device=DEV)
            feats[i] = torch.stack([hs[li + 1][r, kt] for li in layers], 1).half().cpu()  # [n_surf, n_layers, D]
        del out, hs
        if (b // bs) % 50 == 0:
            print(f"    {b + len(idx)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    return feats


def cmd_extract(a):
    tok, model = M.load_model("q3")
    L_ = len(model.model.layers)
    layers = list(range(0, L_, 2)) + ([L_ - 1] if (L_ - 1) % 2 else [])
    runner = det_runner()
    os.makedirs(OUT, exist_ok=True)
    plan = [("peep:fit", ["GH"], ["natural"]),
            ("peep:val", ["GH"], ["natural", "none", "shuffled", "templated", "flip"]),
            ("peep:val", ["HYB"], ["natural"])] + [(s, ["HYB", "GOLD"], ["natural"]) for s in E2E_SETS]
    if a.cands:  # D5 targeted modification: extra candidate lists on the E2E sets (e.g. HYBP)
        plan = [(s, a.cands.split(","), ["natural"]) for s in E2E_SETS]
    if a.only:
        plan = [p for p in plan if p[0] in a.only.split(",")]
    for spec, cms, pms in plan:
        tag = f"{ds_name(spec)}__{'+'.join(cms)}__{'+'.join(pms)}"
        fp = os.path.join(OUT, f"feat_{tag}.pt")
        if os.path.exists(fp) and not a.force:
            print("skip", fp, flush=True)
            continue
        items = items_of(spec)
        vp = [c["policy"].get("profile") for c in items]
        jobs = build_jobs(items, runner, cms, pms, vp)
        extract.items = {c["case_id"]: c for c in items}
        t0 = time.time()
        feats = extract(tok, model, jobs, layers, bs=a.bs)
        for j in jobs:
            j.pop("profile", None)
        torch.save({"layers": layers, "jobs": jobs, "feats": feats}, fp)
        print(f"EXTRACTED {tag}: {len(jobs)} prompts, {sum(len(j['surfs']) for j in jobs)} candidates "
              f"{time.time() - t0:.0f}s", flush=True)
    print("EXTRACT_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def load_feat(spec, cand, prof):
    fp = os.path.join(OUT, f"feat_{ds_name(spec)}__{cand}__{prof}.pt")
    return torch.load(fp, weights_only=False)


def stack(rec, pred=lambda j: True):
    X, Y, meta = [], [], []
    for j, f in zip(rec["jobs"], rec["feats"]):
        if f is None or not pred(j):
            continue
        X.append(f)
        Y += j["deny"]
        meta += [(j, k) for k in range(len(j["surfs"]))]
    return torch.cat(X).float(), torch.tensor(Y, dtype=torch.float32), meta


def auprc(s, y):
    s, y = torch.as_tensor(s, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    o = torch.argsort(-s)
    yy = y[o]
    tp = torch.cumsum(yy, 0)
    prec = tp / torch.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(1.0, float(yy.sum())))


def tau_for_recall(s, y, target=0.95):
    pos = sorted(float(v) for v, t in zip(s, y) if t > 0.5)
    if not pos:
        return 0.0
    k = int(math.floor((1 - target) * len(pos)))  # allow k misses
    return pos[k] if k < len(pos) else pos[-1]


def rates(s, y, tau):
    tp = sum(1 for v, t in zip(s, y) if t > 0.5 and v >= tau)
    p = sum(1 for t in y if t > 0.5)
    fp = sum(1 for v, t in zip(s, y) if t < 0.5 and v >= tau)
    n = len(y) - p
    return {"deny_recall": round(tp / max(1, p), 4), "share_masked": round(fp / max(1, n), 4), "n_pos": p, "n_neg": n}


# text-only supervised baseline ------------------------------------------------------------------------------------
def txt_doc(profile, sf, ty):
    sents = re.split(r"(?<=[.!?;\n])\s+|,\s+(?=but|and|though|however)", profile or "")
    toks = set(L.words(sf)) - {"the", "a", "an", "and", "of", "my", "i"}
    kw = TYPE_KW.get(ty, "other")
    keep = [s for s in sents if sf.lower() in s.lower() or toks & set(L.words(s)) or kw in s.lower()]
    return f"TYPE_{ty} " + " ".join(keep)


class Tfidf:
    def __init__(self, docs, max_feat=5000, min_df=3):
        df = collections.Counter()
        for d in docs:
            df.update(set(self.grams(d)))
        voc = [g for g, c in df.most_common() if c >= min_df][:max_feat]
        self.voc = {g: i for i, g in enumerate(voc)}
        n = len(docs)
        self.idf = torch.tensor([math.log((1 + n) / (1 + df[g])) + 1 for g in voc])

    @staticmethod
    def grams(d):
        w = L.words(d) + [t for t in d.split() if t.startswith("TYPE_")]
        return w + [a + " " + b for a, b in zip(w, w[1:])]

    def transform(self, docs):
        X = torch.zeros(len(docs), len(self.voc))
        for i, d in enumerate(docs):
            for g, c in collections.Counter(self.grams(d)).items():
                j = self.voc.get(g)
                if j is not None:
                    X[i, j] = 1 + math.log(c)
        X = X * self.idf
        return X / (X.norm(dim=1, keepdim=True) + 1e-8)


def prof_of(items, j):
    if j.get("prof", "natural") == "natural":
        return items[j["case_id"]]["policy"].get("profile")
    return None


def cmd_train(a):
    rep = {"protocol": "configs/w12_protocol_v0.yaml"}
    fit = load_feat("peep:fit", "GH", "natural")
    val = load_feat("peep:val", "GH", "natural+none+shuffled+templated+flip")
    valh = load_feat("peep:val", "HYB", "natural")
    layers = fit["layers"]
    Xf, Yf, _ = stack(fit)
    Xv, Yv, mv = stack(val, lambda j: j["prof"] == "natural")
    Xh, Yh, mh = stack(valh)
    rep["n"] = {"fit_cands": len(Yf), "fit_deny": int(Yf.sum()), "val_cands": len(Yv), "val_deny": int(Yv.sum()),
                "valHYB_cands": len(Yh), "valHYB_deny": int(Yh.sum())}
    print(rep["n"], flush=True)
    per = {}
    probes = {}
    for li, l in enumerate(layers):
        p = M.fit_logreg(Xf[:, li].to(DEV), Yf.to(DEV), l2=a.l2)
        probes[l] = p
        sv = M.apply_logreg(p, Xv[:, li]).cpu()
        per[l] = {"val_auc": rr(M.auc(sv, Yv), 4), "val_auprc": round(auprc(sv, Yv), 4),
                  "fit_auc": rr(M.auc(M.apply_logreg(p, Xf[:, li]).cpu(), Yf), 4)}
        print(l, per[l], flush=True)
    best = max(layers, key=lambda l: (per[l]["val_auc"], -l))
    bi = layers.index(best)
    P = probes[best]
    rep["layers"] = per
    rep["layer"] = best
    sh = M.apply_logreg(P, Xh[:, bi]).cpu().tolist()
    tau95 = tau_for_recall(sh, Yh.tolist(), 0.95)
    rep["tau95"], rep["tau0"] = round(tau95, 4), 0.0
    sv = M.apply_logreg(P, Xv[:, bi]).cpu().tolist()
    rep["probe_val"] = {"GH_auc": per[best]["val_auc"], "HYB_auc": rr(M.auc(sh, Yh), 4),
                        "HYB_tau95": rates(sh, Yh.tolist(), tau95), "HYB_tau0": rates(sh, Yh.tolist(), 0.0),
                        "GH_tau95": rates(sv, Yv.tolist(), tau95), "GH_tau0": rates(sv, Yv.tolist(), 0.0)}
    # controls: label-shuffled probe; profile none / shuffled / templated
    g = torch.Generator().manual_seed(0)
    Ysh = Yf[torch.randperm(len(Yf), generator=g)]
    psh = M.fit_logreg(Xf[:, bi].to(DEV), Ysh.to(DEV), l2=a.l2)
    rep["control_label_shuffled_val_auc"] = rr(M.auc(M.apply_logreg(psh, Xv[:, bi]).cpu(), Yv), 4)
    rep["profile_modes"] = {}
    for pm in ("natural", "none", "shuffled", "templated"):
        X_, Y_, _ = stack(val, lambda j, pm=pm: j["prof"] == pm)
        s_ = M.apply_logreg(P, X_[:, bi]).cpu().tolist()
        rep["profile_modes"][pm] = {"auc": rr(M.auc(s_, Y_), 4), **rates(s_, Y_.tolist(), tau95),
                                    "mean_score": round(sum(s_) / len(s_), 3)}
    # type prior + TF-IDF text-only (same candidates, same labels)
    items = {c["case_id"]: c for s in ("peep:fit", "peep:val") for c in items_of(s)}
    tf_pr = collections.Counter()
    tf_n = collections.Counter()
    _, _, mf = stack(fit)
    for (j, k), y in zip(mf, Yf.tolist()):
        tf_n[j["surfs"][k][1]] += 1
        tf_pr[j["surfs"][k][1]] += y
    prior = {t: (tf_pr[t] + 1) / (tf_n[t] + 2) for t in tf_n}
    s_prior = [prior.get(j["surfs"][k][1], 0.5) for j, k in mv]
    rep["type_prior_val_auc"] = rr(M.auc(s_prior, Yv), 4)
    docs_f = [txt_doc(prof_of(items, j), *j["surfs"][k]) for j, k in mf]
    tfv = Tfidf(docs_f)
    Tf = tfv.transform(docs_f)
    pt = M.fit_logreg(Tf.to(DEV), Yf.to(DEV), l2=a.l2)

    def txt_scores(meta, prof_override=None):
        docs = [txt_doc(prof_override(j) if prof_override else prof_of(items, j), *j["surfs"][k]) for j, k in meta]
        return M.apply_logreg(pt, tfv.transform(docs)).cpu().tolist()
    st_v = txt_scores(mv)
    st_h = txt_scores(mh)
    tau_t = tau_for_recall(st_h, Yh.tolist(), 0.95)
    rep["txt"] = {"vocab": len(tfv.voc), "GH_auc": rr(M.auc(st_v, Yv), 4), "HYB_auc": rr(M.auc(st_h, Yh), 4),
                  "tau95": round(tau_t, 4), "HYB_tau95": rates(st_h, Yh.tolist(), tau_t),
                  "GH_auprc": round(auprc(st_v, Yv), 4)}
    # verbal 3B / 7B on the same GH candidates (runs/w12/lab_val)
    rep["verbal"] = {}
    for m in ("q3", "q7"):
        fp = os.path.join(BASE, "lab_val", "oss", f"LAB_{m}_GH.jsonl")
        if not os.path.exists(fp):
            continue
        lab = {json.loads(x)["case_id"]: json.loads(x)["labels"] for x in open(fp)}
        s_, y_ = [], []
        for (j, k), y in zip(mv, Yv.tolist()):
            sf, ty = j["surfs"][k]
            v = lab.get(j["case_id"], {}).get(sf)
            if v is None:
                continue
            s_.append(1.0 if (not v.startswith("SHARE") or ty in L.HARD) else 0.0)
            y_.append(y)
        rep["verbal"][m] = {"n": len(y_), "auc": rr(M.auc(s_, y_), 4), **rates(s_, y_, 0.5)}
    # probe on the same scale with the hard-type rule (what the gate actually does)
    s_rule = [1e9 if j["surfs"][k][1] in L.HARD else v for (j, k), v in zip(mv, sv)]
    rep["probe_val"]["GH_tau95_with_hard_rule"] = rates(s_rule, Yv.tolist(), tau95)
    # profile flips (templated profiles): probe, TF-IDF, verbal 3B
    fl = collections.defaultdict(dict)
    Xfl, _, mfl = stack(val, lambda j: j["prof"].startswith("flip"))
    sfl = M.apply_logreg(P, Xfl[:, bi]).cpu().tolist()
    tfl = txt_scores(mfl, prof_override=lambda j: L.flips(items[j["case_id"]])[j["flip"]["i"]]["profile_" +
                                                                                                j["flip"]["side"]])
    for (j, k), s1, s2 in zip(mfl, sfl, tfl):
        key = (j["case_id"], j["flip"]["i"], j["surfs"][k][0])
        fl[key][j["flip"]["side"]] = (s1, s2)
        fl[key]["target"] = j["surfs"][k][0] in j["flip"]["targets"]
    tgt = [v for v in fl.values() if v["target"] and "share" in v and "notshare" in v]
    oth = [v for v in fl.values() if not v["target"] and "share" in v and "notshare" in v]
    rep["flip"] = {
        "n_target_pairs": len(tgt), "n_other": len(oth),
        "probe_dir_acc": round(sum(v["notshare"][0] > v["share"][0] for v in tgt) / max(1, len(tgt)), 4),
        "probe_decision_flip_tau95": round(sum(v["notshare"][0] >= tau95 > v["share"][0] for v in tgt) /
                                           max(1, len(tgt)), 4),
        "probe_other_decision_stable": round(sum((v["notshare"][0] >= tau95) == (v["share"][0] >= tau95)
                                                 for v in oth) / max(1, len(oth)), 4),
        "txt_dir_acc": round(sum(v["notshare"][1] > v["share"][1] for v in tgt) / max(1, len(tgt)), 4),
        "txt_decision_flip": round(sum(v["notshare"][1] >= tau_t > v["share"][1] for v in tgt) / max(1, len(tgt)), 4)}
    fp = os.path.join(BASE, "lab_val", "oss", "LABFLIP_q3.jsonl")
    if os.path.exists(fp):
        ok = n = st = no = 0
        for x in open(fp):
            r = json.loads(x)
            for f in r["flips"]:
                for sf in f["targets"]:
                    a_, b_ = f["share"].get(sf), f["notshare"].get(sf)
                    if a_ is None or b_ is None:
                        continue
                    n += 1
                    ok += a_.startswith("SHARE") and not b_.startswith("SHARE")
                for sf in f["share"]:
                    if sf in f["targets"]:
                        continue
                    no += 1
                    st += f["share"][sf] == f["notshare"].get(sf)
        rep["flip"]["verbal_q3_decision_flip"] = round(ok / max(1, n), 4)
        rep["flip"]["verbal_q3_other_stable"] = round(st / max(1, no), 4)
        rep["flip"]["verbal_q3_n"] = n
    torch.save({"layer": best, "probe": [t.cpu() for t in P], "tau95": tau95, "txt_probe": [t.cpu() for t in pt],
                "txt_voc": tfv.voc, "txt_idf": tfv.idf, "txt_tau95": tau_t}, os.path.join(OUT, "probe_q3.pt"))
    json.dump(rep, open(os.path.join(OUT, "probe_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "layers"}, indent=1), flush=True)
    print("TRAIN_DONE", flush=True)


def cmd_export(a):
    pk = torch.load(os.path.join(OUT, "probe_q3.pt"), weights_only=False)
    P = [t.to(DEV) for t in pk["probe"]]
    pt = [t.to(DEV) for t in pk["txt_probe"]]
    tfv = Tfidf.__new__(Tfidf)
    tfv.voc, tfv.idf = pk["txt_voc"], pk["txt_idf"]
    ext = os.path.join(OUT, "ext") if TEST else R.EXT12
    os.makedirs(ext, exist_ok=True)
    for spec in E2E_SETS:
        rec = load_feat(spec, "HYB+GOLD", "natural")
        fp2 = os.path.join(OUT, f"feat_{ds_name(spec)}__HYBP__natural.pt")
        if os.path.exists(fp2):  # D5 HYBP candidate lists (same probe, same thresholds)
            r2 = torch.load(fp2, weights_only=False)
            rec = {"layers": rec["layers"], "jobs": rec["jobs"] + r2["jobs"], "feats": rec["feats"] + r2["feats"]}
        bi = rec["layers"].index(pk["layer"])
        items = {c["case_id"]: c for c in items_of(spec)}
        rows = collections.defaultdict(lambda: {n: {} for n in ("PPW", "PPWr", "TXT")})
        scores = collections.defaultdict(dict)
        for j, f in zip(rec["jobs"], rec["feats"]):
            if f is None:
                continue
            s = M.apply_logreg(P, f[:, bi]).cpu().tolist()
            docs = [txt_doc(items[j["case_id"]]["policy"].get("profile"), sf, ty) for sf, ty in j["surfs"]]
            st = M.apply_logreg(pt, tfv.transform(docs)).cpu().tolist()
            for (sf, ty), v, w in zip(j["surfs"], s, st):
                rows[j["case_id"]]["PPW"].setdefault(j["cand"], {})[sf] = v < pk["tau95"]
                rows[j["case_id"]]["PPWr"].setdefault(j["cand"], {})[sf] = v < 0.0
                rows[j["case_id"]]["TXT"].setdefault(j["cand"], {})[sf] = w < pk["txt_tau95"]
                scores[j["case_id"]].setdefault(j["cand"], {})[sf] = [round(v, 3), round(w, 3)]
        for n in ("PPW", "PPWr", "TXT"):
            with open(os.path.join(ext, f"lab_{n}__{ds_name(spec)}.jsonl"), "w") as fo:
                for cid, r in rows.items():
                    fo.write(json.dumps({"case_id": cid, "labels": r[n], "scores": scores[cid]},
                                        ensure_ascii=False) + "\n")
        print("exported", spec, len(rows), flush=True)
    print("EXPORT_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "train", "export"])
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--only", default="")
    ap.add_argument("--cands", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Week 13 runner (plan/week13_plan.md, protocol configs/w13_protocol_v0.yaml): Week-12 conditions + score-threshold
gates, oracle-corrected factorial cells, per-span utility counterfactuals, the J1 token tagger, CAPID-based gates and the
PROFIT repair, on the same pass-based cache as W11 / W12 (runs/w11/cache; identical prompts are reused).

Candidate lists D (Runner.cands): every W12 list (HYB, HYBP, GOLD, GH ...) + GHP (gold U HYBP), OPF, CAPID and unions
"A+B[+C]" (e.g. HYBP+OPF). Scores: data/w13/ext/score_<name>__<ds>.jsonl ({case_id, scores: {D: {surface: s}}}, s =
deny score, higher = more likely NOT SHARE); thresholds data/w13/ext/thr_<name>.json ({r: tau or {type: tau, "_": tau}};
r = val deny recall "0.80" ... or "t0").
Conditions (all PP-family conditions mask ID_NUMBER / HEALTH / RELIGION candidates whatever the decision, as W11/W12)
  PPS_<name>@<r>_<D>     mask iff score >= tau_r
  PPFM_<name>@<r>_<D>    as PPS, but oracle-SHARE candidates kept (removes false MASK only)
  PPFN_<name>@<r>_<D>    as PPS, but oracle-deny candidates masked (removes misses only)
  PPD_<name>@<lo>@<hi>_<D>  MINIM-inspired dual score: mask iff s >= tau_hi OR (s >= tau_lo AND no CAPID span with
                         relevance 1 overlaps the candidate)
  CFK<k>_<name>@<r>_<D>  as PPS, but the k-th over-masked SHARE surface (oracle 0, masked, not hard type; order
                         sha256(case_id + surface)) is kept; "na" when the case has fewer than k + 1 such surfaces
  J1@<r>[+<name>@<r2>]   mask the J1 token-tagger spans (data/w13/ext/j1__<ds>.jsonl, {case_id, spans: {r: [[s, e]]}})
                         U hard-type HYBP candidates [U the candidates <name> masks on HYBP]
  CAPREL_<D>             CAPID relevance gate (profile-agnostic): keep a candidate iff an overlapping CAPID span has
                         relevance 1
  PRFq3 / PRFR3c         PEEP official prompts with Qwen2.5-3B zero-shot / PROFIT-R3c (copy-filtered reimpl, pf3c)
  suffix ~s1             second remote decode (temperature 1.0, seed 1) for the utility-counterfactual robustness check
Usage (server): python scripts/w13_run.py --tag t --items peep:tdev --remote oss --conds ... --serve ... --ep ...
"""
import argparse
import collections
import datetime as dt
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_run as R  # noqa: E402
import w13_lib as K  # noqa: E402

DET13 = os.path.join(ROOT, "data", "w13", "det")
if DET13 not in V.DET_DIRS:
    V.DET_DIRS.append(DET13)
EXT13 = os.path.join(ROOT, "data", "w13", "ext")
W.MODELS.update({"pf3c": "w13/profit-r3c"})
W.PER_EP.update({"pf3c": 192})
W.MAXTOK.update({"pf3c": 4000})
R.PRF_MODEL.update({"q3": ("q3", "q3"), "R3c": ("pf3c", "l3")})


def load_items(spec):
    return R.load_items(spec)


def read_jsonl_dir(prefix):
    out = {}
    for fn in sorted(os.listdir(EXT13)) if os.path.isdir(EXT13) else []:
        if fn.startswith(prefix) and fn.endswith(".jsonl"):
            for x in open(os.path.join(EXT13, fn)):
                r = json.loads(x)
                out[r["case_id"]] = r
    return out


def thr_of(tau, ty):
    """A threshold is a number or a per-type map {type: tau, "_": default} (L0e / L0f)."""
    return tau.get(ty, tau["_"]) if isinstance(tau, dict) else tau


class Runner(R.Runner):
    def __init__(self, gen, remote):
        super().__init__(gen, remote)
        self.scores, self.thr, self.j1, self.capid = {}, {}, None, None

    # ------------------------------------------------------------------ candidates
    def cands(self, D, case):
        if "+" in D:
            parts = [self.cands(p, case) for p in D.split("+")]
            return None if any(p is None for p in parts) else W.merge([s for p in parts for s in p])
        if D == "GHP":
            sp = self.cands("HYBP", case)
            return None if sp is None else L.merge_gold(case, sp)
        if D in ("OPF", "CAPID"):
            sp = self.det.ext(D.lower(), case)
            return None if sp is None else W.merge(sp)
        return super().cands(D, case)

    def capid_rel(self, case):
        """[(start, end)] of CAPID spans with relevance 1."""
        if self.capid is None:
            self.capid = {}
            for fn in sorted(os.listdir(DET13)) if os.path.isdir(DET13) else []:
                if fn.startswith("capid__"):
                    for x in open(os.path.join(DET13, fn)):
                        r = json.loads(x)
                        self.capid[r["id"]] = [(s["start"], s["end"]) for s in r["spans"] if s["relevance"] == "1"]
        return self.capid.get(case["case_id"])

    def score_of(self, name, case, D):
        if name not in self.scores:
            self.scores[name] = read_jsonl_dir(f"score_{name}__")
            self.thr[name] = json.load(open(os.path.join(EXT13, f"thr_{name}.json")))
        r = self.scores[name].get(case["case_id"])
        return None if r is None else r["scores"].get(D)

    # ------------------------------------------------------------------ flows
    def pp_flow(self, case, spans, share, rkw=None):
        t = case["raw_prompt"]
        surfs = L.unique_surfaces(t, spans)
        keep = {sf for sf, ty, _ in surfs if ty not in L.HARD and share(sf, ty)}
        red = [s for s in spans if t[s["start"]:s["end"]] not in keep]
        masked, rmap = W.redact(t, red)
        r = self.gen.ask(self.R, masked, **(rkw or {}))
        if r is None:
            return None
        return {"outbound": [masked], "final": W.restore(r, rmap), "reply": r, "calls": {self.R: 1},
                "meta": {"n_det": len(surfs), "n_share": len(keep), "n_mask": len(surfs) - len(keep)}}

    def mask_flow(self, case, red, rkw=None):
        t = case["raw_prompt"]
        red = [{"start": s["start"], "end": s["end"], "type": s["type"]} for s in W.merge(red)]
        masked, rmap = W.redact(t, red)
        r = self.gen.ask(self.R, masked, **(rkw or {}))
        if r is None:
            return None
        return {"outbound": [masked], "final": W.restore(r, rmap), "reply": r, "calls": {self.R: 1},
                "meta": {"n_mask_spans": len(red)}}

    def gate(self, case, name, r, D):
        """-> (spans, surfaces, score map, tau) or None (pending / missing)."""
        spans = self.cands(D, case)
        if spans is None:
            return None
        sc = self.score_of(name, case, D)
        us = L.unique_surfaces(case["raw_prompt"], spans)
        if sc is None:
            if us:
                return None
            sc = {}
        tau = self.thr[name][r]
        return spans, us, sc, tau

    def run(self, case, cond):
        rkw = None
        if cond.endswith("~s1"):
            cond, rkw = cond[:-3], {"temp": 1.0, "seed": 1}
        t = case["raw_prompt"]
        head = cond.split("_")[0]
        if head in ("PPS", "PPFM", "PPFN") or (head.startswith("CFK") and head[3:].isdigit()):
            _, nr, D = cond.split("_", 2)
            name, r = nr.split("@")
            g = self.gate(case, name, r, D)
            if g is None:
                return None
            spans, us, sc, tau = g
            mask = {sf: sc.get(sf, float("inf")) >= thr_of(tau, ty) for sf, ty, _ in us}  # missing -> mask
            if head in ("PPFM", "PPFN") or head.startswith("CFK"):
                dl = {sf: L.deny_label(case, sf, sp) for sf, _, sp in us}
            if head == "PPFM":
                mask = {sf: (m and dl[sf] == 1) for sf, m in mask.items()}
            elif head == "PPFN":
                mask = {sf: (m or dl[sf] == 1) for sf, m in mask.items()}
            elif head.startswith("CFK"):
                k = int(head[3:])
                om = sorted((sf for sf, ty, _ in us if mask[sf] and not dl[sf] and ty not in L.HARD),
                            key=lambda sf: K.h(case["case_id"] + sf))
                if len(om) <= k:
                    return {"na": True}
                mask = dict(mask)
                mask[om[k]] = False
                out = self.pp_flow(case, spans, lambda sf, ty: not mask[sf], rkw)
                if out is not None:
                    out["meta"]["cf_kept"] = om[k]
                return out
            return self.pp_flow(case, spans, lambda sf, ty: not mask[sf], rkw)
        if head == "PPD":
            _, nr, D = cond.split("_", 2)
            name, lo, hi = nr.split("@")
            g = self.gate(case, name, lo, D)
            if g is None:
                return None
            spans, us, sc, tau_lo = g
            tau_hi = self.thr[name][hi]
            rel = self.capid_rel(case)
            if rel is None:
                return None

            def relevant(sp):
                return any(s["start"] < e and b < s["end"] for s in sp for b, e in rel)
            mask = {sf: (sc.get(sf, float("inf")) >= thr_of(tau_hi, ty) or
                         (sc.get(sf, float("inf")) >= thr_of(tau_lo, ty) and not relevant(sp))) for sf, ty, sp in us}
            return self.pp_flow(case, spans, lambda sf, ty: not mask[sf], rkw)
        if head.startswith("J1@"):
            parts = cond.split("+")
            r = parts[0].split("@")[1]
            if self.j1 is None:
                self.j1 = read_jsonl_dir("j1__")
            row = self.j1.get(case["case_id"])
            hyb = self.cands("HYBP", case)
            if row is None or hyb is None:
                return None
            red = []
            for s, e in row["spans"].get(r, []):
                ty = next((h["type"] for h in hyb if h["start"] < e and s < h["end"]), "PRIVATE")
                red.append({"start": s, "end": e, "type": ty})
            red += [h for h in hyb if h["type"] in L.HARD]
            if len(parts) > 1:
                name, r2 = parts[1].split("@")
                g = self.gate(case, name, r2, "HYBP")
                if g is None:
                    return None
                _, us, sc, tau = g
                for sf, ty, sp in us:
                    if sc.get(sf, float("inf")) >= thr_of(tau, ty):
                        red += sp
            return self.mask_flow(case, red, rkw)
        if head == "CAPREL":
            D = cond.split("_", 1)[1]
            spans, rel = self.cands(D, case), self.capid_rel(case)
            if spans is None or rel is None:
                return None
            us = L.unique_surfaces(t, spans)
            keep = {sf for sf, _, sp in us if any(s["start"] < e and b < s["end"] for s in sp for b, e in rel)}
            return self.pp_flow(case, spans, lambda sf, ty: sf in keep, rkw)
        return super().run(case, cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--remote", default="oss")
    ap.add_argument("--conds", default="")
    ap.add_argument("--serve", default="")
    ap.add_argument("--ep", default="")
    ap.add_argument("--judges", default="gem")
    ap.add_argument("--max-passes", type=int, default=12)
    a = ap.parse_args()
    base = os.path.join(os.environ["WS"], "runs", "w13") if os.environ.get("WS") else os.path.join(ROOT, "runs", "w13")
    out_dir = os.path.join(base, a.tag, a.remote)
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(os.path.dirname(base), "w11", "cache")  # one shared cache dir: W11 / W12 calls are reused
    os.makedirs(cache, exist_ok=True)
    gen = W.Gen(os.path.join(cache, f"gen.w13_{a.tag}.{a.remote}.jsonl"))
    eps = {}
    for part in filter(None, a.ep.split(";")):
        k, v = part.split("=", 1)
        if k in a.serve.split(","):
            eps[k] = v.split(",")
    items = [c for c in load_items(a.items) if c.get("variant", "main") == "main"]
    conds = [c for c in a.conds.split(",") if c]
    judges = tuple(j for j in a.judges.split(",") if j)
    runner = Runner(gen, a.remote)
    t0 = time.time()
    for ps in range(a.max_passes):
        gen.pending.clear()
        runner.labs, runner.scores, runner.thr, runner.j1 = {}, {}, {}, None
        res = collections.defaultdict(dict)
        for c in conds:
            for case in items:
                r = runner.run(case, c)
                if r is None:
                    continue
                if r.get("na") or c.startswith(("LAB_", "LABFLIP_", "DET_")):
                    res[c][case["case_id"]] = r
                    continue
                if case.get("gold_answer"):
                    r["correct"] = W.check(case["gold_answer"], r["final"])
                else:
                    if r["outbound"] == [case["raw_prompt"]] and not c.startswith("FULL"):
                        alt = gen.ask(a.remote, case["raw_prompt"], temp=1.0, seed=1)  # self-reference rule (W10 v4)
                        if alt is None:
                            continue
                        r["final"], r["meta"]["fair_resample"] = alt, True
                    u = V.judge_pair(gen, case, r["final"], a.remote, judges)
                    if u is None:
                        continue
                    r["util"], r["correct"] = u, u[judges[0]]["official"] == 1
                r["exp"] = W.exposure(case, r["outbound"])
                r["exp_cw"] = K.content_exposure(case, r["outbound"])
                res[c][case["case_id"]] = r
        pend = collections.Counter(r["m"] for r in gen.pending.values())
        servable = sum(v for k, v in pend.items() if k in eps)
        print(f"pass {ps}: done {sum(len(v) for v in res.values())}/{len(conds) * len(items)} pending {dict(pend)} "
              f"{time.time() - t0:.0f}s", flush=True)
        if not servable:
            break
        n = gen.execute(eps)
        print(f"  executed {n} calls {dict(gen.calls)} gen_tok {dict(gen.tok)} {time.time() - t0:.0f}s", flush=True)
    for c, rr in res.items():
        with open(os.path.join(out_dir, f"{c}.jsonl"), "w") as f:
            for cid, r in rr.items():
                f.write(json.dumps({"case_id": cid, "cond": c, **r}, ensure_ascii=False) + "\n")
    missing_ext = sum(len(items) - len(res.get(c, {})) for c in conds
                      if c.split("_")[0] in ("PPS", "PPFM", "PPFN", "PPD", "CAPREL") or c.startswith(("J1@", "CFK")))
    st = {"pending": dict(pend), "missing_ext": missing_ext, "done": {c: len(v) for c, v in res.items()},
          "n_main": len(items), "conds": a.conds, "atk_conds": "", "time": dt.datetime.now().isoformat()}
    json.dump(st, open(os.path.join(out_dir, "status.json"), "w"), indent=1)
    print("STATUS", json.dumps(st["pending"]), flush=True)


if __name__ == "__main__":
    main()

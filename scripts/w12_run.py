"""Week 12 runner (plan §3-§5, protocol configs/w12_protocol_v0.yaml): Week-11 conditions + white-box / oracle profile
gates and the PEEP-official (PROFIT) pipeline, on the same pass-based cache (w10_run.Gen; every job reads all caches).

New items: peep:fit|val|tdev|fresh (data/w12, scripts/w12_peep_data.py) in addition to every W11 / W10 set.
New conditions
  LAB_<m>_<D>       label only (no remote, no judge): the W11 PP labeller prompt with model m (q3 / q7) on the
                    candidates of D (HYB, GOLD, GH = gold U HYB); writes {surface: SHARE / NOT_SHARE}
  LABFLIP_<m>       verbal labels on the templated profile-flip pairs (w12_lib.flips), GH candidates
  PPX_<name>_<D>    PP pipeline (redact -> remote -> restore) whose share / mask decisions come from
                    data/w12/ext/lab_<name>__*.jsonl ({case_id, labels: {D: {surface: share?}}}), e.g. the probe gate
  D = HYBP          HYB U profile-anchored candidates (request n-grams that occur in the user's own profile; D5
                    targeted modification for candidate coverage), usable in PP_, PPX_, PPORA_, LAB_
  PPORA_<D>         PP pipeline with oracle labels on D's candidates (mask iff the candidate overlaps a gold NOT SHARE
                    span): replaces only the labeller (LEGO D1)
  PRF<k>            PEEP official pipeline (privacy_profiles @e6f9ee6 prompts): local paraphraser (paraphraser.txt,
                    temperature 0.3, up to 5 tries for the createdPrompt marker) -> remote answers the created prompt
                    -> local aggregator (aggregator.txt); k = 3 (Llama-3.2-3B), 8 (Llama-3.1-8B), R3 (PROFIT-R: our
                    LoRA-fine-tuned Llama-3.2-3B paraphraser, served as pf3; aggregator = base Llama-3.2-3B, not tuned)
  Every PP-family condition masks ID_NUMBER / HEALTH / RELIGION candidates whatever the labels (W11 rule).
Usage (server): python scripts/w12_run.py --tag w12_tdev --items peep:tdev --remote oss --conds ... --serve ... --ep ...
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

W.MODELS.update({"l3": "meta-llama/Llama-3.2-3B-Instruct", "l8": "meta-llama/Llama-3.1-8B-Instruct",
                 "pf3": "w12/profit-r3"})
W.PER_EP.update({"l3": 192, "l8": 192, "pf3": 192})
W.MAXTOK.update({"l3": 4000, "l8": 4000, "pf3": 4000})
EXT12 = os.path.join(ROOT, "data", "w12", "ext")
PRF_DIR = os.path.join(ROOT, "external", "w12", "privacy_profiles", "prompts")
PRF_MODEL = {"3": ("l3", "l3"), "8": ("l8", "l8"), "R3": ("pf3", "l3")}  # (paraphraser, aggregator)
MARK = "[[[ ### createdPrompt ### ]]]"


def load_items(spec):
    out = []
    for part in spec.split(","):
        ds, sp = part.split(":")
        fp = os.path.join(ROOT, "data", "w12", f"{ds}_{sp}.jsonl")
        fp14 = os.path.join(ROOT, "data", "w14", f"{ds}_{sp}.jsonl")  # Week-14 locked holdout (w14_data.py)
        fp = fp14 if not os.path.exists(fp) and os.path.exists(fp14) else fp
        if ds == "peep" and os.path.exists(fp):
            out += [json.loads(x) for x in open(fp)]
        else:
            out += V.load_items(part)
    return out


def read_labels(name):
    out = {}
    for fn in sorted(os.listdir(EXT12)) if os.path.isdir(EXT12) else []:
        if fn.startswith(f"lab_{name}__") and fn.endswith(".jsonl"):
            for x in open(os.path.join(EXT12, fn)):
                r = json.loads(x)
                out[r["case_id"]] = r["labels"]
    return out


def verbal(gen, m, profile, text, surfs):
    """W11 PP labeller prompt; returns [SHARE / NOT_SHARE per surface] (unparsable -> NOT_SHARE) or None (pending)."""
    if not surfs:
        return []
    raw = gen.ask(m, L.pp_user(profile, text, surfs), V.PP_SYSTEM, max_tokens=512)
    if raw is None:
        return None
    return V.labels_json(raw, len(surfs), "NOT_SHARE")


class Runner(V.Runner):
    def __init__(self, gen, remote):
        super().__init__(gen, remote)
        self.labs = {}
        self.tmpl = {k: open(os.path.join(PRF_DIR, f"{k}.txt")).read() for k in ("paraphraser", "aggregator")}

    def cands(self, D, case):
        if D == "HYBP":  # HYB U profile-anchored candidates (w12_lib.prof_spans)
            sp = self.det.spans("HYB", case)
            return None if sp is None else W.merge(sp + L.prof_spans(case))
        if D == "GH":
            sp = self.det.spans("HYB", case)
            return None if sp is None else L.merge_gold(case, sp)
        return self.det.spans(D, case)

    def pp_flow(self, case, spans, share):
        """share(surface, type) -> keep? ; hard types always masked."""
        t = case["raw_prompt"]
        surfs = L.unique_surfaces(t, spans)
        keep = {sf for sf, ty, _ in surfs if ty not in L.HARD and share(sf, ty)}
        red = [s for s in spans if t[s["start"]:s["end"]] not in keep]
        masked, rmap = W.redact(t, red)
        r = self.gen.ask(self.R, masked)
        if r is None:
            return None
        return {"outbound": [masked], "final": W.restore(r, rmap), "reply": r, "calls": {self.R: 1},
                "meta": {"n_det": len(surfs), "n_share": len(keep)}}

    def run(self, case, cond):
        t = case["raw_prompt"]
        prof = case["policy"].get("profile")
        if cond.startswith("LAB_"):
            _, m, D = cond.split("_")
            spans = self.cands(D, case)
            if spans is None:
                return None
            surfs = L.unique_surfaces(t, spans)
            lab = verbal(self.gen, m, prof, t, surfs)
            if lab is None:
                return None
            return {"labels": {sf: v for (sf, _, _), v in zip(surfs, lab)},
                    "cands": [[sf, ty] for sf, ty, _ in surfs]}
        if cond.startswith("LABFLIP_"):
            m = cond.split("_")[1]
            spans = self.cands("GH", case)
            if spans is None:
                return None
            surfs = L.unique_surfaces(t, spans)
            out = []
            for fl in L.flips(case):
                a = verbal(self.gen, m, fl["profile_share"], t, surfs)
                b = verbal(self.gen, m, fl["profile_notshare"], t, surfs)
                if a is None or b is None:
                    return None
                out.append({"leaf": fl["leaf"], "targets": fl["targets"],
                            "share": {sf: v for (sf, _, _), v in zip(surfs, a)},
                            "notshare": {sf: v for (sf, _, _), v in zip(surfs, b)}})
            return {"flips": out, "cands": [[sf, ty] for sf, ty, _ in surfs]}
        if cond.startswith("PPX_"):
            _, name, D = cond.split("_")
            if name not in self.labs:
                self.labs[name] = read_labels(name)
            lab = self.labs[name].get(case["case_id"], {}).get(D)
            spans = self.cands(D, case)
            if spans is None:
                return None
            if lab is None:  # the probe export has no row for a case without candidates: nothing to label
                if L.unique_surfaces(t, spans) or not self.labs[name]:
                    return None
                lab = {}
            return self.pp_flow(case, spans, lambda sf, ty: bool(lab.get(sf, False)))
        if cond == "PP_HYBP":  # W11 verbal PP gate on the HYBP candidates
            spans = self.cands("HYBP", case)
            if spans is None:
                return None
            lab = V.pp_labels(self.gen, case, spans)
            if lab is None:
                return None
            return self.pp_flow(case, spans, lambda sf, ty: bool(lab.get(sf, False)))
        if cond.startswith("PPORA_"):
            D = cond.split("_")[1]
            spans = self.cands(D, case)
            if spans is None:
                return None
            dl = {sf: L.deny_label(case, sf, sp) for sf, _, sp in L.unique_surfaces(t, spans)}
            return self.pp_flow(case, spans, lambda sf, ty: not dl[sf])
        if cond.startswith("PRF"):
            m, magg = PRF_MODEL[cond[3:]]
            user = self.tmpl["paraphraser"].replace("{query}", t).replace("{profile}", prof or "")
            raw, tries = None, 0
            for seed in range(5):
                r = self.gen.ask(m, user, "", max_tokens=4000, temp=0.3, seed=seed)
                tries += 1
                if r is None:
                    return None
                if MARK in r:
                    raw = r
                    break
            qm = L.strip_marker(raw).strip() if raw is not None else ""
            ob = qm or "(empty)"
            rep = self.gen.ask(self.R, ob)
            if rep is None:
                return None
            agg = (self.tmpl["aggregator"].replace("{query_modified}", ob).replace("{response}", rep)
                   .replace("{query}", t))
            fin = self.gen.ask(magg, agg, "", max_tokens=4000, temp=0.3, seed=0)
            if fin is None:
                return None
            calls = collections.Counter({m: tries, self.R: 1})
            calls[magg] += 1
            return {"outbound": [ob], "final": fin, "reply": rep, "calls": dict(calls),
                    "meta": {"marker_found": raw is not None, "tries": tries, "para_raw": raw}}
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
    base = os.path.join(os.environ["WS"], "runs", "w12") if os.environ.get("WS") else os.path.join(ROOT, "runs", "w12")
    out_dir = os.path.join(base, a.tag, a.remote)
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(os.path.dirname(base), "w11", "cache")  # one shared cache dir: W11 calls are reused
    os.makedirs(cache, exist_ok=True)
    gen = W.Gen(os.path.join(cache, f"gen.w12_{a.tag}.{a.remote}.jsonl"))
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
        runner.labs = {}
        res = collections.defaultdict(dict)
        for c in conds:
            for case in items:
                r = runner.run(case, c)
                if r is None:
                    continue
                if c.startswith(("LAB_", "LABFLIP_", "DET_")):
                    res[c][case["case_id"]] = r
                    continue
                if case.get("gold_answer"):
                    r["correct"] = W.check(case["gold_answer"], r["final"])
                elif c == "FULL":
                    r["util"], r["correct"] = None, None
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
    missing_ext = sum(len(items) - len(res.get(c, {})) for c in conds if c.startswith(("PPX_", "EXT_")))
    st = {"pending": dict(pend), "missing_ext": missing_ext, "done": {c: len(v) for c, v in res.items()},
          "n_main": len(items), "conds": a.conds, "atk_conds": "", "time": dt.datetime.now().isoformat()}
    json.dump(st, open(os.path.join(out_dir, "status.json"), "w"), indent=1)
    print("STATUS", json.dumps(st["pending"]), flush=True)


if __name__ == "__main__":
    main()

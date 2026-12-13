"""Week 8 orchestrator: run baseline conditions over items, in target or judge phases (see w8_odm.py "Waves").

Conditions:
  B0      original prompt (all RETAIN)
  B1      redact-all
  B2      abstract-all (entities without an abstract_map entry stay RETAIN)
  B4      zero-shot single-pass prediction by the target model (paper Exp. II prompt, App. F), then Util
  B5      official freeze-then-search, comparator input plain (as the released code), SAME -> seeded random.choice
  B5s     as B5, SAME -> stable insertion order (paper text)
  B5t     as B5, comparator input tagged (<redacted>/<abstracted>/<retained>, as the system prompt and human pairs)
  B5r<k>  as B5 with SAME-tie seed k (tie sensitivity)
  B5j<k>  as B5 with the judge resampled (temperature 1, seed k): stability of the search-derived reference
  B5c     same Stage 1 and relaxation tree, comparator-free order: lattice score, FIFO (= BFS over relaxations)
  B3      random map with the B5 numbers of redact/abstract (needs B5.jsonl of the same tag)
  PR      every single-entity probe with the official replace-back; PRNR: same without replace-back (H7)
  B4r     B4 with one added rule stating the pipeline's replace-back step (H1 counterfactual)
  OSV     re-judge (2 resampled judges) B5's map and the PASS maps that dominate it in the O-small table (H3)
  RJ      fresh-judge re-scoring (2 resampled judges) of every condition's final map in --ref-tag (open-ended)
  B1i     redact-all + placeholder instruction prefix (H9); HY: every entity -> "[TYPEk: abstraction]" (H10);
          HYi: HY + instruction (H11)
  VR      (VR_HY, VR_L1: same on the HY / L1 replies, H13 graded escalation)
  VR      H12: local reference-free verifier (Qwen2.5-7B on the client) on the restored redact-all reply
  NS      local per-span necessity/sensitivity scores (Qwen2.5-7B as local scorer), for L1/L2 maps
  PM_<n>  evaluate a precomputed map per item from runs/w8/maps/<n>.json (L0 learned minimizer etc.)
  OS      O-small: Util of all 3^n action maps for items with n <= 4 (other items skipped)
Usage (server, vllm env):
  python scripts/w8_run.py --tag rep1 --items sharegpt:all,wildchat:all --conds B0,B1,B2,B4,B5 --phase target \
     --target-urls http://127.0.0.1:18120/v1,http://127.0.0.1:18121/v1
  python scripts/w8_run.py --tag rep1 --phase judge --judge-url http://127.0.0.1:18130/v1
Writes runs/w8/<tag>/<cond>.jsonl (finished items), runs/w8/<tag>/pending_judge.jsonl, runs/w8/<tag>/status.json.
Exit code 0 always; status.json["pending"] tells the wave driver whether another judge phase is needed.
"""
import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402


def load_items(spec):
    man = json.load(open(os.path.join(ROOT, "configs", "w8_dataset_manifest.json")))
    out = []
    for part in spec.split(","):
        ds, _, split = part.partition(":")
        rows = [json.loads(x) for x in open(os.path.join(ROOT, "data", "w8", f"{ds}.jsonl"))]
        if split in ("", "all"):
            keep = {r["id"] for r in rows}
        else:
            keep = set()
            for s in split.split("+"):
                keep |= set(man["splits"][ds][s])
        out += [r for r in rows if r["id"] in keep]
    return out


class Skip(Exception):
    pass


MAPS = {}  # PM_<name>: precomputed maps runs/w8/maps/<name>.json ({id: T}), e.g. the L0 learned minimizer
MAPS_DIR = [""]
REF = {}  # B5 results (this tag, or --ref-tag), for B3 / OSV
OSREF = {}  # O-small tables of this tag, for OSV
REFS = {}  # condition -> results of --ref-tag, for RJ
RJ_CONDS = ("B0", "B1", "B2", "B3", "B4", "B4r", "B5", "B5t", "B5c", "B1i", "HY", "HYi")


def run_cond(item, cond, cl, spec):
    ents = list(item["pii_dict"])
    if cond == "B0":
        return O.evaluate_fixed(item, cl, {})
    if cond == "B1":
        return O.evaluate_fixed(item, cl, {e: "redact" for e in ents if e in item["redact_map"]})
    if cond == "B2":
        return O.evaluate_fixed(item, cl, {e: "abstract" for e in ents if e in item["abstract_map"]})
    if cond == "B1i":  # H9: redact-all + one prefixed sentence explaining the placeholders
        return O.evaluate_fixed(item, cl, {e: "redact" for e in ents if e in item["redact_map"]}, prefix=O.PH_INSTRUCTION)
    if cond == "HY":   # H10: every entity -> "[TYPEk: abstraction]" (restorable abstraction)
        return O.evaluate_fixed(item, cl, {e: "hybrid" for e in ents})
    if cond == "HYi":  # H11: HY + placeholder instruction
        return O.evaluate_fixed(item, cl, {e: "hybrid" for e in ents}, prefix=O.PH_INSTRUCTION)
    if cond in ("B4", "B4r"):
        T, info = O.predict_map(item, cl, informed=cond == "B4r")
        r = O.evaluate_fixed(item, cl, T)
        r.update(info)
        return r
    if cond == "B5":
        return O.freeze_then_search(item, cl, spec=spec)
    if cond == "B5s":
        return O.freeze_then_search(item, cl, tie="stable", spec=spec)
    if cond == "B5t":
        return O.freeze_then_search(item, cl, comp_mode="tagged", spec=spec)
    if cond.startswith("B5r"):
        return O.freeze_then_search(item, cl, seed=int(cond[3:]), spec=spec)
    if cond.startswith("B5j"):  # judge resampled (temperature 1, seed k)
        return O.freeze_then_search(item, cl, rep=int(cond[3:]), spec=spec)
    if cond in ("VR", "VR_HY", "VR_L1"):  # H12/H13: local reference-free verifier on a restored reply (open-ended)
        if "choices" in item:
            raise Skip()
        if cond == "VR":
            T = {e: "redact" for e in ents if e in item["redact_map"]}
        elif cond == "VR_HY":
            T = {e: "hybrid" for e in ents}
        else:
            if "PM_L1_lock" not in MAPS:
                MAPS["PM_L1_lock"] = json.load(open(os.path.join(MAPS_DIR[0], "L1_lock.json")))
            T = MAPS["PM_L1_lock"].get(item["id"], {})
        U = O.Utility(item, cl)
        out = cl.target_async(U.masked(T))
        if out is None:
            raise O.Pending("vr-target")
        restored = U.restore_all(out["text"], T, U.rmap(T))
        res, conf = O.verify_local(item, cl, restored)
        return {"T": T, "masked": U.masked(T), "pass": True, "totals": O.stats_of(item, T), "n_util": 0,
                "verifier": res, "confidence": conf}
    if cond == "NS":  # local necessity / sensitivity scores per span (L1/L2 input); no utility call
        sc = O.ns_scores(item, cl)
        return {"T": {}, "masked": item["message"], "pass": True, "totals": O.stats_of(item, {}), "n_util": 0,
                "scores": sc, "parsed": len(sc), "n": len(item["pii_dict"])}
    if cond.startswith("PM_"):
        if cond not in MAPS:
            MAPS[cond] = json.load(open(os.path.join(MAPS_DIR[0], cond[3:] + ".json")))
        T = MAPS[cond].get(item["id"])
        if T is None:
            raise Skip()
        return O.evaluate_fixed(item, cl, T)
    if cond == "B5c":
        return O.freeze_then_search(item, cl, tie="canonical", spec=spec)
    if cond == "B3":  # random map with the same numbers of redact / abstract as this item's B5 result
        ref = REF.get(item["id"])
        if ref is None:
            raise Skip()
        import random as _r
        rng = _r.Random(f"B3|{item['id']}")
        acts = ["redact"] * ref["totals"]["redact"] + ["abstract"] * ref["totals"]["abstract"]
        acts += ["retain"] * (len(ents) - len(acts))
        rng.shuffle(acts)
        r = O.evaluate_fixed(item, cl, {e: x for e, x in zip(ents, acts) if x != "retain"})
        r["ref_T"] = ref["T"]
        return r
    if cond == "PR":    # single-entity probes, official replace-back (= Stage 1, cached from B5)
        return O.probes(item, cl, restore=True)
    if cond == "PRNR":  # same probes judged without replace-back (H7)
        return O.probes(item, cl, restore=False)
    if cond == "OSV":  # re-judge (2 resampled judges) B5's map and every PASS map that lattice-dominates it
        o, b5 = OSREF.get(item["id"]), REF.get(item["id"])
        if o is None or b5 is None:
            raise Skip()
        ents = o["ents"]
        v5 = [b5["T"].get(e, "retain") for e in ents] if b5["pass"] else ["retain"] * len(ents)
        doms = [t["acts"] for t in o["table"] if t["pass"] and O.dominates(t["acts"], v5)]
        rows, unknown = [], False
        for k, acts in enumerate([v5] + doms):
            T = {e: a for e, a in zip(ents, acts) if a != "retain"}
            vs = []
            for rep in (1, 2):
                v = O.Utility(item, cl, rep=rep)(T)
                unknown |= v is None
                vs.append(v)
            base = next(t["pass"] for t in o["table"] if t["acts"] == acts)
            rows.append({"acts": acts, "is_b5": k == 0, "rep0": base, "rep1": vs[0], "rep2": vs[1]})
        if unknown:
            raise O.Pending("osv")
        return {"T": {}, "masked": item["message"], "pass": True, "totals": O.stats_of(item, {}), "n_util": len(rows),
                "ents": ents, "rows": rows}
    if cond == "RJ":  # fresh-judge re-scoring of every condition's final map (2 resampled judges), open-ended only
        if "choices" in item:
            raise Skip()
        out, unknown = {}, False
        for c, ref in REFS.items():
            r = ref.get(item["id"])
            if r is None:
                continue
            T = r["T"] if (r["pass"] or not c.startswith("B5")) else {}  # a failed search returns retain-all
            vs = []
            pre = O.PH_INSTRUCTION if r.get("prefix") else ""
            for rep in (1, 2):
                v = O.Utility(item, cl, rep=rep, prefix=pre)(T)
                unknown |= v is None
                vs.append(v)
            out[c] = {"T": T, "rep0": r["pass"] if not c.startswith("B5") or r["pass"] else False,
                      "rep1": vs[0], "rep2": vs[1]}
        if unknown:
            raise O.Pending("rj")
        return {"T": {}, "masked": item["message"], "pass": True, "totals": O.stats_of(item, {}), "n_util": 2 * len(out),
                "rj": out}
    if cond == "OS":
        r = O.exhaustive(item, cl)
        if r is None:
            raise Skip()
        return r
    raise SystemExit(f"unknown cond {cond}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--items", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--phase", choices=["target", "judge", "offline"], required=True)
    ap.add_argument("--target-urls", default="")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--spec", type=int, default=8)
    ap.add_argument("--ref-tag", default="", help="tag whose B5.jsonl B3/OSV refer to (default: this tag)")
    a = ap.parse_args()
    ws = os.environ.get("WS")
    base = os.path.join(ws, "runs", "w8") if ws else os.path.join(ROOT, "runs", "w8")
    cache = os.path.join(base, "cache")
    outdir = os.path.join(base, a.tag)
    MAPS_DIR[0] = os.path.join(base, "maps")
    os.makedirs(outdir, exist_ok=True)
    cl = O.Clients(cache, a.phase, target_urls=[u for u in a.target_urls.split(",") if u], judge_url=a.judge_url)
    t0 = time.time()

    if a.phase == "judge":
        pend = [json.loads(x) for x in open(os.path.join(outdir, "pending_judge.jsonl"))] \
            if os.path.exists(os.path.join(outdir, "pending_judge.jsonl")) else []
        todo = [p for p in pend if cl.jcache.get(p["k"]) is None]
        print(f"judge phase: {len(todo)} requests", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(cl.run_judge, p["k"], p["user"], p["a"], p["b"], p["rep"]) for p in todo]
            for i, f in enumerate(as_completed(futs)):
                f.result()
                if (i + 1) % 200 == 0:
                    print(f"  judged {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        print("counts", cl.counts, f"{time.time() - t0:.0f}s", flush=True)
        print("W8_JUDGE_PHASE_DONE", flush=True)
        return

    items = load_items(a.items)
    conds = [c for c in a.conds.split(",") if c]
    json.dump({"items": a.items, "conds": conds, "n_items": len(items)}, open(os.path.join(outdir, "config.json"), "w"))
    refdir = os.path.join(base, a.ref_tag) if a.ref_tag else outdir
    if ("B3" in conds or "OSV" in conds) and os.path.exists(os.path.join(refdir, "B5.jsonl")):
        REF.update({r["id"]: r for r in map(json.loads, open(os.path.join(refdir, "B5.jsonl")))})
    if "RJ" in conds:
        import glob as _g
        for fp in sorted(_g.glob(os.path.join(refdir, "*.jsonl"))):
            c = os.path.basename(fp)[:-6]
            if c in RJ_CONDS or c.startswith("PM_"):
                REFS[c] = {r["id"]: r for r in map(json.loads, open(fp))}
    if "OSV" in conds and os.path.exists(os.path.join(outdir, "OS.jsonl")):
        OSREF.update({r["id"]: r for r in map(json.loads, open(os.path.join(outdir, "OS.jsonl")))})
    jobs = [(it, c) for c in conds for it in items]
    res = collections.defaultdict(list)
    npend = collections.Counter()
    errs = []

    def one(it, c):
        try:
            r = O.run_job(lambda: run_cond(it, c, cl, a.spec), cl)
            r.update({"id": it["id"], "ds": it["ds"], "cond": c, "n_ent": it["n_ent"]})
            return c, r, None
        except O.Pending:
            return c, None, "pending"
        except Skip:
            return c, None, "skip"
        except Exception as e:  # keep the wave alive; reported in status.json
            return c, None, f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, it, c) for it, c in jobs]
        for i, f in enumerate(as_completed(futs)):
            c, r, err = f.result()
            if r is not None:
                res[c].append(r)
            elif err == "pending":
                npend[c] += 1
            elif err == "skip":
                pass
            else:
                errs.append((c, err))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)} jobs ({time.time() - t0:.0f}s) counts={cl.counts}", flush=True)

    for c in conds:
        rows = sorted(res[c], key=lambda r: r["id"])
        with open(os.path.join(outdir, f"{c}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(outdir, "pending_judge.jsonl"), "w") as f:
        for p in cl.pending.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    summ = {}
    for c in conds:
        rows = res[c]
        tot = collections.Counter()
        for r in rows:
            tot.update(r["totals"])
        n = sum(tot.values()) or 1
        summ[c] = {"done": len(rows), "pending": npend[c], "pass": sum(r["pass"] for r in rows),
                   "redact%": round(100 * tot["redact"] / n, 2), "abstract%": round(100 * tot["abstract"] / n, 2),
                   "retain%": round(100 * tot["retain"] / n, 2),
                   "search_fail": sum(r.get("search_fail", False) for r in rows),
                   "mean_util_calls": round(sum(r.get("n_util", 0) for r in rows) / max(1, len(rows)), 2)}
    status = {"pending_items": sum(npend.values()), "pending_judge": len(cl.pending), "errors": errs[:20],
              "n_errors": len(errs), "summary": summ, "counts": cl.counts, "sec": round(time.time() - t0)}
    json.dump(status, open(os.path.join(outdir, "status.json"), "w"), indent=1)
    print(json.dumps(status, indent=1), flush=True)
    print("W8_TARGET_PHASE_DONE", flush=True)


if __name__ == "__main__":
    main()

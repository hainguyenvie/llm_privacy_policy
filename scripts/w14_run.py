"""Week 14 runner (plan/week14_plan.md, protocol configs/w14_protocol_v0.yaml): every W13 condition + the W14 ones, on the
same pass-based cache (runs/w11/cache). Scores / thresholds / tagger spans of new gates: data/w14/ext (then data/w13/ext).
New conditions
  RWR                 A-RWR: the LoRA rewriter (w14/rwr, served as rw3) rewrites raw request + profile (greedy); the
                      generation is the outbound text; local restore by placeholder alignment (w14_lib.align_restore)
  PRFC                A-PRFC: PEEP official pipeline, our corrected-target LoRA paraphraser (w14/prfc, served as pfc)
                      + Qwen2.5-3B base aggregator
  RWRO                A-RWR outbound only (no remote / judge; val offline taxonomy)
  PRFT                A-PRFC target pool (fit only, no remote): 4 local Llama-3.1-8B samples, official paraphraser
                      prompt, temperature 0.7, seeds 0-3
  TAG_<t>@<r>[+<name>@<r2>]_<D>  J2: mask the token-tagger spans of t (data/w14/ext/tag_<t>__<ds>.jsonl, {case_id,
                      spans: {r: [[s, e]]}}) U hard-type D candidates [U the D candidates gate <name> masks at r2]
  GRK<k>_<name>@<r>_<D>  E5 group restore: as PPS, but the first k over-masked SHARE surfaces (oracle 0, masked, not
                      hard type; order sha256(case_id + surface)) are kept; "na" if the case has fewer than 3 such
                      surfaces (k in {1, 2, 3}; the same 3-surface case set for every k; all = PPFM)
  PPFA_ / PPFU_<name>@<r>_<D>  E1 oracle split of PPFM: as PPS, but masked oracle-SHARE candidates are kept only if
                      ALLOW_VERIFIED (overlap / same surface as a gold SHARE span) / only if UNSPECIFIED (no gold overlap)
  RWB_<name>@<r>_<D>  E4 hybrid: A-RWR rewrite, then every D candidate surface that gate <name> masks at r (and every
                      hard-type candidate) still verbatim in the rewrite is masked too (placeholders [TYPE_Gk])
  RWT_<t>@<c>_<D>     as RWB, but the backstop is the token-tagger spans of t at cap c
  suffix ~s1 on RWR / RWB / RWT: second remote decode (temperature 1.0, seed 1)
  PPB_<name>@<r>_<D>  E2 boundary / alias closure: PPS decisions, then every case-insensitive word-bounded occurrence of a
                      masked surface is masked, spans are widened to whole words, and standalone capitalised words (>= 3
                      letters, not stopwords) of masked NAME / ORG / GEO surfaces are masked too
Usage (server): python scripts/w14_run.py --tag t --items peep:tdev --remote oss --conds ... --serve ... --ep ...
"""
import argparse
import collections
import datetime as dt
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_run as R  # noqa: E402
import w13_lib as K13  # noqa: E402
import w13_run as R13  # noqa: E402
import w14_lib as K  # noqa: E402

EXT14 = os.path.join(ROOT, "data", "w14", "ext")
W.MODELS.update({"rw3": "w14/rwr", "pfc": "w14/prfc"})
W.PER_EP.update({"rw3": 192, "pfc": 192})
W.MAXTOK.update({"rw3": 6000, "pfc": 4000})
R.PRF_MODEL.update({"C": ("pfc", "q3")})
WORD = re.compile(r"[A-Za-z][A-Za-z'\-]{2,}")


def wfind(text, sf, ci=True):
    rx = re.compile(r"(?<!\w)" + re.escape(sf) + r"(?!\w)", re.IGNORECASE if ci else 0)
    return [(m.start(), m.end()) for m in rx.finditer(text)]


def read_ext(prefix):
    out = {}
    for d in (EXT14, R13.EXT13):
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if fn.startswith(prefix) and fn.endswith(".jsonl"):
                for x in open(os.path.join(d, fn)):
                    r = json.loads(x)
                    out.setdefault(r["case_id"], r)
    return out


class Runner(R13.Runner):
    def __init__(self, gen, remote):
        super().__init__(gen, remote)
        self.tags = {}

    def score_of(self, name, case, D):
        if name not in self.scores:
            self.scores[name] = read_ext(f"score_{name}__")
            fp = os.path.join(EXT14, f"thr_{name}.json")
            self.thr[name] = json.load(open(fp if os.path.exists(fp) else os.path.join(R13.EXT13, f"thr_{name}.json")))
        r = self.scores[name].get(case["case_id"])
        return None if r is None else r["scores"].get(D)

    def decisions(self, case, name, r, D):
        g = self.gate(case, name, r, D)
        if g is None:
            return None
        spans, us, sc, tau = g
        return spans, us, {sf: sc.get(sf, float("inf")) >= R13.thr_of(tau, ty) for sf, ty, _ in us}

    def backstop(self, case, ob, surfs):
        """Mask, in the rewriter's outbound text, every surface of surfs [(surface, type)] that is still there verbatim
        (case-insensitive, word-bounded); returns (new outbound, extra restore map, n masked)."""
        extra, cnt, n = {}, collections.Counter(), 0
        for sf, ty in sorted(set(surfs), key=lambda x: (-len(x[0]), x[0], x[1])):  # deterministic across processes
            occ = wfind(ob, sf, ci=True)
            if not sf.strip() or not occ:
                continue
            cnt[ty] += 1
            ph = f"[{ty}_G{cnt[ty]}]"
            for b, e in sorted(occ, reverse=True):
                ob = ob[:b] + ph + ob[e:]
            extra[ph] = sf
            n += 1
        return ob, extra, n

    def rewrite(self, case):
        t, prof = case["raw_prompt"], case["policy"].get("profile")
        n_tok = len(t) // 3 + 64
        out = self.gen.ask("rw3", K.rwr_user(prof, t), K.RWR_SYSTEM, max_tokens=min(6000, 2 * n_tok))
        return None if out is None else (out.strip() or "(empty)")

    def run(self, case, cond):
        t = case["raw_prompt"]
        prof = case["policy"].get("profile")
        rkw = None
        if cond.endswith("~s1") and cond.startswith(("RWR", "RWB", "RWT")):
            cond, rkw = cond[:-3], {"temp": 1.0, "seed": 1}
        head = cond.split("_")[0]
        if cond == "RWR":
            ob = self.rewrite(case)
            if ob is None:
                return None
            rmap = K.align_restore(t, ob)
            r = self.gen.ask(self.R, ob, **(rkw or {}))
            if r is None:
                return None
            return {"outbound": [ob], "final": W.restore(r, rmap), "reply": r, "calls": {"rw3": 1, self.R: 1},
                    "meta": {"rmap_n": len(rmap), **K.rewriter_checks(t, ob, rmap)}}
        if head in ("RWB", "RWT"):  # E4 hybrids: A-RWR rewrite + a backstop on what it left verbatim
            ob = self.rewrite(case)
            if ob is None:
                return None
            _, nr, D = cond.split("_", 2)
            name, r = nr.split("@")
            cand = self.cands(D, case)
            if cand is None:
                return None
            surfs = [(t[x["start"]:x["end"]], x["type"]) for x in cand if x["type"] in L.HARD]
            if head == "RWB":  # gate backstop: candidates the gate masks at r
                d = self.decisions(case, name, r, D)
                if d is None:
                    return None
                surfs += [(sf, ty) for sf, ty, _ in d[1] if d[2][sf]]
            else:  # tagger backstop: token-tagger spans of t at cap r
                if name not in self.tags:
                    self.tags[name] = read_ext(f"tag_{name}__")
                row = self.tags[name].get(case["case_id"])
                if row is None:
                    return None
                for b, e in row["spans"].get(r, []):
                    ty = next((x["type"] for x in cand if x["start"] < e and b < x["end"]), "PRIVATE")
                    surfs.append((t[b:e], ty))
            rmap = K.align_restore(t, ob)
            ob2, extra, n = self.backstop(case, ob, surfs)
            rep = self.gen.ask(self.R, ob2, **(rkw or {}))
            if rep is None:
                return None
            return {"outbound": [ob2], "final": W.restore(rep, {**rmap, **extra}), "reply": rep,
                    "calls": {"rw3": 1, self.R: 1}, "meta": {"rmap_n": len(rmap), "n_backstop": n}}
        if cond == "RWRO":  # A-RWR outbound only (val offline taxonomy; no remote, no judge)
            n_tok = len(t) // 3 + 64
            out = self.gen.ask("rw3", K.rwr_user(prof, t), K.RWR_SYSTEM, max_tokens=min(6000, 2 * n_tok))
            if out is None:
                return None
            ob = out.strip() or "(empty)"
            rmap = K.align_restore(t, ob)
            return {"outbound": [ob], "meta": {"rmap_n": len(rmap), **K.rewriter_checks(t, ob, rmap)},
                    "exp": W.exposure(case, [ob]), "exp_cw": K13.content_exposure(case, [ob])}
        if cond == "PRFT":
            user = self.tmpl["paraphraser"].replace("{query}", t).replace("{profile}", prof or "")
            smp = [self.gen.ask("l8", user, "", max_tokens=4000, temp=0.7, seed=s) for s in range(4)]
            if any(x is None for x in smp):
                return None
            return {"samples": smp}
        if head == "TAG":
            body, D = cond[4:].rsplit("_", 1)
            parts = body.split("+")
            tname, r = parts[0].split("@")
            if tname not in self.tags:
                self.tags[tname] = read_ext(f"tag_{tname}__")
            row = self.tags[tname].get(case["case_id"])
            cand = self.cands(D, case)
            if row is None or cand is None:
                return None
            red = []
            for s, e in row["spans"].get(r, []):
                ty = next((x["type"] for x in cand if x["start"] < e and s < x["end"]), "PRIVATE")
                red.append({"start": s, "end": e, "type": ty})
            red += [x for x in cand if x["type"] in L.HARD]
            if len(parts) > 1:
                name, r2 = parts[1].split("@")
                d = self.decisions(case, name, r2, D)
                if d is None:
                    return None
                for sf, ty, sp in d[1]:
                    if d[2][sf]:
                        red += sp
            out = self.mask_flow(case, red) if red else self.mask_flow(case, [])
            if out is not None:
                out["meta"]["n_tag_spans"] = len(row["spans"].get(r, []))
            return out
        if head in ("PPFA", "PPFU"):  # E1 oracle split of PPFM: restore only ALLOW_VERIFIED / only UNSPECIFIED masks
            _, nr, D = cond.split("_", 2)
            name, r = nr.split("@")
            d = self.decisions(case, name, r, D)
            if d is None:
                return None
            spans, us, mask = d
            mask = dict(mask)
            n_rest = 0
            for sf, ty, sp in us:
                if not mask[sf] or ty in L.HARD or L.deny_label(case, sf, sp):
                    continue
                verified = any(not g["hard_deny"] and (g["surface"].lower() == sf.lower() or any(
                    x["start"] < g["end"] and g["start"] < x["end"] for x in sp)) for g in case["gold_spans"])
                if verified == (head == "PPFA"):
                    mask[sf] = False
                    n_rest += 1
            out = self.pp_flow(case, spans, lambda sf, ty: not mask[sf])
            if out is not None:
                out["meta"]["n_restored"] = n_rest
            return out
        if head.startswith("GRK") and head[3:].isdigit():
            k = int(head[3:])
            _, nr, D = cond.split("_", 2)
            name, r = nr.split("@")
            d = self.decisions(case, name, r, D)
            if d is None:
                return None
            spans, us, mask = d
            om = sorted((sf for sf, ty, sp in us if mask[sf] and not L.deny_label(case, sf, sp) and ty not in L.HARD),
                        key=lambda sf: K13.h(case["case_id"] + sf))
            if len(om) < 3:
                return {"na": True}
            mask = dict(mask)
            for sf in om[:k]:
                mask[sf] = False
            out = self.pp_flow(case, spans, lambda sf, ty: not mask[sf])
            if out is not None:
                out["meta"]["restored"] = om[:k]
            return out
        if head == "PPB":
            _, nr, D = cond.split("_", 2)
            name, r = nr.split("@")
            d = self.decisions(case, name, r, D)
            if d is None:
                return None
            spans, us, mask = d
            red = []
            for sf, ty, sp in us:
                if not (mask[sf] or ty in L.HARD):
                    continue
                for s in sp:  # the candidate's own spans, widened to whole words
                    b, e = s["start"], s["end"]
                    while b > 0 and t[b - 1].isalnum():
                        b -= 1
                    while e < len(t) and t[e].isalnum():
                        e += 1
                    red.append({"start": b, "end": e, "type": ty})
                for b, e in wfind(t, sf, ci=True):  # every other-case, word-bounded occurrence
                    red.append({"start": b, "end": e, "type": ty})
                if ty in ("NAME", "ORG", "GEO"):  # standalone capitalised parts (alias closure)
                    for w in WORD.findall(sf):
                        if w[0].isupper() and w.lower() not in L.STOP:
                            for b, e in wfind(t, w, ci=False):
                                red.append({"start": b, "end": e, "type": ty})
            return self.mask_flow(case, red)
        return super().run(case, cond)


LABEL_LIKE = ("LAB_", "LABFLIP_", "DET_", "PRFT", "RWRO")
EXT_HEADS = ("PPS", "PPFM", "PPFN", "PPD", "CAPREL", "PPB", "TAG", "PPFA", "PPFU", "RWB", "RWT")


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
    base = os.path.join(os.environ["WS"], "runs", "w14") if os.environ.get("WS") else os.path.join(ROOT, "runs", "w14")
    out_dir = os.path.join(base, a.tag, a.remote)
    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(os.path.dirname(base), "w11", "cache")
    os.makedirs(cache, exist_ok=True)
    gen = W.Gen(os.path.join(cache, f"gen.w14_{a.tag}.{a.remote}.jsonl"))
    eps = {}
    for part in filter(None, a.ep.split(";")):
        k, v = part.split("=", 1)
        if k in a.serve.split(","):
            eps[k] = v.split(",")
    items = [c for c in R13.load_items(a.items) if c.get("variant", "main") == "main"]
    conds = [c for c in a.conds.split(",") if c]
    judges = tuple(j for j in a.judges.split(",") if j)
    runner = Runner(gen, a.remote)
    t0 = time.time()
    for ps in range(a.max_passes):
        gen.pending.clear()
        runner.labs, runner.scores, runner.thr, runner.j1, runner.tags = {}, {}, {}, None, {}
        res = collections.defaultdict(dict)
        for c in conds:
            for case in items:
                r = runner.run(case, c)
                if r is None:
                    continue
                if r.get("na") or c.startswith(LABEL_LIKE):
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
                r["exp_cw"] = K13.content_exposure(case, r["outbound"])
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
                      if c.split("_")[0] in EXT_HEADS or c.startswith(("J1@", "CFK", "GRK")))
    st = {"pending": dict(pend), "missing_ext": missing_ext, "done": {c: len(v) for c, v in res.items()},
          "n_main": len(items), "conds": a.conds, "atk_conds": "", "time": dt.datetime.now().isoformat()}
    json.dump(st, open(os.path.join(out_dir, "status.json"), "w"), indent=1)
    print("STATUS", json.dumps(st["pending"]), flush=True)


if __name__ == "__main__":
    main()

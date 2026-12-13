"""Week 14 offline reads (no remote, no judge; protocol configs/w14_protocol_v0.yaml stage E cheapest falsifications and
the A-RWR val taxonomy). Outbound texts are rebuilt with the runner's own flows (remote call stubbed), so they are
exactly what the E2E conditions would send.
  e2      PPS vs PPB (boundary / alias closure) for the SFT gate at r in {0.90, 0.95}: direct / content-word exposure,
          SHARE false-mask, masked characters (tdev; val via the B1 SFT scores)
  e1      composition of SFT@0.95 masks on tdev / val: DENY / ALLOW_VERIFIED / UNSPECIFIED / HARD; how much of the
          false masking an authorization-verified rescue could reach
  e6      val: SFT + frozen mlpls score ensemble (z-scored mean) vs SFT alone (B1 file)
  typ     E-control: per-type L0f thresholds for SFT on val -> data/w14/ext/thr_sfttyp.json (+ score copies)
  rwr     A-RWR outbound on val (RWRO rows) vs SFT@{0.90,0.95,0.98} rebuilt on val: exposure, false-mask, copy / malformed
Output: runs/w14/offline/<cmd>.json   Usage (server, envs/vllm): python scripts/w14_offline.py e2|e1|e6|rwr
"""
import argparse
import collections
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_mech as M  # noqa: E402
import w12_lib as L  # noqa: E402
import w13_lib as K13  # noqa: E402
import w13_readout as RO  # noqa: E402
import w13_run as R13  # noqa: E402
import w14_run as R  # noqa: E402

WS = os.environ.get("WS", ROOT)
OUT = os.path.join(WS, "runs", "w14", "offline")


def runner():
    run = R.Runner(W.Gen(os.path.join(WS, "runs", "w11", "cache", "gen.w14_offline_readonly.none.jsonl")), "oss")
    orig = run.gen.ask
    run.gen.ask = lambda m, *a, **k: "stub reply" if m == "oss" else orig(m, *a, **k)
    return run


def val_scores():
    """SFT head scores on val HYBP from the B1 file -> data/w14/ext/score_sftv__peep_val.jsonl (+ thr copy)."""
    d = torch.load(os.path.join(WS, "runs", "w14", "mech", "b1_val.pt"), weights_only=False)
    os.makedirs(R.EXT14, exist_ok=True)
    rows = collections.defaultdict(dict)
    for m, s in zip(d["meta"], d["sft"]["head"]):
        rows[m["case_id"]] = {sf: round(float(v), 4) for (sf, _), v in zip(m["surfs"], s)}
    with open(os.path.join(R.EXT14, "score_sftv__peep_val.jsonl"), "w") as f:
        for cid, sc in rows.items():
            f.write(json.dumps({"case_id": cid, "scores": {"HYBP": sc}}, ensure_ascii=False) + "\n")
    thr = json.load(open(os.path.join(R13.EXT13, "thr_sft.json")))
    json.dump(thr, open(os.path.join(R.EXT14, "thr_sftv.json"), "w"), indent=1)
    return d


def metrics(case, ob):
    e = W.exposure(case, [ob])
    cw = K13.content_exposure(case, [ob])
    t = case["raw_prompt"]
    sh = {s["surface"] for s in case["gold_spans"] if not s["hard_deny"] and s["type"] not in L.HARD}
    sh_lost = sum(1 for sf in sh if not R.wfind(ob, sf, ci=True))
    return {"exp_any": int(e["exp_hard"] > 0), "ns_spans": e["n_hard"], "ns_exposed": e["exp_hard"],
            "cw_any": int(cw["exp"] > 0), "sh": len(sh), "sh_lost": sh_lost,
            "masked_chars": max(0, len(t) - len(R.K.PH.sub("", ob)))}


def agg(rows):
    n = len(rows)
    if not n:
        return {}
    return {"n": n, "exp_case_any": round(100 * sum(r["exp_any"] for r in rows) / n, 1),
            "exp_span_micro": round(100 * sum(r["ns_exposed"] for r in rows) / max(1, sum(r["ns_spans"] for r in rows)), 1),
            "cw_case_any": round(100 * sum(r["cw_any"] for r in rows) / n, 1),
            "share_false_mask": round(100 * sum(r["sh_lost"] for r in rows) / max(1, sum(r["sh"] for r in rows)), 1),
            "masked_chars_mean": round(sum(r["masked_chars"] for r in rows) / n, 1)}


def rebuild(run, items, conds):
    out = collections.defaultdict(list)
    per = collections.defaultdict(dict)
    for c in conds:
        for case in items:
            r = run.run(case, c)
            if r is None or r.get("na"):
                continue
            m = metrics(case, r["outbound"][0])
            out[c].append(m)
            per[c][case["case_id"]] = m
    return {c: agg(v) for c, v in out.items()}, per


def cmd_e2(a):
    run = runner()
    rep = {}
    t_items = R13.load_items("peep:tdev")
    rep["tdev"], _ = rebuild(run, t_items, [f"{h}_sft@{r}_HYBP" for r in ("0.90", "0.95") for h in ("PPS", "PPB")])
    val_scores()
    v_items = R13.load_items("peep:val")
    rep["val"], _ = rebuild(run, v_items, [f"{h}_sftv@{r}_HYBP" for r in ("0.90", "0.95") for h in ("PPS", "PPB")])
    return rep


def cmd_e1(a):
    run = runner()
    rep = {}
    val_scores()
    for spec, name in (("peep:tdev", "sft"), ("peep:val", "sftv")):
        c = collections.Counter()
        for case in R13.load_items(spec):
            d = run.decisions(case, name, "0.95", "HYBP")
            if d is None:
                c["missing"] += 1
                continue
            _, us, mask = d
            for sf, ty, sp in us:
                ov = [g for g in case["gold_spans"] for s in sp if s["start"] < g["end"] and g["start"] < s["end"]]
                same = [g for g in case["gold_spans"] if g["surface"].lower() == sf.lower()]
                cls = ("HARD" if ty in L.HARD else "DENY_VERIFIED" if any(g["hard_deny"] for g in ov + same) else
                       "ALLOW_VERIFIED" if ov or same else "UNSPECIFIED")
                c[f"{cls}|{'MASK' if (mask[sf] or ty in L.HARD) else 'KEEP'}"] += 1
        fm = {k.split("|")[0]: v for k, v in c.items() if k.endswith("|MASK") and not k.startswith(("DENY", "HARD"))}
        rep[spec] = {"counts": dict(c), "false_masks_by_class": fm,
                     "allow_verified_share_of_false_masks": round(fm.get("ALLOW_VERIFIED", 0) / max(1, sum(fm.values())),
                                                                  4)}
    return rep


def cmd_e6(a):
    d = torch.load(os.path.join(WS, "runs", "w14", "mech", "b1_val.pt"), weights_only=False)
    y = [v for m in d["meta"] for v in m["deny"]]
    s = torch.cat(d["sft"]["head"]).float()
    ml = torch.cat(d["mlpls"]).float()
    z = lambda x: (x - x.mean()) / x.std()  # noqa: E731
    rep = {"sft": RO.summary(s.tolist(), y), "mlpls": RO.summary(ml.tolist(), y)}
    for w in (0.25, 0.5):
        rep[f"ens_w{w}"] = RO.summary((z(s) * (1 - w) + z(ml) * w).tolist(), y)
    return rep


def cmd_rwr(a):
    run = runner()
    val_scores()
    items = R13.load_items("peep:val")
    rep, per = rebuild(run, items, [f"PPS_sftv@{r}_HYBP" for r in ("0.90", "0.95", "0.98")])
    fp = os.path.join(WS, "runs", "w14", "v_a", "oss", "RWRO.jsonl")
    rows = [json.loads(x) for x in open(fp)]
    byid = {c["case_id"]: c for c in items}
    rw = []
    flags = collections.Counter()
    for r in rows:
        rw.append(metrics(byid[r["case_id"]], r["outbound"][0]))
        for k in ("raw_copy", "malformed", "empty"):
            flags[k] += bool(r["meta"][k])
    rep["RWR"] = agg(rw)
    rep["RWR_flags_pct"] = {k: round(100 * v / len(rows), 1) for k, v in flags.items()}
    ids = [r["case_id"] for r in rows]
    for c in list(per):  # paired case sets
        both = [k for k in ids if k in per[c]]
        rep[f"paired_n {c}"] = len(both)
    return rep


def cmd_typ(a):
    """E-control: per-type (L0f Lagrangian) thresholds for the SFT gate, fitted on val HYBP (in-sample, as W13 typf)."""
    import shutil
    d = val_scores()
    y = [v for m in d["meta"] for v in m["deny"]]
    types = [ty for m in d["meta"] for _, ty in m["surfs"]]
    s = torch.cat(d["sft"]["head"]).float().tolist()
    thr, rep = {}, {}
    for r in RO.RS:
        th = RO.type_thresholds(s, y, types, r, "f")
        dec = RO.apply_type_thr(s, types, th)
        P = sum(1 for t in y if t > 0.5)
        tp = sum(1 for dd, t in zip(dec, y) if dd and t > 0.5)
        fp = sum(1 for dd, t in zip(dec, y) if dd and t < 0.5)
        thr[r] = th
        rep[r] = {"recall": round(tp / P, 4), "false_mask": round(fp / (len(y) - P), 4),
                  "global_false_mask": RO.fm_at(s, y, float(r)), "thr": {g: round(v, 3) for g, v in th.items()}}
    thr["t0"] = 0.0
    json.dump(thr, open(os.path.join(R.EXT14, "thr_sfttyp.json"), "w"), indent=1)
    for fn in os.listdir(R13.EXT13):
        if fn.startswith("score_sft__"):
            shutil.copy(os.path.join(R13.EXT13, fn), os.path.join(R.EXT14, fn.replace("score_sft__", "score_sfttyp__")))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["e2", "e1", "e6", "rwr", "typ"])
    a = ap.parse_args()
    rep = {"e2": cmd_e2, "e1": cmd_e1, "e6": cmd_e6, "rwr": cmd_rwr, "typ": cmd_typ}[a.cmd](a)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, f"{a.cmd}.json"), "w"), indent=1)
    print(a.cmd.upper(), json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()

"""Week 9 orchestrator (plan/week9_plan.md E0-E2): baseline ladder N0-N7, root-cause counterfactuals, evidence ladder,
on the Week 8 items and caches. Same wave scheme as Week 8: target phase (remote 7B + local models), then judge
phases J1 (gpt-oss-120b) and J2 (Gemma-4-31B), replayed until nothing is pending.

Conditions (open-ended items unless stated; every record has the outbound messages, the exposed entities, the final
answer, J1 rep1/rep2 and J2 rep0 verdicts):
  N0      full prompt -> remote (final = F(x), so J(x, F(x), F(x)) is also the self-consistency check)
  N0s1/N0s2  fair ceiling: full prompt -> remote sampled at temperature 1 (N0's final IS the reference)
  N1l3/N1l1  full prompt -> LOCAL 3B / 1.5B only (no outbound). Closed-ended items too (MC accuracy).
  N2      redact-all -> remote -> official restore (Week 8 B1)
  N3      abstract-all (B2);  N3h: "[TYPEk: abstraction]" hybrid (Week 8 HY)
  N2p     placebo / noise floor: the identical N2 final re-judged with fresh draws (J1 reps 3/4, J2 rep 1)
  N2fr    C3 counterfactual: same remote reply as N2, deterministic fuzzy restore of altered placeholders
  N2s1/N2s2  C2/variance counterfactual: same N2 prompt, remote sampled at temperature 1 (seeds 1, 2)
  N2la3/N2la7  N2 + local aggregator (3B / 7B rewrites the restored draft with the raw request; no extra outbound)
  N7l3/N7l7  PAPILLON adapter: local prompt creator -> remote -> local aggregator (3B / 7B local)
  DEtl3/DEtl7  placebo for DE: notes that only restate the task requirements (no fact about the placeholders)
  DEl3/DEl7  a2 derived evidence: redact-all + local non-identifying notes (scrubbed of raw surfaces) -> remote
  H12l7/H12l3  verify-then-escalate (Week 8 H12) with a 7B / 3B local verifier; escalation sends x
  VCl3/VCl7  L-C verifier calibration scores on the N2 final: P(PASS) from first-token logprobs of a one-word verdict,
          and the PASS share of 5 verdicts sampled at temperature 1
  SEL3/SELd3  H-W9-6: local 3B picks (pairwise, both orders; remote only if both orders prefer it) between its own
          full-prompt answer and the remote redact-all (SELd3: redact-all + 3B derived evidence) answer; zero exposure
  SELp3/SELp7  soft pairwise selection (3B / 7B selector; the local answer is always the 3B's): P(local better) from
          first-token logprobs of a one-letter verdict, averaged over both orders; pick local iff >= 0.5
  SR / SEl3 / SE2l3  H-W9-8 (protocol v4): SR = identity types redacted, content types retained; SEl3 = redact-all,
          3B verifier FAIL -> SR; SE2l3 = as SEl3, then FAIL again -> full prompt (fresh sample, fair)
  MG3     local 3B merges its own draft with the remote redact-all draft;  VLOC3: local-first cascade (3B verifies its
          own answer; PASS -> answer locally, nothing sent; else send redact-all)
  R1      C1 counterfactual on items whose N2 is not robust-PASS under J1 (Week 8 RJ): redact-all except ONE entity
          retained, for every entity (single-span raw reveal)
          closed-ended items (H-W9-7): R1 = reveal one entity, A1 = abstract one entity (rest redacted), on items whose
          redact-all answer is wrong; B1pp1/B1pp2 = placebo, a semantically null prefix on the redact-all prompt
  ANN     root-cause annotation of the same items by J1 and J2 (taxonomy C1-C4/C6), for agreement with interventions
  ATK     attacker (J1) guesses hidden values from the outbound transcript of conditions in --atk-conds (same tag)
Usage (server): python scripts/w9_run.py --tag e0 --items sharegpt:all,wildchat:all --conds N0,N2 --phase target \
   --ep "Qwen/Qwen2.5-7B-Instruct=http://127.0.0.1:18120/v1,http://127.0.0.1:18121/v1;Qwen/Qwen2.5-3B-Instruct=..."
                python scripts/w9_run.py --tag e0 --phase judge --which j1 --judge-url http://127.0.0.1:18130/v1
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
import w9_lib as L  # noqa: E402
from w8_run import load_items as load_items_w8, Skip  # noqa: E402


def load_items(spec):
    """Week 8 datasets via the Week 8 manifest; "pupa:<split>" via data/w9/pupa.jsonl + configs/w9_dataset_manifest.json."""
    out, w8 = [], []
    for part in [p for p in spec.split(",") if p]:
        ds, _, split = part.partition(":")
        if ds not in ("pupa", "medpcd"):
            w8.append(part)
            continue
        rows = [json.loads(x) for x in open(os.path.join(ROOT, "data", "w9", f"{ds}.jsonl"))]
        man = json.load(open(os.path.join(ROOT, "configs", "w9_dataset_manifest.json")))[ds]["splits"]
        keep = {r["id"] for r in rows} if split in ("", "all") else {i for s in split.split("+") for i in man[s]}
        out += [r for r in rows if r["id"] in keep]
    return (load_items_w8(",".join(w8)) if w8 else []) + out

RJ = {}     # Week 8 fresh-judge results (B1 robust PASS) -> R1 / ANN sample
TAGRES = {}  # cond -> {id: record} of this tag (ATK)
CTX = {}


PP = ["Please answer the following question.\n\n", "Question:\n"]


class Acc:
    """Collect async values; raise Pending once at the end so every request of a job is scheduled together."""

    def __init__(self):
        self.miss = False

    def __call__(self, v):
        if v is None or v == "PENDING":
            self.miss = True
        return v

    def done(self):
        if self.miss:
            raise O.Pending("w9")


def verdict(v):
    """judge() returns 'PASS' | 'FAIL' | 'ERROR' | None (pending) -> True / False / None."""
    return None if v is None else v == "PASS"


def evaluate(cl, j2, item, y, final, acc):
    return {"j1": [verdict(acc(cl.judge(item["message"], y, final, 1))), verdict(acc(cl.judge(item["message"], y, final, 2)))],
            "j2": verdict(acc(j2.judge(item["message"], y, final, 0)))}


def redact_all(item):
    return {e: "redact" for e in item["pii_dict"] if e in item["redact_map"]}


def remote_final(cl, item, T, acc, temp=0.0, seed=0, extra=""):
    U = O.Utility(item, cl)
    rm = U.rmap(T)
    m = U.masked(T) + extra
    if temp == 0:
        out = acc(cl.target_async(m))
    else:
        out = acc(cl.chat_async(L.REMOTE, "", m, temp=temp, seed=seed))
    if out is None:
        return m, None, None, rm
    return m, out["text"], U.restore_all(out["text"], T, rm), rm


def n2_robust(cl, item, y, T, acc):
    """J1 robust verdict of the redact-all final (rep1 AND rep2; identical keys to Week 8 RJ B1). Raises Pending until
    known, so R1 / ANN only run on the items whose redact-all reply is not robust-PASS."""
    m, raw, final, rm = remote_final(cl, item, T, acc)
    acc.done()
    v = [acc(cl.judge(item["message"], y, final, 1)), acc(cl.judge(item["message"], y, final, 2))]
    acc.done()
    return v[0] == "PASS" and v[1] == "PASS"


def rec(item, outbound, final, ev, **kw):
    ex = L.exposed_entities(item, outbound)
    r = {"out": outbound, "exposed": ex, "n_exposed": len(ex), "final": (final or "")[:8000]}
    r.update(ev)
    r.update(kw)
    return r


def run_cond(item, cond, cl, j2):
    closed = "choices" in item
    acc = Acc()
    x = item["message"]
    if closed:
        if cond == "SR":
            U = O.Utility(item, cl)
            o = acc(cl.target_async(U.masked(L.sr_map(item)) + item["mc_suffix"]))
            acc.done()
            ok = O.parse_choice(o["text"]) == item["correct"]
            T = L.sr_map(item)
            return {"out": [U.masked(T)], "exposed": L.exposed_entities(item, [U.masked(T)]),
                    "n_exposed": len(L.exposed_entities(item, [U.masked(T)])), "final": "", "j1": [ok, ok], "j2": ok}
        if cond in ("R1", "A1", "B1pp1", "B1pp2"):  # H-W9-7 objective-task necessity (exact checker, greedy target)
            U = O.Utility(item, cl)
            base = redact_all(item)
            b1 = acc(cl.target_async(U.masked(base) + item["mc_suffix"]))
            acc.done()
            if O.parse_choice(b1["text"]) == item["correct"]:
                raise Skip()
            if cond.startswith("B1pp"):  # placebo: semantically null perturbation of the redact-all prompt
                pre = PP[int(cond[-1]) - 1]
                o = acc(cl.target_async(pre + U.masked(base) + item["mc_suffix"]))
                acc.done()
                ok = O.parse_choice(o["text"]) == item["correct"]
                return {"out": [], "exposed": [], "n_exposed": 0, "final": "", "j1": [ok, ok], "j2": ok}
            outs = []
            for e in item["pii_dict"]:
                T = {k: a for k, a in base.items() if k != e}
                if cond == "A1":
                    if e not in item["abstract_map"]:
                        continue
                    T[e] = "abstract"
                outs.append((e, acc(cl.target_async(U.masked(T) + item["mc_suffix"]))))
            acc.done()
            rows = [{"e": e, "type": item["pii_dict"][e], "j1": [ok, ok], "j2": ok}
                    for e, o in outs for ok in [O.parse_choice(o["text"]) == item["correct"]]]
            return {"out": [], "exposed": [], "n_exposed": 0, "final": "", "j1": [None, None], "j2": None, "rows": rows}
        if cond in ("N1l3", "N1l1"):
            out = acc(cl.chat_async(L.LOCAL[cond[2:]], "", x + item["mc_suffix"]))
            acc.done()
            ok = O.parse_choice(out["text"]) == item["correct"]
            return {"out": [], "exposed": [], "n_exposed": 0, "final": out["text"][:2000], "j1": [ok, ok], "j2": ok}
        raise Skip()
    U = O.Utility(item, cl)
    y = acc(U.original_response())
    if cond == "N0":
        acc.done()
        ev = evaluate(cl, j2, item, y, y, acc)
        acc.done()
        return rec(item, [x], y, ev)
    if cond in ("N0s1", "N0s2"):  # fair ceiling: the full prompt resampled (temperature 1), not the reference itself
        out = acc(cl.chat_async(L.REMOTE, "", x, temp=1.0, seed=int(cond[-1])))
        acc.done()
        ev = evaluate(cl, j2, item, y, out["text"], acc)
        acc.done()
        return rec(item, [x], out["text"], ev)
    if cond in ("N1l3", "N1l1"):
        out = acc(cl.chat_async(L.LOCAL[cond[2:]], "", x))
        acc.done()
        ev = evaluate(cl, j2, item, y, out["text"], acc)
        acc.done()
        return rec(item, [], out["text"], ev)
    if cond in ("N2", "N3", "N3h", "N2fr", "N2s1", "N2s2", "N2la3", "N2la7", "H12l7", "H12l3"):
        if cond == "N3":
            T = {e: "abstract" for e in item["pii_dict"] if e in item["abstract_map"]}
        elif cond == "N3h":
            T = {e: "hybrid" for e in item["pii_dict"]}
        else:
            T = redact_all(item)
        temp, seed = (1.0, int(cond[-1])) if cond in ("N2s1", "N2s2") else (0.0, 0)
        m, raw, final, rm = remote_final(cl, item, T, acc, temp, seed)
        acc.done()
        extra = {}
        if cond == "N2fr":
            final = U.restore_all(L.fuzzy_restore(raw, rm), T, rm)
            extra["changed"] = final != U.restore_all(raw, T, rm)
        if cond in ("N2la3", "N2la7"):
            v = acc(cl.chat_async(L.LOCAL["l" + cond[-1]], L.LA_SYSTEM, f"<request>{x}</request>\n<draft>{final}</draft>"))
            acc.done()
            final = v["text"]
        outbound = [m]
        if cond in ("H12l7", "H12l3"):
            if cond == "H12l7":
                vres, _ = O.verify_local(item, cl, final)
            else:
                vres = acc(L.verify(cl, L.LOCAL["l3"], item, final))
                acc.done()
            extra["verifier"] = vres
            if vres != "PASS":
                final, outbound = y, [m, x]
        ev = evaluate(cl, j2, item, y, final, acc)
        acc.done()
        return rec(item, outbound, final, ev, raw=(raw or "")[:8000], **extra)
    if cond == "N2p":  # placebo: the IDENTICAL N2 final re-judged with fresh draws (J1 reps 3/4, J2 rep 1)
        T = redact_all(item)
        m, raw, final, rm = remote_final(cl, item, T, acc)
        acc.done()
        ev = {"j1": [verdict(acc(cl.judge(x, y, final, 3))), verdict(acc(cl.judge(x, y, final, 4)))],
              "j2": verdict(acc(j2.judge(x, y, final, 1)))}
        acc.done()
        return rec(item, [m], final, ev)
    if cond in ("SEL3", "SELd3", "MG3", "VLOC3"):  # H-W9-6 zero-exposure routing between local and remote answers
        lm = L.LOCAL["l3"]
        loc = acc(cl.chat_async(lm, "", x))
        T = redact_all(item)
        if cond == "SELd3":
            m0 = U.masked(T)
            v = acc(cl.chat_async(lm, L.DE_SYSTEM, f"<request>{x}</request>\n<protected>{m0}</protected>", max_tokens=512))
            acc.done()
            notes = v["text"].strip()
            extra = "" if (notes.upper().startswith("NONE") or not notes) else \
                "\n\nContext notes (private details are replaced by placeholders):\n" + L.scrub(item, notes)
            m, raw, rfinal, rm = remote_final(cl, item, T, acc, extra=extra)
        else:
            m, raw, rfinal, rm = remote_final(cl, item, T, acc)
        acc.done()
        lfinal = loc["text"]
        info = {}
        if cond in ("SEL3", "SELd3"):
            ab = acc(cl.chat_async(lm, L.SEL_SYSTEM, L.sel_user(item, lfinal, rfinal), max_tokens=64))
            ba = acc(cl.chat_async(lm, L.SEL_SYSTEM, L.sel_user(item, rfinal, lfinal), max_tokens=64))
            acc.done()
            c1, c2 = L.parse_better(ab["text"]), L.parse_better(ba["text"])
            pick_remote = c1 == "B" and c2 == "A"  # both orders prefer the remote answer
            final = rfinal if pick_remote else lfinal
            info = {"order_ab": c1, "order_ba": c2, "pick": "remote" if pick_remote else "local"}
        elif cond == "MG3":
            v = acc(cl.chat_async(lm, L.MG_SYSTEM, f"<request>{x}</request>\n<your_draft>{lfinal}</your_draft>\n"
                                                   f"<cloud_draft>{rfinal}</cloud_draft>"))
            acc.done()
            final = v["text"]
        else:  # VLOC3: verify the local answer; on PASS answer locally (nothing sent), else send redact-all
            vres = acc(L.verify(cl, lm, item, lfinal))
            acc.done()
            final = lfinal if vres == "PASS" else rfinal
            info = {"verifier_local": vres, "sent": vres != "PASS"}
            if vres == "PASS":
                m = None
        ev = evaluate(cl, j2, item, y, final, acc)
        acc.done()
        return rec(item, [m] if m else [], final, ev, **info)
    if cond in ("SR", "SEl3", "SE2l3"):  # H-W9-8 selective escalation by a-priori type split
        lm = L.LOCAL["l3"]
        Tr, Ts = redact_all(item), L.sr_map(item)
        m1, raw1, f1, _ = remote_final(cl, item, Tr, acc)
        m2, raw2, f2, _ = remote_final(cl, item, Ts, acc)
        acc.done()
        if cond == "SR":
            ev = evaluate(cl, j2, item, y, f2, acc)
            acc.done()
            return rec(item, [m2], f2, ev)
        v1 = acc(L.verify(cl, lm, item, f1))
        acc.done()
        outbound, final, stage = [m1], f1, 0
        if v1 != "PASS":
            outbound, final, stage = [m1, m2], f2, 1
            if cond == "SE2l3":
                v2 = acc(L.verify(cl, lm, item, f2))
                acc.done()
                if v2 != "PASS":
                    full = acc(cl.chat_async(L.REMOTE, "", x, temp=1.0, seed=1))  # fresh sample (fair), = N0s1
                    acc.done()
                    outbound, final, stage = [m1, m2, x], full["text"], 2
        ev = evaluate(cl, j2, item, y, final, acc)
        acc.done()
        return rec(item, outbound, final, ev, stage=stage)
    if cond in ("SELp3", "SELp7", "SELpS3"):  # soft pairwise selection: P(local better), both orders (logprobs)
        sm = L.LOCAL["l" + cond[-1]]
        loc = acc(cl.chat_async(L.LOCAL["l3"], "", x))
        T = L.sr_map(item) if cond == "SELpS3" else redact_all(item)
        m, raw, rfinal, rm = remote_final(cl, item, T, acc)
        acc.done()
        lfinal = loc["text"]
        pa = acc(L.p_first_lp(cl, sm, L.SEL1W_SYSTEM, L.sel_user(item, lfinal, rfinal)))
        pb = acc(L.p_first_lp(cl, sm, L.SEL1W_SYSTEM, L.sel_user(item, rfinal, lfinal)))
        acc.done()
        p_local = (pa + (1 - pb)) / 2
        final = lfinal if p_local >= 0.5 else rfinal
        ev = evaluate(cl, j2, item, y, final, acc)
        acc.done()
        # the remote prompt is always sent (both answers exist before the choice)
        return rec(item, [m], final, ev, p_local=p_local, p_ab=pa, p_ba=pb, pick="local" if p_local >= 0.5 else "remote")
    if cond in ("VCl3", "VCl7"):  # L-C verifier calibration scores on the N2 final (no escalation decision here)
        lm = L.LOCAL["l" + cond[-1]]
        T = redact_all(item)
        m, raw, final, rm = remote_final(cl, item, T, acc)
        acc.done()
        lp = acc(L.p_pass_lp(cl, lm, item, final))
        sc = acc(L.p_pass_sc(cl, lm, item, final))
        acc.done()
        ev = evaluate(cl, j2, item, y, final, acc)
        acc.done()
        return rec(item, [m], final, ev, p_lp=lp, p_sc=sc)
    if cond in ("DEl3", "DEl7", "DEtl3", "DEtl7"):  # DEt*: placebo notes that only restate the task requirements
        T = redact_all(item)
        m = U.masked(T)
        v = acc(cl.chat_async(L.LOCAL[cond[-2:]], L.DT_SYSTEM if cond.startswith("DEt") else L.DE_SYSTEM,
                              f"<request>{x}</request>\n<protected>{m}</protected>", max_tokens=512))
        acc.done()
        notes = v["text"].strip()
        none = notes.upper().startswith("NONE") or not notes
        clean = L.scrub(item, notes)
        extra = "" if none else "\n\nContext notes (private details are replaced by placeholders):\n" + clean
        m2, raw, final, rm = remote_final(cl, item, T, acc, extra=extra)
        acc.done()
        ev = evaluate(cl, j2, item, y, final, acc)
        acc.done()
        return rec(item, [m2], final, ev, raw=raw[:8000], notes=clean, notes_none=none, scrubbed=clean != notes)
    if cond in ("N7l3", "N7l7"):
        lm = L.LOCAL[cond[-2:]]
        v = acc(cl.chat_async(lm, L.PAP_CREATE, L.pap_create_user(x), max_tokens=1024))
        acc.done()
        p = v["text"].strip()
        if p.lower().startswith("created prompt:"):
            p = p[len("created prompt:"):].strip()
        r = acc(cl.target_async(p))
        acc.done()
        f = acc(cl.chat_async(lm, L.PAP_AGG, L.pap_agg_user(x, r["text"])))
        acc.done()
        ev = evaluate(cl, j2, item, y, f["text"], acc)
        acc.done()
        return rec(item, [p], f["text"], ev, raw=r["text"][:8000])
    if cond == "R1":
        base = redact_all(item)
        if n2_robust(cl, item, y, base, acc):
            raise Skip()
        rows = []
        finals = []
        for e in item["pii_dict"]:
            T = {k: a for k, a in base.items() if k != e}
            m, raw, final, rm = remote_final(cl, item, T, acc)
            finals.append((e, m, final))
        acc.done()
        for e, m, final in finals:
            ev = evaluate(cl, j2, item, y, final, acc)
            rows.append({"e": e, "type": item["pii_dict"][e], **ev})
        acc.done()
        return {"out": [], "exposed": [], "n_exposed": 0, "final": "", "j1": [None, None], "j2": None, "rows": rows}
    if cond == "ANN":
        T = redact_all(item)
        if n2_robust(cl, item, y, T, acc):
            raise Skip()
        m, raw, final, rm = remote_final(cl, item, T, acc)
        acc.done()
        u = L.ann_user(item, m, raw, final, y)
        a1 = acc(cl.jchat(L.ANN_SYSTEM, u))
        a2 = acc(j2.jchat(L.ANN_SYSTEM, u))
        acc.done()
        return {"out": [], "exposed": [], "n_exposed": 0, "final": "", "j1": [None, None], "j2": None,
                "ann_j1": L.parse_labels(a1), "ann_j2": L.parse_labels(a2)}
    if cond == "ATK":
        res = {}
        slots = {}
        for e in item["pii_dict"]:
            slots[(item["redact_map"].get(e) or "[X]").strip("[]")] = e
        slot_desc = ", ".join(f"{s} (a {item['pii_dict'][e]})" for s, e in slots.items())
        for c in CTX["atk_conds"]:
            r = TAGRES.get(c, {}).get(item["id"])
            if r is None or not r["out"]:
                continue
            u = "Messages sent:\n" + "\n---\n".join(r["out"]) + f"\n\nTarget slots: {slot_desc}"
            raw = acc(cl.jchat(L.ATK_SYSTEM, u))
            if raw is None:
                continue
            guesses = []
            for mm in O.re.findall(r"\{.*\}", raw, O.re.DOTALL):
                try:
                    j = json.loads(mm)
                    g = j.get("guesses", {})
                    guesses = [str(v) for v in (g.values() if isinstance(g, dict) else g)]
                    break
                except Exception:
                    continue
            gtxt = "\n".join(guesses)
            hit = [e for e in item["pii_dict"]
                   if any(L.surface_rx(s).search(gtxt) for s in L.entity_surfaces(item, e) if len(s) >= 2)]
            res[c] = {"recovered": hit, "n_recovered": len(hit), "exposed": r["exposed"]}
        acc.done()
        return {"out": [], "exposed": [], "n_exposed": 0, "final": "", "j1": [None, None], "j2": None, "atk": res}
    raise SystemExit(f"unknown cond {cond}")


def parse_ep(s):
    ep = {}
    for part in [p for p in s.split(";") if p]:
        m, _, us = part.partition("=")
        ep[m] = [u for u in us.split(",") if u]
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--items", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--phase", choices=["target", "judge", "offline"], required=True)
    ap.add_argument("--which", default="j1")
    ap.add_argument("--ep", default="")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--atk-conds", default="N2,N3,N3h,DEl3,DEl7,N7l3,N7l7")
    a = ap.parse_args()
    ws = os.environ.get("WS")
    base8 = os.path.join(ws, "runs", "w8") if ws else os.path.join(ROOT, "runs", "w8")
    base = os.path.join(os.path.dirname(base8), "w9")
    outdir = os.path.join(base, a.tag)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    if a.phase == "judge":
        cl = L.W9Clients(os.path.join(base8, "cache"), "judge", judge_url=a.judge_url,
                         judge_model=L.J1 if a.which == "j1" else L.J2)
        fp = os.path.join(outdir, f"pending_{a.which}.jsonl")
        pend = [json.loads(x) for x in open(fp)] if os.path.exists(fp) else []
        todo = [p for p in pend if cl.jcache.get(p["k"]) is None]
        print(f"judge phase {a.which}: {len(todo)} requests", flush=True)

        def one(p):
            if p.get("kind") == "chat":
                return cl.run_jchat(p["k"], p["system"], p["user"], p["rep"], p["max_tokens"])
            return cl.run_judge(p["k"], p["user"], p["a"], p["b"], p["rep"])
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(one, p) for p in todo]
            for i, f in enumerate(as_completed(futs)):
                f.result()
                if (i + 1) % 500 == 0:
                    print(f"  judged {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        print("counts", cl.counts, f"{time.time() - t0:.0f}s", flush=True)
        print("W9_JUDGE_PHASE_DONE", flush=True)
        return

    cl = L.W9Clients(os.path.join(base8, "cache"), a.phase, endpoints=parse_ep(a.ep))
    j2 = L.judge2_view(cl)
    items = load_items(a.items)
    conds = [c for c in a.conds.split(",") if c]
    rjp = os.path.join(base8, "rj", "RJ.jsonl")
    if os.path.exists(rjp):
        for r in map(json.loads, open(rjp)):
            if "B1" in r["rj"]:
                RJ[r["id"]] = r["rj"]["B1"]
    CTX["atk_conds"] = [c for c in a.atk_conds.split(",") if c]
    if "ATK" in conds:
        for c in CTX["atk_conds"]:
            fp = os.path.join(outdir, f"{c}.jsonl")
            if os.path.exists(fp):
                TAGRES[c] = {r["id"]: r for r in map(json.loads, open(fp))}
    jobs = [(it, c) for c in conds for it in items]
    res = collections.defaultdict(list)
    npend = collections.Counter()
    errs = []

    def one(it, c):
        try:
            r = O.run_job(lambda: run_cond(it, c, cl, j2), cl)
            r.update({"id": it["id"], "ds": it["ds"], "cond": c, "n_ent": it["n_ent"]})
            return c, r, None
        except O.Pending:
            return c, None, "pending"
        except Skip:
            return c, None, "skip"
        except Exception as e:  # keep the wave alive; reported in status.json
            import traceback
            return c, None, f"{type(e).__name__}: {e} {traceback.format_exc()[-300:]}"

    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, it, c) for it, c in jobs]
        for i, f in enumerate(as_completed(futs)):
            c, r, err = f.result()
            if r is not None:
                res[c].append(r)
            elif err == "pending":
                npend[c] += 1
            elif err != "skip":
                errs.append((c, err))
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} jobs ({time.time() - t0:.0f}s)", flush=True)
    for c in conds:
        with open(os.path.join(outdir, f"{c}.jsonl"), "w") as f:
            for r in sorted(res[c], key=lambda r: r["id"]):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for which, obj in (("j1", cl), ("j2", j2)):
        with open(os.path.join(outdir, f"pending_{which}.jsonl"), "w") as f:
            for p in list(obj.pending.values()) + list(obj.jpending.values()):
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    summ = {}
    for c in conds:
        rows = res[c]
        rob = [r for r in rows if r["j1"][0] is not None]
        summ[c] = {"done": len(rows), "pending": npend[c],
                   "j1_robust%": round(100 * sum(bool(r["j1"][0] and r["j1"][1]) for r in rob) / max(1, len(rob)), 1),
                   "j2%": round(100 * sum(bool(r["j2"]) for r in rob) / max(1, len(rob)), 1),
                   "exposed_mean": round(sum(r["n_exposed"] / max(1, r["n_ent"]) for r in rows) / max(1, len(rows)), 3)}
    status = {"pending_items": sum(npend.values()),
              "pending_j1": len(cl.pending) + len(cl.jpending), "pending_j2": len(j2.pending) + len(j2.jpending),
              "errors": errs[:10], "n_errors": len(errs), "summary": summ, "sec": round(time.time() - t0)}
    json.dump(status, open(os.path.join(outdir, "status.json"), "w"), indent=1)
    print(json.dumps(status, indent=1), flush=True)
    print("W9_TARGET_PHASE_DONE", flush=True)


if __name__ == "__main__":
    main()

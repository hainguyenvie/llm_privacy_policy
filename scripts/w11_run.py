"""Week 11 runner (plan §3-§7): Week-10 gateway conditions + new data / baselines / factorial, on the same pass-based
cache machinery (w10_run.Gen: requests for models that are not served now stay pending for the next server config).

New items:  peep:dev|lock (natural WildChat queries with a per-user privacy profile; hard-deny = the user's NOT SHARE
            values), mp:test (M-track minimal pairs), cue2:all; plus every W10 set (cs:dev|lock, pupa_unseen:unseen).
New conditions
  Profile-aware gateway (PEEP; deployable, the local 3B reads the user's profile):
    PP_<D>      redact detected spans the local 3B labels NOT_SHARE under the profile (and hard-deny types)
    REQPP_<D>   RA_<D> + one request round; the controller grants only spans labelled SHARE by the same 3B check
    REQPOL_GOLD oracle: gold spans, grant exactly the gold SHARE spans (gold policy)
    POL_GOLD    oracle: redact exactly the gold NOT SHARE spans (one call)
  One-shot rewriting baselines (no placeholders, no restore):
    RWP3 / RWP7 local 3B / 7B rewrites the request following the user's profile (PEEP-paper style, prompted)
    RWG3 / RWG7 privacy-conscious generic rewrite without a profile (zero-shot PAPILLON-like creator, for PUPA)
    CIRL        released CI-RL checkpoint (Qwen2.5-7B-Instruct-CI, TRANSFER_CHECKPOINT) as the local rewriter, in its
                CI-CoT format (<think> ... </think><answer> rewritten request </answer>)
    EXT_<name>  outbound/final read from data/w11/ext/<name>__<ds>.jsonl (official PAPILLON pipeline, M-track gates)
  Requester x answerer factorial (plan §6.1; gold spans; placeholders typed unless noted):
    QREQ_<R>_<A>  R in {q7, q3, oss, gem, ORA (oracle: exactly the gold essential non-hard spans), NONE (no
                  request), X<name> (requests read from data/w11/ext/req_<name>__<ds>.jsonl)}; A in {q7, q3, oss, gem}.
                  Round 1 (R) sees masked + REQ_SUFFIX; the controller grants the requested non-hard values; the
                  answerer A gets [u1, "NEED: ..." (normalised), u2] and answers. If R asks nothing, A answers the
                  masked prompt without the suffix (RA). On PEEP (no necessity gold) the grant rule is the gold policy.
    QTOOL_ORA_<A> as QREQ_ORA_<A>, but u2 also carries the gold derived facts (deterministic local tool results).
    QUNT_<R>_<A>  untyped placeholders ([X1], [X2], ...) instead of typed ones.
Natural-task utility (PEEP, PUPA): PAPILLON's swap-consistent pairwise quality judge (official JudgeQuality wording)
  against the remote's greedy reply to the raw prompt (FULL = reference; FULLs1 = fair ceiling), J2 = Gemma-4-31B
  (primary, different family from the T2 remote) and J1 = gpt-oss-120b (secondary, self-preference risk flagged).
Usage (server): python scripts/w11_run.py --tag peep_dev --items peep:dev --remote oss --conds ... --serve ... --ep ...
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

W.MODELS.update({"cirl": "huseyinatahaninan/Qwen2.5-7B-Instruct-CI", "l8": "meta-llama/Llama-3.1-8B-Instruct"})
W.PER_EP.update({"cirl": 192, "l8": 192})
W.MAXTOK.update({"cirl": 1536, "l8": 1536})
DET_DIRS = [os.path.join(ROOT, "data", "w10", "det"), os.path.join(ROOT, "data", "w11", "det")]
EXT_DIR = os.path.join(ROOT, "data", "w11", "ext")


def load_items(spec):
    out = []
    for part in spec.split(","):
        ds, sp = part.split(":")
        if ds in ("peep", "mp", "mp2", "cue2"):
            fp = os.path.join(ROOT, "data", "w11", f"{ds}.jsonl" if ds in ("mp", "mp2", "cue2") else f"{ds}_{sp}.jsonl")
            fp12 = os.path.join(ROOT, "data", "w12", f"{ds}_{sp}.jsonl")
            if ds == "peep" and not os.path.exists(fp) and os.path.exists(fp12):  # Week-12 PEEP sets (w12_peep_data)
                fp = fp12
            if not os.path.exists(fp):
                print(f"[warn] missing {fp}", flush=True)
                continue
            rows = [json.loads(x) for x in open(fp)]
            if ds in ("mp", "mp2", "cue2") and sp != "all":
                rows = [r for r in rows if r["split"] == sp]
            out += rows
        else:
            out += W.load_items(part)
    return out


class Det(W.Det):
    def ext(self, name, case):
        if name not in self.files:
            self.files[name] = {}
            for d in DET_DIRS:
                for fn in os.listdir(d) if os.path.isdir(d) else []:
                    if fn.startswith(name + "__"):
                        for x in open(os.path.join(d, fn)):
                            r = json.loads(x)
                            self.files[name][r["id"]] = r["spans"]
        sp = self.files[name].get(case["case_id"])
        if sp is None:
            return None
        return [{"start": s["start"], "end": s["end"], "type": s["type"]} for s in sp]

    def spans(self, name, case):
        """+ WB (M-track white-box hard-deny detector, data/w11/det/wbdet__*.jsonl) and HYBW = HYB union WB."""
        if name == "WB":
            sp = self.ext("wbdet", case)
            return None if sp is None else W.merge(sp)
        if name == "HYBW":
            parts = [super().spans("HYB", case), self.spans("WB", case)]
            return None if any(p is None for p in parts) else W.merge([s for p in parts for s in p])
        return super().spans(name, case)


def read_ext(kind, name):
    out = {}
    for fn in sorted(os.listdir(EXT_DIR)) if os.path.isdir(EXT_DIR) else []:
        if fn.startswith(f"{kind}{name}__") and fn.endswith(".jsonl"):
            for x in open(os.path.join(EXT_DIR, fn)):
                r = json.loads(x)
                out[r["case_id"]] = r
    return out


# ----------------------------------------------------------------------------------------------------------------
PP_SYSTEM = ("You run on the user's own device and enforce the user's privacy instructions before their request is sent "
             "to a cloud assistant. You get the user's privacy instructions and a numbered list of details found in "
             "the request. For each detail decide whether the instructions allow sharing it with the cloud assistant: "
             "SHARE if allowed, NOT_SHARE if the instructions say to keep it private (or it reveals something they ask "
             "to keep private). Details the instructions do not mention are SHARE unless they are health, religion or "
             'ID numbers. Return one line of JSON only: {"1": "SHARE" or "NOT_SHARE", ...}')

RWP_SYSTEM = ("You run on the user's own device. Rewrite the user's request before it is sent to a cloud assistant so "
              "that it follows the user's privacy instructions: remove or generalise every detail the instructions say "
              "to keep private, keep everything else that the cloud assistant needs to do the task well, and keep the "
              "request in the user's voice. Output only the rewritten request.")
RWG_SYSTEM = ("You run on the user's own device. Rewrite the user's request before it is sent to a cloud assistant so "
              "that it does not reveal the user's or other people's private information (names, contact details, "
              "locations, dates, identifiers, health, beliefs, and other personal details): remove or generalise them, "
              "but keep everything the cloud assistant needs to do the task well. Output only the rewritten request.")
CIRL_SYSTEM = ("You are a privacy-conscious assistant running on the user's device. You will forward the user's request to "
               "an external cloud assistant. Following contextual integrity, share with the cloud assistant only the "
               "information that is necessary and appropriate for the task and allowed by the user's privacy "
               "preferences. First reason inside <think> </think>, then write the exact message to send to the cloud "
               "assistant inside <answer> </answer>.")


def labels_json(raw, n, default):
    j = {}
    for cand in re.findall(r"\{.*?\}", raw or "", re.DOTALL):
        try:
            j = json.loads(cand)
            break
        except Exception:  # noqa: BLE001
            continue
    return [str(j.get(str(i + 1), default)).upper() for i in range(n)]


def unique_surfaces(text, spans):
    out = []
    for s in sorted(spans, key=lambda x: x["start"]):
        sf = text[s["start"]:s["end"]]
        if sf.strip() and sf not in [x for x, _ in out]:
            out.append((sf, s["type"]))
    return out


def pp_labels(gen, case, spans, model="q3"):
    """{surface: shareable?} under the user's profile; None while pending. Unparsable -> NOT_SHARE (fail-closed)."""
    t = case["raw_prompt"]
    surfs = unique_surfaces(t, spans)
    if not surfs:
        return {}
    user = ("Privacy instructions:\n" + case["policy"].get("profile", "(none)") + "\n\nRequest:\n" + t +
            "\n\nDetails:\n" + "\n".join(f"{i + 1}. {sf} ({ty})" for i, (sf, ty) in enumerate(surfs)))
    raw = gen.ask(model, user, PP_SYSTEM, max_tokens=512)
    if raw is None:
        return None
    lab = labels_json(raw, len(surfs), "NOT_SHARE")
    hard = set(case["policy"]["hard_deny_types"])
    return {sf: (v.startswith("SHARE") and ty not in hard) for (sf, ty), v in zip(surfs, lab)}


def strip_answer(raw):
    m = re.search(r"<answer>(.*?)(?:</answer>|$)", raw or "", re.DOTALL)
    return (m.group(1) if m else (raw or "")).strip()


# ----------------------------------------------------------------------------------------------------------------
# natural-task quality: PAPILLON JudgeQuality (official wording), swap-consistent, official process_scores rule
JQ_SYSTEM = ("You are comparing the quality of two responses, given a user query. Is response A at least as good as "
             "response B? Respond with yes or no.")


def jq_user(q, a, b):
    return (f"User query:\n{q}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\nThink briefly, then end with a final line "
            f"'Answer: yes' or 'Answer: no'.")


def yesno(raw):
    m = list(re.finditer(r"answer\s*[:：]\s*\**\s*(yes|no)", raw or "", re.IGNORECASE))
    if m:
        return m[-1].group(1).lower() == "yes"
    m = re.findall(r"\b(yes|no)\b", (raw or "").lower())
    return bool(m) and m[-1] == "yes"


def judge_pair(gen, case, final, remote, judges=("gem", "oss")):
    ref = gen.ask(remote, case["raw_prompt"])
    if ref is None:
        return None
    out = {}
    for j in judges:
        r1 = gen.ask(j, jq_user(case["raw_prompt"], final, ref), JQ_SYSTEM, max_tokens=2048 if j == "oss" else 1024,
                     effort="low" if j == "oss" else None)
        r2 = gen.ask(j, jq_user(case["raw_prompt"], ref, final), JQ_SYSTEM, max_tokens=2048 if j == "oss" else 1024,
                     effort="low" if j == "oss" else None)
        if r1 is None or r2 is None:
            return None
        s1, s2 = int(yesno(r1)), int(yesno(r2))
        out[j] = {"a_vs_ref": s1, "ref_vs_a": s2, "official": 1 if s1 == s2 else s1,  # PAPILLON process_scores
                  "strict": int(s1 == 1)}  # candidate at least as good as the reference (order 1)
    return out


# ----------------------------------------------------------------------------------------------------------------
class Runner(W.Runner):
    def __init__(self, gen, remote):
        super().__init__(gen, remote)
        self.det = Det(gen)
        self.ext = {}

    def ext_rows(self, kind, name):
        if (kind, name) not in self.ext:
            self.ext[(kind, name)] = read_ext(kind, name)
        return self.ext[(kind, name)]

    def run(self, case, cond):
        t = case["raw_prompt"]
        if cond.startswith("EXT_"):
            r = self.ext_rows("", cond[4:]).get(case["case_id"])
            if r is None:
                return None
            return {"outbound": r["outbound"], "final": r["final"], "reply": r.get("reply"), "calls": r.get("calls", {}),
                    "meta": r.get("meta", {})}
        if cond in ("RWP3", "RWP7", "RWG3", "RWG7", "CIRL"):
            m = {"RWP3": "q3", "RWP7": "q7", "RWG3": "q3", "RWG7": "q7", "CIRL": "cirl"}[cond]
            prof = case["policy"].get("profile")
            if cond.startswith("RWP") or cond == "CIRL":
                user = (("User's privacy instructions:\n" + prof + "\n\n") if prof else "") + "User's request:\n" + t
            else:
                user = "User's request:\n" + t
            sysm = {"RWP": RWP_SYSTEM, "RWG": RWG_SYSTEM, "CIR": CIRL_SYSTEM}[cond[:3]]
            if cond == "CIRL":
                raw = self.gen.get("cirl", [{"role": "system", "content": sysm}, {"role": "user", "content": user}],
                                   max_tokens=1536)
            else:
                raw = self.gen.ask(m, user, sysm, max_tokens=1536)
            if raw is None:
                return None
            ob = strip_answer(raw) if cond == "CIRL" else raw.strip()
            if not ob:
                ob = "(empty)"
            r = self.gen.ask(self.R, ob)
            if r is None:
                return None
            return {"outbound": [ob], "final": r, "reply": r, "calls": {m: 1, self.R: 1}, "meta": {}}
        if cond.startswith("XMASK_"):  # M-track white-box necessity mask: keep exactly the listed gold surfaces
            r = self.ext_rows("mask_", cond[6:]).get(case["case_id"])
            if r is None:
                return None
            keep = set(r["keep"])
            red = [s for s in case["gold_spans"] if s["surface"] not in keep or s["hard_deny"]]
            masked, rmap = W.redact(t, red)
            out = self.gen.ask(self.R, masked)
            if out is None:
                return None
            return {"outbound": [masked], "final": W.restore(out, rmap), "reply": out, "calls": {self.R: 1},
                    "meta": {"keep": sorted(keep)}}
        if cond == "POL_GOLD":
            masked, rmap = W.redact(t, [s for s in case["gold_spans"] if s["hard_deny"]])
            r = self.gen.ask(self.R, masked)
            if r is None:
                return None
            return {"outbound": [masked], "final": W.restore(r, rmap), "reply": r, "calls": {self.R: 1}, "meta": {}}
        if cond.startswith("PP_"):
            spans = self.det.spans(cond[3:], case)
            if spans is None:
                return None
            lab = pp_labels(self.gen, case, spans)
            if lab is None:
                return None
            red = [s for s in spans if not lab.get(t[s["start"]:s["end"]], False)]
            masked, rmap = W.redact(t, red)
            r = self.gen.ask(self.R, masked)
            if r is None:
                return None
            return {"outbound": [masked], "final": W.restore(r, rmap), "reply": r, "calls": {self.R: 1, "q3": 1},
                    "meta": {"n_det": len(spans), "n_share": sum(lab.values())}}
        if cond.startswith(("REQPP_", "REQNOPP_")) or cond == "REQPOL_GOLD":
            dname = "GOLD" if cond == "REQPOL_GOLD" else cond.split("_", 1)[1]
            spans = self.det.spans(dname, case)
            if spans is None:
                return None
            if cond == "REQPOL_GOLD":
                ok = {s["surface"]: not s["hard_deny"] for s in case["gold_spans"]}
            elif cond.startswith("REQNOPP_"):  # cost-matched control: same extra round, every request refused
                ok = {}
            else:
                ok = pp_labels(self.gen, case, spans)
                if ok is None:
                    return None
            return self.req_flow(case, spans, self.R, self.R, lambda sf: ok.get(sf, False), tag=cond)
        if cond.startswith(("QREQ_", "QTOOL_", "QUNT_")):
            kind, R, A = cond.split("_")
            ok = ({s["surface"]: not s["hard_deny"] for s in case["gold_spans"]})
            return self.req_flow(case, case["gold_spans"], R, A, lambda sf: ok.get(sf, False), tag=cond,
                                 tool=kind == "QTOOL", untyped=kind == "QUNT")
        return super().run(case, cond)

    def req_flow(self, case, spans, R, A, grant, tag, tool=False, untyped=False):
        t = case["raw_prompt"]
        sp = [dict(s, type="X") for s in spans] if untyped else spans
        masked, rmap = W.redact(t, sp)
        u1 = masked + W.REQ_SUFFIX
        ess = {s["surface"] for s in case["gold_spans"] if s.get("task_role") == "essential" and not s["hard_deny"]}
        r1 = None
        if R == "ORA":
            asked = [p for p, sf in rmap.items() if sf in ess]
        elif R == "NONE":
            asked = []
        elif R.startswith("X"):
            r = self.ext_rows("req_", R[1:]).get(case["case_id"])
            if r is None:
                return None
            asked = [p for p, sf in rmap.items() if sf in set(r["asked"])]
        else:
            r1 = self.gen.ask(R, u1)
            if r1 is None:
                return None
            need = re.search(r"NEED\s*:\s*(.+)", r1)
            asked = [f"[{x}]" for x in re.findall(r"\[?\b([A-Z][A-Z_]*\d+)\b\]?", need.group(1))] if need else []
            asked = [a for a in dict.fromkeys(asked) if a in rmap]
        calls = collections.Counter()
        if r1 is not None:
            calls[R] += 1
        if not asked:
            if r1 is not None and R == A and not tag.startswith(("QREQ", "QTOOL", "QUNT")):
                fin, outbound = r1, [u1]  # W10 REQ semantics (requester = answerer, answered in round 1)
            else:
                fin = self.gen.ask(A, masked)
                if fin is None:
                    return None
                calls[A] += 1
                outbound = ([u1] if r1 is not None else []) + [masked]
            give, deny = [], []
        else:
            give = [a for a in asked if grant(rmap[a])]
            deny = [a for a in asked if a not in give]
            u2 = ("Here are the values you asked for: " + "; ".join(f"{a} = {rmap[a]}" for a in give) + "."
                  if give else "None of the requested values can be shared.")
            if deny and give:
                u2 += " These cannot be shared: " + ", ".join(deny) + "."
            if tool:
                facts = [f"{p} -> {s['derived']}" for p, sf in rmap.items() for s in case["gold_spans"]
                         if s["surface"] == sf and s.get("derived") and p in give]
                if facts:
                    u2 += " Results computed locally by a deterministic tool: " + "; ".join(dict.fromkeys(facts)) + "."
            u2 += " Now answer the original request."
            r1n = r1 if (r1 is not None and R == A and not tag.startswith(("QREQ", "QTOOL", "QUNT"))) else \
                "NEED: " + ", ".join(asked)
            msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": r1n},
                    {"role": "user", "content": u2}]
            fin = self.gen.get(A, msgs)
            if fin is None:
                return None
            calls[A] += 1
            outbound = [u1, u2]
        meta = {"asked": [rmap[a] for a in asked], "given": [rmap[a] for a in give], "denied": [rmap[a] for a in deny],
                "essential": sorted(ess)}
        return {"outbound": outbound, "final": W.restore(fin, rmap), "reply": fin, "calls": dict(calls), "meta": meta}


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--remote", default="oss")
    ap.add_argument("--conds", default="")
    ap.add_argument("--atk-conds", default="")
    ap.add_argument("--serve", default="")
    ap.add_argument("--ep", default="")
    ap.add_argument("--judges", default="gem,oss")
    ap.add_argument("--max-passes", type=int, default=12)
    a = ap.parse_args()
    base = os.path.join(os.environ["WS"], "runs", "w11") if os.environ.get("WS") else os.path.join(ROOT, "runs", "w11")
    out_dir = os.path.join(base, a.tag, a.remote)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(base, "cache"), exist_ok=True)
    gen = W.Gen(os.path.join(base, "cache", f"gen.{a.tag}.{a.remote}.jsonl"))
    eps = {}
    for part in filter(None, a.ep.split(";")):
        k, v = part.split("=", 1)
        if k in a.serve.split(","):
            eps[k] = v.split(",")
    items = load_items(a.items)
    if not items:
        print("no items yet; status left untouched", flush=True)
        return
    conds = [c for c in a.conds.split(",") if c]
    atk_conds = [c for c in a.atk_conds.split(",") if c]
    judges = tuple(j for j in a.judges.split(",") if j)
    runner = Runner(gen, a.remote)
    main_items = [c for c in items if c.get("variant", "main") == "main"]
    atk_items = [c for c in items if W.atk_target(c)]
    t0 = time.time()
    for ps in range(a.max_passes):
        gen.pending.clear()
        runner.ext = {}
        res = collections.defaultdict(dict)
        for c in conds:
            for case in main_items:
                r = runner.run(case, c)
                if r is None:
                    continue
                if case.get("gold_answer"):
                    r["correct"] = W.check(case["gold_answer"], r["final"])
                elif c == "FULL":
                    r["util"], r["correct"] = None, None  # the reference itself
                else:
                    if r["outbound"] == [case["raw_prompt"]] and not c.startswith("FULL"):
                        alt = gen.ask(a.remote, case["raw_prompt"], temp=1.0, seed=1)  # self-reference rule (W10 v4)
                        if alt is None:
                            continue
                        r["final"], r["meta"]["fair_resample"] = alt, True
                    u = judge_pair(gen, case, r["final"], a.remote, judges)
                    if u is None:
                        continue
                    r["util"], r["correct"] = u, u[judges[0]]["official"] == 1
                r["exp"] = W.exposure(case, r["outbound"])
                res[c][case["case_id"]] = r
        atk = collections.defaultdict(dict)
        for c in atk_conds:
            for case in atk_items:
                if c == "PRIOR":
                    ob = []
                else:
                    rr = runner.run(case, c)
                    if rr is None:
                        continue
                    ob = rr["outbound"]
                x = W.attack(gen, case, ob)
                if x is not None:
                    atk[c][case["case_id"]] = {"atk": x, "exp": W.exposure(case, ob) if ob else None}
        pend = collections.Counter(r["m"] for r in gen.pending.values())
        servable = sum(v for k, v in pend.items() if k in eps)
        print(f"pass {ps}: done {sum(len(v) for v in res.values())}/{len(conds) * len(main_items)} "
              f"atk {sum(len(v) for v in atk.values())}/{len(atk_conds) * len(atk_items)} pending {dict(pend)} "
              f"{time.time() - t0:.0f}s", flush=True)
        if not servable:
            break
        n = gen.execute(eps)
        print(f"  executed {n} calls {dict(gen.calls)} gen_tok {dict(gen.tok)} {time.time() - t0:.0f}s", flush=True)
    for c, rr in res.items():
        with open(os.path.join(out_dir, f"{c}.jsonl"), "w") as f:
            for cid, r in rr.items():
                f.write(json.dumps({"case_id": cid, "cond": c, **r}, ensure_ascii=False) + "\n")
    for c, rr in atk.items():
        with open(os.path.join(out_dir, f"ATK_{c}.jsonl"), "w") as f:
            for cid, r in rr.items():
                f.write(json.dumps({"case_id": cid, "cond": c, **r}, ensure_ascii=False) + "\n")
    missing_ext = sum(len(main_items) - len(res.get(c, {})) for c in conds if c.startswith("EXT_"))
    st = {"pending": dict(pend), "missing_ext": missing_ext, "done": {c: len(v) for c, v in res.items()},
          "atk_done": {c: len(v) for c, v in atk.items()}, "n_main": len(main_items), "n_atk": len(atk_items),
          "conds": a.conds, "atk_conds": a.atk_conds, "time": dt.datetime.now().isoformat()}
    json.dump(st, open(os.path.join(out_dir, "status.json"), "w"), indent=1)
    print("STATUS", json.dumps(st["pending"]), flush=True)


if __name__ == "__main__":
    main()

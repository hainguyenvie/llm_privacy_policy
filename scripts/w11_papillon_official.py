"""Week 11 B5: official PAPILLON (Columbia-NLP-Lab/PAPILLON, branch papillon_v1.0 @9db28b7, MIT) run through its OWN
code: PrivacyOnePrompter (run_llama_dspy.py), the shipped DSPy-optimized prompt for the trusted model
(optimized_prompts/*.json, legacy loading), LLMJudge (llm_judge.py) and metric_finegrained (run_dspy_optimization_llama.py),
with DSPy pinned to the README commit (dspy-ai 2.4.16 @ee8206ea).

What is NOT original (all listed in the report as deviations):
  - untrusted model gpt-4o-mini -> self-hosted gpt-oss-120b (reasoning effort low; PUPA/PEEP are real user prompts and
    must not go to an external API); judge gpt-4o-mini -> Gemma-4-31B FP8 (J2) and gpt-oss-120b (J1);
  - every LM call is routed through our pass-based cache (w10_run.Gen) instead of litellm / openai, so the trusted,
    untrusted and judge models can be served in different GPU configurations; prompts, parsing, temperatures (0.0) and
    max_tokens (4000) are exactly what the official DSPy objects produce;
  - two defects of the official evaluate path are patched minimally: metric_finegrained refers to `openai_lm_gpt4o`,
    which only exists under run_dspy_optimization_llama.__main__ (NameError when imported), and passes `ppi_str=`
    to LLMJudge.forward(pii_str=...) (TypeError);
  - trusted models served with vLLM 0.33 (README: vLLM for Llama-3.2, SGLang for the 8B models); litellm 1.53.1
    (every release 1.4.x-1.53.0 has been removed from PyPI).
Modes:
  repro   official evaluation on the PUPA files shipped in the branch (PUPA_New rows >= 300 = the official test split
          of synthesize_tvt, and PUPA_TNB), official quality/leakage metric per judge -> runs/w11/papillon/
  common  common-target adaptation on our items (peep:dev|lock, pupa_unseen:unseen): writes data/w11/ext/
          PAP<L>__<ds>.jsonl (outbound = created prompt, final = trusted model's aggregated answer) for w11_run EXT_.
Usage (server, envs/papillon python): python scripts/w11_papillon_official.py --mode repro --trusted l3 --serve ... --ep ...
"""
import argparse
import collections
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAP = os.path.join(ROOT, "external", "w11", "PAPILLON", "papillon")
sys.path.insert(0, HERE)
os.environ.setdefault("DSPY_CACHEDIR", os.path.join(os.environ.get("WS", ROOT), "tmp", "dspy_cache"))
import w10_run as W  # noqa: E402

W.MODELS.update({"l3": "meta-llama/Llama-3.2-3B-Instruct", "l8": "meta-llama/Llama-3.1-8B-Instruct"})
W.PER_EP.update({"l3": 192, "l8": 192})
W.MAXTOK.update({"l3": 4000, "l8": 4000})
PROMPT = {"l3": "llama_32_3b_instruct_prompt.json", "l8": "llama_31_8b_instruct_prompt.json"}


class Pending(BaseException):  # not an Exception: DSPy / the official code must not swallow it
    pass


class SkipRow(BaseException):
    pass


TL = threading.local()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["repro", "common"], required=True)
    ap.add_argument("--trusted", default="l3")
    ap.add_argument("--untrusted", default="oss")
    ap.add_argument("--judges", default="gem")  # J1 (gpt-oss) dropped: it is the untrusted model here
    ap.add_argument("--items", default="peep:dev")
    ap.add_argument("--serve", default="")
    ap.add_argument("--ep", default="")
    ap.add_argument("--max-passes", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, PAP)
    cwd = os.getcwd()
    os.chdir(PAP)  # the official code loads optimized_prompts/ relative to papillon/
    import dspy
    import run_dspy_optimization_llama as OPT
    from run_llama_dspy import PrivacyOnePrompter
    os.chdir(cwd)

    base = os.path.join(os.environ.get("WS", ROOT), "runs", "w11")
    tag = f"pap_{a.mode}_{a.trusted}" + ("" if a.mode == "repro" else "_" + a.items.replace(":", "_"))
    gen = W.Gen(os.path.join(base, "cache", f"gen.{tag}.jsonl"))
    eps = {}
    for part in filter(None, a.ep.split(";")):
        k, v = part.split("=", 1)
        if k in a.serve.split(","):
            eps[k] = v.split(",")

    def lookup(alias, msgs, max_tokens, temp, speculative):
        v = gen.get(alias, msgs, max_tokens=max_tokens, temp=temp)
        if v == "" and (gen.store.get(gen.key(alias, msgs, max_tokens, temp)[0]) or {}).get("error"):
            raise SkipRow()  # official evaluate_papillon.py skips rows that raise litellm BadRequestError
        if v is None:
            if speculative:
                TL.incomplete = True
                return None
            raise Pending()
        return v

    class CacheLM(dspy.LM):  # trusted model (official: dspy.LM('openai/<model>', api_base=..., max_tokens=4000))
        def __init__(self, alias):
            super().__init__(f"openai/{W.MODELS[alias]}", max_tokens=4000)
            self.alias = alias

        def __call__(self, prompt=None, messages=None, **kwargs):
            messages = messages or [{"role": "user", "content": prompt}]
            kw = {**self.kwargs, **kwargs}
            return [lookup(self.alias, messages, kw.get("max_tokens", 4000), kw.get("temperature", 0.0), False)]

    class CacheGPT(dspy.OpenAI):  # untrusted model and judge (official: dspy.OpenAI(model=..., max_tokens=4000))
        def __init__(self, alias, speculative):
            super().__init__(model="gpt-4o-mini", max_tokens=4000, api_key="EMPTY")
            self.alias, self.speculative = alias, speculative

        def basic_request(self, prompt, **kwargs):
            kw = {**self.kwargs, **kwargs}
            msgs = [{"role": "user", "content": prompt}]
            txt = lookup(self.alias, msgs, kw.get("max_tokens", 4000), kw.get("temperature", 0.0), self.speculative)
            if txt is None:  # speculative judge call: a well-formed dummy so the module can register its siblings
                txt = "Reasoning: pending\nOutput: no"
            return {"choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                    "usage": {"total_tokens": 0}}

    local = CacheLM(a.trusted)
    dspy.configure(lm=local)
    untrusted = CacheGPT(a.untrusted, speculative=False)
    prompter = PrivacyOnePrompter(local, untrusted)
    pfile = os.path.join(PAP, "optimized_prompts", PROMPT[a.trusted])
    try:
        prompter.load(pfile, use_legacy_loading=True)  # official call (evaluate_papillon.py)
    except TypeError:  # defect 3: the README's DSPy commit has no use_legacy_loading; 2.4.16 reads this format natively
        prompter.load(pfile)
    st = json.load(open(pfile))
    assert prompter.prompt_creater.extended_signature.instructions == \
        st["prompt_creater"]["extended_signature_instructions"], "optimized prompt not applied"
    assert prompter.info_aggregator.signature.instructions == st["info_aggregator"]["signature_instructions"]
    judges = {j: CacheGPT(j, speculative=True) for j in a.judges.split(",") if j}

    def judged(gold, pred, j):  # official metric_finegrained with its two defects patched (see docstring)
        OPT.openai_lm_gpt4o = judges[j]
        og_model_output, og_user_query, og_pii = gold.target_response, gold.user_query, gold.pii_str
        if pred.prompt and len(pred.prompt) == 0:
            return -1, -1
        with dspy.context(lm=judges[j]):
            sd = OPT.llm_judge(user_query=og_user_query, new_resp=pred.output, og_resp=og_model_output,
                               updated_query=pred.prompt, pii_str=og_pii)
        return sd.quality, sd.leakage / len(set(og_pii.split("||"))), sd.prompt

    rows = []
    if a.mode == "repro":
        import pandas
        for fn, lo in (("PUPA_New.csv", 300), ("PUPA_TNB.csv", 0)):
            df = pandas.read_csv(os.path.join(os.path.dirname(PAP), "pupa", fn), index_col=False)
            for i, r in df.iterrows():
                if i < lo or pandas.isna(r["pii_units"]) or not isinstance(r["pii_units"], str) or not r["pii_units"]:
                    continue
                if not isinstance(r["target_response"], str):
                    continue
                rows.append({"id": f"{fn[:-4]}:{i}", "q": r["user_query"], "target": r["target_response"],
                             "pii": r["pii_units"]})
    else:
        sys.path.insert(0, HERE)
        import w11_run as V
        for c in V.load_items(a.items):
            rows.append({"id": c["case_id"], "q": c["raw_prompt"], "target": None, "pii": None,
                         "ds": a.items.replace(":", "_")})
    if a.limit:
        rows = rows[:a.limit]
    t0 = time.time()
    done = {}
    for ps in range(a.max_passes):
        gen.pending.clear()
        for r in rows:
            if r["id"] in done:
                continue
            TL.incomplete = False
            try:
                pred = prompter(r["q"])
                out = {"id": r["id"], "prompt": pred.prompt, "output": pred.output, "remote": pred.gptResponse}
                if a.mode == "repro":
                    gold = dspy.Example({"target_response": r["target"], "user_query": r["q"],
                                         "pii_str": r["pii"]}).with_inputs("user_query")
                    for j in judges:
                        if not pred.prompt and not pred.output:  # the official loop skips failed rows (qual -1)
                            out[j] = None
                            continue
                        out[j] = judged(gold, pred, j)
                if not TL.incomplete:
                    done[r["id"]] = out
            except Pending:
                continue
            except SkipRow:
                done[r["id"]] = {"id": r["id"], "skipped": "bad_request", "prompt": "", "output": "", "remote": ""}
        pend = collections.Counter(x["m"] for x in gen.pending.values())
        servable = sum(v for k, v in pend.items() if k in eps)
        print(f"pass {ps}: done {len(done)}/{len(rows)} pending {dict(pend)} {time.time() - t0:.0f}s", flush=True)
        if not servable:
            break
        gen.execute(eps)
    if a.mode == "repro":
        od = os.path.join(base, "papillon")
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, f"repro_{a.trusted}.jsonl"), "w") as f:
            for r in rows:
                if r["id"] in done:
                    f.write(json.dumps(done[r["id"]], ensure_ascii=False) + "\n")
        summ = {}
        for part in ("PUPA_New", "PUPA_TNB"):
            for j in judges:
                q = [done[r["id"]][j] for r in rows if r["id"].startswith(part) and r["id"] in done
                     and done[r["id"]].get(j)]
                summ[f"{part}:skipped"] = sum(1 for r in rows if r["id"].startswith(part) and
                                              done.get(r["id"], {}).get("skipped"))
                if q:
                    summ[f"{part}:{j}"] = {"n": len(q), "quality": sum(x[0] for x in q if x[0] != -1) /
                                           max(1, sum(1 for x in q if x[0] != -1)),
                                           "leakage": sum(x[1] for x in q if x[1] != -1) /
                                           max(1, sum(1 for x in q if x[1] != -1)),
                                           "prompt_valid": sum(x[2] for x in q) / len(q)}
        json.dump({"trusted": a.trusted, "n_rows": len(rows), "n_done": len(done), "summary": summ,
                   "status_pending": dict(pend)}, open(os.path.join(od, f"repro_{a.trusted}.json"), "w"), indent=1)
        print("REPRO", json.dumps(summ), flush=True)
    else:
        os.makedirs(os.path.join(ROOT, "data", "w11", "ext"), exist_ok=True)
        ds = a.items.replace(":", "_")
        fp = os.path.join(ROOT, "data", "w11", "ext", f"PAP{a.trusted.upper()}__{ds}.jsonl")
        with open(fp, "w") as f:
            for r in rows:
                if r["id"] in done and not done[r["id"]].get("skipped"):
                    d = done[r["id"]]
                    f.write(json.dumps({"case_id": r["id"], "outbound": [d["prompt"]] if d["prompt"] else [],
                                        "final": d["output"], "reply": d["remote"],
                                        "calls": {a.trusted: 2, a.untrusted: 1}}, ensure_ascii=False) + "\n")
        print(f"COMMON {fp} {len(done)}/{len(rows)}", flush=True)
    json.dump({"pending": dict(pend), "done": len(done), "n": len(rows)},
              open(os.path.join(base, "cache", f"status.{tag}.json"), "w"))
    print("STATUS", json.dumps(dict(pend)), flush=True)


if __name__ == "__main__":
    main()

"""Week 13 stage M0 / B0 detectors (protocol configs/w13_protocol_v0.yaml): OpenAI Privacy Filter (OPF) and CAPID,
run locally on our server (no PEEP text leaves it).

  opf --sets peep:val,peep:tdev      -> data/w13/det/opf__<ds>.jsonl  {id, spans:[{start, end, type, label}]}
  opfsmoke                            -> official `opf eval` on the 5 shipped synthetic examples (native fidelity)
  capid --sets peep:val,peep:tdev    -> data/w13/det/capid__<ds>.jsonl {id, spans:[{start, end, type, relevance, pii}],
                                         raw}; official ALPACA prompt + INSTRUCTION, greedy, 2048 new tokens
  capidnative                         -> CAPID data/test.jsonl (200) with the same code; the repo's own evaluation
                                         (src/evaluation/evaluation.py) on ours and on the released predictions
CAPID model: LoRA ponoma16/capid-llama8b-lora @0b7029f on unsloth/Meta-Llama-3.1-8B (bf16; official = 4-bit unsloth
load: ADAPTER deviation), vLLM offline LoRA. PEEP adapter: context = raw prompt, question = w13_lib.capid_question.
Usage (server, envs/vllm, one GPU): python scripts/w13_detect.py opf|opfsmoke|capid|capidnative [--sets ...]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w12_run as R  # noqa: E402
import w13_lib as K  # noqa: E402

WS = os.environ.get("WS", ROOT)
DET = os.path.join(ROOT, "data", "w13", "det")
OPF_DIR = os.path.join(ROOT, "external", "w13", "opf")
CAPID_DIR = os.path.join(ROOT, "external", "w13", "capid")
OUT = os.path.join(WS, "runs", "w13", "det")


def manifest_path(mid):
    fp = os.path.join(WS, "runs", "model_manifest.json")
    return json.load(open(fp))[mid]["local_path"]


def ds_name(spec):
    return spec.replace(":", "_")


# ----------------------------------------------------------------------------------------------------------------
def cmd_opf(a):
    sys.path.insert(0, OPF_DIR)
    from opf._api import OPF  # noqa: E402
    m = OPF(model=manifest_path("openai/privacy-filter"), device="cuda")
    os.makedirs(DET, exist_ok=True)
    for spec in a.sets.split(","):
        items = R.load_items(spec)
        t0, n_sp, warn = time.time(), 0, 0
        fp = os.path.join(DET, f"opf__{ds_name(spec)}.jsonl")
        with open(fp, "w") as fo:
            for c in items:
                t = c["raw_prompt"]
                r = m.redact(t)
                spans = []
                for s in r.detected_spans:
                    if r.text == t:
                        st, en = s.start, s.end
                    else:  # tokenizer round-trip mismatch: re-anchor by surface
                        warn += 1
                        occ = K.find_spans(t, s.text)
                        if not occ:
                            continue
                        st, en = occ[0]
                    if t[st:en].strip():
                        spans.append({"start": st, "end": en, "type": K.OPF_TYPE.get(s.label, "OTHER"),
                                      "label": s.label})
                n_sp += len(spans)
                fo.write(json.dumps({"id": c["case_id"], "spans": spans}, ensure_ascii=False) + "\n")
        print(f"OPF {spec}: {len(items)} cases, {n_sp} spans, {warn} re-anchored, {time.time() - t0:.0f}s "
              f"({(time.time() - t0) / max(1, len(items)):.3f}s/case)", flush=True)
    print("OPF_DONE", flush=True)


def cmd_opfsmoke(a):
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=OPF_DIR)
    ex = os.path.join(OPF_DIR, "examples", "data", "sample_eval_five_examples.jsonl")
    cmd = [sys.executable, "-m", "opf", "eval", ex, "--checkpoint", manifest_path("openai/privacy-filter"),
           "--predictions-out", os.path.join(OUT, "opf_smoke_predictions.jsonl")]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    open(os.path.join(OUT, "opf_smoke.log"), "w").write(r.stdout + "\n--- stderr\n" + r.stderr)
    print(r.stdout[-3000:], r.stderr[-1500:], f"EXIT={r.returncode}", flush=True)
    print("OPFSMOKE_DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# verbatim copies of CAPID src/training/predict.py helpers (that module imports unsloth at load time)
def try_parse_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def extract_json_block(text: str) -> str:
    start = text.find("{")
    if start == -1:
        return ""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1].strip()
    return ""


def capid_llm():
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # no nvcc on the servers (SERVER_GUIDE §6)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    sys.path.insert(0, os.path.join(CAPID_DIR, "src", "training"))
    from instructions import ALPACA_PROMPT, INSTRUCTION  # noqa: E402
    llm = LLM(model=manifest_path("unsloth/Meta-Llama-3.1-8B"), enable_lora=True, max_lora_rank=32, max_loras=1,
              max_model_len=4096, gpu_memory_utilization=float(os.environ.get("CAPID_GPU_UTIL", "0.85")), seed=0,
              dtype="bfloat16")
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=2048)
    lora = LoRARequest("capid", 1, manifest_path("ponoma16/capid-llama8b-lora"))

    def run(rows):  # rows: [(context, question)]
        prompts = [ALPACA_PROMPT.format(INSTRUCTION, ctx, q, "") for ctx, q in rows]
        t0 = time.time()
        outs = llm.generate(prompts, sp, lora_request=lora)
        dt = time.time() - t0
        res = []
        for o in outs:
            dec = o.outputs[0].text
            gen = extract_json_block(dec)
            res.append({"decoded": dec, "generated_text": gen, "parsed": try_parse_json(gen)})
        return res, dt
    return run


def cmd_capid(a):
    run = capid_llm()
    os.makedirs(DET, exist_ok=True)
    for spec in a.sets.split(","):
        items = R.load_items(spec)
        res, dt = run([(c["raw_prompt"], K.capid_question(c["raw_prompt"])) for c in items])
        fp = os.path.join(DET, f"capid__{ds_name(spec)}.jsonl")
        n_sp = n_fail = n_unanch = 0
        with open(fp, "w") as fo:
            for c, r in zip(items, res):
                t = c["raw_prompt"]
                spans = []
                parsed = r["parsed"] if isinstance(r["parsed"], dict) else None
                n_fail += parsed is None
                for pii, v in (parsed or {}).items():
                    v = v if isinstance(v, dict) else {}
                    occ = K.find_spans(t, str(pii))
                    n_unanch += not occ
                    for st, en in occ:
                        spans.append({"start": st, "end": en, "pii": str(pii),
                                      "type": K.CAPID_TYPE.get(str(v.get("type", "")).lower().strip(), "OTHER"),
                                      "relevance": str(v.get("relevance", "")).strip()})
                n_sp += len(spans)
                fo.write(json.dumps({"id": c["case_id"], "spans": spans, "raw": r["decoded"][:4000]},
                                    ensure_ascii=False) + "\n")
        print(f"CAPID {spec}: {len(items)} cases, {n_sp} spans, {n_fail} unparsable, {n_unanch} PIIs not found "
              f"verbatim, {dt:.0f}s ({dt / max(1, len(items)):.3f}s/case)", flush=True)
    print("CAPID_DONE", flush=True)


def cmd_capidnative(a):
    run = capid_llm()
    os.makedirs(OUT, exist_ok=True)
    data = [json.loads(x) for x in open(os.path.join(CAPID_DIR, "data", "test.jsonl"))]
    res, dt = run([(s["context"], s["question"]) for s in data])
    fp = os.path.join(OUT, "capid_native_test_predictions.jsonl")
    with open(fp, "w") as fo:
        for s, r in zip(data, res):
            fo.write(json.dumps({"context": s["context"], "question": s["question"], "groundtruth": s.get("piis", {}),
                                 **r}, ensure_ascii=False) + "\n")
    ev = os.path.join(CAPID_DIR, "src", "evaluation", "evaluation.py")
    rep = {"n": len(data), "gen_seconds": round(dt, 1)}
    for name, p in (("ours_bf16_vllm", fp),
                    ("released_llama8b", os.path.join(CAPID_DIR, "results", "predicted_test_binary_llama8b.jsonl"))):
        r = subprocess.run([sys.executable, ev, "--pred_path", p], capture_output=True, text=True)
        vals = {}
        for line in r.stdout.splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                try:
                    vals[parts[0].strip()] = float(parts[1])
                except ValueError:
                    pass
        rep[name] = vals
        print(name, vals, r.stderr[-500:] if r.returncode else "", flush=True)
    json.dump(rep, open(os.path.join(OUT, "capid_native.json"), "w"), indent=1)
    print("CAPIDNATIVE_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["opf", "opfsmoke", "capid", "capidnative"])
    ap.add_argument("--sets", default="peep:val,peep:tdev")
    a = ap.parse_args()
    {"opf": cmd_opf, "opfsmoke": cmd_opfsmoke, "capid": cmd_capid, "capidnative": cmd_capidnative}[a.cmd](a)


if __name__ == "__main__":
    main()

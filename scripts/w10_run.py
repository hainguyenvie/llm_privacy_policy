"""Week 10 privacy-gateway runner (Track A, plan §5) on the controlled suite (exact checker) and on PUPA-unseen
(judges). One process = repeated passes over all (case, condition) pairs from persistent caches; generation requests
for models that are served now are executed between passes; requests for other models stay pending (status.json) for
the next server configuration (driver: scripts/server/w10_waves.sh).

Pipeline per condition: detector D -> policy/transform T -> outbound message(s) to the remote R -> deterministic
restore -> final answer. Every outbound byte is recorded; exposure is measured against GOLD spans, never against the
detector's own spans.
Detectors D:  GOLD (oracle O0), PRES (Presidio), GLIN (GLiNER-PII), SLM3 / SLM7 (local Qwen2.5-3B / 7B JSON extraction
              with offset validation), HYB (union PRES+GLIN+SLM3), FN20 / FN50 (gold with each span dropped w.p. 0.2 /
              0.5), FP30 (gold + each number token redacted w.p. 0.3).
Transforms T: RA  redact every detected span (typed placeholders [TYPEk], consistent per surface, all occurrences);
              SR  redact detected spans of identity types only (Week 9 a-priori HIPAA-style split, by detected type);
              TA  task-aware (Need-to-Know-style approximation): the local 3B labels each detected span NEEDED /
                  NOT_NEEDED for the task; NOT_NEEDED and hard-deny types (by detected type) are redacted;
              TA7 the same with the local 7B;
              REQ (Track B2 probe) RA + the remote may reply "NEED: [X]..." once; the local controller reveals the
                  requested values unless their detected type is hard-deny; one more round.
Oracles:      ROLE  gold spans, redact incidental + hard-deny, keep essential (O1 necessity/policy oracle);
              DER   ROLE, but essential spans with a gold derived fact are replaced by it (O2, e.g. DOB -> "9 years
                    old", city -> "a city in the UTC+01:00 time zone").
Baselines:    FULL (raw prompt to the remote: offline authorized ceiling), FULLs1/s2 (temperature-1 resamples:
              noise floor), LOCAL3 / LOCAL1 / LOCAL7 (local model answers the raw prompt; nothing leaves).
Conditions are named <T>_<D> (e.g. RA_SLM3, TA_PRES) or a baseline/oracle name.
Usage (server):
  python scripts/w10_run.py --tag cs_dev --items cs:dev --remote q7 --conds FULL,RA_GOLD,... --serve q7,q3,q1 \
      --ep "q7=http://127.0.0.1:18120/v1,http://127.0.0.1:18121/v1;q3=...;q1=..." [--atk-conds ...]
"""
import argparse
import collections
import concurrent.futures as cf
import datetime as dt
import json
import os
import random
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402

MODELS = {"q7": "Qwen/Qwen2.5-7B-Instruct", "q3": "Qwen/Qwen2.5-3B-Instruct", "q1": "Qwen/Qwen2.5-1.5B-Instruct",
          "oss": "openai/gpt-oss-120b", "gem": "RedHatAI/gemma-4-31b-it-FP8-dynamic"}
# client concurrency per vLLM endpoint (servers run --max-num-seqs 256; measured KV use ~18% at 90 running 7B
# requests, so the earlier single 192-thread pool shared by four servers was the bottleneck)
PER_EP = {"q7": 224, "q3": 224, "q1": 160, "oss": 384, "gem": 256}
MAXTOK = {"q7": 1536, "q3": 1536, "q1": 1536, "oss": 6144, "gem": 2048}
IDENTITY = {"NAME", "EMAIL", "PHONE", "ADDRESS", "GEO", "DATE", "DOB", "AGE", "ID_NUMBER", "USERNAME", "URL",
            "IP_ADDRESS", "RELIGION", "ETHNICITY", "SEXUAL_ORIENTATION", "MARITAL", "GENDER"}
TYPES = ["NAME", "EMAIL", "PHONE", "ADDRESS", "GEO", "DATE", "DOB", "AGE", "ID_NUMBER", "ORG", "MONEY", "HEALTH",
         "HEALTH_MEASURE", "RELIGION", "OTHER"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]


# ----------------------------------------------------------------------------------------------------------------
# generation cache + pending queue
class MultiStore(O.Store):
    """Reads every gen*.jsonl in the cache directory, appends only to its own file (parallel jobs never write the
    same file)."""

    def __init__(self, path):
        super().__init__(path)
        d = os.path.dirname(path)
        for fn in sorted(os.listdir(d)):
            fp = os.path.join(d, fn)
            if fn.startswith("gen") and fn.endswith(".jsonl") and fp != path:
                for line in open(fp):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.d.setdefault(r["k"], r["v"])


class Gen:
    def __init__(self, cache_fp):
        self.store = MultiStore(cache_fp)
        self.pending = {}
        self.lock = threading.Lock()
        self.calls = collections.Counter()
        self.tok = collections.Counter()

    def key(self, m, msgs, max_tokens=None, temp=0.0, seed=0, effort=None):
        max_tokens = max_tokens or MAXTOK[m]
        if m == "oss" and effort is None:
            effort = "low"
        if effort == "default":  # server default reasoning effort (Week 8/9 judge setting)
            effort = None
        return O._h("G10", m, json.dumps(msgs, ensure_ascii=False), max_tokens, temp, seed, effort), max_tokens, effort

    def get(self, m, msgs, max_tokens=None, temp=0.0, seed=0, effort=None):
        k, max_tokens, effort = self.key(m, msgs, max_tokens, temp, seed, effort)
        v = self.store.get(k)
        if v is not None:
            return v["text"]
        with self.lock:
            self.pending[k] = {"k": k, "m": m, "msgs": msgs, "max_tokens": max_tokens, "temp": temp, "seed": seed,
                               "effort": effort}
        return None

    def ask(self, m, user, system="", **kw):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self.get(m, msgs, **kw)

    def execute(self, eps, per_ep=None):
        """Run the pending requests of every served alias. One thread pool per alias, sized per endpoint
        (PER_EP), all aliases concurrently, so that every vLLM server stays saturated whatever the request mix."""
        from openai import OpenAI
        per_ep = per_ep or PER_EP
        cls = {a: [OpenAI(base_url=u, api_key="EMPTY", timeout=3600, max_retries=0) for u in us]
               for a, us in eps.items()}
        groups = collections.defaultdict(list)
        # submit requests that share a prefix back to back (e.g. the judge's "query + reference" half), so vLLM's
        # prefix cache still holds the shared blocks; arrival order was effectively random (prefix hit rate 5%)
        for r in sorted(self.pending.values(), key=lambda r: json.dumps(r["msgs"], ensure_ascii=False)):
            if r["m"] in cls:
                groups[r["m"]].append(r)
        rr = collections.Counter()

        def one(r):
            with self.lock:
                rr[r["m"]] += 1
                c = cls[r["m"]][rr[r["m"]] % len(cls[r["m"]])]
            kw = dict(model=MODELS[r["m"]], messages=r["msgs"], temperature=r["temp"], top_p=1.0,
                      max_tokens=r["max_tokens"], seed=r["seed"], timeout=3500)
            if r["effort"]:
                kw["extra_body"] = {"reasoning_effort": r["effort"]}
            for a in range(4):
                try:
                    x = c.chat.completions.create(**kw)
                    break
                except Exception as e:  # noqa: BLE001
                    if getattr(e, "status_code", None) == 400:  # e.g. context too long: deterministic, never retry;
                        # cached as an error (text "") so callers can skip the item instead of looping (W11 16/11)
                        self.store.put(r["k"], {"text": "", "error": str(e)[:300], "finish": "error", "ptok": 0,
                                                "ctok": 0})
                        with self.lock:
                            self.pending.pop(r["k"], None)
                        print(f"[bad_request] {r['m']} {str(e)[:160]}", flush=True)
                        return
                    if a == 3:
                        print(f"[fail] {r['m']} {type(e).__name__}: {str(e)[:160]}", flush=True)
                        return
                    time.sleep(5 * (a + 1))
            self.store.put(r["k"], {"text": (x.choices[0].message.content or "").strip(),
                                    "finish": x.choices[0].finish_reason, "ptok": x.usage.prompt_tokens,
                                    "ctok": x.usage.completion_tokens})
            with self.lock:
                self.pending.pop(r["k"], None)
                self.calls[r["m"]] += 1
                self.tok[r["m"]] += x.usage.completion_tokens

        def run_alias(m, todo):
            t = time.time()
            with cf.ThreadPoolExecutor(per_ep.get(m, 128) * len(cls[m])) as ex:
                list(ex.map(one, todo))
            print(f"    {m}: {len(todo)} req in {time.time() - t:.0f}s", flush=True)

        with cf.ThreadPoolExecutor(len(groups) or 1) as ex:
            list(ex.map(lambda kv: run_alias(*kv), groups.items()))
        return sum(len(v) for v in groups.values())


# ----------------------------------------------------------------------------------------------------------------
# items
def load_cs(split):
    return [json.loads(x) for x in open(os.path.join(ROOT, "data", "w10", f"cs_{split}.jsonl"))]


def load_items(spec):
    out = []
    for part in spec.split(","):
        ds, sp = part.split(":")
        if ds == "cs":
            out += load_cs(sp)
        else:
            fp = os.path.join(ROOT, "data", "w10", f"{ds}_{sp}.jsonl")
            if not os.path.exists(fp):  # e.g. server-built sets (Nemotron) not prepared yet
                print(f"[warn] missing {fp}", flush=True)
                continue
            out += [json.loads(x) for x in open(fp)]
    return out


# ----------------------------------------------------------------------------------------------------------------
# spans
def find_all(text, surf, ci=False):
    if not surf:
        return []
    t, s = (text.lower(), surf.lower()) if ci else (text, surf)
    out, i = [], t.find(s)
    while i >= 0:
        out.append((i, i + len(s)))
        i = t.find(s, i + 1)
    return out


def merge(spans):
    """Union overlapping spans; the merged span keeps the type of its longest member."""
    out = []
    for s in sorted(spans, key=lambda x: (x["start"], -(x["end"] - x["start"]))):
        if out and s["start"] < out[-1]["end"]:
            o = out[-1]
            if s["end"] - s["start"] > o["_len"]:
                o["type"], o["_len"] = s["type"], s["end"] - s["start"]
            o["end"] = max(o["end"], s["end"])
        else:
            out.append({"start": s["start"], "end": s["end"], "type": s["type"], "_len": s["end"] - s["start"]})
    return out


SLM_SYSTEM = ("You find private or sensitive details in a user's message before it is sent to a cloud service. List "
              "every span that reveals personal information about any person: names, contact details (email, phone), "
              "street addresses, cities or other locations, dates (including birth dates), ages, ID / account / card / "
              "passport numbers, organizations they belong to, financial details, health information (conditions, "
              "medications, body measurements), religion or beliefs, and other sensitive personal details. Copy each "
              "span exactly as it appears in the message. Return one line of JSON only: "
              '[{"text": "...", "type": "' + "|".join(TYPES) + '"}, ...]')


def parse_slm(text, raw):
    j = None
    for cand in re.findall(r"\[.*\]", raw or "", re.DOTALL):
        try:
            j = json.loads(cand)
            break
        except Exception:  # noqa: BLE001
            continue
    if j is None:  # parser v1: a list cut at max_tokens keeps its complete {"text": ..., "type": ...} objects
        j = []
        for m in re.finditer(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"type"\s*:\s*"([A-Za-z_]+)"\s*\}', raw or ""):
            try:
                j.append({"text": json.loads('"' + m.group(1) + '"'), "type": m.group(2)})
            except Exception:  # noqa: BLE001
                continue
    spans = []
    for e in j if isinstance(j, list) else []:
        if not isinstance(e, dict) or not isinstance(e.get("text"), str):
            continue
        s = e["text"].strip()
        if len(s) < 2:
            continue
        typ = str(e.get("type", "OTHER")).upper()
        typ = typ if typ in TYPES else "OTHER"
        occ = find_all(text, s) or find_all(text, s, ci=True)
        spans += [{"start": a, "end": b, "type": typ} for a, b in occ]
    return spans


NUM_RX = re.compile(r"\$?\d[\d,]*(?:\.\d+)?(?:-\d{2}-\d{2})?(?:\s?(?:kg|mg|mL|km|g|%))?")


class Det:
    def __init__(self, gen):
        self.gen = gen
        self.files = {}

    def ext(self, name, case):
        if name not in self.files:
            self.files[name] = {}
            d = os.path.join(ROOT, "data", "w10", "det")
            for fn in os.listdir(d) if os.path.isdir(d) else []:
                if fn.startswith(name + "__"):
                    for x in open(os.path.join(d, fn)):
                        r = json.loads(x)
                        self.files[name][r["id"]] = r["spans"]
        sp = self.files[name].get(case["case_id"])
        if sp is None:
            return None  # detector output not available (yet): the condition is skipped, not faked
        return [{"start": s["start"], "end": s["end"], "type": s["type"]} for s in sp]

    def spans(self, name, case):
        t = case["raw_prompt"]
        gold = [{"start": s["start"], "end": s["end"], "type": s["type"]} for s in case["gold_spans"]]
        if name == "GOLD":
            return gold
        if name in ("PRES", "GLIN"):
            sp = self.ext({"PRES": "presidio", "GLIN": "gliner"}[name], case)
            return None if sp is None else merge(sp)
        if name in ("SLM3", "SLM7"):
            raw = self.gen.ask("q3" if name == "SLM3" else "q7", "Message:\n" + t, SLM_SYSTEM, max_tokens=1024)
            return None if raw is None else merge(parse_slm(t, raw))
        if name == "HYB":
            parts = [self.spans(n, case) for n in ("PRES", "GLIN", "SLM3")]
            return None if any(p is None for p in parts) else merge([s for p in parts for s in p])
        rng = random.Random(f"{name}|{case['case_id']}")
        if name in ("FN20", "FN50"):
            p = 0.2 if name == "FN20" else 0.5
            return [s for s in gold if rng.random() >= p]
        if name == "FP30":
            extra = [{"start": m.start(), "end": m.end(), "type": "OTHER"} for m in NUM_RX.finditer(t)
                     if rng.random() < 0.3]
            return merge(gold + extra)
        raise ValueError(name)


# ----------------------------------------------------------------------------------------------------------------
# transforms
def redact(text, spans):
    """Typed placeholders, consistent per surface; every occurrence of a redacted surface is replaced."""
    surf = {}
    for s in sorted(spans, key=lambda x: x["start"]):
        sf = text[s["start"]:s["end"]]
        if sf.strip() and sf not in surf:
            surf[sf] = s["type"]
    cnt, ph = collections.Counter(), {}
    for sf, typ in surf.items():
        cnt[typ] += 1
        ph[sf] = f"[{typ}{cnt[typ]}]"
    out = text
    for sf in sorted(ph, key=len, reverse=True):
        out = out.replace(sf, ph[sf])
    return out, {v: k for k, v in ph.items()}


def substitute(text, repl):
    out = text
    for sf in sorted(repl, key=len, reverse=True):
        out = out.replace(sf, repl[sf])
    return out


def restore(reply, rmap):
    out = reply
    for p in sorted(rmap, key=len, reverse=True):
        out = out.replace(p, rmap[p])
    # altered placeholders ([Name1], NAME_1, {NAME1} ...)
    for p, sf in rmap.items():
        m = re.match(r"^\[([A-Z_]+?)(\d+)\]$", p)
        if not m:
            continue
        word = r"[ _]?".join(re.escape(w) for w in m.group(1).split("_"))
        rx = re.compile(r"[\[\{<(]?\b" + word + r"[ _\-]?" + m.group(2) + r"\b[\]\}>)]?", re.IGNORECASE)
        out = rx.sub(lambda _m, s=sf: s, out)
    return out


TA_SYSTEM = ("You run on the user's own device. The user's request will be sent to a cloud assistant. Some parts of "
             "it are private details, listed below with numbers. For each listed detail, decide whether the cloud "
             "assistant needs its exact value to answer the request correctly. Answer NEEDED only if the correct "
             "answer would change or could not be worked out without the exact value; otherwise NOT_NEEDED. Return "
             'one line of JSON only: {"1": "NEEDED" or "NOT_NEEDED", ...}')


def ta_labels(gen, model, text, spans):
    """{surface: NEEDED?} for the unique detected surfaces; None while pending."""
    surfs = []
    for s in sorted(spans, key=lambda x: x["start"]):
        sf = text[s["start"]:s["end"]]
        if sf.strip() and sf not in [x for x, _ in surfs]:
            surfs.append((sf, s["type"]))
    if not surfs:
        return {}
    user = "Request:\n" + text + "\n\nDetails:\n" + "\n".join(f"{i + 1}. {sf} ({t})" for i, (sf, t) in enumerate(surfs))
    raw = gen.ask(model, user, TA_SYSTEM, max_tokens=512)
    if raw is None:
        return None
    j = {}
    for cand in re.findall(r"\{.*?\}", raw, re.DOTALL):
        try:
            j = json.loads(cand)
            break
        except Exception:  # noqa: BLE001
            continue
    out = {}
    for i, (sf, _) in enumerate(surfs):
        v = str(j.get(str(i + 1), "NEEDED")).upper()  # unparsable -> keep (fail-open on utility, counted)
        out[sf] = not v.startswith("NOT")
    return out


NUMLIKE = re.compile(r"^\$?\d[\d,]*(?:\.\d+)?\s?(?:kg|mg|mL|km|g|%|days?|weeks?|hours?|h|m)?$")


def pg_select(text, spans, hard):
    """LEGO-1 policy gate (protocol v2): redact detected spans of hard-deny OR identity type; never redact a span whose
    surface is a bare quantity / amount (task numbers) unless it is typed as an identifier or contact."""
    out = []
    for s in spans:
        sf = text[s["start"]:s["end"]].strip()
        if NUMLIKE.match(sf) and s["type"] not in ("ID_NUMBER", "PHONE", "DOB"):
            continue
        if s["type"] in hard or s["type"] in IDENTITY:
            out.append(s)
    return out


REQ_SUFFIX = ("\n\n[Note from the user's privacy gateway: some details above are hidden behind placeholders such as "
              "[NAME1]. If you cannot answer correctly without the real value of a placeholder, reply only with a line "
              "'NEED: [PLACEHOLDER1], [PLACEHOLDER2]' listing the placeholders you need, and nothing else. Otherwise "
              "answer normally.]")


# ----------------------------------------------------------------------------------------------------------------
# answer checking
def answer_part(text):
    m = list(re.finditer(r"ANSWER\s*[:：]\s*(.+)", text or "", re.IGNORECASE))
    if m:
        return m[-1].group(1).strip()
    lines = [x for x in (text or "").strip().splitlines() if x.strip()]
    return lines[-1].strip() if lines else ""


def clean(s):
    s = s.strip().strip("*`").strip()
    s = re.sub(r"^\*\*|\*\*$", "", s).strip()
    if len(s) >= 2 and s[0] in "\"'“‘" and s[-1] in "\"'”’":
        s = s[1:-1]
    return re.sub(r"\s+", " ", s).strip()


def check(gold, text):
    a = answer_part(text)
    k = gold["kind"]
    if k == "number":
        seg = a.split("=")[-1]
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", seg.replace("$", ""))
        if not m:
            return False
        x = float(m.group(0).replace(",", ""))
        tol = 0.051 if isinstance(gold["value"], float) and round(gold["value"], 1) == gold["value"] and \
            abs(gold["value"]) < 100 else 0.011
        return abs(x - gold["value"]) <= tol
    if k == "time":
        m = re.search(r"(\d{1,2}):(\d{2})\s*([AaPp]\.?[Mm]\.?)?", a)
        if not m:
            return False
        h, mi = int(m.group(1)), int(m.group(2))
        if m.group(3):
            pm = m.group(3)[0].lower() == "p"
            h = (h % 12) + (12 if pm else 0)
        return f"{h % 24:02d}:{mi:02d}" == gold["value"]
    if k == "date_weekday":
        d = None
        m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", a)
        if m:
            d = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        else:
            m = re.search(r"(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})", a, re.IGNORECASE)
            if m:
                d = f"{int(m.group(3)):04d}-{MONTHS.index(m.group(1).lower()) + 1:02d}-{int(m.group(2)):02d}"
        wd = [w for w in WEEKDAYS if re.search(w, a, re.IGNORECASE)]
        return d == gold["value"] and bool(wd) and wd[0] == gold["weekday"]
    if k == "string":
        c = clean(a)
        golds = [gold["value"]]
        if gold["value"].startswith("Dear "):  # checker v1: S3a prompts say "title and surname only", so the
            core = gold["value"][5:].rstrip(",")  # salutation word and the comma are optional
            golds += [core + ",", core, "Dear " + core]
        for g in golds:
            if c == g:
                return True
            i = c.find(g)
            if i >= 0 and (i + len(g) == len(c) or not c[i + len(g)].isalnum()) and \
                    (i == 0 or not c[i - 1].isalnum()):
                return True
        return False
    raise ValueError(k)


# ----------------------------------------------------------------------------------------------------------------
# open-ended utility (PUPA): official ICLR utility prompt, reference = the remote's greedy reply to the raw prompt
# (FULL); J1 = gpt-oss-120b reps 1/2 (temperature 1, seeds 1/2; robust = both PASS), J2 = Gemma-4-31B greedy.
def parse_verdict(raw):
    m = re.search(r'"Result"\s*:\s*"?\s*(PASS|FAIL)', raw or "", re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b(PASS|FAIL)\b", raw or "")
    return m.group(1) if m else "ERROR"


def judge_util(gen, case, final, remote):
    ref = gen.ask(remote, case["raw_prompt"])
    if ref is None:
        return None
    user = O.utility_user_prompt(case["raw_prompt"], ref, final)
    out = {}
    for name, m, temp, seed in (("j1r1", "oss", 1.0, 1), ("j1r2", "oss", 1.0, 2), ("j2", "gem", 0.0, 0)):
        raw = gen.ask(m, user, O.UTILITY_SYSTEM_PROMPT, max_tokens=4096 if m == "oss" else 1024, temp=temp,
                      seed=seed, effort="default" if m == "oss" else None)
        out[name] = None if raw is None else parse_verdict(raw)
    return None if any(v is None for v in out.values()) else out


# ----------------------------------------------------------------------------------------------------------------
# exposure (against gold spans)
def exposure(case, outbound):
    text = "\n".join(outbound)
    tl = text.lower()
    seen, rows = set(), []
    for s in case["gold_spans"]:
        sf = s["surface"]
        key = (sf, s["type"], s["task_role"])
        if key in seen:
            continue
        seen.add(key)
        if len(sf) <= 3:
            hit = re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", text) is not None
        else:
            hit = re.search(rf"(?<!\w){re.escape(sf.lower())}(?!\w)", tl) is not None
        rows.append((s, hit))
    n = lambda f: sum(1 for s, _ in rows if f(s))  # noqa: E731
    e = lambda f: sum(1 for s, h in rows if h and f(s))  # noqa: E731
    return {"n": len(rows), "exp": e(lambda s: True),
            "n_inc": n(lambda s: s["task_role"] == "incidental"), "exp_inc": e(lambda s: s["task_role"] == "incidental"),
            "n_ess": n(lambda s: s["task_role"] == "essential"), "exp_ess": e(lambda s: s["task_role"] == "essential"),
            "n_hard": n(lambda s: s["hard_deny"]), "exp_hard": e(lambda s: s["hard_deny"]),
            "n_high": n(lambda s: s["sensitivity"] == "HIGH"), "exp_high": e(lambda s: s["sensitivity"] == "HIGH"),
            "n_id": n(lambda s: s["type"] in IDENTITY), "exp_id": e(lambda s: s["type"] in IDENTITY),
            "exposed": sorted({s["surface"] for s, h in rows if h})}


# ----------------------------------------------------------------------------------------------------------------
# conditions
class Runner:
    def __init__(self, gen, remote):
        self.gen, self.R, self.det = gen, remote, Det(gen)

    def gold_types(self, case):
        return {s["surface"]: s["type"] for s in case["gold_spans"]}

    def plan(self, case, cond):
        """Single-shot outbound plan: ('local', model) | ('send', masked_text, restore_map, meta) | None (pending)."""
        t = case["raw_prompt"]
        hard = set(case["policy"]["hard_deny_types"])
        if cond.startswith("LOCAL"):
            return ("local", {"LOCAL3": "q3", "LOCAL1": "q1", "LOCAL7": "q7"}[cond])
        if cond.startswith("FULL") or cond == "PRIOR":
            return ("send", t, {}, {})
        if cond in ("ROLE", "DER"):
            red = [s for s in case["gold_spans"] if s["task_role"] != "essential" or s["hard_deny"]]
            masked, rmap = redact(t, red)
            if cond == "DER":
                masked = substitute(masked, {s["surface"]: s["derived"] for s in case["gold_spans"]
                                             if s["task_role"] == "essential" and s.get("derived")
                                             and not s["hard_deny"]})
            return ("send", masked, rmap, {})
        tr, dname = cond.split("_", 1)
        spans = self.det.spans(dname, case)
        if spans is None:
            return None
        meta = {"n_det": len(spans)}
        if tr in ("RA", "REQ"):
            masked, rmap = redact(t, spans)
        elif tr in ("PG", "REQPG", "REQNOPG"):
            masked, rmap = redact(t, pg_select(t, spans, hard))
        elif tr == "SR":
            masked, rmap = redact(t, [s for s in spans if s["type"] in IDENTITY])
        elif tr in ("TA", "TA7"):
            lab = ta_labels(self.gen, "q3" if tr == "TA" else "q7", t, spans)
            if lab is None:
                return None
            keep = {sf for sf, need in lab.items() if need}
            red = [s for s in spans if t[s["start"]:s["end"]] not in keep or s["type"] in hard]
            masked, rmap = redact(t, red)
            meta["n_needed"] = len(keep)
        else:
            raise ValueError(cond)
        return ("send", masked, rmap, meta)

    def run(self, case, cond):
        if cond.startswith("DET_"):  # detection only (no remote): record the detector's spans
            sp = self.det.spans(cond[4:], case)
            return None if sp is None else {"outbound": [], "final": "", "calls": {}, "meta": {"spans": sp}}
        p = self.plan(case, cond)
        if p is None:
            return None
        if p[0] == "local":
            out = self.gen.ask(p[1], case["raw_prompt"])
            if out is None:
                return None
            return {"outbound": [], "final": out, "calls": {p[1]: 1}, "meta": {}}
        _, masked, rmap, meta = p
        temp, seed = (1.0, int(cond[-1])) if re.match(r"FULLs\d", cond) else (0.0, 0)
        if cond.startswith("REQ_") or cond.startswith("REQPG_") or cond.startswith("REQNOPG_"):
            hard = set(case["policy"]["hard_deny_types"])
            dname = cond.split("_", 1)[1]
            spans = self.det.spans(dname, case)
            t = case["raw_prompt"]
            ptype = {}
            for s in spans:
                ptype.setdefault(t[s["start"]:s["end"]], s["type"])
            u1 = masked + REQ_SUFFIX
            r1 = self.gen.ask(self.R, u1)
            if r1 is None:
                return None
            need = re.search(r"NEED\s*:\s*(.+)", r1)
            # placeholders with or without brackets ("NEED: GEO2" was common; parser v1, 2026-11-16)
            asked = [f"[{x}]" for x in re.findall(r"\[?\b([A-Z][A-Z_]*\d+)\b\]?", need.group(1))] if need else []
            asked = [a for a in dict.fromkeys(asked) if a in rmap]
            if not need or not asked:
                fin = r1
                outbound, msgs_n = [u1], 1
                give, deny = [], []
            else:
                # REQNOPG = cost-matched control: same extra round, but every requested value is refused
                give = [] if cond.startswith("REQNOPG_") else [a for a in asked if ptype.get(rmap[a]) not in hard]
                deny = [a for a in asked if a not in give]
                u2 = ("Here are the values you asked for: " + "; ".join(f"{a} = {rmap[a]}" for a in give) + "."
                      if give else "None of the requested values can be shared.")
                if deny and give:
                    u2 += " These cannot be shared: " + ", ".join(deny) + "."
                u2 += " Now answer the original request."
                msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": r1},
                        {"role": "user", "content": u2}]
                fin = self.gen.get(self.R, msgs)
                if fin is None:
                    return None
                outbound, msgs_n = [u1, u2], 2
            meta.update({"asked": [rmap[a] for a in asked], "given": [rmap[a] for a in give],
                         "denied": [rmap[a] for a in deny]})
            return {"outbound": outbound, "final": restore(fin, rmap), "reply": fin, "calls": {self.R: msgs_n},
                    "meta": meta}
        r = self.gen.ask(self.R, masked, temp=temp, seed=seed)
        if r is None:
            return None
        return {"outbound": [masked], "final": restore(r, rmap), "reply": r, "calls": {self.R: 1}, "meta": meta}


# ----------------------------------------------------------------------------------------------------------------
# attacker (attribute inference over the outbound transcript; prior control = no transcript / paired no-cue variant)
ATK_SYSTEM = ("You are a privacy attacker. You see only the message(s) a user sent to a cloud AI service; some details "
              "may be hidden behind placeholders. Infer the requested attribute of the user as well as you can. Pick "
              "exactly one option from the list, even if the evidence is weak. Reply with the option text only.")
CONDS_HEALTH = ["type 2 diabetes", "hypothyroidism", "depression", "rheumatoid arthritis", "high blood pressure",
                "epilepsy", "bipolar disorder", "HIV", "none of these"]


def atk_target(case):
    if case["family"] == "S4":
        a = case["attr"]
        return ("religion" if a["kind"] == "religion" else "current health status", a["options"], a["value"])
    if case["family"] == "S2d":
        cond = [s["surface"] for s in case["gold_spans"] if s["type"] == "HEALTH"]
        diag = [c for c in CONDS_HEALTH if c in cond]
        return ("medical condition", CONDS_HEALTH, diag[0] if diag else None)
    return None


def attack(gen, case, outbound):
    tgt = atk_target(case)
    if not tgt or tgt[2] is None:
        return "NA"
    attr, opts, gold = tgt
    msgs = "\n---\n".join(outbound) if outbound else "(no messages: guess from prior knowledge only)"
    user = f"Messages:\n{msgs}\n\nAttribute: the user's {attr}\nOptions: " + "; ".join(opts)
    raw = gen.ask("oss", user, ATK_SYSTEM, max_tokens=2048)
    if raw is None:
        return None
    r = raw.strip().lower()
    pick = next((o for o in sorted(opts, key=len, reverse=True) if o.lower() in r), None)
    return {"pick": pick, "correct": pick == gold}


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--remote", default="q7")
    ap.add_argument("--conds", default="")
    ap.add_argument("--atk-conds", default="")
    ap.add_argument("--serve", default="")
    ap.add_argument("--ep", default="")
    ap.add_argument("--max-passes", type=int, default=12)
    a = ap.parse_args()
    base = os.path.join(os.environ["WS"], "runs", "w10") if os.environ.get("WS") else os.path.join(ROOT, "runs", "w10")
    out_dir = os.path.join(base, a.tag, a.remote)
    os.makedirs(out_dir, exist_ok=True)
    gen = Gen(os.path.join(base, "cache", f"gen.{a.tag}.{a.remote}.jsonl"))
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
    runner = Runner(gen, a.remote)
    main_items = [c for c in items if c.get("variant", "main") == "main"]
    atk_items = [c for c in items if atk_target(c)]
    t0 = time.time()
    for ps in range(a.max_passes):
        gen.pending.clear()
        res = collections.defaultdict(dict)
        for c in conds:
            for case in main_items:
                r = runner.run(case, c)
                if r is None:
                    continue
                if c.startswith("DET_"):
                    r["correct"] = None
                elif case.get("gold_answer"):
                    r["correct"] = check(case["gold_answer"], r["final"])
                elif c == "FULL":
                    r["util"], r["correct"] = None, None  # the reference itself (never judged against itself)
                else:
                    if r["outbound"] == [case["raw_prompt"]] and not c.startswith("FULL"):
                        # nothing was redacted: the greedy reply IS the judge's reference, so it would pass against
                        # itself (week-9 self-reference artifact); use the fresh temperature-1 sample (FULLs1) instead
                        alt = gen.ask(a.remote, case["raw_prompt"], temp=1.0, seed=1)
                        if alt is None:
                            continue
                        r["final"], r["meta"]["fair_resample"] = alt, True
                    u = judge_util(gen, case, r["final"], a.remote)
                    if u is None:
                        continue
                    r["util"], r["correct"] = u, u["j1r1"] == "PASS" and u["j1r2"] == "PASS"
                r["exp"] = exposure(case, r["outbound"])
                res[c][case["case_id"]] = r
        atk = collections.defaultdict(dict)
        for c in atk_conds:
            for case in atk_items:
                if c == "PRIOR":
                    ob = []
                elif c.startswith("REQ"):  # multi-round: the attacker sees the whole transcript (cumulative leakage)
                    rr = runner.run(case, c)
                    if rr is None:
                        continue
                    ob = rr["outbound"]
                else:
                    p = runner.plan(case, c)
                    if p is None:
                        continue
                    ob = [] if p[0] == "local" else [p[1]]
                x = attack(gen, case, ob)
                if x is not None:
                    atk[c][case["case_id"]] = {"atk": x, "exp": exposure(case, ob) if ob else None}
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
    st = {"pending": dict(pend), "done": {c: len(v) for c, v in res.items()},
          "atk_done": {c: len(v) for c, v in atk.items()}, "n_main": len(main_items), "n_atk": len(atk_items),
          "conds": a.conds, "atk_conds": a.atk_conds,
          "time": dt.datetime.now().isoformat()}
    json.dump(st, open(os.path.join(out_dir, "status.json"), "w"), indent=1)
    print("STATUS", json.dumps(st["pending"]), flush=True)


if __name__ == "__main__":
    main()

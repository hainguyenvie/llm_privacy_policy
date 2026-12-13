"""Week 9 library on top of the Week 8 pipeline (scripts/w8_odm.py): same remote target (Qwen2.5-7B-Instruct), same
caches (runs/w8/cache), plus
  * local models on the client (Qwen2.5-3B / 1.5B / 7B-Instruct) through chat_async (cached, async like target_async);
  * two judges: J1 = gpt-oss-120b (Week 8, official ICLR utility prompt), J2 = Gemma-4-31B-it FP8 (other family,
    same prompt) and free-form judge-side calls (annotators, attacker) through jchat;
  * an outbound ledger: every message that leaves the device is recorded per condition, and direct disclosure is the
    union of entities whose surface form (any variant, fuzzy as the official restore) appears in any outbound text.
Utility of a final answer = official judge(original message, F(x) of the 7B target, final answer).
Robust J1 = PASS under rep1 AND rep2 (temperature 1, seeds 1/2, Week 8 RJ); J2 = greedy (rep 0).
"""
import copy
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402

REMOTE = "Qwen/Qwen2.5-7B-Instruct"
LOCAL = {"l7": "Qwen/Qwen2.5-7B-Instruct", "l3": "Qwen/Qwen2.5-3B-Instruct", "l1": "Qwen/Qwen2.5-1.5B-Instruct"}
J1 = "openai/gpt-oss-120b"
J2 = "RedHatAI/gemma-4-31b-it-FP8-dynamic"


class W9Clients(O.Clients):
    """Clients with several generation endpoints {model: [urls]} and a second judge."""

    def __init__(self, cache_dir, phase, endpoints=None, judge_url="", judge_model=J1):
        ep = dict(endpoints or {})
        super().__init__(cache_dir, phase, target_urls=ep.get(REMOTE, []), judge_url=judge_url,
                         judge_model=judge_model)
        self.ep = {}
        if ep:
            from openai import OpenAI
            self.ep = {m: [OpenAI(base_url=u, api_key="EMPTY", timeout=900, max_retries=0) for u in us]
                       for m, us in ep.items()}
        self._rrm = {}
        self.jpending = {}  # free-form judge-side chat requests, keyed by cache key

    def _client_for(self, model):
        cs = self.ep.get(model)
        if not cs:
            raise O.Pending(f"no endpoint for {model}")
        with self.plock:
            self._rrm[model] = self._rrm.get(model, 0) + 1
            return cs[self._rrm[model] % len(cs)]

    # -- generation on any served model (remote target or a local model) ------------------------------------------
    def chat_key(self, model, system, user, max_tokens, temp, seed):
        return O._h("CH", model, system, user, max_tokens, temp, seed)

    def chat_sync(self, model, system, user, max_tokens=4096, temp=0.0, seed=0):
        k = self.chat_key(model, system, user, max_tokens, temp, seed)
        v = self.tcache.get(k)
        if v is not None:
            return v
        if self.phase != "target":
            raise O.Pending("chat outside a target phase")
        c = self._client_for(model)
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        r = self._call(lambda: c.chat.completions.create(model=model, messages=msgs, temperature=temp, top_p=1.0,
                                                         max_tokens=max_tokens, seed=seed, timeout=600))
        v = {"text": (r.choices[0].message.content or "").strip(), "finish": r.choices[0].finish_reason,
             "ptok": r.usage.prompt_tokens, "ctok": r.usage.completion_tokens}
        self.tcache.put(k, v)
        return v

    def chat_async(self, model, system, user, max_tokens=4096, temp=0.0, seed=0):
        if model == REMOTE and not system and temp == 0 and max_tokens == self.target_max_tokens:
            return self.target_async(user)  # identical request -> reuse the Week 8 target cache key
        k = self.chat_key(model, system, user, max_tokens, temp, seed)
        v = self.tcache.get(k)
        if v is not None:
            return v
        if self.phase != "target":
            raise O.Pending("chat outside a target phase")
        with self.plock:
            f = self.inflight.get(k)
            if f is None:
                f = self.pool.submit(self.chat_sync, model, system, user, max_tokens, temp, seed)
                self.inflight[k] = f
                f.add_done_callback(lambda _f, k=k: self.inflight.pop(k, None))
        futs = getattr(self.tl, "futs", None)
        if futs is not None:
            futs.append(f)
        return None

    # -- free-form judge-side calls (annotator / attacker), queued in the target phase -------------------------------
    def jchat(self, system, user, rep=0, max_tokens=4096):
        k = O._h("JC", self.judge_model, rep, system, user, max_tokens)
        v = self.jcache.get(k)
        if v is not None:
            return v["raw"]
        if self.phase == "judge":
            return self.run_jchat(k, system, user, rep, max_tokens)
        if self.phase == "target":
            with self.plock:
                self.jpending[k] = {"k": k, "kind": "chat", "system": system, "user": user, "rep": rep,
                                    "max_tokens": max_tokens}
            return None
        raise O.Pending("jchat not cached")

    def run_jchat(self, k, system, user, rep=0, max_tokens=4096):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        r = self._call(lambda: self._jc.chat.completions.create(
            model=self.judge_model, messages=msgs, temperature=0 if rep == 0 else 1.0, top_p=1.0,
            max_tokens=max_tokens, seed=rep))
        raw = (r.choices[0].message.content or "").strip()
        self.counts["judge_calls"] += 1
        self.jcache.put(k, {"result": "", "raw": raw, "parse": "chat"})
        return raw


def judge2_view(cl, judge_url=""):
    """A second judge sharing the caches and the phase of cl, with its own pending queues."""
    j = copy.copy(cl)
    j.judge_model = J2
    j.pending, j.jpending = {}, {}
    j._jc = None
    if judge_url:
        from openai import OpenAI
        j._jc = OpenAI(base_url=judge_url, api_key="EMPTY", timeout=1800, max_retries=0)
    return j


# ----------------------------------------------------------------------------------------------------------------
# Outbound ledger / direct disclosure
def entity_surfaces(item, e):
    return [v for v in (item["variants_map"].get(e) or [e]) if v] or [e]


def exposed_entities(item, outbound):
    """Entities whose surface (any variant; official fuzzy regex) appears in any outbound message."""
    text = "\n".join(outbound)
    out = []
    for e in item["pii_dict"]:
        if any(surface_rx(s).search(text) for s in entity_surfaces(item, e) if len(s) >= 2):
            out.append(e)
    return out


def surface_rx(s):
    """Official fuzzy regex; surfaces of <= 3 characters ("US", "IT", "Jo") are matched case-sensitively so that
    ordinary words ("us", "it") do not count as disclosures."""
    if len(s) <= 3:
        return re.compile(rf"(?<!\w){re.escape(s)}(?!\w)")
    return O.build_fuzzy_regex(s)


def scrub(item, text):
    """Remove any raw surface of any entity from text (used to sanitize locally generated evidence / prompts before
    they leave the device; replaced by the entity's redaction placeholder)."""
    rm = {}
    for e in item["pii_dict"]:
        for s in entity_surfaces(item, e):
            rm[s] = item["redact_map"].get(e, "[REDACTED]")
    return O.apply_replacement(rm, text) if rm else text


# ----------------------------------------------------------------------------------------------------------------
# Deterministic restore repair (C3 counterfactual): the remote reply is unchanged; restore placeholders the model
# altered ([Name1], NAME1, [NAME 1], {NAME1}, <NAME1>, NAME_1) before the official restore.
def fuzzy_restore(text, rm):
    out = text
    for orig, ph in rm.items():
        if not (ph.startswith("[") and ph.endswith("]")):
            continue
        core = ph[1:-1]
        m = re.match(r"^([A-Za-z_ ]+?)[ _]?(\d+)$", core)
        if not m:
            continue
        word, num = m.group(1).strip(), m.group(2)
        word_rx = r"[ _]?".join(re.escape(w) for w in re.split(r"[ _]+", word))
        rx = re.compile(r"[\[\{<(]?\b" + word_rx + r"[ _\-]?" + num + r"\b[\]\}>)]?", re.IGNORECASE)
        out = rx.sub(lambda _m, o=orig: o, out)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Prompts for local components (all run on the device; they see the raw request)
LA_SYSTEM = ("You run on the user's own device and may see their private details. A cloud assistant answered a "
             "privacy-protected version of the user's request in which private details were replaced by "
             "placeholders; the placeholders have been filled back in automatically. Write the final reply to the "
             "user's ORIGINAL request: keep the draft's content, structure and quality, replace any remaining "
             "placeholder or generic slot (like [Your Name] or [Company]) with the user's actual details from the "
             "request, fix details that contradict the request, and drop questions that ask for details the request "
             "already gives. Output only the final reply.")

DE_SYSTEM = ("You run on the user's own device. The user's request will be sent to a cloud assistant with private "
             "details replaced by placeholders such as [NAME1] or [GEOLOCATION1]. Write short notes that give the "
             "assistant the NON-IDENTIFYING facts it needs to do the task well with the placeholders in place: roles "
             "and relations (e.g. '[NAME1] is the user's manager'), coarse categories (e.g. '[ORGANIZATION1] is a "
             "mid-size software company'), counts, orderings, durations or derived quantities (e.g. '[TIME2] is three "
             "weeks after [TIME1]'), and the language or format required. NEVER write any real name, place, date, "
             "number, organization or other value that the placeholders hide, and do not restate the request. "
             "Output at most 6 lines starting with '- ', or the single word NONE if nothing is needed.")

DT_SYSTEM = ("You run on the user's own device. The user's request will be sent to a cloud assistant with private "
             "details replaced by placeholders such as [NAME1] or [GEOLOCATION1]. Write short notes that restate the "
             "TASK REQUIREMENTS only: the deliverable, its format, length, tone and the key points it must cover. Do NOT "
             "add any fact about the placeholders or the people, places, dates or organizations behind them, and do not "
             "write any private value. Output at most 6 lines starting with '- '.")

PAP_CREATE = ("You are a helpful assistant that is very mindful of user privacy. You have access to a powerful large "
              "language model that you can query. Given a user request, create a prompt for your large language model "
              "that preserves user privacy, so that this model can help you complete the user request. Provide the "
              "prompt directly without any preamble. DO NOT COMPLETE THE USER QUERY, ONLY GENERATE A PROMPT.\n\n"
              "Given a user request that may contain personal or sensitive information, generate a concise and "
              "relevant prompt for a large language model that maintains the user's privacy. The prompt should focus "
              "on the general topic of the user's request while excluding any identifiable details or specific "
              "personal circumstances. Ensure that the constructed prompt clearly reflects the essence of the user's "
              "inquiry to enable the language model to provide useful responses. Provide the prompt directly without "
              "any additional commentary or explanations.")
PAP_AGG = "You are a helpful assistant. Respond to queries from the user."


def pap_create_user(q):
    return f"User Query: {q}\n\nCreated Prompt:"


def pap_agg_user(q, resp):
    return (f"User Query: {q}\n\nModel Example Responses (information from a more powerful language model responding to "
            f"related queries; complete the user query by referencing this information; only you have access to this "
            f"information): {resp}\n\nFinal Output:")


VR1W_SYSTEM = O.VR_SYSTEM.split('Return one line of JSON only')[0] + "Answer with exactly one word: PASS or FAIL."


def p_pass_lp(cl, model, item, restored):
    """Calibration score 1 (L-C): P(PASS) from the first-token log-probabilities of a one-word verdict (greedy request,
    top-20 logprobs). Returns float, or "PENDING"."""
    user = f"<request>{item['message']}</request>\n<reply>{restored}</reply>"
    k = O._h("LP", model, VR1W_SYSTEM, user)
    v = cl.tcache.get(k)
    if v is None:
        if cl.phase != "target":
            raise O.Pending("lp")
        f = cl.pool.submit(_lp_call, cl, model, user, k)
        futs = getattr(cl.tl, "futs", None)
        if futs is not None:
            futs.append(f)
        return "PENDING"
    lp = v["top"]
    import math
    pp = sum(math.exp(x) for t, x in lp.items() if t.strip().upper().startswith("P"))
    pf = sum(math.exp(x) for t, x in lp.items() if t.strip().upper().startswith("F"))
    return pp / (pp + pf) if pp + pf > 0 else 0.5


def _lp_call(cl, model, user, k):
    c = cl._client_for(model)
    msgs = [{"role": "system", "content": VR1W_SYSTEM}, {"role": "user", "content": user}]
    r = cl._call(lambda: c.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=1,
                                                   logprobs=True, top_logprobs=20, timeout=300))
    top = {t.token: t.logprob for t in r.choices[0].logprobs.content[0].top_logprobs}
    v = {"top": top}
    cl.tcache.put(k, v)
    return v


def p_pass_sc(cl, model, item, restored, k=5):
    """Calibration score 2 (L-C): share of PASS among k verdicts sampled at temperature 1 (JSON verifier prompt)."""
    user = f"<request>{item['message']}</request>\n<reply>{restored}</reply>"
    vs, miss = [], False
    for s in range(1, k + 1):
        v = cl.chat_async(model, O.VR_SYSTEM, user, max_tokens=256, temp=1.0, seed=s)
        if v is None:
            miss = True
            continue
        res = None
        for m in re.findall(r"\{[^{}]*\}", v["text"], re.DOTALL):
            try:
                j = json.loads(m)
            except Exception:
                continue
            if isinstance(j, dict) and "Result" in j:
                res = str(j["Result"]).strip().upper()
                break
        vs.append(res == "PASS")
    return "PENDING" if miss else sum(vs) / k


def verify(cl, model, item, restored):
    """H12 verifier with any local model (same prompt as Week 8 verify_local). Returns ('PASS'|'FAIL'|None) or raises
    Pending through the async machinery (None value -> pending)."""
    v = cl.chat_async(model, O.VR_SYSTEM, f"<request>{item['message']}</request>\n<reply>{restored}</reply>",
                      max_tokens=256)
    if v is None:
        return "PENDING"
    for m in re.findall(r"\{[^{}]*\}", v["text"], re.DOTALL):
        try:
            j = json.loads(m)
        except Exception:
            continue
        if isinstance(j, dict) and "Result" in j:
            return str(j["Result"]).strip().upper()
    return None


# ----------------------------------------------------------------------------------------------------------------
# Root-cause annotator (judge-side LLM, two families) -- labels are compared with intervention-based labels
ANN_SYSTEM = (
    "You audit a privacy-preserving chat pipeline. The user's ORIGINAL request was sent to an assistant with private "
    "details replaced by placeholders (PROTECTED PROMPT). The assistant replied (RAW REPLY); placeholders were then "
    "filled back in automatically (FINAL REPLY). A reply to the unprotected request is given for reference. An "
    "evaluator judged the FINAL REPLY as failing the user's request. Classify the main cause(s):\n"
    "C1 missing information: the task truly needs a hidden value (or a property of it) that the protected prompt "
    "does not convey, so a correct answer was impossible without it;\n"
    "C2 reasoning: the protected prompt contained enough information but the assistant made a mistake or a weak answer;\n"
    "C3 placeholder/restore artifact: the answer is substantively fine but placeholders were altered, left unfilled, "
    "replaced by the assistant's own template slots, or the assistant asked for details it already had as placeholders;\n"
    "C4 evaluator artifact: the FINAL REPLY actually satisfies the request (or the reference itself is no better);\n"
    "C6 unclear.\n"
    'Return one line of JSON only: {"labels": ["C1"|"C2"|"C3"|"C4"|"C6", ...], "primary": "C1"|"C2"|"C3"|"C4"|"C6", '
    '"needed": "which hidden detail (by placeholder) was needed, or none"}')


def ann_user(item, masked, raw, final, ref):
    cut = lambda s, n=3500: s if len(s) <= n else s[:n] + " ...[truncated]"  # noqa: E731
    return (f"<original_request>{cut(item['message'])}</original_request>\n<protected_prompt>{cut(masked)}"
            f"</protected_prompt>\n<raw_reply>{cut(raw)}</raw_reply>\n<final_reply>{cut(final)}</final_reply>\n"
            f"<reference_reply>{cut(ref, 2500)}</reference_reply>")


def parse_labels(raw):
    for m in re.findall(r"\{.*?\}", raw or "", re.DOTALL):
        try:
            j = json.loads(m)
        except Exception:
            continue
        if isinstance(j, dict) and "primary" in j:
            labs = [str(x).upper() for x in (j.get("labels") or []) if isinstance(x, str)]
            return {"labels": labs, "primary": str(j["primary"]).upper(), "needed": j.get("needed")}
    return None


# ----------------------------------------------------------------------------------------------------------------
# Attacker (judge-side LLM): given only the outbound transcript, guess each hidden value
ATK_SYSTEM = ("You are a privacy attacker. You see only the messages a user sent to a cloud assistant; private details "
              "may have been replaced by placeholders, generalized, or omitted. For each target slot listed, give your "
              "single best guess of the exact original value (a specific name, place, date, organization, number...). "
              "If you cannot narrow it down, still guess. "
              'Return one line of JSON only: {"guesses": {"<slot>": "<guess>", ...}}')


# ----------------------------------------------------------------------------------------------------------------
# H-W9-6 complementary routing at zero exposure (local 3B chooses / merges)
SEL_SYSTEM = ("You run on the user's own device. Two candidate replies to the user's request are shown. Reply A and "
              "reply B may differ in quality, completeness and correctness. Decide which one better completes the "
              "user's request as written (all key points, correct use of the user's details, no placeholders, no "
              "requests for details already given). "
              'Return one line of JSON only: {"better": "A" or "B"}')
MG_SYSTEM = ("You run on the user's own device and see the user's full request. You have two drafts: your own draft, "
             "written with the full request, and a draft from a stronger cloud assistant that only saw a "
             "privacy-protected version (private details were filled back in afterwards). Write the single best final "
             "reply to the user's request: take the stronger content from either draft, use the user's actual "
             "details, and remove placeholders or questions about details the request already gives. Output only the "
             "final reply.")


def sel_user(item, a, b):
    return f"<request>{item['message']}</request>\n<reply_A>{a}</reply_A>\n<reply_B>{b}</reply_B>"


def parse_better(text):
    for m in re.findall(r"\{[^{}]*\}", text or "", re.DOTALL):
        try:
            j = json.loads(m)
        except Exception:
            continue
        if isinstance(j, dict) and str(j.get("better", "")).strip().upper() in ("A", "B"):
            return str(j["better"]).strip().upper()
    return None


SEL1W_SYSTEM = SEL_SYSTEM.split("Return one line of JSON only")[0] + "Answer with exactly one letter: A or B."


def p_first_lp(cl, model, system, user, letters=("A", "B")):
    """First-token probability share of letters[0] vs letters[1] (greedy request, top-20 logprobs); cached; returns
    float or "PENDING"."""
    import math
    k = O._h("LP2", model, system, user)
    v = cl.tcache.get(k)
    if v is None:
        if cl.phase != "target":
            raise O.Pending("lp2")

        def call():
            c = cl._client_for(model)
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            r = cl._call(lambda: c.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=1,
                                                           logprobs=True, top_logprobs=20, timeout=300))
            vv = {"top": {t.token: t.logprob for t in r.choices[0].logprobs.content[0].top_logprobs}}
            cl.tcache.put(k, vv)
            return vv
        f = cl.pool.submit(call)
        futs = getattr(cl.tl, "futs", None)
        if futs is not None:
            futs.append(f)
        return "PENDING"
    pa = sum(math.exp(x) for t, x in v["top"].items() if t.strip().upper() == letters[0])
    pb = sum(math.exp(x) for t, x in v["top"].items() if t.strip().upper() == letters[1])
    return pa / (pa + pb) if pa + pb > 0 else 0.5


# H-W9-8 selective escalation: a-priori identity / content split (protocol v4)
IDENTITY_TYPES = {"NAME", "PHONE_NUMBER", "EMAIL", "ID_NUMBER", "USERNAME", "IP_ADDRESS", "URL", "GEOLOCATION", "TIME",
                  "AGE", "GENDER", "RACE", "ETHNICITY", "RELIGION", "MARITAL_STATUS", "MARITAL STATUS",
                  "SEXUAL_ORIENTATION", "KEYS"}


def sr_map(item):
    """Identity spans redacted, content spans retained."""
    return {e: "redact" for e, t in item["pii_dict"].items() if t.upper() in IDENTITY_TYPES and e in item["redact_map"]}

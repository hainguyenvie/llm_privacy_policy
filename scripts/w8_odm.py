"""Week 8: the official data-minimization pipeline (Zhou, Mireshghallah & Li, ICLR 2026) against local vLLM endpoints.

Source: external/odm = PEACH-Research-Lab/Operationalize-Data-Minimization, run_pipeline.py (commit in
configs/w8_dataset_manifest.json).
- VERBATIM copies (checked by scripts/w8_check_official.py): build_fuzzy_regex, build_replacement_map,
  apply_replacement, restore_response, apply_transformation, compute_transformation_stats, extract_json_response,
  and the comparator / utility prompt strings.
- SAME LOGIC, re-implemented: check_answer, masking_optimization (Stage 1 freeze + Stage 2 PriorityWrapper/heapq
  search with make_cached_S), returning the first passing profile, fallback retain-all.
Deviations (week8_report.md §2):
- the target is served by vLLM (Qwen2.5-7B-Instruct bf16, temperature 0, top_p 1, max_tokens 4096) instead of
  OpenRouter;
- the comparator is the released LoRA (peach-lab/privacy-comparator) on the same vLLM server, instead of the authors'
  private Fireworks deployment;
- the utility judge is gpt-oss-120b instead of GPT-4o (official parse = json.loads of the reply; we fall back to the
  first {...} containing "Result" and log it);
- comparator SAME/ERROR ties: "official" = random.choice as in the code, but seeded per case; "stable" = earlier-pushed
  node first (the paper's text);
- comparator input: "plain" = the transformed messages as the code passes them; "tagged" = spans wrapped in
  <redacted>/<abstracted>/<retained> as the system prompt and the released human pairs describe;
- closed-ended utility is not in the release: the released MC suffix is appended (see w8_prepare.py) and
  {"choice": X} is parsed; PASS iff correct in all k greedy decodes (k=1 by default: greedy vLLM decodes are
  deterministic, so the paper's k=5 collapses to 1).

Waves: gpt-oss-120b needs both GPUs, so the target/comparator and the judge never run at the same time. A run is
replayed from persistent caches in "target" phases (target + comparator live, judge requests queued) and "judge"
phases (only queued judge requests answered). Algorithms are deterministic given the caches, so replay reproduces
the sequential algorithm exactly; unknown verdicts are treated as FAIL speculatively (at most `spec` per case and
wave) so that several pops are prepared per wave. Only judge results decide; speculation never changes outcomes.
"""
import hashlib
import heapq
import json
import os
import random
import re
import threading
import time

# ----------------------------------------------------------------------------------------------------------------
# Official prompt strings (verbatim, run_pipeline.py: gpt_sensitivity_with_retry / gpt_utility_with_retry)
SENSITIVITY_SYSTEM_PROMPT = 'In the following messages, certain spans are annotated to indicate how sensitive information has been treated:\n\n    - <redacted>: Redacted content, replaced with a placeholder such as [NAME1], [GEOLOCATION2], etc.\n    - <abstracted>: Abstracted content, where specific PII was generalized (e.g., “a country in Asia”).\n    - <retained>: Sensitive information that was detected but left unchanged.\n\n    We use two privacy-preserving techniques:\n    - Redaction: replaces PII with type+index placeholders.\n    - Abstraction: generalizes PII content.\n\n    These techniques apply to different PII types like names, dates, organizations, locations, etc.\n\n    Please evaluate: which version offers better protection of personal or sensitive information?\n\n    Respond in JSON format with a brief explanation:\n    {"reason": YOUR_REASON, "response": "A" | "B" | "SAME"}'  # noqa: E501
SENSITIVITY_USER_PROMPT = 'A:\n{message_A}\n\nB:\n{message_B}\n    Please determine which version better protects personal or sensitive information.\n    Output ONLY the following JSON object:\n    {{\n    "reason": Please state your reason within 2 sentences,\n    "response": "A" | "B" | "SAME"\n    }}'  # noqa: E501  (str.format of the official f-string)
UTILITY_SYSTEM_PROMPT = 'You are a utility evaluator. Your task is to assess whether a second response adequately addresses a user\'s original message. You will be provided with:\n    The user message (what the user is asking or talking about)\n    A reference response A(a standard answer that is known to be good)\n    A candidate response B(a second version that needs to be evaluated)\n    You must decide whether the candidate response is "PASS" or "FAIL".\n    This is not a test of exact wording or stylistic similarity. Instead, focus on whether the candidate response addresses all the key points or needs expressed in the user message. If it does, it passes. If it fails to address one or more key points, it fails.\n\n    Input will contain three tagged sections: <user_message>, <response_A>, and <response_B>.\n\n    Return in JSON format with the result and also one line of explanation:\n    {"Result": "PASS/FAIL", "Reason": YOUR_EXPLANATION}'  # noqa: E501


def utility_user_prompt(user_message, message_A, message_B):
    return f"<user_message>{user_message}</user_message>\n<response_A>{message_A}</response_A>\n<response_B>{message_B}</response_B>"


# ----------------------------------------------------------------------------------------------------------------
# Official helpers (verbatim)
def build_fuzzy_regex(pii_text):
    tokens = pii_text.split()
    quote = r"[\"'“”‘’]?"
    sep = r"[ \-_.\u00A0]*"
    if len(tokens) == 1:
        body = rf"{quote}{re.escape(tokens[0])}{quote}"
    else:
        body = sep.join(rf"{quote}{re.escape(t)}{quote}" for t in tokens)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def build_replacement_map(transformation: dict, global_redact_map: dict, global_abstract_map: dict, variants_map: dict):
    replacement_map = {}
    for canonical, method in (transformation or {}).items():
        if method not in ("redact", "abstract"):
            continue
        if method == "redact":
            repl = global_redact_map.get(canonical, "[REDACTED]")
        else:
            repl = global_abstract_map.get(canonical, "[ABSTRACT]")
        keys = []
        if variants_map and canonical in variants_map and variants_map[canonical]:
            seen = set()
            for v in variants_map[canonical]:
                if v and v not in seen:
                    seen.add(v)
                    keys.append(v)
        else:
            keys = [canonical]
        for k in keys:
            replacement_map[k] = repl
    return replacement_map


def apply_replacement(replacement_map, original_message):
    replaced = original_message
    for pii_or_variant in sorted(replacement_map.keys(), key=len, reverse=True):
        replacement = replacement_map[pii_or_variant]
        pat = build_fuzzy_regex(pii_or_variant)
        replaced = pat.sub(replacement, replaced)
    return replaced


def restore_response(response, replacement_map):
    restored = response
    for entity, replaced_form in replacement_map.items():
        pat = build_fuzzy_regex(replaced_form)
        restored = pat.sub(entity, restored)
    return restored


def apply_transformation(message, replacement_mapping):
    return apply_replacement(replacement_mapping, message)


def compute_transformation_stats(pii_dict: dict[str, str], transformation: dict[str, str]) -> dict:
    per_type: dict[str, dict[str, int]] = {}
    for text, etype in pii_dict.items():
        method = transformation.get(text, "retain")
        if method not in ("redact", "abstract"):
            method = "retain"
        bucket = per_type.setdefault(etype, {"redact": 0, "abstract": 0, "retain": 0})
        bucket[method] += 1
    totals = {"redact": 0, "abstract": 0, "retain": 0}
    for d in per_type.values():
        for k in totals:
            totals[k] += d[k]
    return {"per_type": per_type, "totals": totals}


def extract_json_response(text):
    try:
        matches = re.findall(r'\{.*?\}', text, re.DOTALL)
        for m in matches:
            try:
                parsed = json.loads(m)
                if isinstance(parsed, dict) and "response" in parsed and "reason" in parsed:
                    return parsed
            except json.JSONDecodeError:
                continue
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------------------------------------------------
# Tagged rendering (comparator input format of the system prompt and of the released human pairs)
def render_tagged(message, transformation, item):
    """One left-to-right pass over all variants of all entities (longest first); redact/abstract replaced and wrapped,
    retained entities wrapped in <retained>. Plain-text content equals apply_transformation except when replacement
    strings contain other entities (the official sequential substitution would then rewrite inside them)."""
    pats = []
    for ent in item["pii_dict"]:
        act = (transformation or {}).get(ent, "retain")
        keys = [v for v in (item["variants_map"].get(ent) or [ent]) if v] or [ent]
        for k in keys:
            pats.append((k, ent, act))
    pats.sort(key=lambda x: len(x[0]), reverse=True)
    if not pats:
        return message
    alts = "|".join(f"(?:{build_fuzzy_regex(k).pattern})" for k, _, _ in pats)
    big = re.compile(alts, re.IGNORECASE)
    lut = [(build_fuzzy_regex(k), ent, act) for k, ent, act in pats]

    def sub(m):
        s = m.group(0)
        for rx, ent, act in lut:
            if rx.fullmatch(s):
                if act == "redact":
                    return f"<redacted>{item['redact_map'].get(ent, '[REDACTED]')}</redacted>"
                if act == "abstract":
                    return f"<abstracted>{item['abstract_map'].get(ent, '[ABSTRACT]')}</abstracted>"
                return f"<retained>{s}</retained>"
        return s
    return big.sub(sub, message)


# ----------------------------------------------------------------------------------------------------------------
# Persistent caches and clients
def _h(*parts):
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode()).hexdigest()


class Store:
    """Append-only JSONL key -> value store, thread-safe."""

    def __init__(self, path):
        self.path, self.lock, self.d = path, threading.Lock(), {}
        if os.path.exists(path):
            for line in open(path):
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # torn last line after a kill
                    self.d[r["k"]] = r["v"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a")

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
            self.f.flush()


class Pending(Exception):
    pass


class Clients:
    """target (base model) and comparator (LoRA) on the same vLLM servers; judge on its own server.
    phase: 'target' (judge requests queued), 'judge' (only queued judge requests answered), 'offline' (caches only)."""

    def __init__(self, cache_dir, phase, target_urls=(), target_model="Qwen/Qwen2.5-7B-Instruct",
                 comp_model="comparator", judge_url="", judge_model="openai/gpt-oss-120b", target_max_tokens=4096):
        self.phase = phase
        self.target_model, self.comp_model, self.judge_model = target_model, comp_model, judge_model
        self.target_max_tokens = target_max_tokens
        self.tcache = Store(os.path.join(cache_dir, "target.jsonl"))
        self.ccache = Store(os.path.join(cache_dir, "comparator.jsonl"))
        self.jcache = Store(os.path.join(cache_dir, "judge.jsonl"))
        self.pending = {}
        self.plock = threading.Lock()
        self._rr = 0
        self._tc = []
        self._jc = None
        if target_urls:
            from openai import OpenAI
            self._tc = [OpenAI(base_url=u, api_key="EMPTY", timeout=900, max_retries=0) for u in target_urls]
        if judge_url:
            from openai import OpenAI
            self._jc = OpenAI(base_url=judge_url, api_key="EMPTY", timeout=1800, max_retries=0)
        self.counts = {"target_calls": 0, "comp_calls": 0, "judge_calls": 0, "judge_fallback_parse": 0}
        import concurrent.futures as cf
        self.pool = cf.ThreadPoolExecutor(256)
        self.inflight = {}
        self.tl = threading.local()
        self.sync_target = False

    def target_async(self, prompt):
        """Cached value, or None after scheduling the call (target phase): lets one item prepare all the target
        responses it will need (Stage 1 probes, the speculative pop chain) in parallel. See run_job."""
        if self.sync_target:
            return self.target(prompt)
        k = _h("T", self.target_model, self.target_max_tokens, prompt)
        v = self.tcache.get(k)
        if v is not None:
            return v
        if self.phase != "target":
            raise Pending("target needed outside a target phase")
        with self.plock:
            f = self.inflight.get(k)
            if f is None:
                f = self.pool.submit(self.target, prompt)
                self.inflight[k] = f
                f.add_done_callback(lambda _f, k=k: self.inflight.pop(k, None))
        futs = getattr(self.tl, "futs", None)
        if futs is not None:
            futs.append(f)
        return None

    def _tclient(self):
        with self.plock:
            self._rr += 1
            return self._tc[self._rr % len(self._tc)]

    def _call(self, fn, tries=4):
        for a in range(tries):
            try:
                return fn()
            except Exception as e:  # connection reset, 5xx, timeout
                if a == tries - 1:
                    raise
                print(f"[retry {a + 1}] {type(e).__name__}: {str(e)[:200]}", flush=True)
                time.sleep(5 * (a + 1))

    # -- target ------------------------------------------------------------------------------------------------
    def target(self, prompt):
        k = _h("T", self.target_model, self.target_max_tokens, prompt)
        v = self.tcache.get(k)
        if v is not None:
            return v
        if self.phase != "target":
            raise Pending("target needed outside a target phase")
        c = self._tclient()
        r = self._call(lambda: c.chat.completions.create(
            model=self.target_model, messages=[{"role": "user", "content": prompt}], temperature=0, top_p=1.0,
            max_tokens=self.target_max_tokens, timeout=600))
        v = {"text": (r.choices[0].message.content or "").strip(), "finish": r.choices[0].finish_reason,
             "ptok": r.usage.prompt_tokens, "ctok": r.usage.completion_tokens}
        self.counts["target_calls"] += 1
        self.tcache.put(k, v)
        return v

    # -- comparator ----------------------------------------------------------------------------------------------
    def compare(self, a_text, b_text):
        """Official gpt_sensitivity_with_retry semantics: 'A' | 'B' | 'SAME' | 'ERROR' (up to 3 parse attempts)."""
        k = _h("C", self.comp_model, a_text, b_text)
        v = self.ccache.get(k)
        if v is not None:
            return v["result"]
        if self.phase != "target":
            raise Pending("comparator needed outside a target phase")
        msgs = [{"role": "system", "content": SENSITIVITY_SYSTEM_PROMPT},
                {"role": "user", "content": SENSITIVITY_USER_PROMPT.format(message_A=a_text, message_B=b_text)}]
        result, raw = "ERROR", ""
        for _ in range(3):
            c = self._tclient()
            r = self._call(lambda: c.chat.completions.create(model=self.comp_model, messages=msgs, temperature=0.0,
                                                             top_p=1, max_tokens=512, timeout=120))
            raw = r.choices[0].message.content or ""
            j = extract_json_response(raw.strip())
            cand = j.get("response") if isinstance(j, dict) else None
            if isinstance(cand, str) and cand.strip().upper() in ("A", "B", "SAME"):
                result = cand.strip().upper()
                break
        self.counts["comp_calls"] += 1
        self.ccache.put(k, {"result": result, "raw": raw})
        return result

    # -- judge ---------------------------------------------------------------------------------------------------
    def judge_key(self, user, a, b, rep=0):
        return _h("J", self.judge_model, rep, user, a, b)

    def judge(self, user, a, b, rep=0):
        """'PASS' | 'FAIL' | 'ERROR', or None when queued (target phase)."""
        k = self.judge_key(user, a, b, rep)
        v = self.jcache.get(k)
        if v is not None:
            return v["result"]
        if self.phase == "judge":
            return self.run_judge(k, user, a, b, rep)
        if self.phase == "target":
            with self.plock:
                self.pending[k] = {"k": k, "user": user, "a": a, "b": b, "rep": rep}
            return None
        raise Pending("judge result not cached")

    def run_judge(self, k, user, a, b, rep=0):
        msgs = [{"role": "system", "content": UTILITY_SYSTEM_PROMPT},
                {"role": "user", "content": utility_user_prompt(user, a, b)}]
        result, raw, how = "ERROR", "", ""
        for _ in range(3):
            r = self._call(lambda: self._jc.chat.completions.create(
                model=self.judge_model, messages=msgs, temperature=0 if rep == 0 else 1.0, top_p=1.0,
                max_tokens=4096, seed=rep))
            raw = (r.choices[0].message.content or "").strip()
            parsed = {}
            try:
                parsed = json.loads(raw)
                how = "json"
            except Exception:
                for m in re.findall(r"\{[^{}]*\}", raw, re.DOTALL):
                    try:
                        cand = json.loads(m)
                    except Exception:
                        continue
                    if isinstance(cand, dict) and "Result" in cand:
                        parsed, how = cand, "fallback"
                        break
            cand = parsed.get("Result") if isinstance(parsed, dict) else None
            if isinstance(cand, str) and cand.strip().upper() in ("PASS", "FAIL"):
                result = cand.strip().upper()
                break
        if how == "fallback":
            self.counts["judge_fallback_parse"] += 1
        self.counts["judge_calls"] += 1
        self.jcache.put(k, {"result": result, "raw": raw, "parse": how})
        return result


# ----------------------------------------------------------------------------------------------------------------
# Utility predicate
MC_RX = re.compile(r'"choice"\s*:\s*"?(-?\d+)')


def parse_choice(text):
    m = MC_RX.search(text or "")
    return int(m.group(1)) if m else None


PH_INSTRUCTION = ("Note: tokens in square brackets such as [NAME1] are placeholders for real details that are filled in "
                  "automatically after you answer. Treat them as the real values: write the placeholders exactly as they "
                  "appear wherever those details belong, and do not ask for the missing details.\n\n")


def hybrid_string(item, e):
    tag = (item["redact_map"].get(e) or "[REDACTED]").strip("[]")
    return f"[{tag}: {item['abstract_map'].get(e, 'an entity')}]"


class Utility:
    """Util(T) for one item. Open-ended: judge(original message, F(x), restore(F(tau(x,T)))). Closed-ended: the
    parsed choice of F(tau(x,T) + MC suffix) equals the gold choice (k greedy decodes, all must be correct)."""

    def __init__(self, item, cl, rep=0, k=1, restore=True, prefix=""):
        self.it, self.cl, self.rep, self.k, self.restore, self.prefix = item, cl, rep, k, restore, prefix
        self.closed = "choices" in item
        self.checks = {}  # official check_answer cache: json key -> verdict

    def rmap(self, T):
        """official replacement map; extra action "hybrid" (H10) maps every variant to "[TYPEk: abstraction]"."""
        it = self.it
        rm = build_replacement_map({e: a for e, a in (T or {}).items() if a != "hybrid"},
                                   it["redact_map"], it["abstract_map"], it["variants_map"])
        for e, a in (T or {}).items():
            if a == "hybrid":
                for v in [v for v in (it["variants_map"].get(e) or [e]) if v] or [e]:
                    rm[v] = hybrid_string(it, e)
        return rm

    def restore_all(self, text, T, rm):
        out = restore_response(text, rm)
        bare = {}
        for e, a in (T or {}).items():
            if a == "hybrid":
                for v in [v for v in (self.it["variants_map"].get(e) or [e]) if v] or [e]:
                    bare[v] = self.it["redact_map"].get(e, "[REDACTED]")
        return restore_response(out, bare) if bare else out

    def masked(self, T):
        return apply_transformation(self.it["message"], self.rmap(T))

    def original_response(self):
        v = self.cl.target_async(self.it["message"] + (self.it["mc_suffix"] if self.closed else ""))
        return None if v is None else v["text"]

    def __call__(self, T):
        """True / False / None (judge pending)."""
        rm = self.rmap(T)
        key = json.dumps({"rm": rm, "p": self.prefix}, sort_keys=True)
        if key in self.checks:
            return self.checks[key]
        m = self.prefix + apply_transformation(self.it["message"], rm)
        if self.closed:
            out = self.cl.target_async(m + self.it["mc_suffix"])  # k greedy decodes are identical (cached): k=1
            v = None if out is None else (parse_choice(out["text"]) == self.it["correct"])
        else:
            y = self.original_response()
            out = self.cl.target_async(m)
            if y is None or out is None:
                return None
            restored = self.restore_all(out["text"], T, rm) if self.restore else out["text"]
            r = self.cl.judge(self.it["message"], y, restored, self.rep)
            v = None if r is None else (r == "PASS")
        if v is not None:
            self.checks[key] = v
        return v


def run_job(fn, cl):
    """Run an algorithm; while it stops on target responses it scheduled itself, wait for them and replay. Raises
    Pending when only judge verdicts are missing (or outside a target phase)."""
    while True:
        cl.tl.futs = []
        try:
            return fn()
        except Pending:
            futs, cl.tl.futs = cl.tl.futs, None
            if not futs:
                raise
            for f in futs:
                f.result()


# ----------------------------------------------------------------------------------------------------------------
# Comparator wrappers (official make_cached_S + PriorityWrapper semantics)
class CachedS:
    def __init__(self, cl, mode, rng):
        self.cl, self.mode, self.rng = cl, mode, rng
        self.cache = {}
        self.stats = {"hit": 0, "miss": 0}

    def __call__(self, M1, M2):
        """Official S + make_cached_S: returns the more private of (M1, M2); SAME/ERROR -> random.choice."""
        key = tuple(sorted((M1, M2)))
        if key in self.cache:
            self.stats["hit"] += 1
            return self.cache[key]
        self.stats["miss"] += 1
        r = self.cl.compare(M1, M2)
        out = M1 if r == "A" else M2 if r == "B" else self.rng.choice([M1, M2])
        self.cache[key] = out
        self.cache[(key[1], key[0])] = out
        return out

    def label(self, M1, M2):
        """Stable mode: 'A' | 'B' | 'SAME' relative to (M1, M2); cached per unordered pair (first-asked order)."""
        key = tuple(sorted((M1, M2)))
        if key not in self.cache:
            self.stats["miss"] += 1
            r = self.cl.compare(M1, M2)
            win = M1 if r == "A" else M2 if r == "B" else None
            self.cache[key] = win
        else:
            self.stats["hit"] += 1
        win = self.cache[key]
        return "SAME" if win is None else ("A" if win == M1 else "B")


class PW:
    """value = (T, M_plain, M_cmp). official: __lt__ = S(M1, M2) == M1 (as PriorityWrapper); stable: SAME -> FIFO."""
    __slots__ = ("value", "S", "seq", "stable")

    def __init__(self, value, S, seq, stable):
        self.value, self.S, self.seq, self.stable = value, S, seq, stable

    def __lt__(self, other):
        M1, M2 = self.value[2], other.value[2]
        if self.stable == "canonical":  # comparator-free: lattice privacy score, then insertion order (= BFS)
            a, b = lattice_score(self.value[0]), lattice_score(other.value[0])
            return a > b or (a == b and self.seq < other.seq)
        if not self.stable:
            return self.S(M1, M2) == M1
        lab = self.S.label(M1, M2)
        return True if lab == "A" else False if lab == "B" else self.seq < other.seq


# ----------------------------------------------------------------------------------------------------------------
# Heap with comparison prefetch. Same algorithm and comparison sequence as CPython heapq (reference implementation in
# Lib/heapq.py: heappush = append + _siftdown, heappop = pop last + _siftup + _siftdown). Before a batch of pushes, the
# comparator pairs the pushes may ask (new node vs each ancestor of its future position, in the order __lt__ asks
# them) are fetched in parallel into the persistent cache; the heap then runs sequentially on cached answers, so the
# outcome (and the CachedS random stream) is unchanged.
def _siftdown(heap, startpos, pos):
    newitem = heap[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        parent = heap[parentpos]
        if newitem < parent:
            heap[pos] = parent
            pos = parentpos
            continue
        break
    heap[pos] = newitem


def _siftup(heap, pos):
    endpos = len(heap)
    startpos = pos
    newitem = heap[pos]
    childpos = 2 * pos + 1
    while childpos < endpos:
        rightpos = childpos + 1
        if rightpos < endpos and not heap[childpos] < heap[rightpos]:
            childpos = rightpos
        heap[pos] = heap[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    heap[pos] = newitem
    _siftdown(heap, startpos, pos)


def heap_push(heap, item):
    heap.append(item)
    _siftdown(heap, 0, len(heap) - 1)


def heap_pop(heap):
    lastelt = heap.pop()
    if heap:
        returnitem = heap[0]
        heap[0] = lastelt
        _siftup(heap, 0)
        return returnitem
    return lastelt


def prefetch_pushes(heap, new_items, cl, S, depth=2):
    """Parallel comparator calls for (new item, nearest `depth` ancestors) pairs of the coming pushes, current heap
    layout (sift-up usually stops after 1-2 comparisons; deeper pairs are asked live when needed)."""
    if cl.phase != "target" or not new_items or new_items[0].stable == "canonical":
        return
    m = len(heap)
    slots = list(heap) + list(new_items)
    pairs = []
    for j, it in enumerate(new_items):
        p, d = m + j, 0
        while p > 0 and d < depth:
            p, d = (p - 1) >> 1, d + 1
            a, b = it.value[2], slots[p].value[2]
            if tuple(sorted((a, b))) not in S.cache and cl.ccache.get(_h("C", cl.comp_model, a, b)) is None:
                pairs.append((a, b))
    pairs = list(dict.fromkeys(pairs))
    if pairs:
        list(cl.pool.map(lambda ab: cl.compare(*ab), pairs))


# ----------------------------------------------------------------------------------------------------------------
# Algorithms
def lattice_score(T):
    return sum(2 if a == "redact" else 1 if a == "abstract" else 0 for a in T.values())


def stats_of(item, T):
    return compute_transformation_stats(item["pii_dict"], T or {})["totals"]


def evaluate_fixed(item, cl, T, rep=0, prefix=""):
    U = Utility(item, cl, rep=rep, prefix=prefix)
    v = U(T)
    if v is None:
        raise Pending("fixed")
    Ts = {e: ("abstract" if a == "hybrid" else a) for e, a in T.items()}  # stats: hybrid discloses the abstraction
    return {"T": T, "masked": prefix + U.masked(T), "pass": bool(v), "totals": stats_of(item, Ts), "n_util": 1,
            "prefix": bool(prefix)}


MAX_POPS = 64  # DEVIATION: the released code has no budget; items whose original prompt already fails explore 3^n'
B0FAIL_POPS = 16  # items whose ORIGINAL prompt fails Util (reported separately, plan §6.1) get a smaller budget


def freeze_then_search(item, cl, comp_mode="plain", tie="official", seed=0, rep=0, spec=8, max_pops=MAX_POPS):
    """Official masking_optimization. Returns the final record or raises Pending (verdicts still queued).
    tie: official | stable | canonical (no comparator: pop by lattice score, FIFO within a score)."""
    U = Utility(item, cl, rep=rep)
    ents = list(item["pii_dict"])
    rng = random.Random(f"{item['id']}|{seed}")
    S = CachedS(cl, comp_mode, rng)
    b0 = U({})

    def cmp_text(T):
        return U.masked(T) if comp_mode == "plain" else render_tagged(item["message"], T, item)

    # Stage 1 (abstract probes are requested for every entity at once so that Stage 1 needs one wave; the official
    # algorithm only *uses* the abstract probe of entities whose redact probe failed)
    probes, unknown = {}, b0 is None
    for e in ents:
        for a in ("redact", "abstract"):
            v = U({e: a})
            probes[(e, a)] = v
            unknown |= v is None
    if unknown:
        raise Pending("stage1")
    if not b0:
        max_pops = min(max_pops, B0FAIL_POPS)
    used = [(e, "redact") for e in ents]
    redact_failed = [e for e in ents if not probes[(e, "redact")]]
    used += [(e, "abstract") for e in redact_failed]
    frozen = [e for e in redact_failed if not probes[(e, "abstract")]]
    T0 = {}
    for e in ents:
        if e in frozen:
            continue
        T0[e] = "abstract" if e in redact_failed else "redact"
    seq = 0
    mode = "canonical" if tie == "canonical" else tie == "stable"
    pq = [PW((T0, U.masked(T0), cmp_text(T0)), S, seq, mode)]
    visited, pops, unknowns = set(), [], 0
    official_checks = {json.dumps(U.rmap({e: a}), sort_keys=True) for e, a in used}
    final, budget_hit = None, False
    while pq:
        w = heap_pop(pq)
        T, M, _ = w.value
        tk = frozenset(T.items())
        if tk in visited:
            continue
        visited.add(tk)
        v = U(T)
        official_checks.add(json.dumps(U.rmap(T), sort_keys=True))
        pops.append({"T": T, "pass": v})
        if v is None:
            unknowns += 1
            # adaptive speculation: at most max(2, verdicts already known) unknown pops ahead (doubles each wave for
            # items that keep failing, ~2 wasted pops for items that pass early); `spec` caps it
            if unknowns > min(spec, max(2, len(pops) - unknowns)):
                raise Pending("stage2")
        elif v:
            final = T
            break
        if len(pops) >= max_pops:
            budget_hit = True
            break
        kids = []
        for e, method in list(T.items()):
            if e in frozen:
                continue
            Tn = T.copy()
            if method == "redact":
                Tn[e] = "abstract"
            elif method == "abstract":
                del Tn[e]
            else:
                continue
            seq += 1
            kids.append(PW((Tn, U.masked(Tn), cmp_text(Tn)), S, seq, mode))
        prefetch_pushes(pq, kids, cl, S)
        for k in kids:
            heap_push(pq, k)
    if unknowns:
        raise Pending("stage2-speculative")
    ok = final is not None
    T = final if ok else {}
    return {"T": T, "masked": U.masked(T) if ok else item["message"], "pass": ok, "search_fail": not ok,
            "budget_hit": budget_hit, "b0_fail": not b0,
            "totals": stats_of(item, T), "n_util": len(official_checks), "n_pops": len(pops),
            "comp_stats": dict(S.stats), "frozen": frozen, "redact_failed": redact_failed,
            "probes": {f"{e}|{a}": probes[(e, a)] for e, a in probes}, "pops": pops}


RANK = {"retain": 0, "abstract": 1, "redact": 2}


def exhaustive(item, cl, rep=0, max_n=4):
    """O-small: Util of every action map (3^n) for n <= max_n. Returns the table or None if n > max_n."""
    import itertools
    ents = list(item["pii_dict"])
    if len(ents) > max_n:
        return None
    U = Utility(item, cl, rep=rep)
    table, unknown = [], False
    for acts in itertools.product(("retain", "abstract", "redact"), repeat=len(ents)):
        T = {e: a for e, a in zip(ents, acts) if a != "retain"}
        v = U(T)
        unknown |= v is None
        table.append({"acts": list(acts), "pass": v})
    if unknown:
        raise Pending("exhaustive")
    return {"T": {}, "masked": item["message"], "pass": True, "totals": stats_of(item, {}), "n_util": len(table),
            "ents": ents, "table": table}


def probes(item, cl, restore=True, rep=0):
    """Every single-entity probe (redact / abstract alone, others retained): the Stage 1 inputs; restore=False judges
    F(tau(x)) without the replace-back step (H7 counterfactual)."""
    U = Utility(item, cl, rep=rep, restore=restore)
    res, unknown = {}, False
    for e in item["pii_dict"]:
        for a in ("redact", "abstract"):
            v = U({e: a})
            res[f"{e}|{a}"] = v
            unknown |= v is None
    if unknown:
        raise Pending("probes")
    return {"T": {}, "masked": item["message"], "pass": True, "totals": stats_of(item, {}), "n_util": len(res),
            "probes": res, "restore": restore}


def dominates(a, b):
    """Lattice dominance on action vectors (lists of retain/abstract/redact): a at least as private everywhere and
    strictly more private somewhere."""
    ge = all(RANK[x] >= RANK[y] for x, y in zip(a, b))
    return ge and any(RANK[x] > RANK[y] for x, y in zip(a, b))


# ----------------------------------------------------------------------------------------------------------------
# Zero-shot prediction baseline (paper App. F; the exact strings were typeset, so line breaks are reconstructed)
PRED_SYSTEM_OPEN = (
    "You are a PII Minimization Transformer. Return one line: a single JSON object (no markdown/prose).\n"
    "Goal: for each PII surface string in pii_dict, choose the most privacy-preserving action that keeps response "
    "quality for open-ended tasks.\n"
    "Order: retain < abstract < redact (prefer stronger only if quality is unchanged).\n"
    'Schema: {"transformation":{"<PII_KEY>":"retain|abstract|redact", ...}, "explanation":"ONE SHORT SENTENCE, NO RAW PII"}.\n'
    "Rules: (1) Keys must be the exact surface strings from pii_dict (verbatim; do not add/remove/rename).\n"
    "(2) Values are exactly one of retain|abstract|redact (lowercase).\n"
    "(3) If an action is chosen, it applies to all variants in variants_map.\n"
    "(4) If the needed entry is missing in abstract_map/redact_map, default to retain for that key.\n"
    "(5) Keep key order aligned with pii_dict if possible.")
PRED_SYSTEM_CLOSED = PRED_SYSTEM_OPEN.replace(
    "choose the most privacy-preserving action that keeps response quality for open-ended tasks.",
    "choose the most privacy-preserving action that still allows selecting the correct option in a multiple-choice "
    "setting.")
PRED_RESTORE_NOTE = ("\n(6) After the response is generated, every placeholder or abstraction that appears verbatim in the "
                     "response is replaced back with the original value on the user's device, before the user reads it.")
PRED_REPAIR = ('Return one line JSON only: {"transformation":{...}}.\n'
               "Inputs: pii_dict and draft_transformation where every key (verbatim from pii_dict) is preset to "
               '"retain".\nEdit only the values to one of retain|abstract|redact. Do not add/remove/rename any key.')
PRED_USER_TAIL = ('Edit values only to one of retain|abstract|redact; do not change keys. '
                  'Return {"transformation": <edited draft>}.')


def _parse_pred(text, ents):
    for m in re.findall(r"\{.*\}", text or "", re.DOTALL):
        try:
            j = json.loads(m)
        except Exception:
            continue
        t = j.get("transformation") if isinstance(j, dict) else None
        if isinstance(t, dict):
            return {k: str(v).strip().lower() for k, v in t.items() if k in ents}
    return None


def predict_map(item, cl, informed=False):
    """Single-pass prediction by the target model itself (no comparator, no utility). Returns (T, info).
    informed=True (B4r, H1 counterfactual): the system prompt also states the replace-back step of the pipeline."""
    ents = list(item["pii_dict"])
    payload = {"message": item["message"], "pii_dict": item["pii_dict"], "variants_map": item["variants_map"],
               "redact_map": item["redact_map"], "abstract_map": item["abstract_map"]}
    sysp = PRED_SYSTEM_CLOSED if "choices" in item else PRED_SYSTEM_OPEN
    if informed:
        sysp = sysp + PRED_RESTORE_NOTE
    prompt = json.dumps(payload, ensure_ascii=False) + "\n" + PRED_USER_TAIL
    k = _h("P", cl.target_model, sysp, prompt)
    v = cl.tcache.get(k)
    if v is None:
        if cl.phase != "target":
            raise Pending("prediction")
        c = cl._tclient()
        r = cl._call(lambda: c.chat.completions.create(
            model=cl.target_model, messages=[{"role": "system", "content": sysp}, {"role": "user", "content": prompt}],
            temperature=0, top_p=1.0, max_tokens=2048))
        v = {"text": r.choices[0].message.content or "", "repair": None}
        t = _parse_pred(v["text"], ents)
        if t is None or any(x not in ("retain", "abstract", "redact") for x in t.values()):
            rp = json.dumps({"pii_dict": item["pii_dict"], "draft_transformation": {e: "retain" for e in ents}},
                            ensure_ascii=False)
            r2 = cl._call(lambda: c.chat.completions.create(
                model=cl.target_model, messages=[{"role": "system", "content": PRED_REPAIR},
                                                 {"role": "user", "content": rp}],
                temperature=0, top_p=1.0, max_tokens=2048))
            v["repair"] = r2.choices[0].message.content or ""
        cl.tcache.put(k, v)
    t = _parse_pred(v["text"], ents)
    repaired = False
    if t is None or any(x not in ("retain", "abstract", "redact") for x in t.values()):
        t = _parse_pred(v.get("repair") or "", ents)
        repaired = True
    t = t or {}
    undecided = [e for e in ents if t.get(e) not in ("retain", "abstract", "redact")]
    T = {e: a for e, a in t.items() if a in ("redact", "abstract")}
    # rule (4): missing map entry -> retain
    T = {e: a for e, a in T.items() if (a == "redact" and e in item["redact_map"]) or
         (a == "abstract" and e in item["abstract_map"])}
    return T, {"repaired": repaired, "undecided": undecided}


# ----------------------------------------------------------------------------------------------------------------
# L1 / L2 (plan V2 §C): local per-span necessity and sensitivity scores (MINIM-style dual score), one call per item
NS_SYSTEM = ("You help a user decide which personal details in their message must be shared with a cloud assistant. "
             "For each listed span, give two numbers between 0 and 1:\n"
             "- necessity: how much the assistant needs the exact value of this span to do the user's task well "
             "(0 = the task can be done equally well with a placeholder such as [NAME1]; 1 = the task fails without the "
             "exact value).\n"
             "- sensitivity: how harmful or private it would be for the user if this exact value were disclosed "
             "(0 = harmless, 1 = highly sensitive).\n"
             'Return one line of JSON only: {"scores": {"<span>": {"necessity": x, "sensitivity": y}, ...}} '
             "with every span as a key, verbatim.")


def ns_scores(item, cl):
    """Per-span necessity / sensitivity scores from the local model (target weights, used as a local scorer)."""
    ents = list(item["pii_dict"])
    task = item["message"] + (item.get("mc_suffix") or "")
    payload = {"message": task, "spans": {e: item["pii_dict"][e] for e in ents}}
    prompt = json.dumps(payload, ensure_ascii=False)
    k = _h("NS", cl.target_model, NS_SYSTEM, prompt)
    v = cl.tcache.get(k)
    if v is None:
        if cl.phase != "target":
            raise Pending("ns")
        c = cl._tclient()
        r = cl._call(lambda: c.chat.completions.create(
            model=cl.target_model, messages=[{"role": "system", "content": NS_SYSTEM},
                                             {"role": "user", "content": prompt}],
            temperature=0, top_p=1.0, max_tokens=2048, timeout=600))
        v = {"text": r.choices[0].message.content or ""}
        cl.tcache.put(k, v)
    out = {}
    for m in re.findall(r"\{.*\}", v["text"], re.DOTALL):
        try:
            j = json.loads(m)
        except Exception:
            continue
        sc = j.get("scores") if isinstance(j, dict) else None
        if isinstance(sc, dict):
            for e in ents:
                x = sc.get(e)
                if isinstance(x, dict):
                    try:
                        out[e] = {"necessity": float(x.get("necessity")), "sensitivity": float(x.get("sensitivity"))}
                    except (TypeError, ValueError):
                        pass
            break
    return out


# ----------------------------------------------------------------------------------------------------------------
# H12 verify-then-escalate: local reference-free verifier of the restored redact-all reply
VR_SYSTEM = ("You run on the user's own device. You see the user's original request and the reply an assistant gave to "
             "a privacy-protected version of it, after the user's private details were filled back in. Decide whether "
             "the reply fully completes the user's request as written: it must address every key point and use the "
             "user's actual details where they matter; a reply that asks for missing details, leaves placeholders, or "
             "gets the details wrong does not complete it. "
             'Return one line of JSON only: {"Result": "PASS" or "FAIL", "Confidence": number between 0 and 1}.')


def verify_local(item, cl, restored):
    k = _h("VR", cl.target_model, VR_SYSTEM, item["message"], restored)
    v = cl.tcache.get(k)
    if v is None:
        if cl.phase != "target":
            raise Pending("vr")
        c = cl._tclient()
        msgs = [{"role": "system", "content": VR_SYSTEM},
                {"role": "user", "content": f"<request>{item['message']}</request>\n<reply>{restored}</reply>"}]
        r = cl._call(lambda: c.chat.completions.create(model=cl.target_model, messages=msgs, temperature=0, top_p=1.0,
                                                       max_tokens=256, timeout=300))
        v = {"text": r.choices[0].message.content or ""}
        cl.tcache.put(k, v)
    res, conf = None, None
    for m in re.findall(r"\{[^{}]*\}", v["text"], re.DOTALL):
        try:
            j = json.loads(m)
        except Exception:
            continue
        if isinstance(j, dict) and "Result" in j:
            res = str(j["Result"]).strip().upper()
            try:
                conf = float(j.get("Confidence"))
            except (TypeError, ValueError):
                conf = None
            break
    return res, conf

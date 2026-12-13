"""Week 8: offline test that wave replay + speculation in w8_odm.freeze_then_search returns exactly what the official
sequential masking_optimization returns (same oracles). Fake target/judge/comparator, random instances.
Usage: python -I scripts/w8_test_waves.py
"""
import heapq
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402


class FakeClients(O.Clients):
    """target echoes the prompt; judge PASS iff every 'needed' entity keeps a non-redact form (seeded per instance);
    comparator: more '[' placeholders = more private, ties SAME with probability."""

    def __init__(self, d, phase, need, rng_seed):
        super().__init__(d, phase)
        self.need, self.rs = need, rng_seed

    def target(self, prompt):
        k = O._h("T", self.target_model, self.target_max_tokens, prompt)
        v = self.tcache.get(k)
        if v is not None:
            return v
        if self.phase != "target":
            raise O.Pending("t")
        v = {"text": prompt}
        self.tcache.put(k, v)
        return v

    def compare(self, a, b):
        k = O._h("C", a, b)
        v = self.ccache.get(k)
        if v is not None:
            return v["result"]
        if self.phase != "target":
            raise O.Pending("c")
        r = random.Random(O._h(self.rs, a, b))
        sa, sb = a.count("[") + 0.5 * a.count("~"), b.count("[") + 0.5 * b.count("~")
        res = "SAME" if (sa == sb or r.random() < 0.15) else ("A" if sa > sb else "B")
        if r.random() < 0.1:  # non-transitive noise
            res = {"A": "B", "B": "A", "SAME": "SAME"}[res]
        self.ccache.put(k, {"result": res, "raw": ""})
        return res

    def run_judge(self, k, user, a, b, rep=0):
        ok = all(("[" + n.upper() + "]") not in b for n in self.need[0]) and \
            all(("~" + n) not in b for n in self.need[1])
        res = "PASS" if ok else "FAIL"
        self.jcache.put(k, {"result": res, "raw": "", "parse": "json"})
        return res


def official_sequential(item, cl, seed):
    """Transcription of run_pipeline.masking_optimization with the same oracles (no waves)."""
    U = O.Utility(item, cl)
    rng = random.Random(f"{item['id']}|{seed}")
    S = O.CachedS(cl, "plain", rng)
    ents = list(item["pii_dict"])
    rf = set(e for e in ents if not U({e: "redact"}))
    af = set(e for e in rf if not U({e: "abstract"}))
    frozen = set(e for e in rf if e in af)
    T0 = {e: ("abstract" if e in rf else "redact") for e in ents if e not in frozen}
    pq = [O.PW((T0, U.masked(T0), U.masked(T0)), S, 0, False)]
    visited = set()
    while pq:
        T, M, _ = heapq.heappop(pq).value
        if frozenset(T.items()) in visited:
            continue
        visited.add(frozenset(T.items()))
        if U(T):
            return T
        for e, m in list(T.items()):
            if e in frozen:
                continue
            Tn = T.copy()
            if m == "redact":
                Tn[e] = "abstract"
            else:
                del Tn[e]
            Mn = U.masked(Tn)
            heapq.heappush(pq, O.PW((Tn, Mn, Mn), S, 0, False))
    return {}


def main():
    bad = 0
    for inst in range(60):
        r = random.Random(inst)
        n = r.randint(2, 7)
        ents = [f"e{i}" for i in range(n)]
        item = {"id": f"t{inst}", "message": " ".join(f"w{j} {e}" for j, e in enumerate(ents)) + " end",
                "pii_dict": {e: "NAME" for e in ents}, "variants_map": {e: [e] for e in ents},
                "redact_map": {e: f"[{e.upper()}]" for e in ents}, "abstract_map": {e: f"~{e}" for e in ents}}
        need = ([e for e in ents if r.random() < 0.4], [e for e in ents if r.random() < 0.15])
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            seq = FakeClients(d1, "judge", need, inst)
            seq.phase = "target"
            seq.sync_target = True
            seq.judge = lambda u, a, b, rep=0, s=seq: s.run_judge(None, u, a, b)  # always available
            ref = official_sequential(item, seq, 0)
            waves = 0
            while True:
                cl = FakeClients(d2, "target", need, inst)
                waves += 1
                sp = r.choice([0, 1, 3, 8])
                try:
                    got = O.run_job(lambda: O.freeze_then_search(item, cl, spec=sp), cl)["T"]
                    break
                except O.Pending:
                    jl = FakeClients(d2, "judge", need, inst)
                    for p in cl.pending.values():
                        jl.run_judge(p["k"], p["user"], p["a"], p["b"])
                if waves > 200:
                    raise SystemExit("no convergence")
            if got != ref:
                bad += 1
                print("MISMATCH", inst, ref, got)
    print(f"{60 - bad}/60 instances identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

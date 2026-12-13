"""Fake end-to-end test of w14_run.py (no servers): canned replies; the fake rewriter returns the gold-mask target (so
RWR must not expose and must restore the placeholders); fake score / threshold / tag files cover PPS from data/w14/ext,
TAG (+ union with a gate), GRK1/2/3 (incl. "na"), PPB (closure masks every occurrence), PRFT (4 samples, no remote) and
PRFC; plus w14_lib (alignment restore, rewriter checks) and w14_analyze.matched_fixed. Must print W14_FAKE_OK before
every push. Usage: python -I scripts/w14_test_fake.py
"""
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_test_fake as F12  # noqa: E402
import w13_run as R13  # noqa: E402
import w14_lib as K  # noqa: E402
import w14_run as R  # noqa: E402


def main():
    tmp = tempfile.mkdtemp()
    os.environ["WS"] = tmp
    calls = {"n": 0}
    orig = R13.load_items
    items_all = [c for c in orig("peep:dev")][:6]
    by_req = {c["raw_prompt"]: c for c in items_all}

    def reply(r):
        if r["m"] == "rw3":
            req = r["msgs"][-1]["content"].split("\n\nRequest:\n", 1)[1]
            return K.rwr_target(by_req[req])
        return F12.fake_reply(r)

    def execute(self, eps, per_ep=None):
        todo = [r for r in list(self.pending.values()) if r["m"] in eps]
        for r in todo:
            self.store.put(r["k"], {"text": reply(r), "finish": "stop", "ptok": 1, "ctok": 1})
            self.pending.pop(r["k"], None)
        calls["n"] += len(todo)
        return len(todo)

    W.Gen.execute = execute
    R13.load_items = lambda spec: items_all
    items = items_all
    R.EXT14 = os.path.join(tmp, "ext14")
    R13.EXT13 = os.path.join(tmp, "ext13")
    os.makedirs(R.EXT14)
    os.makedirs(R13.EXT13)
    run0 = R.Runner(W.Gen(os.path.join(tmp, "probe.jsonl")), "oss")
    hyb = {}
    for c in items:
        hy = run0.cands("HYBP", c)
        if hy is None:
            run0.gen.execute({"q3": ["x"]})
            hy = run0.cands("HYBP", c)
        hyb[c["case_id"]] = hy
    # GOLD scores in ext14 (oracle: 5 deny / -5 allow) and ALL (mask everything) on GOLD + HYBP
    with open(os.path.join(R.EXT14, "score_ORA__peep_dev.jsonl"), "w") as f, \
            open(os.path.join(R.EXT14, "score_ALL__peep_dev.jsonl"), "w") as fa:
        for c in items:
            us = L.unique_surfaces(c["raw_prompt"], run0.cands("GOLD", c))
            f.write(json.dumps({"case_id": c["case_id"], "scores": {"GOLD": {
                sf: (5.0 if L.deny_label(c, sf, sp) else -5.0) for sf, _, sp in us}}}) + "\n")
            uh = L.unique_surfaces(c["raw_prompt"], hyb[c["case_id"]])
            fa.write(json.dumps({"case_id": c["case_id"], "scores": {"GOLD": {sf: 9.0 for sf, _, _ in us},
                                                                       "HYBP": {sf: 9.0 for sf, _, _ in uh}}}) + "\n")
    json.dump({"0.95": 0.0}, open(os.path.join(R.EXT14, "thr_ORA.json"), "w"))
    json.dump({"0.95": 0.0}, open(os.path.join(R.EXT14, "thr_ALL.json"), "w"))
    with open(os.path.join(R.EXT14, "tag_TG__peep_dev.jsonl"), "w") as f:  # tagger = exactly the NOT SHARE gold spans
        for c in items:
            f.write(json.dumps({"case_id": c["case_id"], "spans": {"c10": [[s["start"], s["end"]] for s in
                                                                           c["gold_spans"] if s["hard_deny"]]}}) + "\n")
    ep = "q3=x;oss=x;gem=x;l8=x;rw3=x;pfc=x"
    conds = ("RWR,PRFC,PPS_ORA@0.95_GOLD,TAG_TG@c10_HYBP,TAG_TG@c10+ALL@0.95_HYBP,GRK1_ALL@0.95_GOLD,"
             "GRK3_ALL@0.95_GOLD,PPB_ORA@0.95_GOLD,PPB_ALL@0.95_GOLD,PRFT,RWB_ALL@0.95_HYBP,RWT_TG@c10_HYBP,RWR~s1")
    sys.argv = ["x", "--tag", "fake", "--items", "peep:dev", "--remote", "oss", "--conds", conds, "--serve",
                "q3,oss,gem,l8,rw3,pfc", "--ep", ep]
    R.main()
    d = os.path.join(tmp, "runs", "w14", "fake", "oss")
    st = json.load(open(os.path.join(d, "status.json")))
    assert not st["pending"], st
    rows = {}
    for c in conds.split(","):
        rows[c] = {json.loads(x)["case_id"]: json.loads(x) for x in open(os.path.join(d, f"{c}.jsonl"))}
        assert len(rows[c]) == 6, (c, len(rows[c]))
    n_grk = 0
    for c in items:
        cid, t = c["case_id"], c["raw_prompt"]
        rw = rows["RWR"][cid]
        assert rw["exp"]["exp_hard"] == 0 and rw["outbound"] == [K.rwr_target(c).strip()], cid
        assert rw["calls"]["rw3"] == 1 and not rw["meta"]["malformed"]
        for ph, seg in K.align_restore(t, rw["outbound"][0]).items():  # restore map = the masked gold surfaces
            assert any(seg.lower() == s["surface"].lower() for s in c["gold_spans"] if s["hard_deny"]), (ph, seg)
        assert rows["PRFC"][cid]["calls"]["pfc"] >= 1 and rows["PRFC"][cid]["calls"]["q3"] == 1
        assert rows["PPS_ORA@0.95_GOLD"][cid]["exp"]["exp_hard"] == 0
        assert rows["TAG_TG@c10_HYBP"][cid]["exp"]["exp_hard"] == 0
        assert rows["TAG_TG@c10+ALL@0.95_HYBP"][cid]["exp"]["exp_hard"] == 0
        g1, g3 = rows["GRK1_ALL@0.95_GOLD"][cid], rows["GRK3_ALL@0.95_GOLD"][cid]
        assert bool(g1.get("na")) == bool(g3.get("na"))
        if not g1.get("na"):
            n_grk += 1
            assert len(g1["meta"]["restored"]) == 1 and len(g3["meta"]["restored"]) == 3
            assert g3["meta"]["restored"][:1] == g1["meta"]["restored"]
            assert g1["exp"]["exp_hard"] == 0 and g3["exp"]["exp_hard"] == 0  # restores only oracle-SHARE surfaces
        pb = rows["PPB_ALL@0.95_GOLD"][cid]["outbound"][0]
        for s in c["gold_spans"]:  # closure: no gold surface survives in any letter case
            assert not re.search(r"(?<!\w)" + re.escape(s["surface"]) + r"(?!\w)", pb, re.I), (cid, s["surface"])
        assert rows["PPB_ORA@0.95_GOLD"][cid]["exp"]["exp_hard"] == 0
        assert len(rows["PRFT"][cid]["samples"]) == 4 and "util" not in rows["PRFT"][cid]
        rb = rows["RWB_ALL@0.95_HYBP"][cid]
        assert rb["exp"]["exp_hard"] == 0 and rb["calls"]["rw3"] == 1
        for sf, _, _ in L.unique_surfaces(t, hyb[cid]):  # every HYBP surface is gone from the RWB outbound
            assert not re.search(r"(?<!\w)" + re.escape(sf) + r"(?!\w)", rb["outbound"][0], re.I) or not sf.strip(), sf
        assert rows["RWT_TG@c10_HYBP"][cid]["exp"]["exp_hard"] == 0
        assert rows["RWR~s1"][cid]["outbound"] == rw["outbound"]
    # w14_lib
    raw = "Hi, I am John Smith, 34. Write to Anna about John Smith."
    out = "Hi, I am [NAME1], [AGE1]. Write to Anna about [NAME1]."
    assert K.align_restore(raw, out) == {"[NAME1]": "John Smith", "[AGE1]": "34"}
    ch = K.rewriter_checks(raw, out)
    assert not ch["malformed"] and not ch["raw_copy"] and ch["n_placeholders"] == 2
    assert K.rewriter_checks(raw, raw)["raw_copy"] and K.rewriter_checks(raw, "Something else entirely.")["malformed"]
    # w14_analyze.matched_fixed: mean over a fixed grid
    import w14_analyze as Y
    Rr = {"A@1": {}, "A@2": {}, "B@1": {}, "B@2": {}}
    ids = [f"c{i}" for i in range(40)]
    for i, k in enumerate(ids):
        Rr["A@1"][k] = {"exp": i % 10 == 0, "q": i % 2 == 0}
        Rr["A@2"][k] = {"exp": i % 3 == 0, "q": i % 4 != 3}
        Rr["B@1"][k] = {"exp": i % 8 == 0, "q": i % 3 == 0}
        Rr["B@2"][k] = {"exp": i % 2 == 0, "q": i % 5 != 4}
    its = [{"case_id": k, "group": k} for k in ids]
    m = Y.matched_fixed(Rr, ["A@1", "A@2"], ["B@1", "B@2"], its, {k: k for k in ids}, grid=[0.2, 0.3])
    assert m["grid_fixed"] == [0.2, 0.3] and "mean" in m and m["mean"]["n_boot_defined"] <= 2000
    shutil.rmtree(tmp)
    print("W14_FAKE_OK calls", calls["n"], "grk_cases", n_grk)


if __name__ == "__main__":
    main()

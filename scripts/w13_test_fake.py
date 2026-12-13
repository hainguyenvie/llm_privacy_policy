"""Fake end-to-end test of w13_run.py (no servers): canned replies; fake score / threshold / J1 / OPF / CAPID files cover
PPS (global and per-type thresholds), PPFM, PPFN, CFK (incl. "na"), PPD, J1 (+ union with a score gate), CAPREL,
union candidate lists, the ~s1 second decode and PRFq3; plus w13_lib (content-word exposure, interpolation, CAPID
question rule). Must print W13_FAKE_OK before every push. Usage: python -I scripts/w13_test_fake.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w11_run as V  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_test_fake as F12  # noqa: E402
import w13_lib as K  # noqa: E402
import w13_run as R  # noqa: E402


def main():
    tmp = tempfile.mkdtemp()
    os.environ["WS"] = tmp
    calls = {"n": 0, "s1": 0}

    def execute(self, eps, per_ep=None):
        todo = [r for r in list(self.pending.values()) if r["m"] in eps]
        for r in todo:
            calls["s1"] += r["seed"] == 1 and r["temp"] == 1.0
            self.store.put(r["k"], {"text": F12.fake_reply(r), "finish": "stop", "ptok": 1, "ctok": 1})
            self.pending.pop(r["k"], None)
        calls["n"] += len(todo)
        return len(todo)

    W.Gen.execute = execute
    orig = R.load_items
    R.load_items = lambda spec: [c for c in orig(spec)][:6]
    items = R.load_items("peep:dev")
    R.EXT13 = os.path.join(tmp, "ext")
    R.DET13 = os.path.join(tmp, "det")
    os.makedirs(R.EXT13)
    os.makedirs(R.DET13)
    V.DET_DIRS.append(R.DET13)
    # fake OPF: the first gold span; fake CAPID: every gold span, relevance 1 for SHARE spans
    with open(os.path.join(R.DET13, "opf__peep_dev.jsonl"), "w") as fo, \
            open(os.path.join(R.DET13, "capid__peep_dev.jsonl"), "w") as fc:
        for c in items:
            g = c["gold_spans"]
            fo.write(json.dumps({"id": c["case_id"], "spans": [{"start": g[0]["start"], "end": g[0]["end"],
                                                                  "type": "NAME"}] if g else []}) + "\n")
            fc.write(json.dumps({"id": c["case_id"], "spans": [{"start": s["start"], "end": s["end"], "type": s["type"],
                                                                  "relevance": "0" if s["hard_deny"] else "1"}
                                                                 for s in g]}) + "\n")
    # fake scores: deny score = 5 for oracle-deny candidates, -5 otherwise; thresholds 0 ("0.95") / per type ("pt")
    run0 = R.Runner(W.Gen(os.path.join(tmp, "probe.jsonl")), "oss")
    with open(os.path.join(R.EXT13, "score_ORA__peep_dev.jsonl"), "w") as f:
        for c in items:
            sc = {}
            for D in ("GOLD",):
                us = L.unique_surfaces(c["raw_prompt"], run0.cands(D, c))
                sc[D] = {sf: (5.0 if L.deny_label(c, sf, sp) else -5.0) for sf, _, sp in us}
            f.write(json.dumps({"case_id": c["case_id"], "scores": sc}) + "\n")
    with open(os.path.join(R.EXT13, "score_ALL__peep_dev.jsonl"), "w") as f:  # mask everything
        for c in items:
            us = L.unique_surfaces(c["raw_prompt"], run0.cands("GOLD", c))
            f.write(json.dumps({"case_id": c["case_id"], "scores": {"GOLD": {sf: 9.0 for sf, _, _ in us}}}) + "\n")
    json.dump({"0.95": 0.0, "pt": {"NAME": 100.0, "_": 0.0}}, open(os.path.join(R.EXT13, "thr_ORA.json"), "w"))
    json.dump({"0.95": 0.0, "pt": {"NAME": 100.0, "_": 0.0}}, open(os.path.join(R.EXT13, "thr_ALL.json"), "w"))
    with open(os.path.join(R.EXT13, "j1__peep_dev.jsonl"), "w") as f:  # J1 = exactly the NOT SHARE gold spans
        for c in items:
            f.write(json.dumps({"case_id": c["case_id"], "spans": {"0.95": [[s["start"], s["end"]] for s in
                                                                            c["gold_spans"] if s["hard_deny"]]}}) + "\n")
    ep = "q7=x;q3=x;oss=x;gem=x;cirl=x;l8=x;l3=x;pf3c=x"
    conds = ("PPS_ORA@0.95_GOLD,PPS_ORA@pt_GOLD,PPS_ALL@0.95_GOLD,PPFM_ALL@0.95_GOLD,PPFN_ORA@0.95_GOLD,"
             "CFK0_ALL@0.95_GOLD,CFK5_ALL@0.95_GOLD,CFK0_ALL@0.95_GOLD~s1,PPS_ORA@0.95_GOLD~s1,PPD_ALL@0.95@0.95_GOLD,"
             "J1@0.95,J1@0.95+ALL@0.95,CAPREL_CAPID,PPORA_HYBP+OPF,PPORA_CAPID,PRFq3")
    sys.argv = ["x", "--tag", "fake", "--items", "peep:dev", "--remote", "oss", "--conds", conds, "--serve",
                "q7,q3,oss,gem,cirl,l8,l3,pf3c", "--ep", ep]
    # J1 / J1+ALL need HYBP spans and score_ALL on HYBP: give ALL a HYBP entry too
    rows_all = [json.loads(x) for x in open(os.path.join(R.EXT13, "score_ALL__peep_dev.jsonl"))]
    with open(os.path.join(R.EXT13, "score_ALL__peep_dev.jsonl"), "w") as f:
        for c, r in zip(items, rows_all):
            hy = run0.cands("HYBP", c)
            if hy is None:  # SLM3 pending in the probe generator: answer it with the fake replies
                run0.gen.execute({"q3": ["x"]})
                hy = run0.cands("HYBP", c)
            if hy is not None:
                r["scores"]["HYBP"] = {sf: 9.0 for sf, _, _ in L.unique_surfaces(c["raw_prompt"], hy)}
            f.write(json.dumps(r) + "\n")
    R.main()
    d = os.path.join(tmp, "runs", "w13", "fake", "oss")
    st = json.load(open(os.path.join(d, "status.json")))
    assert not st["pending"], st
    rows = {}
    for c in conds.split(","):
        rows[c] = {json.loads(x)["case_id"]: json.loads(x) for x in open(os.path.join(d, f"{c}.jsonl"))}
        assert len(rows[c]) == 6, (c, len(rows[c]))
    n_cf = 0
    for c in items:
        cid, t = c["case_id"], c["raw_prompt"]
        ns = [s for s in c["gold_spans"] if s["hard_deny"]]
        # oracle scores -> no NOT SHARE exposure; mask-all -> every gold surface masked
        assert rows["PPS_ORA@0.95_GOLD"][cid]["exp"]["exp_hard"] == 0, cid
        assert rows["PPS_ALL@0.95_GOLD"][cid]["meta"]["n_share"] == 0
        # per-type threshold: NAME candidates kept (tau 100) unless oracle-deny scores exceed it (they do not)
        names = [s for s in c["gold_spans"] if s["type"] == "NAME" and s["hard_deny"]]
        if names:
            assert rows["PPS_ORA@pt_GOLD"][cid]["exp"]["exp_hard"] >= 1, cid
        # PPFM on mask-all keeps every oracle-SHARE candidate (= oracle gate); PPFN on oracle = oracle
        assert rows["PPFM_ALL@0.95_GOLD"][cid]["exp"]["exp_hard"] == 0
        assert rows["PPFM_ALL@0.95_GOLD"][cid]["outbound"] == rows["PPS_ORA@0.95_GOLD"][cid]["outbound"]
        assert rows["PPFN_ORA@0.95_GOLD"][cid]["outbound"] == rows["PPS_ORA@0.95_GOLD"][cid]["outbound"]
        # CFK5: not applicable; CFK0 keeps exactly one more surface than mask-all when applicable
        assert rows["CFK5_ALL@0.95_GOLD"][cid].get("na") or "cf_kept" in rows["CFK5_ALL@0.95_GOLD"][cid]["meta"]
        cf = rows["CFK0_ALL@0.95_GOLD"][cid]
        if not cf.get("na"):
            n_cf += 1
            assert cf["meta"]["cf_kept"] in t and cf["meta"]["n_share"] == 1
            assert not L.deny_label(c, cf["meta"]["cf_kept"], [s for s in c["gold_spans"] if s["surface"] ==
                                                              cf["meta"]["cf_kept"]] or [])
            assert "exp_cw" in cf
        # J1 = exact NOT SHARE spans -> no direct exposure
        assert rows["J1@0.95"][cid]["exp"]["exp_hard"] == 0
        assert rows["J1@0.95+ALL@0.95"][cid]["exp"]["exp_hard"] == 0
        # CAPREL keeps relevance-1 (SHARE) spans only -> NOT SHARE never kept unless it shares a surface
        clash = any(a["hard_deny"] and not b["hard_deny"] and a["start"] < b["end"] and b["start"] < a["end"]
                    for a in c["gold_spans"] for b in c["gold_spans"])  # gold NOT SHARE overlapping a SHARE span
        if not clash:
            assert rows["CAPREL_CAPID"][cid]["exp"]["exp_hard"] == 0, cid
        assert rows["PPORA_CAPID"][cid]["exp"]["exp_hard"] == 0
        assert rows["PRFq3"][cid]["calls"]["q3"] >= 2
        for c2 in conds.split(","):
            if not rows[c2][cid].get("na"):
                assert rows[c2][cid]["util"]["gem"]["official"] == 1
    assert n_cf >= 1 and calls["s1"] >= 1
    # w13_lib
    case = {"raw_prompt": "I am 35 years old, live in Hanoi and my name is Lan.", "gold_spans": [
        {"surface": "35 years old", "hard_deny": True}, {"surface": "Hanoi", "hard_deny": True},
        {"surface": "Lan", "hard_deny": False}]}
    assert K.content_exposure(case, ["I am [AGE1] years old, live in [GEO1] and my name is Lan."])["exp"] == 0
    assert K.content_exposure(case, ["I am [AGE1] old, live in Hanoi."])["exposed"] == ["Hanoi"]
    assert K.content_exposure(case, ["I am 35 [X], live in [X]."])["exposed"] == ["35 years old"]
    assert K.interp([(0.1, 0.5), (0.3, 0.7)], 0.2) == 0.6 and K.interp([(0.1, 0.5)], 0.2) is None
    assert K.capid_question("I live here. Can you help? Thanks.") == "Can you help?"
    assert K.find_spans("Anna and anna", "anna") == [(9, 13)] and K.find_spans("Annabel", "Anna") == []
    shutil.rmtree(tmp)
    print("W13_FAKE_OK calls", calls["n"], "cf_cases", n_cf)


if __name__ == "__main__":
    main()

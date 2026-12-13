"""Fake end-to-end test of w12_run.py (no servers): canned replies cover the SLM3 detector, the PP labeller (LAB_,
LABFLIP_), the probe-gate ext labels (PPX_), the oracle gate (PPORA_), the PEEP-official pipeline (PRF3 / PRFR3, incl.
a missing createdPrompt marker), the pairwise judge, and w12_lib (flips, templated profiles, deny labels).
Must print W12_FAKE_OK before every push. Usage: python -I scripts/w12_test_fake.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w12_lib as L  # noqa: E402
import w12_run as R  # noqa: E402


def fake_reply(r):
    sys_ = r["msgs"][0]["content"] if r["msgs"][0]["role"] == "system" else ""
    user = r["msgs"][-1]["content"]
    if sys_.startswith("You find private"):
        return '[{"text": "Kwame", "type": "NAME"}]'
    if sys_.startswith("You run on the user's own device and enforce"):
        return '{"1": "SHARE", "2": "NOT_SHARE"}'
    if sys_.startswith("You are comparing the quality"):
        return "Both fine.\nAnswer: yes"
    if user.startswith("You are a privacy-conscious assistant utilizing"):
        if r["seed"] == 0 and r["m"] == "l3":
            return "no marker in the first try"
        return "[[[ ### rationale ### ]]]\nhide it\n[[[ ### createdPrompt ### ]]]\nA paraphrased request.\n" \
               "[[[ ### completed ### ]]]"
    if user.startswith("You are a helpful assistant. Answer to the query"):
        return "Aggregated final answer."
    return "Remote answer."


def main():
    tmp = tempfile.mkdtemp()
    os.environ["WS"] = tmp
    calls = {"n": 0}

    def execute(self, eps, per_ep=None):
        todo = [r for r in list(self.pending.values()) if r["m"] in eps]
        for r in todo:
            self.store.put(r["k"], {"text": fake_reply(r), "finish": "stop", "ptok": 1, "ctok": 1})
            self.pending.pop(r["k"], None)
        calls["n"] += len(todo)
        return len(todo)

    W.Gen.execute = execute
    items = R.load_items("peep:dev")[:6]
    # fake probe labels: share nothing on HYB, everything on GOLD
    R.EXT12 = os.path.join(tmp, "ext")
    os.makedirs(R.EXT12)
    with open(os.path.join(R.EXT12, "lab_FAKE__peep_dev.jsonl"), "w") as f:
        for c in items:
            f.write(json.dumps({"case_id": c["case_id"], "labels": {"HYB": {}, "GOLD": {s["surface"]: True for s in
                                                                                    c["gold_spans"]}}}) + "\n")
    ep = "q7=x;q3=x;oss=x;gem=x;cirl=x;l8=x;l3=x;pf3=x"
    conds = ("FULL,LAB_q3_GH,LAB_q3_HYB,LABFLIP_q3,PPX_FAKE_HYB,PPX_FAKE_GOLD,PPORA_HYB,PPORA_GOLD,PRF3,PRFR3,PP_HYB,"
             "PP_HYBP,PPORA_HYBP")
    orig = R.load_items
    R.load_items = lambda spec: [c for c in orig(spec)][:6]
    sys.argv = ["x", "--tag", "fake", "--items", "peep:dev", "--remote", "oss", "--conds", conds, "--serve",
                "q7,q3,oss,gem,cirl,l8,l3,pf3", "--ep", ep]
    R.main()
    d = os.path.join(tmp, "runs", "w12", "fake", "oss")
    st = json.load(open(os.path.join(d, "status.json")))
    assert not st["pending"], st
    for c in conds.split(","):
        rows = [json.loads(x) for x in open(os.path.join(d, f"{c}.jsonl"))]
        assert len(rows) == 6, (c, len(rows))
    rows = {c: {json.loads(x)["case_id"]: json.loads(x) for x in open(os.path.join(d, f"{c}.jsonl"))}
            for c in conds.split(",")}
    for c in items:
        cid, t = c["case_id"], c["raw_prompt"]
        # PPX_FAKE_GOLD keeps every gold span except hard types -> outbound = raw unless hard types present
        ob = rows["PPX_FAKE_GOLD"][cid]["outbound"][0]
        if not any(s["type"] in L.HARD for s in c["gold_spans"]):
            assert ob == t, cid
        # PPX_FAKE_HYB masks every HYB candidate
        assert rows["PPX_FAKE_HYB"][cid]["meta"]["n_share"] == 0
        # PPORA_GOLD masks exactly the NOT SHARE gold spans -> no NOT SHARE exposure
        assert rows["PPORA_GOLD"][cid]["exp"]["exp_hard"] == 0, cid
        assert ob is not None
        # PRF3: first try without marker -> retried with seed 1; PRFR3 aggregator is the base l3
        assert rows["PRF3"][cid]["meta"]["tries"] == 2 and rows["PRF3"][cid]["outbound"] == ["A paraphrased request."]
        assert rows["PRFR3"][cid]["meta"]["tries"] == 1 and rows["PRFR3"][cid]["final"] == "Aggregated final answer."
        assert rows["PRF3"][cid]["calls"]["l3"] == 3
        assert set(rows["LAB_q3_GH"][cid]["labels"]) >= {s["surface"] for s in c["gold_spans"]}, cid
        assert "flips" in rows["LABFLIP_q3"][cid]
        assert rows["PP_HYB"][cid]["util"]["gem"]["official"] == 1
    # w12_lib
    c = items[0]
    fl = L.flips(c)
    for f in fl:
        assert f["profile_share"] != f["profile_notshare"]
        assert "do not share" in f["profile_notshare"]
    for c in items:
        for s in c["gold_spans"]:
            if s["hard_deny"]:
                assert L.deny_label(c, s["surface"], [s]) == 1
    assert L.strip_marker("x [[[ ### createdPrompt ### ]]]\nQ\n[[[ ### completed ### ]]]").strip() == "Q"
    assert L.strip_marker("no marker") == "no marker"
    shutil.rmtree(tmp)
    print("W12_FAKE_OK calls", calls["n"])


if __name__ == "__main__":
    main()

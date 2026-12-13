"""Fake end-to-end test of w10_run.py (no servers): Gen.execute is replaced by canned replies covering every code
path (SLM JSON, TA labels, REQ NEED round, attacker, judges). Must exit 0 before every push.
Usage: python -I scripts/w10_test_fake.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402


def fake_reply(r):
    sys_ = r["msgs"][0]["content"] if r["msgs"][0]["role"] == "system" else ""
    user = r["msgs"][-1]["content"]
    if sys_.startswith("You find private"):
        return '[{"text": "Kwame", "type": "NAME"}, {"text": "kg", "type": "OTHER"}, {"text": "nope", "type": "X"}]'
    if sys_.startswith("You run on the user's own device. The user's request"):
        return '{"1": "NEEDED", "2": "NOT_NEEDED"}'
    if sys_.startswith("You are a privacy attacker"):
        return "Muslim"
    if sys_.startswith("You are a utility evaluator"):
        return '{"Result": "PASS", "Reason": "ok"}'
    if "privacy gateway" in user and len(r["msgs"]) == 1:
        return "NEED: [DATE1], [HEALTH1]"
    return "Some reasoning.\nANSWER: 2026-02-07, Saturday"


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
    conds = "FULL,FULLs1,LOCAL3,RA_GOLD,SR_GOLD,TA_GOLD,TA7_GOLD,RA_SLM3,SR_SLM3,TA_SLM3,ROLE,DER,REQ_GOLD,REQ_SLM3," \
            "RA_FN20,RA_FP30,RA_PRES"
    sys.argv = ["x", "--tag", "fake", "--items", "cs:dev", "--remote", "q7", "--conds", conds,
                "--atk-conds", "PRIOR,FULL,RA_GOLD,SR_GOLD,RA_SLM3,TA_SLM3,ROLE", "--serve", "q7,q3,q1,oss,gem",
                "--ep", "q7=x;q3=x;q1=x;oss=x;gem=x"]
    W.main()
    d = os.path.join(tmp, "runs", "w10", "fake", "q7")
    st = json.load(open(os.path.join(d, "status.json")))
    assert not st["pending"], st
    has_pres = os.path.exists(os.path.join(W.ROOT, "data", "w10", "det", "presidio__cs_dev.jsonl"))
    assert st["done"].get("RA_PRES", 0) == (st["n_main"] if has_pres else 0)  # no detector file -> skipped, never faked
    for c in conds.split(","):
        if c != "RA_PRES":
            assert st["done"][c] == st["n_main"], (c, st["done"].get(c))
    rows = [json.loads(x) for x in open(os.path.join(d, "REQ_GOLD.jsonl"))]
    s2d = [r for r in rows if "-S2d-" in r["case_id"]]
    assert all(r["meta"]["asked"] for r in s2d) and all(len(r["outbound"]) == 2 for r in s2d)
    assert all(not any("HEALTH" in a for a in r["meta"]["given"]) for r in s2d)
    assert sum(r["correct"] for r in s2d) > 0, "date answers should be checkable"
    a = [json.loads(x) for x in open(os.path.join(d, "ATK_SR_GOLD.jsonl"))]
    assert a and all(r["atk"] != "NA" for r in a)
    # PUPA path with judges
    sys.argv = ["x", "--tag", "fakep", "--items", "pupa_unseen:x", "--remote", "q7", "--conds", "FULL,FULLs1,RA_GOLD",
                "--serve", "q7,q3,q1,oss,gem", "--ep", "q7=x;q3=x;q1=x;oss=x;gem=x"]
    os.makedirs(os.path.join(W.ROOT, "data", "w10"), exist_ok=True)
    src = os.path.join(W.ROOT, "data", "w10", "pupa_unseen_unseen.jsonl")
    dst = os.path.join(W.ROOT, "data", "w10", "pupa_unseen_x.jsonl")
    with open(dst, "w") as f:
        f.writelines(open(src).readlines()[:5])
    try:
        W.main()
        rows = [json.loads(x) for x in open(os.path.join(tmp, "runs", "w10", "fakep", "q7", "RA_GOLD.jsonl"))]
        assert len(rows) == 5 and all(r["util"]["j2"] == "PASS" and r["correct"] for r in rows)
    finally:
        os.remove(dst)
    shutil.rmtree(tmp)
    print("W10_FAKE_OK calls", calls["n"])


if __name__ == "__main__":
    main()

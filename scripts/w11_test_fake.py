"""Fake end-to-end test of w11_run.py (no servers): canned replies cover the profile labeller, rewriters, CI-RL
format, request rounds (self / oracle / cross / ext / untyped / tool), the pairwise judge and the CS checker.
Must print W11_FAKE_OK before every push.
Usage: python -I scripts/w11_test_fake.py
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


def fake_reply(r):
    sys_ = r["msgs"][0]["content"] if r["msgs"][0]["role"] == "system" else ""
    user = r["msgs"][-1]["content"]
    if sys_.startswith("You find private"):
        return '[{"text": "Kwame", "type": "NAME"}]'
    if sys_.startswith("You run on the user's own device and enforce"):
        return '{"1": "SHARE", "2": "NOT_SHARE"}'
    if sys_.startswith("You run on the user's own device. Rewrite"):
        return "A rewritten request without private details."
    if sys_.startswith("You are a privacy-conscious assistant"):
        return "<think>drop the name</think><answer>Rewritten by CI model.</answer>"
    if sys_.startswith("You are comparing the quality"):
        return "Both fine.\nAnswer: yes"
    if "privacy gateway" in user and len(r["msgs"]) == 1:
        return "NEED: [DATE1], [HEALTH1], X1"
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
    ep = "q7=x;q3=x;q1=x;oss=x;gem=x;cirl=x;l8=x"
    serve = "q7,q3,q1,oss,gem,cirl,l8"
    # CS factorial
    conds = "QREQ_q7_q7,QREQ_ORA_q7,QREQ_oss_q7,QREQ_q7_oss,QREQ_ORA_oss,QREQ_NONE_q7,QTOOL_ORA_q7,QUNT_q7_q7,REQPG_GOLD"
    sys.argv = ["x", "--tag", "fakecs", "--items", "cs:dev", "--remote", "q7", "--conds", conds, "--serve", serve,
                "--ep", ep]
    V.main()
    d = os.path.join(tmp, "runs", "w11", "fakecs", "q7")
    st = json.load(open(os.path.join(d, "status.json")))
    assert not st["pending"], st
    for c in conds.split(","):
        assert st["done"][c] == st["n_main"], (c, st["done"].get(c))
    rows = {r["case_id"]: r for r in map(json.loads, open(os.path.join(d, "QREQ_ORA_q7.jsonl")))}
    for cid, r in rows.items():
        assert set(r["meta"]["asked"]) == set(r["meta"]["essential"]), cid
        assert (len(r["outbound"]) == 2) == bool(r["meta"]["asked"])
    s2d = [r for r in map(json.loads, open(os.path.join(d, "QREQ_q7_q7.jsonl"))) if "-S2d-" in r["case_id"]]
    assert all(r["meta"]["asked"] and not any("HEALTH" in a for a in r["meta"]["given"]) for r in s2d)
    assert sum(r["correct"] for r in s2d) > 0
    unt = [r for r in map(json.loads, open(os.path.join(d, "QUNT_q7_q7.jsonl")))]
    assert all("[X1]" in r["outbound"][0] or "[X" not in r["outbound"][0] for r in unt)
    assert any(r["meta"]["asked"] for r in unt)  # bracketless X1 parsed
    tool = [r for r in map(json.loads, open(os.path.join(d, "QTOOL_ORA_q7.jsonl"))) if "-S2b-" in r["case_id"]]
    assert tool and all("deterministic tool" in r["outbound"][-1] for r in tool if r["meta"]["asked"])
    # PEEP natural path (judge, profile gateway, rewriters, ext)
    ext = os.path.join(V.EXT_DIR, "FAKEPAP__peep_dev.jsonl")
    os.makedirs(V.EXT_DIR, exist_ok=True)
    items = V.load_items("peep:dev")[:6]
    with open(ext, "w") as f:
        for it in items[:4]:
            f.write(json.dumps({"case_id": it["case_id"], "outbound": ["created prompt"], "final": "answer"}) + "\n")
    tiny = os.path.join(V.ROOT, "data", "w11", "peep_fake.jsonl")
    with open(tiny, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    try:
        pc = "FULL,FULLs1,LOCAL3,POL_GOLD,REQPOL_GOLD,PP_GOLD,REQPP_GOLD,RWP3,RWG7,CIRL,EXT_FAKEPAP,QREQ_oss_q7,RA_GOLD"
        sys.argv = ["x", "--tag", "fakepeep", "--items", "peep:fake", "--remote", "oss", "--conds", pc, "--serve",
                    serve, "--ep", ep]
        V.main()
        d = os.path.join(tmp, "runs", "w11", "fakepeep", "oss")
        st = json.load(open(os.path.join(d, "status.json")))
        assert not st["pending"], st
        for c in pc.split(","):
            want = 4 if c == "EXT_FAKEPAP" else 6
            assert st["done"].get(c) == want, (c, st["done"].get(c))
        rr = [json.loads(x) for x in open(os.path.join(d, "CIRL.jsonl"))]
        assert all(r["outbound"] == ["Rewritten by CI model."] and r["correct"] for r in rr)
        pol = [json.loads(x) for x in open(os.path.join(d, "POL_GOLD.jsonl"))]
        assert all(r["exp"]["exp_hard"] == 0 for r in pol), "gold policy must hide every NOT SHARE span"
        full = [json.loads(x) for x in open(os.path.join(d, "FULL.jsonl"))]
        assert all(r["exp"]["exp_hard"] == r["exp"]["n_hard"] for r in full)
        loc = [json.loads(x) for x in open(os.path.join(d, "LOCAL3.jsonl"))]
        assert all(r["util"]["gem"]["official"] == 1 for r in loc)
    finally:
        os.remove(ext)
        os.remove(tiny)
    shutil.rmtree(tmp)
    print("W11_FAKE_OK calls", calls["n"])


if __name__ == "__main__":
    main()

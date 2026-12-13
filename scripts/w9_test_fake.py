"""Week 9 offline end-to-end test of scripts/w9_run.py with fake model servers: target phase -> J1 -> J2 -> target
must finish every job with no errors and no pending request. Usage: python -I scripts/w9_test_fake.py
"""
import hashlib
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402
import w9_lib as L  # noqa: E402
import w9_run as R  # noqa: E402


def h(s):
    return int(hashlib.sha1(s.encode()).hexdigest(), 16)


class FakeCompletions:
    def create(self, model, messages, **kw):
        sys_ = messages[0]["content"] if messages[0]["role"] == "system" else ""
        user = messages[-1]["content"]
        if sys_ == O.UTILITY_SYSTEM_PROMPT:
            txt = json.dumps({"Result": "PASS" if h(model + user + str(kw.get("seed"))) % 3 else "FAIL", "Reason": "x"})
        elif sys_ == O.VR_SYSTEM:
            txt = '{"Result": "%s", "Confidence": 0.97}' % ("PASS" if h(user) % 2 else "FAIL")
        elif sys_ == L.ANN_SYSTEM:
            txt = '{"labels": ["C3"], "primary": "C3", "needed": "none"}'
        elif sys_ == L.ATK_SYSTEM:
            txt = '{"guesses": {"NAME1": "John"}}'
        elif sys_ in (L.DE_SYSTEM, L.DT_SYSTEM):
            txt = "- [NAME1] is the user's friend"
        elif sys_ == L.SEL_SYSTEM:
            txt = '{"better": "%s"}' % ("A" if h(user) % 2 else "B")
        elif sys_ == L.PAP_CREATE:
            txt = "Created Prompt: write a generic email"
        else:
            txt = "reply: " + user[:300]
        msg = types.SimpleNamespace(content=txt)
        tl = [types.SimpleNamespace(token="PASS", logprob=-0.3), types.SimpleNamespace(token="FAIL", logprob=-1.5),
              types.SimpleNamespace(token="A", logprob=-0.5), types.SimpleNamespace(token="B", logprob=-1.0)]
        lps = types.SimpleNamespace(content=[types.SimpleNamespace(top_logprobs=tl)])
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop", logprobs=lps)],
                                     usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1))


FAKE = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))
sys.modules.setdefault("openai", types.SimpleNamespace(OpenAI=lambda **k: FAKE))


def run(argv):
    sys.argv = ["w9_run.py"] + argv
    R.RJ.clear()
    R.TAGRES.clear()
    R.main()


def main():
    d = tempfile.mkdtemp()
    os.environ["WS"] = d
    os.makedirs(os.path.join(d, "runs", "w8", "rj"), exist_ok=True)
    items = R.load_items("sharegpt:smoke,wildchat:smoke,medqa:smoke")
    with open(os.path.join(d, "runs", "w8", "rj", "RJ.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps({"id": it["id"], "rj": {"B1": {"rep1": False, "rep2": True}}}) + "\n")
    O.Clients._tclient = lambda self: FAKE
    L.W9Clients._client_for = lambda self, m: FAKE
    orig_init = L.W9Clients.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self._jc = FAKE
        self._tc = [FAKE]
    L.W9Clients.__init__ = init
    orig_view = L.judge2_view

    def view(cl, judge_url=""):
        j = orig_view(cl, judge_url)
        j._jc = FAKE
        return j
    L.judge2_view = view
    R.L.judge2_view = view
    conds = "SELpS3,SR,SEl3,SE2l3,SELp3,SELp7,N0s1,N0s2,DEtl3,DEtl7,SEL3,SELd3,MG3,VLOC3,VCl3,VCl7,N2p,N0,N1l3,N1l1,N2,N3,N3h,N2fr,N2s1,N2la3,N2la7,N7l3,DEl3,DEl7,H12l7,H12l3,R1,ANN"
    common = ["--tag", "t", "--items", "sharegpt:smoke,wildchat:smoke,medqa:smoke", "--conds", conds]
    for _ in range(3):
        run(common + ["--phase", "target", "--ep", "x=y"])
        run(["--tag", "t", "--phase", "judge", "--which", "j1", "--judge-url", "u"])
        run(["--tag", "t", "--phase", "judge", "--which", "j2", "--judge-url", "u"])
    run(common + ["--phase", "target", "--ep", "x=y"])
    st = json.load(open(os.path.join(d, "runs", "w9", "t", "status.json")))
    assert st["n_errors"] == 0, st["errors"]
    assert st["pending_items"] == 0 and st["pending_j1"] == 0 and st["pending_j2"] == 0, st
    run(["--tag", "c", "--items", "medqa:smoke", "--conds", "R1,A1,B1pp1,B1pp2,SR", "--phase", "target", "--ep", "x=y"])
    run(["--tag", "c", "--items", "medqa:smoke", "--conds", "R1,A1,B1pp1,B1pp2", "--phase", "target", "--ep", "x=y"])
    stc = json.load(open(os.path.join(d, "runs", "w9", "c", "status.json")))
    assert stc["n_errors"] == 0 and stc["pending_items"] == 0, stc
    run(common[:4] + ["--conds", "ATK", "--phase", "target", "--ep", "x=y", "--atk-conds", "N2,DEl3,N7l3"])
    run(["--tag", "t", "--phase", "judge", "--which", "j1", "--judge-url", "u"])
    run(common[:4] + ["--conds", "ATK", "--phase", "target", "--ep", "x=y", "--atk-conds", "N2,DEl3,N7l3"])
    st = json.load(open(os.path.join(d, "runs", "w9", "t", "status.json")))
    assert st["n_errors"] == 0 and st["pending_items"] == 0, st
    r = [json.loads(x) for x in open(os.path.join(d, "runs", "w9", "t", "H12l3.jsonl"))]
    assert all(("verifier" in x) for x in r)
    n2 = [json.loads(x) for x in open(os.path.join(d, "runs", "w9", "t", "N2.jsonl"))]
    assert all(isinstance(v, bool) for x in n2 for v in x["j1"] + [x["j2"]]), "verdicts must be booleans"
    assert 0 < sum(x["j1"][0] for x in n2) < len(n2), "fake judge should give a mix"
    print("W9_FAKE_OK", {k: v["done"] for k, v in st["summary"].items()})


if __name__ == "__main__":
    main()

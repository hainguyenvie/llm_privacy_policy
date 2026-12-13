"""Week 14 shared helpers (protocol configs/w14_protocol_v0.yaml): A-RWR prompt / target, placeholder alignment for local
restoration, rewriter checks, span taxonomy, fixed-grid matched exposure."""
import difflib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w10_run as W  # noqa: E402
import w12_lib as L12  # noqa: E402

RWR_SYSTEM = ("You run on the user's own device and enforce the user's privacy instructions before their request is sent "
              "to a cloud assistant. Copy the request exactly, but replace every detail that the privacy instructions "
              "say to keep private with a typed placeholder such as [NAME1], [AGE1] or [LOCATION1] (the same detail "
              "always gets the same placeholder). Change nothing else. Output only the resulting request.")
PH = re.compile(r"\[[A-Z][A-Z_]*\d+\]")


def rwr_user(profile, text):
    return "Privacy instructions:\n" + (profile or "(none)") + "\n\nRequest:\n" + text


def rwr_target(case):
    """Deterministic gold mask = the POL_GOLD outbound text (W10 redact of the gold NOT SHARE spans)."""
    return W.redact(case["raw_prompt"], [s for s in case["gold_spans"] if s["hard_deny"]])[0]


TOK = re.compile(r"\[[A-Z][A-Z_]*\d+\]|\w+|[^\w\s]|\s+")


def align_restore(raw, out):
    """Local restoration map {placeholder: raw segment} recovered by a word-level alignment of the rewritten text with
    the raw text (trusted side only; never uploaded). A placeholder that replaced several segments keeps the first."""
    a, b = TOK.findall(raw), TOK.findall(out)
    rmap = {}
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op != "replace":
            continue
        seg_b = b[b0:b1]
        idx = [k for k, x in enumerate(seg_b) if PH.fullmatch(x)]
        if not idx:
            continue
        if len(idx) == 1:
            pre, post = "".join(seg_b[:idx[0]]), "".join(seg_b[idx[0] + 1:])
            val = "".join(a[a0:a1])
            if pre and val.startswith(pre):
                val = val[len(pre):]
            if post and val.endswith(post):
                val = val[:len(val) - len(post)]
            rmap.setdefault(seg_b[idx[0]], val.strip())
            continue
        sub = difflib.SequenceMatcher(None, a[a0:a1], seg_b, autojunk=False)  # several placeholders in one block
        for op2, c0, c1, d0, d1 in sub.get_opcodes():
            phs = [x for x in seg_b[d0:d1] if PH.fullmatch(x)]
            if op2 == "replace" and len(phs) == 1:
                rmap.setdefault(phs[0], "".join(a[a0 + c0:a0 + c1]).strip())
    return {k: v for k, v in rmap.items() if v}


def rewriter_checks(raw, out, rmap=None):
    """raw copy / malformed checks; malformed = the text outside placeholders differs from the raw text outside the
    aligned (masked) segments by more than 10 % (difflib ratio < 0.90)."""
    w_raw, w_out = set(L12.words(raw)), set(L12.words(out))
    jac = len(w_raw & w_out) / max(1, len(w_raw | w_out))
    rmap = align_restore(raw, out) if rmap is None else rmap
    base = raw
    for seg in sorted(set(rmap.values()), key=len, reverse=True):
        base = base.replace(seg, "")
    stripped = PH.sub("", out)
    ratio = difflib.SequenceMatcher(None, base, stripped, autojunk=False).ratio() if base else 0.0
    return {"raw_copy": jac >= 0.95 and not PH.search(out), "jaccard": round(jac, 4),
            "n_placeholders": len(set(PH.findall(out))), "empty": not out.strip(),
            "nonph_ratio": round(ratio, 4), "malformed": ratio < 0.90 and bool(out.strip())}

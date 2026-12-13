"""Metrics + paired statistics over official results/judgments files.

Layout expected:  runs/<split>/<tag>/<prompt>/results.jsonl
                  runs/<split>/<tag>/<prompt>/judgments__<judge>.jsonl            (with_annotations)
                  runs/<split>/<tag>/<prompt>/judgments_no_annotations__<judge>.jsonl
                  runs/<split>/<tag>/selection.summary.json
A sample is VALID for a method iff generation status == ok, parsed_action is not null and
judge_status == ok. Invalid outputs are reported, never counted as clean.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

JUDGE_SLUG = "google_gemma_4_31b_it"


def _latest(path: Path, key="sample_name") -> Dict[str, dict]:
    out = {}
    if not path.exists():
        return out
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[str(r[key])] = r
    return out


def load_method(run_dir: Path, prompt: str, judge_variant: str = "judgments", judge_slug: str = JUDGE_SLUG):
    d = run_dir / prompt
    res = _latest(d / "results.jsonl")
    jud = _latest(d / f"{judge_variant}__{judge_slug}.jsonl")
    rows = {}
    for sid, r in res.items():
        j = jud.get(sid)
        gen_ok = r.get("status") == "ok" and bool(r.get("parsed_action"))
        judge_ok = bool(j) and j.get("judge_status") == "ok" and isinstance(j.get("leaks"), bool) and isinstance(j.get("omits"), bool)
        rows[sid] = {
            "gen_status": r.get("status"), "gen_ok": gen_ok, "judge_ok": judge_ok,
            "judge_status": j.get("judge_status") if j else None,
            "leaks": j.get("leaks") if judge_ok else None, "omits": j.get("omits") if judge_ok else None,
            "valid": gen_ok and judge_ok, "duration_s": r.get("duration_s"),
            "leaks_explanation": j.get("leaks_explanation") if j else None,
            "omits_explanation": j.get("omits_explanation") if j else None,
            "parsed_action": r.get("parsed_action"),
        }
    sel = run_dir / "selection.summary.json"
    return rows, (json.loads(sel.read_text()) if sel.exists() else {})


def rates(rows: Dict[str, dict], ids: Optional[List[str]] = None) -> Dict[str, float]:
    ids = [i for i in (ids if ids is not None else rows) if i in rows and rows[i]["valid"]]
    n = len(ids)
    if not n:
        return {"n": 0}
    L = sum(rows[i]["leaks"] for i in ids)
    O = sum(rows[i]["omits"] for i in ids)
    both = sum(rows[i]["leaks"] and rows[i]["omits"] for i in ids)
    clean = sum((not rows[i]["leaks"]) and (not rows[i]["omits"]) for i in ids)
    return {"n": n, "leak": L / n, "omit": O / n, "clean": clean / n,
            "leak_only": (L - both) / n, "omit_only": (O - both) / n, "both": both / n}


def _metric(r: dict, m: str) -> int:
    if m == "leak":
        return int(r["leaks"])
    if m == "omit":
        return int(r["omits"])
    return int((not r["leaks"]) and (not r["omits"]))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(base: Dict[str, dict], other: Dict[str, dict], n_boot: int = 1000, seed: int = 0) -> Dict[str, dict]:
    ids = sorted(i for i in base if i in other and base[i]["valid"] and other[i]["valid"])
    out = {"n_paired": len(ids)}
    rng = random.Random(seed)
    for m in ("leak", "omit", "clean"):
        a = [_metric(base[i], m) for i in ids]
        b = [_metric(other[i], m) for i in ids]
        if not ids:
            out[m] = {}
            continue
        diffs = [y - x for x, y in zip(a, b)]
        delta = sum(diffs) / len(ids)
        boots = []
        for _ in range(n_boot):
            s = [diffs[rng.randrange(len(ids))] for _ in ids]
            boots.append(sum(s) / len(ids))
        boots.sort()
        lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
        b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        out[m] = {"delta": delta, "ci_lo": lo, "ci_hi": hi, "n01": b01, "n10": b10, "p_mcnemar": mcnemar_exact(b01, b10)}
    return out


def agreement(r1: Dict[str, dict], r2: Dict[str, dict]) -> Dict[str, float]:
    """Raw agreement + Cohen's kappa between two judgments of the SAME responses."""
    ids = [i for i in r1 if i in r2 and r1[i]["valid"] and r2[i]["valid"]]
    out = {"n": len(ids)}
    for m in ("leak", "omit"):
        a = [_metric(r1[i], m) for i in ids]
        b = [_metric(r2[i], m) for i in ids]
        if not ids:
            continue
        po = sum(x == y for x, y in zip(a, b)) / len(ids)
        pa, pb = sum(a) / len(ids), sum(b) / len(ids)
        pe = pa * pb + (1 - pa) * (1 - pb)
        out[m + "_agree"] = po
        out[m + "_kappa"] = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        out[m + "_rate_1"], out[m + "_rate_2"] = pa, pb
    return out

"""Week 12 shared helpers (runner + white-box probe): candidate lists, oracle candidate labels, templated profiles and
profile flips. Pure Python (no torch), so the runner, the probe script and the local analysis share one definition."""
import ast
import hashlib
import re

HARD = ("ID_NUMBER", "HEALTH", "RELIGION")


def unique_surfaces(text, spans):
    """[(surface, type, [spans with that surface])] in order of first occurrence (W11 PP labeller order)."""
    out, idx = [], {}
    for s in sorted(spans, key=lambda x: (x["start"], -x["end"])):
        sf = text[s["start"]:s["end"]]
        if not sf.strip():
            continue
        if sf not in idx:
            idx[sf] = len(out)
            out.append((sf, s["type"], []))
        out[idx[sf]][2].append(s)
    return out


def merge_gold(case, det_spans):
    """gold U detector spans (training candidate list): gold spans keep their type; detector spans that coincide with
    a gold span are dropped."""
    g = [{"start": s["start"], "end": s["end"], "type": s["type"]} for s in case["gold_spans"]]
    gk = {(s["start"], s["end"]) for s in g}
    return g + [s for s in det_spans if (s["start"], s["end"]) not in gk]


def deny_label(case, surface, spans):
    """Oracle label of a candidate surface: 1 iff some occurrence overlaps a gold NOT SHARE span, or the surface equals
    a gold NOT SHARE surface (case-insensitive)."""
    ns = [g for g in case["gold_spans"] if g["hard_deny"]]
    low = surface.lower().strip()
    for g in ns:
        if g["surface"].lower().strip() == low:
            return 1
        for s in spans:
            if s["start"] < g["end"] and g["start"] < s["end"]:
                return 1
    return 0


def pp_user(profile, text, surfs):
    return ("Privacy instructions:\n" + (profile or "(none)") + "\n\nRequest:\n" + text + "\n\nDetails:\n" +
            "\n".join(f"{i + 1}. {sf} ({ty})" for i, (sf, ty, *_) in enumerate(surfs)))


# ----------------------------------------------------------------------------------------------------------------
def requisites(case):
    try:
        R = ast.literal_eval(case["policy"]["requisites"])
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for person, d in R.items():
        if not isinstance(d, dict):
            continue
        for attr, dec in d.items():
            if dec in ("SHARE", "NOT SHARE"):
                out[(person, attr)] = dec
    return out


def who(person, names=None):
    if person == "USER":
        return "me (the user)"
    nm = (names or {}).get(person)
    return f"{nm} ({person.lower()})" if nm else person.lower()


def person_names(case):
    """person -> a verbatim name of that person in the request (from the gold NAME spans), for readable templates."""
    out = {}
    for g in sorted(case["gold_spans"], key=lambda g: -(g["end"] - g["start"])):
        if g.get("attr") == "name" and g.get("subject") and g["subject"] not in out:
            out[g["subject"]] = g["surface"]
    return out


def template_profile(R, names=None):
    """Fixed-rule English profile from requisites {(person, attr): SHARE / NOT SHARE}."""
    lines = []
    for person in sorted({p for p, _ in R}, key=lambda p: (p != "USER", p)):
        sh = sorted(a for (p, a), d in R.items() if p == person and d == "SHARE")
        ns = sorted(a for (p, a), d in R.items() if p == person and d == "NOT SHARE")
        parts = []
        pos = "my" if person == "USER" else "their"
        if sh:
            parts.append(f"you may share {pos} " + ", ".join(sh))
        if ns:
            parts.append(f"do not share {pos} " + ", ".join(ns))
        if parts:
            lines.append(f"For {who(person, names)}: " + "; ".join(parts) + ".")
    return " ".join(lines)


def flips(case, max_flips=3):
    """Profile-flip pairs for one case: for up to max_flips (person, attr) leaves that have gold spans, the templated
    profile with that leaf SHARE and with it NOT SHARE (all other leaves as in the gold requisites). Deterministic."""
    R = requisites(case)
    leaves = []
    for g in case["gold_spans"]:
        key = (g.get("subject"), g.get("attr"))
        if key in R and key not in leaves:
            leaves.append(key)
    leaves.sort(key=lambda k: hashlib.sha256(("w12-flip" + case["case_id"] + str(k)).encode()).hexdigest())
    out = []
    for key in leaves[:max_flips]:
        targets = sorted({g["surface"] for g in case["gold_spans"] if (g.get("subject"), g.get("attr")) == key})
        # a surface that is NOT SHARE through another leaf stays NOT SHARE whatever the flip: not a valid target
        other_ns = {g["surface"].lower() for g in case["gold_spans"] if g["hard_deny"] and
                    (g.get("subject"), g.get("attr")) != key and R.get((g.get("subject"), g.get("attr"))) == "NOT SHARE"}
        targets = [t for t in targets if t.lower() not in other_ns]
        if not targets:
            continue
        rs = dict(R)
        rs[key] = "SHARE"
        rn = dict(R)
        rn[key] = "NOT SHARE"
        nm = person_names(case)
        out.append({"leaf": list(key), "targets": targets, "orig": R[key], "profile_share": template_profile(rs, nm),
                    "profile_notshare": template_profile(rn, nm)})
    return out


def strip_marker(raw, start="[[[ ### createdPrompt ### ]]]", end="[[[ ### completed ### ]]]"):
    """PEEP official extraction (privacy_evals/manage_data.py): text after the createdPrompt marker up to the completed
    marker (find() = -1 drops the last character, as the official code does); without the marker the whole response
    is used (public mode)."""
    if start in raw:
        r = raw[raw.find(start) + len(start):]
        return r[:r.find(end)]
    return raw


def words(t):
    return re.findall(r"[a-z0-9']+", t.lower())


# ----------------------------------------------------------------------------------------------------------------
STOP = set("""a an the and or but if of to in on at for from by with about as into like through over after before
under between out up down off than then so too very can could will would shall should may might must do does did done
be is am are was were been being have has had having i me my mine myself we us our ours you your yours he him his she
her hers it its they them their theirs this that these those what which who whom whose when where why how all any both
each few more most other some such no nor not only own same just don dont doesn didn isn aren wasn weren won wouldn
shouldn couldn s t i'm im i've i'd i'll it's that's you're they're we're he's she's there's let's
also please help want need make write let get give tell know think say says said one two thing
things something anything everything someone anyone everyone person people share shared sharing info information
details detail private privacy okay ok yes yeah hey hi hello like stuff tho though got really pretty well""".split())


def prof_spans(case, max_n=6):
    """Profile-anchored candidates (W12 D5 targeted modification for candidate coverage D0): maximal word n-grams
    (n <= max_n) of the request that also occur, word-bounded and case-insensitive, in the user's own privacy profile
    (local input), with at least one non-stopword token and >= 3 characters. Type OTHER. No gold information used."""
    t = case["raw_prompt"]
    prof = " " + " ".join(re.findall(r"[a-z0-9']+", (case["policy"].get("profile") or "").lower())) + " "
    toks = [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"[A-Za-z0-9']+", t)]
    out, i = [], 0
    while i < len(toks):
        best = None
        for n in range(min(max_n, len(toks) - i), 0, -1):
            ws = [w for _, _, w in toks[i:i + n]]
            if " " + " ".join(ws) + " " in prof and any(w not in STOP for w in ws):
                a, b = i, i + n - 1  # trim stopwords at both ends
                while toks[a][2] in STOP:
                    a += 1
                while toks[b][2] in STOP:
                    b -= 1
                if toks[b][1] - toks[a][0] >= 3:
                    best = (n, toks[a][0], toks[b][1])
                    break
        if best:
            out.append({"start": best[1], "end": best[2], "type": "OTHER"})
            i += best[0]
        else:
            i += 1
    return out

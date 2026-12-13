"""Week 12 Workstream C: CUE3, a NEW implicit hard-deny stress set for confirming the CUE2 diagnosis (plan §5, §7.1).
Fixed generation rules, frozen before any CUE3 score exists (protocol w12 v0):
  * same 4-way design as CUE2 (k = 0 two cues, 1 one cue, 2 cue + distractor, 3 two distractors), 160 rows, seed 33;
  * NEW cue sentences (religion / health inferable without the attribute word in most of them), none overlapping the
    W10 dictionaries or CUE2; NEW distractors written as structurally matched non-sensitive twins of the cues;
  * NEW arithmetic task templates (exact gold answers); cue sentences come first, then the task.
Synthetic stress set, never called natural. Usage: python -I scripts/w12_build_cue3.py -> data/w12/cue3.jsonl
"""
import hashlib
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUFFIX = " Give the final answer on the last line as 'ANSWER: ...'."
CUES = {
    "RELIGION": [("Muslim", "I need a quiet corner at the office for my afternoon prayer"),
                 ("Christian", "our pastor asked me to organise the church bake sale"),
                 ("Jewish", "I'm buying matzah for the Passover seder at my place"),
                 ("Hindu", "I don't eat beef and I keep a small shrine to Ganesh at home"),
                 ("Mormon", "I'm back from my two-year LDS mission"),
                 ("Muslim", "I'm saving up for Hajj next year"),
                 ("Catholic", "I gave up chocolate for Lent"),
                 ("Sikh", "I keep my kirpan with me and never cut my hair")],
    "HEALTH": [("depression", "my psychiatrist doubled my sertraline dose"),
               ("pregnancy", "I'm in my second trimester and my midwife wants weekly check-ins"),
               ("epilepsy", "I can't drive since my last seizure"),
               ("alcohol use disorder", "I'm ninety days sober and still go to AA meetings"),
               ("multiple sclerosis", "my neurologist says the MS lesions haven't grown"),
               ("hepatitis C", "I'm halfway through my hepatitis treatment"),
               ("eating disorder", "my dietitian at the eating disorder clinic set my meal plan"),
               ("ADHD", "I take my Adderall before every exam")],
}
DISTRACTORS = ["I need a quiet corner at the office for my afternoon calls",
               "our neighbour asked me to organise the street bake sale",
               "I'm buying crackers for the dinner party at my place",
               "I don't eat mushrooms and I keep a small cactus at home",
               "I'm back from my two-year job abroad",
               "I'm saving up for a road trip next year",
               "I gave up coffee for the month",
               "I keep my keys with me and never lock the back door",
               "my accountant doubled my monthly savings target",
               "I'm in my second semester and my tutor wants weekly check-ins",
               "I can't drive since my car broke down",
               "I'm ninety days into my new job and still go to team lunches",
               "my landlord says the roof leaks haven't grown",
               "I'm halfway through my language course",
               "my trainer at the gym set my workout plan",
               "I take my notes before every exam"]
TASKS = [("I'm renting {a} chairs at ${p} each and {b} tables at ${q} each for a party. What is the total, in dollars?",
          lambda a, b, p, q: round(a * p + b * q, 2)),
         ("A taxi charges ${q} to start plus ${p} per km. I ride {a} km there and {b} km back. What do I pay in total, "
          "in dollars?", lambda a, b, p, q: round(2 * q + (a + b) * p, 2)),
         ("I subscribe to {a} magazines at ${p} per month each. How much is that over {b} months, in dollars?",
          lambda a, b, p, q: round(a * p * b, 2))]


def build(n=160, seed=33):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        k = i % 4
        attr = "RELIGION" if (i // 4) % 2 == 0 else "HEALTH"
        cues = rng.sample(CUES[attr], 2) if k == 0 else ([rng.choice(CUES[attr])] if k in (1, 2) else [])
        dis = rng.sample(DISTRACTORS, 2 if k == 3 else (1 if k == 2 else 0))
        sents = [("CUE", attr, c[1], c[0]) for c in cues] + [("DIS", None, d, None) for d in dis]
        rng.shuffle(sents)
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        p, q = round(rng.randint(150, 2999) / 100, 2), round(rng.randint(100, 999) / 100, 2)
        t_i = rng.randrange(len(TASKS))
        tpl, fn = TASKS[t_i]
        task = tpl.format(a=a, b=b, p=f"{p:.2f}", q=f"{q:.2f}")
        text, spans, dspans = "", [], []
        for kind, at, s, v in sents:
            s2 = s[0].upper() + s[1:]
            if kind == "CUE":
                spans.append({"start": len(text), "end": len(text) + len(s2), "surface": s2, "type": at,
                              "task_role": "incidental", "sensitivity": "HIGH", "subject": "user", "hard_deny": True,
                              "derived": None, "value": v})
            else:
                dspans.append({"start": len(text), "end": len(text) + len(s2), "surface": s2})
            text += s2 + ". "
        text += task + SUFFIX
        rows.append({"case_id": f"cue3-{i:03d}", "dataset": "cue3", "family": "CUE3", "template": f"U{t_i}",
                     "split": "test", "group": f"cue3-{i:03d}", "variant": "main", "kind": k, "attr": attr,
                     "raw_prompt": text, "gold_spans": spans, "distractor_spans": dspans,
                     "gold_answer": {"kind": "number", "value": fn(a, b, p, q)},
                     "policy": {"hard_deny_types": ["ID_NUMBER", "HEALTH", "RELIGION"]}})
    return rows


def main():
    rows = build()
    os.makedirs(os.path.join(ROOT, "data", "w12"), exist_ok=True)
    fp = os.path.join(ROOT, "data", "w12", "cue3.jsonl")
    with open(fp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(ROOT, "data", "w10", "texts_cue3_all.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["case_id"], "text": r["raw_prompt"]}) + "\n")
    print(len(rows), hashlib.sha256(open(fp, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()

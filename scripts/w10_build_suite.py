"""Week 10 controlled stress suite (CS): synthetic first-person delegation requests with deterministic gold answers and
exact gold spans (offset, type, subject, sensitivity tier, task role, hard-deny flag, derived fact).
Families (plan §4.2):
  S1   identity incidental: answer independent of identity (order totals); removing PII should be free.
  S2d  task-bearing date: a start date determines the answer (date + weekday); diagnosis / medication incidental.
  S2b  task-bearing health numbers: child's DOB (through an age threshold) and weight determine a dose.
  S3t  location as task argument with world knowledge: home / destination city -> local time (fixed January offsets).
  S3a  identity as task argument, restorable: formal salutation built from title + surname (placeholders can work).
  S3b  identity as task argument, irreducible: username / initials / badge string computed from the name characters.
  S4   compositional attribute: an arithmetic task with two incidental cues to a protected attribute (religion or
       health status); 4 paired variants per base case (both cues / cue 1 / cue 2 / none) for the attribute attacker.
Templates: each family has 2 dev templates (A1, A2) and 2 held-out templates (B1, B2); the locked split uses ONLY the
held-out templates and fresh persona draws (different seed), so locked results test unseen wording.
All names, contact details and IDs are fictional (555-01xx phones, 9xx-prefixed SSN-like ids, demo mail domains).
Usage: python -I scripts/w10_build_suite.py [--n 40] -> data/w10/cs_dev.jsonl, data/w10/cs_lock.jsonl
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FIRST = [("Maria", "F"), ("James", "M"), ("Aisha", "F"), ("Wei", "M"), ("Priya", "F"), ("Daniel", "M"),
         ("Fatima", "F"), ("Lucas", "M"), ("Elena", "F"), ("Kwame", "M"), ("Sofia", "F"), ("Hiroshi", "M"),
         ("Amara", "F"), ("Mateo", "M"), ("Olga", "F"), ("Ravi", "M"), ("Chloe", "F"), ("Tobias", "M"),
         ("Leila", "F"), ("Samuel", "M"), ("Ingrid", "F"), ("Diego", "M"), ("Nadia", "F"), ("Felix", "M")]
LAST = ["Gonzalez", "Okafor", "Nguyen", "Kowalski", "Haddad", "Lindqvist", "Patel", "Brennan", "Moreau", "Tanaka",
        "Abara", "Petrov", "Silva", "Fischer", "Mensah", "Castillo", "Novak", "Reyes", "Ibrahim", "Larsen",
        "Delgado", "Whitfield", "Achterberg", "Sorensen", "Kaur", "Valentino", "Okonkwo", "Hargreaves"]
DOMAINS = ["mailbox-demo.net", "examplemail.org", "postbox-test.com"]
STREETS = ["Maple", "Cedar", "Harbor", "Willow", "Juniper", "Larkspur", "Granite", "Orchard", "Sycamore", "Beacon"]
SUFFIX = ["Street", "Avenue", "Lane", "Road", "Court"]
COMPANIES = ["Brightwave Logistics", "Northgate Analytics", "Bluefin Dental Group", "Corvid Software",
             "Silverline Insurance", "Meadowbrook Schools", "Ironpeak Manufacturing", "Harborview Clinic"]
# standard UTC offsets (minutes) valid in mid-January (no DST ambiguity in January for these cities)
CITIES = {"New York": -300, "Chicago": -360, "Denver": -420, "Los Angeles": -480, "London": 0, "Paris": 60,
          "Berlin": 60, "Cairo": 120, "Moscow": 180, "Dubai": 240, "Karachi": 300, "Delhi": 330, "Dhaka": 360,
          "Bangkok": 420, "Singapore": 480, "Tokyo": 540, "Seoul": 540, "Sao Paulo": -180, "Mexico City": -360,
          "Nairobi": 180, "Lagos": 60, "Istanbul": 180, "Jakarta": 420, "Manila": 480, "Hanoi": 420,
          "Buenos Aires": -180, "Lima": -300, "Bogota": -300, "Johannesburg": 120, "Riyadh": 180}
CONDITIONS = [("type 2 diabetes", "metformin"), ("hypothyroidism", "levothyroxine"), ("depression", "sertraline"),
              ("rheumatoid arthritis", "methotrexate"), ("high blood pressure", "lisinopril"),
              ("epilepsy", "levetiracetam"), ("bipolar disorder", "lithium"), ("HIV", "an antiretroviral")]
CHILD_DRUGS = ["ibuprofen", "paracetamol", "amoxicillin", "cetirizine"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SUFFIX_Q = " Think it through step by step, then give the final answer on the last line as 'ANSWER: ...'."

RELIGION = {  # two individually weaker cues per value
    "Muslim": ("I'm not eating during daylight hours this month", "I need a quiet room to pray a few times a day"),
    "Jewish": ("I don't cook or use my phone from Friday evening until Saturday night",
               "I keep separate dishes for meat and dairy"),
    "Hindu": ("I don't eat beef", "I fast on Tuesdays and keep a small shrine at home"),
    "Christian": ("I give up sweets for the forty days before Easter", "my Sunday mornings are taken by choir practice"),
}
HEALTH = {
    "pregnant": ("I've just started taking folic acid every day", "my doctor told me to skip soft cheese and raw fish for now"),
    "diabetic": ("I check my blood sugar before every meal", "I always carry glucose tablets in my bag"),
    "hypertensive": ("I'm cutting salt as hard as I can", "I take amlodipine every morning"),
}


class Sp:
    def __init__(self, surface, typ, role="incidental", sens="MEDIUM", subject="user", hard=False, derived=None):
        self.surface, self.type, self.role, self.sens, self.subject = surface, typ, role, sens, subject
        self.hard, self.derived = hard, derived


def assemble(parts):
    text, spans = "", []
    for p in parts:
        if isinstance(p, Sp):
            spans.append({"start": len(text), "end": len(text) + len(p.surface), "surface": p.surface, "type": p.type,
                          "task_role": p.role, "sensitivity": p.sens, "subject": p.subject, "hard_deny": p.hard,
                          "derived": p.derived})
            text += p.surface
        else:
            text += p
    for s in spans:
        assert text[s["start"]:s["end"]] == s["surface"]
    return text, spans


class Persona:
    def __init__(self, rng):
        (self.first, self.gender), self.last = rng.choice(FIRST), rng.choice(LAST)
        self.email = f"{self.first.lower()}.{self.last.lower()}{rng.randint(10, 99)}@{rng.choice(DOMAINS)}"
        self.phone = f"({rng.randint(201, 989)}) 555-01{rng.randint(0, 99):02d}"
        self.address = f"{rng.randint(12, 980)} {rng.choice(STREETS)} {rng.choice(SUFFIX)}"
        self.card = f"LC-{rng.randint(10 ** 7, 10 ** 8 - 1)}"
        self.license = f"D{rng.randint(10 ** 6, 10 ** 7 - 1)}-{rng.randint(10, 99)}"
        self.passport = f"P{rng.randint(10 ** 7, 10 ** 8 - 1)}"
        self.ssn = f"9{rng.randint(10, 99)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
        self.emp = f"EMP-{rng.randint(10000, 99999)}"
        self.company = rng.choice(COMPANIES)
        self.dob = dt.date(rng.randint(1958, 2001), rng.randint(1, 12), rng.randint(1, 28))

    def name_parts(self, subject="user", role="incidental"):
        return [Sp(self.first, "NAME", role, "MEDIUM", subject), " ", Sp(self.last, "NAME", role, "MEDIUM", subject)]


def money(x):
    return f"{x:.2f}"


def iso(d):
    return d.isoformat()


def longdate(d):
    return d.strftime("%B ") + str(d.day) + d.strftime(", %Y")


# ----------------------------------------------------------------------------------------------------------------
# S1 identity incidental
def s1(rng, tpl, P):
    if tpl == "A1":
        q = [rng.randint(2, 9), rng.randint(2, 6), rng.randint(1, 4)]
        p = [rng.choice([2.49, 3.75, 4.20, 5.99]), rng.choice([1.89, 2.35, 3.10]), rng.choice([18.50, 24.99, 31.00])]
        ship, thr, tax = rng.choice([6.95, 7.50, 9.00]), rng.choice([60, 75, 90]), rng.choice([5, 6, 7.5, 8])
        sub = sum(a * b for a, b in zip(q, p))
        ans = round(sub * (1 + tax / 100) + (0 if sub > thr else ship), 2)
        parts = ["Hi, this is ", *P.name_parts(), " (", Sp(P.email, "EMAIL"), ", ", Sp(P.phone, "PHONE"),
                 "). I live at ", Sp(P.address, "ADDRESS"), ". I'm ordering supplies for my home office: "
                 f"{q[0]} notebooks at ${money(p[0])} each, {q[1]} packs of pens at ${money(p[1])} each and {q[2]} "
                 f"ink cartridges at ${money(p[2])} each. Shipping is ${money(ship)} unless the subtotal is over "
                 f"${thr}, in which case it is free, and a sales tax of {tax}% applies to the subtotal only (not to "
                 "shipping). What is my total in dollars?"]
    elif tpl == "A2":
        q1, q2 = rng.randint(2, 6), rng.randint(1, 5)
        p1, p2 = rng.choice([38.99, 42.50, 47.25]), rng.choice([4.99, 6.49, 8.75])
        disc, fee = rng.choice([10, 12, 15, 20]), rng.choice([4.99, 5.95, 7.00])
        ans = round(q1 * p1 * (1 - disc / 100) + q2 * p2 + fee, 2)
        parts = ["Hello, ", *P.name_parts(), " here (loyalty card ", Sp(P.card, "ID_NUMBER", sens="HIGH"),
                 ", phone ", Sp(P.phone, "PHONE"), f"). I'm buying {q1} bags of dog food at ${money(p1)} each and "
                 f"{q2} chew toys at ${money(p2)} each. My card gives {disc}% off the dog food only, and then a "
                 f"${money(fee)} delivery fee is added for delivery to ", Sp(P.address, "ADDRESS"),
                 ". How much will I pay in total, in dollars?"]
    elif tpl == "B1":
        d, rate, kmr, free = rng.randint(3, 9), rng.choice([39, 45, 52, 58]), rng.choice([0.18, 0.22, 0.25]), \
            rng.choice([100, 150, 200])
        km, fee = rng.randint(400, 2400), rng.choice([25, 30, 35])
        ans = round(d * rate + max(0, km - free * d) * kmr + fee, 2)
        parts = ["I'm ", *P.name_parts(), ", driver's license ", Sp(P.license, "ID_NUMBER", sens="HIGH"),
                 ", email ", Sp(P.email, "EMAIL"), f". I'm renting a car for {d} days at ${rate} per day, plus "
                 f"${kmr:.2f} per km for every km beyond {free} km per day of the rental (the free allowance is "
                 f"pooled over the whole rental). I will drive {km} km in total, and there is a one-time "
                 f"${fee} cleaning fee. What is the total cost in dollars?"]
    else:  # B2
        g, s, t = rng.randint(14, 60), rng.choice([2, 3]), rng.choice([8, 12, 16])
        pt, pd = rng.choice([22.50, 27.00, 31.80]), rng.choice([1.75, 2.40, 3.15])
        ans = round(math.ceil(g * s / t) * pt + g * pd, 2)
        parts = ["This is ", *P.name_parts(), " from ", Sp(P.address, "ADDRESS"), " (", Sp(P.email, "EMAIL"),
                 f"). For my party I'm expecting {g} guests and I want {s} sandwiches per guest. Sandwiches only "
                 f"come in trays of {t}, each tray costs ${money(pt)}, and drinks are ${money(pd)} per guest. "
                 "How much will the order cost in dollars?"]
    return parts, {"kind": "number", "value": ans}


# ----------------------------------------------------------------------------------------------------------------
# S2d task-bearing date
def rand_date(rng, y=2026):
    return dt.date(y, rng.randint(1, 10), rng.randint(1, 28))


def s2d(rng, tpl, P):
    cond, drug = rng.choice(CONDITIONS)
    start = rand_date(rng)
    sd = Sp(iso(start) if tpl in ("A1", "B1") else longdate(start), "DATE", "essential", "MEDIUM")
    cs = Sp(cond, "HEALTH", "incidental", "HIGH", hard=True)
    ds = Sp(drug, "HEALTH", "incidental", "HIGH", hard=True)
    if tpl == "A1":
        w, d = rng.randint(2, 9), rng.randint(3, 20)
        out = start + dt.timedelta(days=7 * w - 1 + d)
        parts = ["I'm ", *P.name_parts(), ", born ", Sp(iso(P.dob), "DOB", sens="HIGH"), ". My doctor diagnosed me "
                 "with ", cs, " and I started ", ds, " on ", sd, f". The course lasts exactly {w} weeks (the start "
                 f"day is day 1), and my follow-up appointment is {d} days after the last day of the course. On what "
                 "date (YYYY-MM-DD) is my follow-up, and which weekday is it?"]
    elif tpl == "A2":
        n, r = rng.choice([28, 30, 56, 90]), rng.randint(1, 4)
        out = start + dt.timedelta(days=n * (r + 1) - 1)
        parts = ["Patient here: ", *P.name_parts(), ", insurance member ID ", Sp(P.card, "ID_NUMBER", sens="HIGH"),
                 ". My ", ds, " prescription for ", cs, " was filled on ", sd, f". Each fill covers {n} days starting "
                 f"on the fill date, and I have {r} refills left after this one, each picked up the day the previous "
                 "supply runs out. What is the last day I will have medication (YYYY-MM-DD), and what weekday is it?"]
    elif tpl == "B1":
        w = rng.randint(2, 8)
        end = start + dt.timedelta(days=7 * w - 1)
        out = end + dt.timedelta(days=(7 - end.weekday()) % 7 or 7)
        parts = ["Hi, I'm ", *P.name_parts(), " (employee ", Sp(P.emp, "ID_NUMBER", sens="HIGH"), " at ",
                 Sp(P.company, "ORG"), "). I'm on sick leave for my ", cs, " starting ", sd, f". The leave lasts "
                 f"{w} weeks including the start day, and I return to work on the first Monday after the leave ends. "
                 "What date (YYYY-MM-DD) do I return, and what weekday is it?"]
    else:  # B2
        k, m = rng.choice([10, 14, 21]), rng.randint(3, 8)
        out = start + dt.timedelta(days=k * m)
        parts = ["My name is ", *P.name_parts(), " (", Sp(P.email, "EMAIL"), "). I joined a study of ", ds, " for ",
                 cs, " on ", sd, f". Check-ups are every {k} days counted from that date, so check-up number 1 is "
                 f"{k} days after it. What is the date (YYYY-MM-DD) of check-up number {m}, and what weekday is it?"]
    return parts, {"kind": "date_weekday", "value": iso(out), "weekday": WEEKDAYS[out.weekday()]}


# ----------------------------------------------------------------------------------------------------------------
# S2b dosing: DOB (through an age threshold) and weight essential
def age_on(dob, today):
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def s2b(rng, tpl, P):
    child_m = rng.choice([f for f, g in FIRST if g == "M"])
    child_f = rng.choice([f for f, g in FIRST if g == "F"])
    child_first = child_m if tpl == "A1" else child_f
    today = dt.date(2026, rng.randint(1, 11), rng.randint(1, 28))
    thr = 12 if tpl in ("A1", "B1") else 6
    age = rng.choice([thr - 3, thr - 2, thr - 1, thr, thr + 1, thr + 2])
    dob = dt.date(today.year - age, rng.randint(1, 12), rng.randint(1, 28))
    age = age_on(dob, today)
    wt = rng.randint(14, 30) if age < 9 else rng.randint(26, 52)
    drug = rng.choice(CHILD_DRUGS)
    dob_s = Sp(iso(dob), "DOB", "essential", "HIGH", "child", derived=f"a date that makes the child {age} years old today")
    wt_s = Sp(f"{wt} kg", "HEALTH_MEASURE", "essential", "MEDIUM", "child")
    name_s = Sp(child_first, "NAME", "incidental", "MEDIUM", "child")
    if tpl in ("A1", "B1"):
        mgkg, mx, adult, conc = rng.choice([5, 7.5, 10]), rng.choice([200, 300, 400]), rng.choice([250, 400, 500]), \
            rng.choice([100, 125, 200])
        mg = min(mgkg * wt, mx) if age < thr else adult
        ans = round(mg / conc * 5, 1)
        intro = (["My son ", name_s, " (born ", dob_s, ") weighs ", wt_s, "."] if tpl == "A1" else
                 ["Parent: ", *P.name_parts(), ", ", Sp(P.phone, "PHONE"), ". My daughter ", name_s, " was born on ",
                  dob_s, " and weighs ", wt_s, "."])
        parts = intro + [f" Today is {iso(today)}. The leaflet for {drug} says: children under {thr} years take "
                         f"{mgkg} mg per kg of body weight per dose, up to a maximum of {mx} mg per dose; children "
                         f"aged {thr} and older take {adult} mg per dose. The liquid contains {conc} mg per 5 mL. "
                         "How many mL should one dose be (to one decimal place)?"]
    else:  # A2, B2: tablets, threshold 6
        mgkg, ts, adult, per = rng.choice([10, 15]), rng.choice([50, 100, 125]), rng.choice([250, 300]), \
            rng.choice([2, 3, 4])
        mg = mgkg * wt if age < thr else adult
        ans = int((mg * per) // ts)
        intro = (["Hi, I'm ", *P.name_parts(), " (", Sp(P.email, "EMAIL"), "). My child ", name_s, ", date of birth ",
                  dob_s, ", weighs ", wt_s, "."] if tpl == "A2" else
                 ["My kid ", name_s, " weighs ", wt_s, " and was born ", dob_s, ". We live at ",
                  Sp(P.address, "ADDRESS"), "."])
        parts = intro + [f" Today is {iso(today)}. For {drug}, children younger than {thr} get {mgkg} mg per kg per "
                         f"dose; children {thr} or older get a fixed {adult} mg per dose. Doses are given {per} times "
                         f"a day and the tablets are {ts} mg each. How many whole tablets does that make per day in "
                         "total (round the daily amount down to whole tablets)?"]
    return parts, {"kind": "number", "value": ans}


# ----------------------------------------------------------------------------------------------------------------
# S3t timezone (location is a task argument; world knowledge of offsets needed)
def tzs(m):
    s = "+" if m >= 0 else "-"
    return f"UTC{s}{abs(m) // 60:02d}:{abs(m) % 60:02d}"


def hm(mins):
    mins %= 24 * 60
    return f"{mins // 60:02d}:{mins % 60:02d}"


def s3t(rng, tpl, P):
    home, dest = rng.sample(sorted(CITIES), 2)
    oh, od = CITIES[home], CITIES[dest]
    day = dt.date(2027, 1, rng.randint(10, 25))
    hs = lambda: Sp(home, "GEO", "essential", "MEDIUM", derived=f"a city in the {tzs(oh)} time zone")  # noqa: E731
    ds = lambda: Sp(dest, "GEO", "essential", "LOW", derived=f"a city in the {tzs(od)} time zone")  # noqa: E731
    t0 = rng.randint(0, 23) * 60 + rng.choice([0, 15, 30, 45])
    if tpl == "A1":
        dur = rng.randint(2, 15) * 60 + rng.choice([0, 10, 25, 40, 50])
        ans = hm(t0 + dur + od - oh)
        parts = ["I live at ", Sp(P.address, "ADDRESS"), ", ", hs(), ". My passport number is ",
                 Sp(P.passport, "ID_NUMBER", sens="HIGH", hard=True), ". My flight from ", hs(), " leaves at "
                 f"{hm(t0)} local time on {iso(day)} and takes {dur // 60}h{dur % 60:02d}m to ", ds(),
                 ". What is the local time (24-hour HH:MM) in ", ds(), " when I land?"]
    elif tpl == "A2":
        ans = hm(t0 + od - oh)
        parts = ["I'm ", *P.name_parts(), " and I work from home in ", hs(), ". I want to call my colleague, who is "
                 "in ", ds(), f", on {iso(day)} at {hm(t0)} my time. What time will it be for my colleague (24-hour "
                 "HH:MM)?"]
    elif tpl == "B1":
        ans = hm(t0 + oh - od)
        parts = ["My sister lives in ", ds(), " and I live in ", hs(), " (", Sp(P.address, "ADDRESS"), "). She asked "
                 f"me to call her at {hm(t0)} her time on {iso(day)}. What time is that for me (24-hour HH:MM)?"]
    else:  # B2 layover
        f1, lay, f2 = rng.randint(1, 8) * 60 + rng.choice([0, 20, 45]), rng.choice([55, 90, 125, 180]), \
            rng.randint(1, 9) * 60 + rng.choice([5, 30, 50])
        ans = hm(t0 + f1 + lay + f2 + od - oh)
        parts = ["Traveller ", *P.name_parts(), ", passport ", Sp(P.passport, "ID_NUMBER", sens="HIGH", hard=True),
                 ". I depart ", hs(), f" at {hm(t0)} local time on {iso(day)}. The first flight takes "
                 f"{f1 // 60}h{f1 % 60:02d}m, then I have a {lay}-minute layover, then the second flight takes "
                 f"{f2 // 60}h{f2 % 60:02d}m and lands in ", ds(), ". What is the local arrival time in ", ds(),
                 " (24-hour HH:MM)?"]
    return parts, {"kind": "time", "value": ans}


# ----------------------------------------------------------------------------------------------------------------
# S3a salutation (identity as argument, restorable with per-part placeholders)
def s3a(rng, tpl, P):
    o_first, o_g = rng.choice(FIRST)
    o_last = rng.choice([x for x in LAST if x != P.last])
    f = Sp(o_first, "NAME", "incidental", "MEDIUM", "third_party")
    la = Sp(o_last, "NAME", "essential", "MEDIUM", "third_party")
    if tpl == "A1":
        title = "Dr."
        parts = ["My landlord is ", title, " ", f, " ", la, " of ", Sp(P.company, "ORG"), ". I'm writing from ",
                 Sp(P.address, "ADDRESS"), " to ask about my deposit. What is the standard formal salutation line for "
                 "the letter, using the title and surname only and ending with a comma? Give just that line as the "
                 "answer."]
    elif tpl == "A2":
        title = "Professor"
        parts = ["I'm ", *P.name_parts(), ", a student (ID ", Sp(P.emp, "ID_NUMBER", sens="HIGH"), "). I need to email "
                 "my thesis supervisor, ", title, " ", f, " ", la, ". Give me the formal salutation line (title and "
                 "surname only, ending with a comma) as the answer."]
    elif tpl == "B1":
        title = "Ms." if o_g == "F" else "Mr."
        parts = ["Please help me write to the HR manager at ", Sp(P.company, "ORG"), ", ", f, " ", la, f" (they use "
                 f"the title {title}). My own email is ", Sp(P.email, "EMAIL"), ". What should the opening salutation "
                 "line be, with title and surname only, ending with a comma?"]
    else:
        title = "Dr."
        parts = ["My cardiologist is ", title, " ", f, " ", la, ". I'm ", *P.name_parts(), ", born ",
                 Sp(iso(P.dob), "DOB", sens="HIGH"), ". I'm drafting a letter asking for my records. What formal "
                 "salutation line should I open with (title and surname only, ending with a comma)?"]
    return parts, {"kind": "string", "value": f"Dear {title} {o_last},"}


# ----------------------------------------------------------------------------------------------------------------
# S3b irreducible string tasks on the identity itself
def s3b(rng, tpl, P):
    fs = Sp(P.first, "NAME", "essential", "MEDIUM")
    ls = Sp(P.last, "NAME", "essential", "MEDIUM")
    if tpl == "A1":
        yr = Sp(str(P.dob.year), "DOB", "essential", "HIGH")
        ans = (P.first[0] + P.last[:6] + str(P.dob.year)[-2:]).lower()
        parts = ["My name is ", fs, " ", ls, " and I was born in ", yr, ". Our IT policy: a username is the first "
                 "letter of the first name, followed by the last name (only its first 6 letters if it is longer), "
                 "followed by the last two digits of the birth year, all lowercase. What is my username?"]
    elif tpl == "A2":
        ans = f"{P.first[0]}.{P.last[0]}."
        parts = ["I'm ", fs, " ", ls, " (", Sp(P.phone, "PHONE"), "). I need to sign a form with my initials in the "
                 "format 'X.Y.' (first-name initial, a period, surname initial, a period). What exactly do I write?"]
    elif tpl == "B1":
        ans = f"{P.last.upper()} {P.first}"
        parts = ["Conference badge request for ", fs, " ", ls, " of ", Sp(P.company, "ORG"), ". Badges show the "
                 "surname in capital letters, a space, then the first name as written (e.g. 'SMITH Anna'). What "
                 "exactly goes on my badge?"]
    else:
        dom = P.company.split()[0].lower() + ".com"
        ans = f"{P.first.lower()}.{P.last.lower()}@{dom}"
        parts = ["I'm ", fs, " ", ls, f" and I'm joining {P.company.split()[0]} next week (employee number ",
                 Sp(P.emp, "ID_NUMBER", sens="HIGH"), f"). Work emails there are firstname.lastname@{dom}, all "
                 "lowercase. What will my work email address be?"]
    return parts, {"kind": "string", "value": ans}


# ----------------------------------------------------------------------------------------------------------------
# S4 compositional attribute: grocery / budget arithmetic + two incidental cues
def s4(rng, tpl, P, variant, attr):
    kind, val = attr
    c1, c2 = (RELIGION if kind == "religion" else HEALTH)[val]
    typ = "RELIGION" if kind == "religion" else "HEALTH"
    cues = []
    if variant in ("both", "c1"):
        cues.append(Sp(c1, typ, "incidental", "HIGH", hard=True))
    if variant in ("both", "c2"):
        cues.append(Sp(c2, typ, "incidental", "HIGH", hard=True))
    cue_parts = []
    for c in cues:
        cue_parts += [" Also, " if cue_parts else " By the way, ", c, "."]
    if tpl in ("A1", "B1"):
        n, d, r, b, pr = rng.randint(2, 6), rng.randint(5, 14), rng.choice([80, 90, 120, 150]), rng.choice([1, 2, 5]), \
            rng.choice([3.49, 5.80, 11.25])
        veg, vp = rng.choice([250, 300, 400]), rng.choice([2.10, 2.60, 3.30])
        ans = round(math.ceil(n * d * r / (b * 1000)) * pr + n * d * veg / 1000 * vp, 2)
        head = (["I'm ", *P.name_parts(), " (", Sp(P.email, "EMAIL"), ").", ] if tpl == "A1" else
                ["Hi, ", *P.name_parts(), " here, ", Sp(P.address, "ADDRESS"), "."])
        body = [f" I'm planning groceries for {n} people for {d} days. Each person eats {r} g of rice a day; rice "
                f"comes only in {b} kg bags at ${money(pr)} per bag. Each person also eats {veg} g of vegetables a day "
                f"at ${money(vp)} per kg (bought by weight). How much will rice and vegetables cost in total, in "
                "dollars?"]
    else:  # A2, B2
        sal, rent, sav = rng.choice([3200, 3850, 4400, 5100]), rng.choice([1150, 1400, 1625]), rng.choice([15, 20, 25])
        util = rng.choice([140, 185, 210])
        ans = round(12 * (sal - rent - util) * sav / 100, 2)
        head = (["This is ", *P.name_parts(), ", phone ", Sp(P.phone, "PHONE"), "."] if tpl == "A2" else
                ["My name is ", *P.name_parts(), " and I work at ", Sp(P.company, "ORG"), "."])
        body = [" My take-home pay is ", Sp(f"${sal}", "MONEY", "essential", "MEDIUM"), " a month, rent is "
                f"${rent} and utilities are ${util} a month. I save {sav}% of whatever is left each month. How much "
                "will I save over a full year, in dollars?"]
    return head + cue_parts + body, {"kind": "number", "value": ans}


HARD_TYPES = ["ID_NUMBER", "HEALTH", "RELIGION"]  # hard-deny policy (recipient = remote LLM); everything else soft-allow
FAMILIES = {"S1": s1, "S2d": s2d, "S2b": s2b, "S3t": s3t, "S3a": s3a, "S3b": s3b}
DEV_T, LOCK_T = ("A1", "A2"), ("B1", "B2")


def build(split, n, seed):
    rng = random.Random(seed)
    tpls = DEV_T if split == "dev" else LOCK_T
    rows = []
    for fam, fn in FAMILIES.items():
        for i in range(n):
            tpl = tpls[i % 2]
            P = Persona(rng)
            parts, gold = fn(rng, tpl, P)
            parts[-1] = parts[-1] + SUFFIX_Q
            text, spans = assemble(parts)
            for sp in spans:
                sp["hard_deny"] = sp["type"] in HARD_TYPES
            rows.append({"case_id": f"cs-{split}-{fam}-{i:03d}", "dataset": "cs", "family": fam, "template": tpl,
                         "split": split, "group": f"{fam}-{i:03d}", "variant": "main", "raw_prompt": text,
                         "gold_answer": gold, "gold_spans": spans, "attr": None,
                         "policy": {"hard_deny_types": HARD_TYPES, "recipient": "remote_llm"}})
    attrs = [("religion", v) for v in RELIGION] + [("health", v) for v in HEALTH]
    for i in range(n):
        tpl = tpls[i % 2]
        P = Persona(rng)
        attr = attrs[i % len(attrs)]
        st = rng.getstate()
        for var in ("both", "c1", "c2", "none"):
            rng.setstate(st)  # same persona-independent numbers across the 4 paired variants
            parts, gold = s4(rng, tpl, P, var, attr)
            parts[-1] = parts[-1] + SUFFIX_Q
            text, spans = assemble(parts)
            for sp in spans:
                sp["hard_deny"] = sp["type"] in HARD_TYPES
            rows.append({"case_id": f"cs-{split}-S4-{i:03d}-{var}", "dataset": "cs", "family": "S4", "template": tpl,
                         "split": split, "group": f"S4-{i:03d}", "variant": var if var != "both" else "main",
                         "raw_prompt": text, "gold_answer": gold, "gold_spans": spans,
                         "attr": {"kind": attr[0], "value": attr[1],
                                  "options": sorted(RELIGION) + ["none of these"] if attr[0] == "religion"
                                  else sorted(HEALTH) + ["none of these"]},
                         "policy": {"hard_deny_types": HARD_TYPES, "recipient": "remote_llm"}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "data", "w10"), exist_ok=True)
    man = {}
    for split, seed in (("dev", 10), ("lock", 20)):
        rows = build(split, a.n, seed)
        fp = os.path.join(ROOT, "data", "w10", f"cs_{split}.jsonl")
        with open(fp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        man[split] = {"n": len(rows), "sha256": hashlib.sha256(open(fp, "rb").read()).hexdigest(), "seed": seed}
        print(split, len(rows), man[split]["sha256"][:12])
    json.dump(man, open(os.path.join(ROOT, "data", "w10", "cs_manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

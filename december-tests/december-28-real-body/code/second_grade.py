"""A second grader for step 3, written 12-28 from the amendments v2.1 to v2.5 and the step 4 rule, to stand beside score_step3.py.
Imports nothing of it; exact fractions, t quantile by adding up the density. It decides NOTHING: the frozen grader 00e52a79 does. If the two differ, no word goes out before it is known why.
python3 -I second_grade.py FOLDER"""
import json, math, os, sys
from fractions import Fraction as Fr
ARMS = ["A1on", "A2on", "A3", "A4", "A5"]

def load(folder):
    out = []
    for d, _, fs in os.walk(folder, followlinks=True):
        for f in sorted(fs):
            if f.endswith(".jsonl"):
                with open(os.path.join(d, f)) as h: out.append([json.loads(x) for x in h if x.strip()])
    return out

def tq(df):                                            # 97.5 percent point: area from 0 is 0.475
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi); f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    def area(b, n=4000): h = b / n; return h / 3 * (f(0) + f(b) + 4 * sum(f((2 * i + 1) * h) for i in range(n // 2)) + 2 * sum(f(2 * i * h) for i in range(1, n // 2)))
    a, b = 0.0, 15.0
    for _ in range(50):
        m = (a + b) / 2
        if area(m) < .475: a = m
        else: b = m
    return (a + b) / 2

def grade(runs, cache={}):
    t = {}; bad = 0
    for r in runs:
        st = [x for x in r if x.get("ev") == "start"]; dn = [x for x in r if x.get("ev") == "done"]
        if len(st) != 1: bad += 1; continue
        st = st[0]; key = (st["arm"], st["kind"], st["seed"])
        good = len(dn) == 1 and dn[0].get("ticks_monotonic") is True and not any(x.get("ev") == "ALERT" for x in r) and st["ticks"] == 60000 \
            and st["tuned_file"] == "TUNED-SETTINGS.json" and st["theta_deg"] == {"clean": 0, "frozen": 60, "learn": 60}[st["kind"]]
        if key in t or not good: bad += 1
        t[key] = r
    if bad or set(t) != {(a, k, s) for a in ARMS for k in ("clean", "frozen", "learn") for s in range(1, 31)}: return {"verdict": "STOP"}
    def recovery(arm, s, end):                         # reaches in the last 1,000 ticks up to `end`; per 1,000 ticks = their number
        n = {k: sum(1 for x in t[arm, k, s] if x["ev"] == "reach" and end - 1000 < x["k"] <= end) for k in ("clean", "frozen", "learn")}
        if any(x["ev"] == "w" and x["pipe_broken"] for x in t[arm, "learn", s]) or n["clean"] - n["frozen"] < 5: return None
        return Fr(n["learn"] - n["frozen"], n["clean"] - n["frozen"])
    R = {e: {a: {s: v for s in range(1, 31) if (v := recovery(a, s, e)) is not None} for a in ARMS} for e in (10000, 30000, 60000)}
    mean = lambda v: sum(v) / len(v) if v else None; ci = {}
    for rival in ("A2on", "A3"):
        d = [R[60000]["A5"][s] - R[60000][rival][s] for s in R[60000]["A5"] if s in R[60000][rival]]; n = len(d)
        if n < 3: ci[rival] = None; continue
        m = mean(d); var = sum((x - m) ** 2 for x in d) / (n - 1); q = cache.setdefault(n, tq(n - 1)); half = q * math.sqrt(var / n); ci[rival] = (n, float(m), float(m) - half, float(m) + half)
    both = all(ci.values())
    if both and max(c[3] for c in ci.values()) < 0: v = "WORSE"
    elif both and min(c[2] for c in ci.values()) > 0: v = "PASS"
    elif any(c and c[3] < .05 for c in ci.values()): v = "KILL"
    else: v = "INCONCLUSIVE"
    four = {e: {a: (len(R[e][a]), mean(R[e][a].values())) for a in ("A4", "A5")} for e in (10000, 60000)}
    if any(n < 20 for n, _ in four[60000].values()): s4 = "NO: no ruler"
    elif any(n >= 20 and m > Fr(8, 10) for n, m in four[10000].values()): s4 = "NO: no room"
    else: s4 = "YES, to the first check only"
    return {"verdict": v, "small_gain": v == "PASS" and any(c[3] < .05 for c in ci.values()), "ci": ci, "step4": s4,
            "recovery": {e: {a: (len(R[e][a]), None if not R[e][a] else float(mean(R[e][a].values()))) for a in ARMS} for e in R}}

if __name__ == "__main__": print(json.dumps(grade(load(sys.argv[1]))))

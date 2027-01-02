"""score_step3.py (step 3, 2026-12-21): GATE ON on the BODIES, exactly as plan v2 + amendments v2.1-v2.4 fix it.
Input: a folder of shootout2.js JSONL runs (any file names; each run names itself in its start record). Rules, all fixed before the data:
- CELLS: seeds 1-30 x arms A4, A5, A1on, A2on, A3 x kinds learn / frozen / clean = 450 runs. NO GRADE until all 450 are present and valid
  (plan v2: no look at outcomes before all 30 seeds are in): fewer = STOP, with the missing cells counted.
- A run is VALID: 60,000 ticks, a 'done' record with ticks_monotonic true, no ALERT, tuned_file TUNED-SETTINGS.json (the frozen settings,
  never the bridge file), theta 60 for learn/frozen and 0 for clean. A learn run with ANY window where pipe_broken is true is VOID (v2.3:
  the reward pipe broken while the body moved); stalls are measured, not voided, and reported.
- R = reaches per 1,000 ticks in 59,001-60,000 (v2.3: the primary window); RECOVERY = (R_learn - R_frozen) / (R_clean - R_frozen), VOID for
  that arm-seed if R_clean - R_frozen < 5 (v2.3).
- GATE ON: A5 minus rival per seed (rival = A2on, then A3), on seeds where both recoveries exist; exact paired-t 95% interval, df = n - 1.
  PASS: lower > 0 vs BOTH.  WORSE (v2.2): upper < 0 vs BOTH.  KILL: upper < +0.05 vs A2on OR vs A3.  Else INCONCLUSIVE.
  ORDER (amendment v2.5, before any test seed): WORSE, then PASS, then KILL, then INCONCLUSIVE. WORSE is also a KILL and is reported
  as the stronger finding. A PASS whose upper bound is < +0.05 vs a rival also meets KILL: it is reported PASS with small_gain_flag
  true (a real gain under 5 points). n < 3 paired seeds vs a rival = no interval for it, so no PASS / WORSE (INCONCLUSIVE or KILL).
- REPORT-ONLY: the 10k and 30k windows (same formula), A4 and A1on recoveries, rot at 60k per arm (mean), VOID and stall counts.
Usage: python3 -I score_step3.py <folder>   -> one JSON line; exit 0 when graded (any verdict), 2 on STOP."""
import glob, json, math, os, sys
ARMS, KINDS, SEEDS = ("A4", "A5", "A1on", "A2on", "A3"), ("learn", "frozen", "clean"), range(1, 31)
MIN_GAP, KILL_MARGIN = 5.0, 0.05

def _betacf(a, b, x):
    qab, qap, qam, c, d = a + b, a + 1, a - 1, 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > 1e-300 else 1e-300); h = d
    for m in range(1, 300):
        m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300); c = 1 + aa / c if abs(c) > 1e-300 else 1e300; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300); c = 1 + aa / c if abs(c) > 1e-300 else 1e300; de = d * c; h *= de
        if abs(de - 1) < 1e-15:
            break
    return h

def _ibeta(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b

def t_cdf(t, df):
    x = df / (df + t * t); p = 0.5 * _ibeta(df / 2, 0.5, x)
    return 1 - p if t > 0 else p

def t975(df):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < 0.975: lo = mid
        else: hi = mid
    return (lo + hi) / 2

def paired_ci(d):
    n = len(d); m = sum(d) / n; sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)); h = t975(n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "lower": m - h, "upper": m + h}

def read(path):
    st = done = None; alert = pipe = False; reach = []; stalls = 0; rot60 = None
    for line in open(path):
        d = json.loads(line); e = d.get("ev")
        if e == "start": st = d
        elif e == "done": done = d
        elif e == "ALERT": alert = True
        elif e == "reach": reach.append(d["k"])
        elif e == "w":
            pipe |= bool(d.get("pipe_broken")); stalls += bool(d.get("stall"))
        elif e == "rot" and d.get("k") == 60000: rot60 = d["rot"]
    if st is None:
        return None
    ok = (done is not None and done.get("ticks_monotonic") is True and not alert and st.get("ticks") == 60000
          and st.get("tuned_file") == "TUNED-SETTINGS.json" and st.get("theta_deg") == (0 if st.get("kind") == "clean" else 60))
    return {"cell": (st.get("arm"), st.get("kind"), int(st.get("seed", 0))), "valid": ok, "pipe_void": pipe and st.get("kind") == "learn",
            "reach": reach, "stalls": stalls, "rot60": rot60}

def rate(r, lo, hi):
    return 1000.0 * sum(lo <= k <= hi for k in r) / (hi - lo + 1)

def score(runs):
    cells = {}; dup = invalid = 0
    for r in runs:
        if r is None:
            invalid += 1; continue
        if r["cell"] in cells: dup += 1
        cells[r["cell"]] = r
        invalid += not r["valid"]
    want = [(a, k, s) for a in ARMS for k in KINDS for s in SEEDS]
    missing = [c for c in want if c not in cells or not cells[c]["valid"]]
    if missing or dup:
        return {"verdict": "STOP", "why": "not all 450 cells present and valid (no grade before all 30 seeds are in)", "missing_or_invalid": len(missing),
                "duplicates": dup, "unreadable_or_invalid_runs": invalid, "example_missing": [list(c) for c in missing[:5]]}
    def rec(arm, s, lo, hi):
        L, F, C = (cells[(arm, k, s)] for k in KINDS)
        if L["pipe_void"]:
            return None, "pipe"
        rl, rf, rc = rate(L["reach"], lo, hi), rate(F["reach"], lo, hi), rate(C["reach"], lo, hi)
        return (None, "gap") if rc - rf < MIN_GAP else ((rl - rf) / (rc - rf), None)
    out = {"recovery": {}, "void": {}, "report_only": {}}
    for lo, hi, tag in ((59001, 60000, "60k"), (29001, 30000, "30k"), (9001, 10000, "10k")):
        tab = {a: {s: rec(a, s, lo, hi) for s in SEEDS} for a in ARMS}
        if tag == "60k":
            R = {a: {s: v for s, (v, w) in tab[a].items() if v is not None} for a in ARMS}
            out["void"] = {a: {"pipe": sum(w == "pipe" for v, w in tab[a].values()), "gap": sum(w == "gap" for v, w in tab[a].values())} for a in ARMS}
            out["recovery"] = {a: {"n": len(R[a]), "mean": (sum(R[a].values()) / len(R[a])) if R[a] else None} for a in ARMS}
        else:
            vals = {a: [v for v, w in tab[a].values() if v is not None] for a in ARMS}
            out["report_only"][f"recovery_{tag}_mean"] = {a: (sum(v) / len(v) if v else None) for a, v in vals.items()}
    out["report_only"]["rot60_mean"] = {a: (lambda xs: sum(xs) / len(xs) if xs else None)([cells[(a, "learn", s)]["rot60"] for s in SEEDS if cells[(a, "learn", s)]["rot60"] is not None]) for a in ARMS}
    out["report_only"]["stall_windows"] = {a: sum(cells[(a, k, s)]["stalls"] for k in KINDS for s in SEEDS) for a in ARMS}
    vs = {}
    for rival in ("A2on", "A3"):
        d = [R["A5"][s] - R[rival][s] for s in SEEDS if s in R["A5"] and s in R[rival]]
        vs[rival] = paired_ci(d) if len(d) >= 3 else {"n": len(d), "underpowered": True}
    out["A5_vs"] = vs
    ok = all("lower" in vs[r] for r in vs)
    if ok and all(vs[r]["upper"] < 0 for r in vs): v = "WORSE"
    elif ok and all(vs[r]["lower"] > 0 for r in vs): v = "PASS"
    elif any("upper" in vs[r] and vs[r]["upper"] < KILL_MARGIN for r in vs): v = "KILL"
    else: v = "INCONCLUSIVE"
    out["verdict"] = v
    # v2.5: PASS and KILL can both hold (a real but small gain: lower > 0 vs both, upper < +0.05 vs one). PASS wins; this flag says so.
    out["small_gain_flag"] = v == "PASS" and any(vs[r]["upper"] < KILL_MARGIN for r in vs)
    return out

if __name__ == "__main__":
    runs = [read(p) for p in sorted(glob.glob(os.path.join(sys.argv[1], "**", "*.jsonl"), recursive=True))]
    r = score(runs); print(json.dumps(r)); sys.exit(2 if r["verdict"] == "STOP" else 0)

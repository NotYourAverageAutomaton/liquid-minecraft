"""test_b1.py: the B1 gate rule on PLANTED per-seed numbers (no sim run): a clearly shorter-path liquid PASSES; an identical one is KILLED;
a noisy mixed one is INCONCLUSIVE; a liquid that loses reach does not pass; n != 30 is refused; the t quantile is right."""
import os, random, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import b1 as B
FAILS = []; N = [0]
def check(name, ok, detail=""):
    N[0] += 1; print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok: FAILS.append(name)
r = random.Random(1); S = range(1, 31)
def world(liq_path, liq_reach, rival_path=1.8, rival_reach=0.96, noise=0.02):
    return {"A4": {s: (liq_reach + r.gauss(0, 0.005), liq_path + r.gauss(0, noise)) for s in S},
            "A1": {s: (rival_reach + r.gauss(0, 0.005), rival_path + r.gauss(0, noise)) for s in S},
            "A2": {s: (rival_reach + r.gauss(0, 0.005), rival_path + r.gauss(0, noise)) for s in S}}
check("liquid path 1.5 vs rivals 1.8, same reach -> PASS", B.gate(world(1.5, 0.96))["verdict"] == "PASS")
check("liquid identical to rivals -> KILL (adds nothing frozen)", B.gate(world(1.8, 0.96))["verdict"] == "KILL")
check("liquid shorter path but loses reach (0.90 vs 0.96) -> not PASS", B.gate(world(1.5, 0.90))["verdict"] != "PASS")
check("noisy, small difference -> INCONCLUSIVE", B.gate(world(1.75, 0.96, noise=0.3))["verdict"] == "INCONCLUSIVE")
try:
    B.tci([0.1] * 29); ok = False
except AssertionError:
    ok = True
check("n != 30 is refused (the plan fixes 30 seeds)", ok)
check("t(0.975, df 29) = 2.0452", abs(B.T975_DF29 - 2.0452) < 1e-4)
print(f"test_b1: {N[0] - len(FAILS)} passed, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)

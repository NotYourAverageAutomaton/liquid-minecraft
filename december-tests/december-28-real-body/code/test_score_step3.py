"""test_score_step3.py: t quantiles match known values; every verdict (PASS, WORSE, KILL, INCONCLUSIVE, STOP) is reachable on synthetic
runs and each guard says NO."""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import score_step3 as S
n = f = 0
def chk(name, cond, extra=""):
    global n, f
    n += 1; f += (not cond); print(("PASS " if cond else "FAIL ") + name + ("  " + extra if extra and not cond else ""))
chk("t975(29) = 2.045229642 (b1.py's constant)", abs(S.t975(29) - 2.045229642132703) < 1e-8, str(S.t975(29)))
chk("t975(9) = 2.262157163", abs(S.t975(9) - 2.262157162798) < 1e-8, str(S.t975(9)))
chk("t975(2) = 4.302652730", abs(S.t975(2) - 4.302652729749) < 1e-8, str(S.t975(2)))
chk("t975(1000) ~ 1.962339", abs(S.t975(1000) - 1.962339) < 1e-5, str(S.t975(1000)))
def mk(arm, kind, seed, r60=10, pipe=False, **st):
    s = {"ev": "start", "arm": arm, "kind": kind, "seed": seed, "ticks": 60000, "theta_deg": 0 if kind == "clean" else 60, "tuned_file": "TUNED-SETTINGS.json"}
    s.update(st); reach = [{"ev": "reach", "k": 59001 + int(i * 999 / max(1, r60))} for i in range(int(r60))]
    w = [{"ev": "w", "k": 60000, "pipe_broken": pipe, "stall": False}]
    run = {"cell": (arm, kind, seed), "valid": True, "pipe_void": False, "reach": [d["k"] for d in reach], "stalls": 0, "rot60": -0.7}
    return run, [s] + reach + w + [{"ev": "rot", "k": 60000, "rot": -0.7}, {"ev": "done", "ticks_monotonic": True}]
def world(rec, noise=0.0, seed=0, drop=None):
    """rec[arm] = target recovery; frozen 10, clean 30 (gap 20), learn = 10 + 20 * (rec + noise)."""
    rnd = random.Random(seed); runs = []
    for a in S.ARMS:
        for s in S.SEEDS:
            for k in S.KINDS:
                if drop == (a, k, s): continue
                if k == "frozen": r = 10
                elif k == "clean": r = 30
                else: r = 10 + 20 * (rec[a] + rnd.gauss(0, noise))
                runs.append(mk(a, k, s, r60=max(0, round(r)))[0])
    return runs
base = {"A4": 0.3, "A1on": 0.3}
r = S.score(world(dict(base, A5=0.6, A2on=0.2, A3=0.2), noise=0.05, seed=1)); chk("A5 clearly above both -> PASS", r["verdict"] == "PASS", json.dumps(r.get("A5_vs")))
r = S.score(world(dict(base, A5=0.1, A2on=0.5, A3=0.5), noise=0.05, seed=2)); chk("A5 clearly below both -> WORSE", r["verdict"] == "WORSE", json.dumps(r.get("A5_vs")))
r = S.score(world(dict(base, A5=0.4, A2on=0.4, A3=0.1), noise=0.05, seed=3)); chk("A5 = A2on (upper < +0.05 vs A2on) -> KILL", r["verdict"] == "KILL", json.dumps(r.get("A5_vs")))
r = S.score(world(dict(base, A5=0.5, A2on=0.4, A3=0.2), noise=0.6, seed=4)); chk("noisy, +0.1 vs A2on -> INCONCLUSIVE", r["verdict"] == "INCONCLUSIVE", json.dumps(r.get("A5_vs")))
r = S.score(world(dict(base, A5=0.42, A2on=0.40, A3=0.40), noise=0.01, seed=5)); chk("a real but small gain (+0.02, tight) -> PASS with small_gain_flag (v2.5)", r["verdict"] == "PASS" and r["small_gain_flag"] is True, json.dumps(r.get("A5_vs")))
r = S.score(world(dict(base, A5=0.6, A2on=0.2, A3=0.2), noise=0.05, seed=1)); chk("a large gain -> PASS without the flag", r["verdict"] == "PASS" and r["small_gain_flag"] is False)
r = S.score(world(dict(base, A5=0.6, A2on=0.2, A3=0.2), drop=("A3", "clean", 17))); chk("one cell missing -> STOP, no grade", r["verdict"] == "STOP" and r["missing_or_invalid"] == 1)
w = world(dict(base, A5=0.6, A2on=0.2, A3=0.2)); w[0]["valid"] = False
chk("one invalid run -> STOP", S.score(w)["verdict"] == "STOP")
w = world(dict(base, A5=0.6, A2on=0.2, A3=0.2)); w.append(dict(w[0]))
chk("a duplicate cell -> STOP", S.score(w)["verdict"] == "STOP")
w = world(dict(base, A5=0.6, A2on=0.2, A3=0.2), noise=0.05, seed=1)
for x in w:
    if x["cell"][0] == "A5" and x["cell"][1] == "learn" and x["cell"][2] <= 28: x["pipe_void"] = True
r = S.score(w); chk("A5 pipe broken on 28 seeds -> n = 2 < 3 -> not PASS (underpowered)", r["verdict"] != "PASS" and r["void"]["A5"]["pipe"] == 28, json.dumps(r.get("A5_vs")))
w = [x for x in world(dict(base, A5=0.6, A2on=0.2, A3=0.2))]
for x in w:
    if x["cell"][0] == "A2on" and x["cell"][1] == "clean": x["reach"] = x["reach"][:12]   # clean 12 vs frozen 10: gap 2 < 5
r = S.score(w); chk("rotation barely hurts A2on (gap 2 < 5) -> A2on VOID on all seeds", r["void"]["A2on"]["gap"] == 30)
import tempfile
d = tempfile.mkdtemp(); run, lines = mk("A5", "learn", 1, tuned_file="bridge-nov2b.json"); p = os.path.join(d, "x.jsonl"); open(p, "w").write("\n".join(json.dumps(l) for l in lines) + "\n")
chk("read(): a run on the BRIDGE settings file is invalid", S.read(p)["valid"] is False)
run, lines = mk("A5", "clean", 1, theta_deg=60); open(p, "w").write("\n".join(json.dumps(l) for l in lines) + "\n")
chk("read(): a 'clean' run with theta 60 is invalid", S.read(p)["valid"] is False)
run, lines = mk("A5", "learn", 1, pipe=True); open(p, "w").write("\n".join(json.dumps(l) for l in lines) + "\n")
chk("read(): a learn run with a broken pipe window is VOID", S.read(p)["pipe_void"] is True)
run, lines = mk("A5", "learn", 1); open(p, "w").write("\n".join(json.dumps(l) for l in lines) + "\n")
chk("read(): a good run is valid with its reaches", S.read(p)["valid"] is True and len(S.read(p)["reach"]) == 10)
print(f"test_score_step3: {n - f} passed, {f} failed"); sys.exit(1 if f else 0)

"""tune.py (AMENDMENT-v2.2): per learning arm, 16 configurations drawn ONCE (seed 20261220) from the fixed ranges, each run on
TUNING seeds 1001-1010 (never test seeds) under the 60 deg rotation for 10k ticks; recovery per amendment v2.1 at ticks 9,001-10,000.
R_frozen / R_clean do not depend on the configuration, so they are computed once per (arm, seed). Writes tune_draws.json BEFORE any run and
tune_results.json after; the chosen setting per arm = the highest MEAN recovery over the 10 seeds (VOID seeds left out and counted).
Arms: A4 (liquid + rung-2 rule), A5 (liquid + stabilised rule), A1on (MLP + A5 rule), A2on (fixed-tau RNN + A5 rule), A3 (frozen liquid +
learned 2x2 map, A5 rule). Usage: python3 -I -B tune.py <out_dir> [--ticks 10000] [--seeds 1001-1010] [--n 16] [--procs 8]"""
import copy, json, math, os, random, sys
from multiprocessing import Pool
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import sim as S, cfc as C, arms as A, rules as R

ARMS = ("A4", "A5", "A1on", "A2on", "A3")

def draws(n=16, seed=20261220):
    r = random.Random(seed); lu = lambda lo, hi: math.exp(r.uniform(math.log(lo), math.log(hi))); out = {}
    for arm in ARMS:
        if arm == "A4":
            out[arm] = [{"lr": lu(0.005, 0.2), "decay": r.choice([0.0, 1e-6, 3e-6, 1e-5])} for _ in range(n)]
        else:
            out[arm] = [{"lr": lu(0.005, 0.2), "beta": lu(0.001, 0.1), "lam": r.uniform(0.0, 0.95), "oja": r.uniform(0.0, 1.0)} for _ in range(n)]
    return out

_G = None
def _g():
    global _G
    if _G is None:
        _G = A.rung2a_defs()
    return _G

def base(arm):
    """a FRESH frozen network for this arm (weights loaded from the frozen sets)."""
    w = S.weights()
    if arm in ("A4", "A5", "A3"):
        return C.CfC(w)
    aw = json.load(open(os.path.join(here, "arms_weights.json"))); g = _g()
    cls, d = (A.MLPArm, aw["A1_mlp"]) if arm == "A1on" else (A.RNNArm, aw["A2_rnn"])
    o = cls(g, 1); o.Wx, o.Wout, o.wconf = copy.deepcopy(d["Wx"]), copy.deepcopy(d["Wout"]), d["wconf"]
    if d["Wh"] is not None:
        o.Wh = d["Wh"]
    return o

def controller(arm, cfg):
    b = base(arm)
    if arm == "A4":
        return R.A4Rule(b, cfg["lr"], cfg["decay"])
    if arm == "A3":
        return R.A5Rule(R.MapArm(b), cfg["lr"], cfg["beta"], cfg["lam"], cfg["oja"])
    return R.A5Rule(b, cfg["lr"], cfg["beta"], cfg["lam"], cfg["oja"])

class Frozen:
    def __init__(self, net): self.net = net
    def reset(self): self.net.reset()
    def step(self, obs, dt):
        o = self.net.step(obs, dt); return o if isinstance(o, dict) else {"act": o[0], "conf": o[1]}
    def learn(self, *a): pass
    def decay(self, *a): pass

def job(args):
    kind, arm, ci, cfg, seed, ticks = args
    lo, hi = ticks - 999, ticks
    if kind == "frozen":
        r = S.run_continuous(Frozen(base(arm)), seed, K_ticks=ticks, theta_deg=60, learn=False)
    elif kind == "clean":
        r = S.run_continuous(Frozen(base(arm)), seed, K_ticks=ticks, theta_deg=0, learn=False)
    else:
        r = S.run_continuous(controller(arm, cfg), seed, K_ticks=ticks, theta_deg=60, learn=True)
    ok = r["ticks_monotonic"] and (kind != "learn" or all(v > 0 for v in r["canary"]))
    return {"kind": kind, "arm": arm, "ci": ci, "seed": seed, "rate": S.rate(r["reach_ticks"], lo, hi), "bridge_ok": ok}

def main(argv):
    out = argv[0]; os.makedirs(out, exist_ok=True)
    g = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    ticks = int(g("--ticks", "10000")); n = int(g("--n", "16")); procs = int(g("--procs", "8"))
    lo, hi = (int(x) for x in g("--seeds", "1001-1010").split("-")); seeds = list(range(lo, hi + 1))
    assert all(s >= 1001 for s in seeds), "tuning seeds only (>= 1001); test seeds 1-30 are never tuned on"
    D = draws(n); json.dump(D, open(os.path.join(out, "tune_draws.json"), "w"), indent=1)
    jobs = [("frozen", a, None, None, s, ticks) for a in ARMS for s in seeds] + [("clean", a, None, None, s, ticks) for a in ARMS for s in seeds]
    jobs += [("learn", a, ci, cfg, s, ticks) for a in ARMS for ci, cfg in enumerate(D[a]) for s in seeds]
    with Pool(procs) as p:
        res = p.map(job, jobs, chunksize=1)
    fr = {(x["arm"], x["seed"]): x["rate"] for x in res if x["kind"] == "frozen"}; cl = {(x["arm"], x["seed"]): x["rate"] for x in res if x["kind"] == "clean"}
    table = {}
    for a in ARMS:
        rows = []
        for ci, cfg in enumerate(D[a]):
            recs, void, bad = [], 0, 0
            for x in res:
                if x["kind"] == "learn" and x["arm"] == a and x["ci"] == ci:
                    bad += (not x["bridge_ok"]); rv = S.recovery(x["rate"], fr[(a, x["seed"])], cl[(a, x["seed"])])
                    if rv is None: void += 1
                    else: recs.append(rv)
            rows.append({"ci": ci, "cfg": cfg, "mean_recovery": (sum(recs) / len(recs)) if recs else None, "n": len(recs), "void": void, "bridge_fail": bad})
        ok = [r for r in rows if r["mean_recovery"] is not None and r["bridge_fail"] == 0]
        table[a] = {"rows": rows, "chosen": max(ok, key=lambda r: r["mean_recovery"]) if ok else None}
    json.dump({"ticks": ticks, "seeds": seeds, "frozen": {f"{k[0]}:{k[1]}": v for k, v in fr.items()}, "clean": {f"{k[0]}:{k[1]}": v for k, v in cl.items()}, "table": table},
              open(os.path.join(out, "tune_results.json"), "w"), indent=1)
    for a in ARMS:
        c = table[a]["chosen"]; print(a, "chosen", None if not c else {"ci": c["ci"], "mean_recovery": round(c["mean_recovery"], 3), "n": c["n"], "void": c["void"]})
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

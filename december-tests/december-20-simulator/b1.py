"""b1.py: GATE OFF (plan v2, B1): frozen liquid (A4) vs A1 (MLP) and A2 (fixed-tau RNN) on rung-3 courses 0-3, TEST seeds 1-30 (fixed in
the plan; all 30 computed before any number is looked at). Per seed: reach = waypoints reached / 32; path = median over waypoints that BOTH
the arm and pursuit (A0) reached of arm_path / pp_path. Comparisons are PAIRED per seed (A4 minus rival), exact paired-t 95% interval, df 29.
PASS: path difference upper bound < 0 vs BOTH A1 and A2, AND reach difference lower bound > -0.02 vs both.
KILL: vs A1 OR A2, reach difference interval inside +/-0.02 AND path difference interval inside +/-0.1 ("adds nothing frozen").
Otherwise INCONCLUSIVE. Path < 1.2x is report-only."""
import json, math, os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
T975_DF29 = 2.045229642132703   # Student t, 0.975 quantile, 29 degrees of freedom

def tci(diffs):
    n = len(diffs); assert n == 30, f"plan v2 fixes 30 test seeds, got {n}"
    m = sum(diffs) / n; sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (n - 1)); h = T975_DF29 * sd / math.sqrt(n)
    return m, m - h, m + h

def per_seed(runs_arm, runs_pp):
    reach = sum(w["reached"] for c in runs_arm for w in c) / sum(len(c) for c in runs_arm)
    ratios = sorted(a["path"] / p["path"] for ca, cp in zip(runs_arm, runs_pp) for a, p in zip(ca, cp) if a["reached"] and p["reached"] and p["path"] > 0)
    return reach, (ratios[len(ratios) // 2] if ratios else float("nan"))

def gate(m):
    """m[arm][seed] = (reach, path). Returns the verdict and the intervals (counts only)."""
    out = {}; seeds = sorted(m["A4"])
    for rival in ("A1", "A2"):
        dr = [m["A4"][s][0] - m[rival][s][0] for s in seeds]; dp = [m["A4"][s][1] - m[rival][s][1] for s in seeds]
        out[rival] = {"reach_diff": tci(dr), "path_diff": tci(dp)}
    pass_ = all(out[r]["path_diff"][2] < 0 and out[r]["reach_diff"][1] > -0.02 for r in ("A1", "A2"))
    kill = any(-0.02 <= out[r]["reach_diff"][1] and out[r]["reach_diff"][2] <= 0.02 and -0.1 <= out[r]["path_diff"][1] and out[r]["path_diff"][2] <= 0.1 for r in ("A1", "A2"))
    out["verdict"] = "PASS" if pass_ else ("KILL" if kill else "INCONCLUSIVE")
    out["report_only_A4_path_median"] = sorted(m["A4"][s][1] for s in seeds)[15]
    return out

def run(seeds=range(1, 31), courses=("0", "1", "2", "3")):
    import sim as S, arms as A, cfc as C
    w = S.weights(); aw = json.load(open(os.path.join(here, "arms_weights.json"))); g = A.rung2a_defs()
    def load(cls, d):
        o = cls(g, 1)
        o.Wx, o.Wout, o.wconf = d["Wx"], d["Wout"], d["wconf"]
        if d["Wh"] is not None: o.Wh = d["Wh"]
        return o
    a1, a2 = load(A.MLPArm, aw["A1_mlp"]), load(A.RNNArm, aw["A2_rnn"])
    m = {"A4": {}, "A1": {}, "A2": {}, "A0": {}}
    for s in seeds:
        pp = [S.run_course("pp", s, c, w) for c in courses]
        m["A4"][s] = per_seed([S.run_course("liq", s, c, w) for c in courses], pp)
        m["A1"][s] = per_seed([S.run_course("ctrl", s, c, w, ctrl_obj=a1) for c in courses], pp)
        m["A2"][s] = per_seed([S.run_course("ctrl", s, c, w, ctrl_obj=a2) for c in courses], pp)
        m["A0"][s] = per_seed(pp, pp)
    return m

if __name__ == "__main__":
    m = run(); res = gate(m); res["per_seed"] = {a: {str(s): v for s, v in d.items()} for a, d in m.items()}
    json.dump(res, open(sys.argv[1], "w"), indent=1, default=float); print("B1", res["verdict"], json.dumps({r: {k: [round(x, 4) for x in v] for k, v in res[r].items()} for r in ("A1", "A2")}))

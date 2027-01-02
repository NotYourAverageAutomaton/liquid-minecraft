"""tune_rot.py (AMENDMENT-v2.4): tune each learning arm in the SIM on what the sim reproduces, the learned counter-rotation.
score = -| rotEst(final action rows, start) - (-60 deg) |  at 60k ticks, 60 deg, tuning seeds 1001-1010, the 16 draws logged in
tune_draws.json (the same draws as the 10k run). Highest mean score = the arm's setting. --check runs the objective's own checks first:
A4 at rung 2b's real setting gives rot within +/- 0.05 rad of the body (~-0.70); lr 0 gives |rot| < 0.01."""
import copy, json, math, os, sys
from multiprocessing import Pool
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import sim as S, cfc as C, rules as R, tune as T, rot_compare as RC
TARGET = -math.radians(60)

def readout(ctrl):
    a = ctrl.arm
    return a.Wout                                       # A4Rule/A5Rule wrap .arm; for A3 the arm is the MapArm, its Wout is M

def job(args):
    arm, ci, cfg, seed, ticks = args
    ctrl = T.controller(arm, cfg) if cfg is not None else R.A4Rule(C.CfC(S.weights()), 0.0, 0.0)
    W0 = copy.deepcopy(readout(ctrl))
    r = S.run_continuous(ctrl, seed, K_ticks=ticks, theta_deg=60, learn=True)
    rot = RC.rot_est(readout(ctrl), W0)
    return {"arm": arm, "ci": ci, "seed": seed, "rot": rot, "score": -abs(rot - TARGET), "pipe_broken": r["pipe_broken_windows"]}

def main(argv):
    out = argv[0]; os.makedirs(out, exist_ok=True); ticks = int(argv[argv.index("--ticks") + 1]) if "--ticks" in argv else 60000
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 4
    D = json.load(open(os.path.join(here, "tune_draws.json"))); seeds = list(range(1001, 1011))
    if "--check" in argv:
        with Pool(procs) as p:
            real = p.map(job, [("A4", -1, {"lr": 0.05, "decay": 3e-6}, s, ticks) for s in (1001, 1002)])
            zero = p.map(job, [("A4", -2, {"lr": 0.0, "decay": 0.0}, s, ticks) for s in (1001,)])
        ok1 = all(abs(x["rot"] - (-0.70)) <= 0.05 for x in real); ok2 = all(abs(x["rot"]) < 0.01 for x in zero)
        print("CHECK", "PASS" if ok1 and ok2 else "FAIL", {"real_setting_rot": [round(x["rot"], 4) for x in real], "lr0_rot": [round(x["rot"], 4) for x in zero]})
        if not (ok1 and ok2):
            return 2
    jobs = [(a, ci, cfg, s, ticks) for a in T.ARMS for ci, cfg in enumerate(D[a]) for s in seeds]
    with Pool(procs) as p:
        res = p.map(job, jobs, chunksize=1)
    table = {}
    for a in T.ARMS:
        rows = []
        for ci, cfg in enumerate(D[a]):
            xs = [x for x in res if x["arm"] == a and x["ci"] == ci]; good = [x for x in xs if x["pipe_broken"] == 0]
            rows.append({"ci": ci, "cfg": cfg, "mean_score": sum(x["score"] for x in good) / len(good) if good else None,
                         "mean_rot": sum(x["rot"] for x in good) / len(good) if good else None, "n": len(good), "pipe_broken_runs": len(xs) - len(good)})
        ok = [r for r in rows if r["mean_score"] is not None]
        table[a] = {"rows": rows, "chosen": max(ok, key=lambda r: r["mean_score"]) if ok else None}
    json.dump({"ticks": ticks, "seeds": seeds, "target_rad": TARGET, "table": table}, open(os.path.join(out, "tune_rot_results.json"), "w"), indent=1)
    for a in T.ARMS:
        c = table[a]["chosen"]; print(a, "chosen", None if not c else {"ci": c["ci"], "mean_rot": round(c["mean_rot"], 3), "mean_score": round(c["mean_score"], 3), "n": c["n"]})
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""sim.py (liquid shootout v2, 2026-12-20): the rung-3 tick loop on a simulated body, so the SIM arms run on CPU.
THE WALKING MODEL (stated before any run, so it can be judged): the real body's control path through adapter.js: yaw snaps to the force
direction and 'forward' is held when |force| > 0.05 (sprint never: rung 3 used sprintThr 2). Ground physics at 20 ticks/s, Minecraft's
horizontal rule: v <- 0.546 * (v + a * dir) each tick while forward is held (v <- 0.546 * v otherwise), position += v. a is set so the
steady speed is the real walk speed, 4.317 blocks/s (0.21585 per tick): a = 0.21585 * (1 - 0.546) / 0.546. Flat ground, no jump.
Observation = rung3.js decide(): the carrot (target clipped to 5 blocks), [dx/5, dz/5, vx/5, vz/5, 0, 0] with v in blocks per TICK (the
mineflayer unit), CfC dt = 0.1 per tick. Reach < 1.2 blocks, per-waypoint tick limit = course.limit_ticks, stall = 40 ticks < 0.005.
A miss moves the target on from wherever the body is (rung 3 pre-reg). Same arms as rung 3: pp, liq, liqreset, zero.
BRIDGE FALSIFIER (kit README, fixed before any run): on seeds 301-305 x courses 0-3, pp reach >= 0.99, liq reach within +/-0.05 of the
real 0.9625, and the median liq/pp path ratio within +/-0.3 of the real 1.66. Else the sim is not a stand-in for the body."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfc as C, course as K
FRICTION = 0.546; WALK_TICK = 4.317 / 20; ACCEL = WALK_TICK * (1 - FRICTION) / FRICTION
_HERE = os.path.dirname(os.path.abspath(__file__))
def weights():
    return json.load(open(os.path.join(_HERE, "walkcfc_weights.json")))

def run_course(arm, seed, course, w=None, start=(0.5, 0.0, 0.5), ctrl_obj=None):
    """-> list of per-waypoint dicts {i, turn, reached, ticks, path, stalls}, as rung3.js's 'wp' records."""
    w = w or weights(); wps = K.make_course(seed, course, start)
    ctrl = None
    if arm == "ctrl":                     # any baseline arm (arms.py): same carrot observation and tick loop as the liquid unit
        ctrl = ctrl_obj; ctrl.reset()
    if arm in ("liq", "liqreset", "zero"):
        ctrl = C.CfC(w); ctrl.reset()
        if arm == "zero":
            ctrl.Wout = [[0.0] * len(r) for r in ctrl.Wout]
    px, pz, vx, vz = start[0], start[2], 0.0, 0.0; out = []
    for wp in wps:
        if arm == "liqreset" and wp["i"] > 0:
            ctrl.reset()
        lim = K.limit_ticks(wp["len"]); ticks = 0; path = 0.0; stall = 0; stalls = 0; reached = False
        while ticks < lim:
            dx, dz = wp["x"] - px, wp["z"] - pz; dist = math.hypot(dx, dz)
            if dist < K.REACH:
                reached = True; break
            if arm == "pp":
                fx, fz = dx / dist, dz / dist
            else:
                cx, cz = (dx * K.CARROT / dist, dz * K.CARROT / dist) if dist > K.CARROT else (dx, dz)
                r = ctrl.stepd([cx / 5, cz / 5, vx / 5, vz / 5, 0, 0], w["arch"]["dt"]) if arm == "ctrl" else ctrl.step([cx / 5, cz / 5, vx / 5, vz / 5, 0, 0], w["arch"]["dt"])
                fx, fz = r["act"][0], r["act"][1]
            mag = math.hypot(fx, fz)
            if mag > 0.05:
                ux, uz = fx / mag, fz / mag; vx = FRICTION * (vx + ACCEL * ux); vz = FRICTION * (vz + ACCEL * uz)
            else:
                vx *= FRICTION; vz *= FRICTION
            px += vx; pz += vz; ticks += 1
            mv = math.hypot(vx, vz); path += mv
            stall = stall + 1 if mv < 0.005 else 0
            if stall == K.STALL_TICKS:
                stalls += 1
        out.append({"i": wp["i"], "turn": wp["turn"], "reached": reached, "ticks": ticks, "path": path, "stalls": stalls})
    return out

def bridge(seeds=(301, 302, 303, 304, 305), courses=("0", "1", "2", "3")):
    """The bridge falsifier's numbers, computed as score_rung3.py does (pooled reach; median liq/pp path over wps both reached)."""
    w = weights(); R = {a: {} for a in ("pp", "liq", "liqreset", "zero")}
    for a in R:
        for s in seeds:
            for c in courses:
                R[a][(s, c)] = run_course(a, s, c, w)
    reach = {a: sum(x["reached"] for v in R[a].values() for x in v) / sum(len(v) for v in R[a].values()) for a in R}
    ratios = sorted(l["path"] / p["path"] for key in R["liq"] for l, p in zip(R["liq"][key], R["pp"][key])
                    if l["reached"] and p["reached"] and p["path"] > 0)
    med = ratios[len(ratios) // 2] if ratios else None
    ok = {"pp_reach>=0.99": reach["pp"] >= 0.99, "liq_reach_in_0.9125..1.0125": abs(reach["liq"] - 0.9625) <= 0.05,
          "path_ratio_in_1.36..1.96": med is not None and abs(med - 1.66) <= 0.3}
    return {"reach": reach, "path_ratio_liq_over_pp_median": med, "checks": ok, "BRIDGE": "PASS" if all(ok.values()) else "FAIL"}

if __name__ == "__main__":
    print(json.dumps(bridge(), indent=1))


def run_continuous(arm_ctrl, seed, K_ticks=10000, lr=0.05, decay=0.0, theta_deg=0.0, learn=True, start=(0.5, 0.5), log_every=1000,
                   reward_mode="tick"):
    """rung2.js modeC in the sim: random targets within 7 blocks of the start (seeded), reach < 1.2 = a reach tick (no update, new target),
    the planted rotation theta on the force output, reward = dist before acting - dist after the tick (11-05 fix), learn() + decay() per tick.
    arm_ctrl: an object with step(obs, dt)->{act, conf} and learn(reward, lr, conf), decay(d) (a CfC or a baseline arm).
    Returns {"reach_ticks": [...], "canary": [var per 1k window], "ticks_monotonic": bool} (counts only)."""
    import random
    r = random.Random(seed * 7919 + 13); dt = weights()["arch"]["dt"]; th = math.radians(theta_deg); c, s = math.cos(th), math.sin(th)
    rnd = lambda: (start[0] + (r.random() * 2 - 1) * 7, start[1] + (r.random() * 2 - 1) * 7)
    px, pz, vx, vz = start[0], start[1], 0.0, 0.0; tx, tz = rnd(); reach, rewards, canary, last_k, mono = [], [], [], 0, True
    st = {"moved": 0.0, "stalls": 0, "pipe": 0, "stuck": 0}; motion = []; stuck = 0   # v2.3: split a broken reward PIPE from a STALLED body
    def close_window():   # every log_every ticks, INCLUDING when that tick is a reach tick (it was skipped before v2.3)
        m = sum(rewards) / len(rewards) if rewards else 0.0
        var = sum((x - m) ** 2 for x in rewards) / len(rewards) if rewards else 0.0
        canary.append(var); motion.append(st["moved"])
        if var == 0.0 and st["moved"] >= 0.5: st["pipe"] += 1     # the body moved but no reward reached the rule: the 11-05 kind of bug
        elif st["moved"] < 0.5: st["stalls"] += 1                  # the body stood still: a STALL, counted as measured
        rewards.clear(); st["moved"] = 0.0
    for k in range(1, K_ticks + 1):
        if k <= last_k:
            mono = False
        last_k = k
        dx, dz = tx - px, tz - pz; dist = math.hypot(dx, dz)
        if dist < K.REACH:
            reach.append(k); tx, tz = rnd(); vx *= FRICTION; vz *= FRICTION; px += vx; pz += vz; st["moved"] += math.hypot(vx, vz)
            if k % log_every == 0:
                close_window()
            continue
        cx, cz = (dx * 5 / dist, dz * 5 / dist) if dist > 5 else (dx, dz)
        out = arm_ctrl.step([cx / 5, cz / 5, vx / 5, vz / 5, 0, 0], dt); fx, fz = out["act"][0], out["act"][1]
        fx, fz = c * fx - s * fz, s * fx + c * fz
        mag = math.hypot(fx, fz)
        if mag > 0.05:
            vx = FRICTION * (vx + ACCEL * fx / mag); vz = FRICTION * (vz + ACCEL * fz / mag)
        else:
            vx *= FRICTION; vz *= FRICTION
        px += vx; pz += vz; st["moved"] += math.hypot(vx, vz)
        # "tick" = the 11-05 fix (dist before acting - dist after); "broken_1105" = the bug it fixed (two reads, no tick between): always 0
        rew = dist - math.hypot(tx - px, tz - pz) if reward_mode == "tick" else dist - dist
        if learn and lr > 0:
            arm_ctrl.learn(rew, lr, out["conf"]); arm_ctrl.decay(decay)
        rewards.append(rew)
        # rung2.js modeC parity (missing before 12-20), AFTER the reward as in rung2.js ("same target both reads"): a body pressing
        # forward but not moving for 100 ticks is STUCK -> a new target
        stuck = stuck + 1 if (mag > 0.05 and math.hypot(vx, vz) < 0.005) else 0
        if stuck >= 100:
            tx, tz = rnd(); stuck = 0; st["stuck"] += 1
        if k % log_every == 0:
            close_window()
    return {"reach_ticks": reach, "canary": canary, "ticks_monotonic": mono, "motion": motion, "stall_windows": st["stalls"],
            "pipe_broken_windows": st["pipe"], "stuck_retargets": st["stuck"]}

def rate(reach_ticks, lo, hi):
    """reaches per 1,000 ticks in ticks lo..hi inclusive."""
    return 1000.0 * sum(1 for k in reach_ticks if lo <= k <= hi) / (hi - lo + 1)

def recovery(R_learn, R_frozen, R_clean, min_gap=5.0):   # v2.3: min_gap 2 -> 5
    """Amendment v2.1: (R_learn - R_frozen) / (R_clean - R_frozen); None (VOID) when the rotation did not hurt (gap < min_gap per 1k)."""
    gap = R_clean - R_frozen
    return None if gap < min_gap else (R_learn - R_frozen) / gap

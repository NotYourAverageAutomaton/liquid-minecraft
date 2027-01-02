"""test_continuous.py: the continuous loop's guards. The reward-variance canary is > 0 on a real learning run and EXACTLY 0 when the reward
is broken the 11-05 way (read twice with no tick between); ticks are monotonic; the 60-degree rotation hurts the frozen unit (fewer
reaches than clean); recovery() returns 0 / 1 / VOID on planted rates."""
import copy, os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import sim as S, cfc as C
FAILS = []; N = [0]
def check(name, ok, detail=""):
    N[0] += 1; print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok: FAILS.append(name)
w = S.weights()
res = S.run_continuous(C.CfC(w), seed=1001, K_ticks=3000, theta_deg=60, learn=True)
check("canary > 0 in every 1k window of a real learning run", len(res["canary"]) == 3 and all(v > 0 for v in res["canary"]), str(res["canary"]))
check("ticks strictly increase", res["ticks_monotonic"])
bad = S.run_continuous(C.CfC(w), seed=1001, K_ticks=3000, theta_deg=60, learn=True, reward_mode="broken_1105")
check("the 11-05 broken reward, really run, gives canary EXACTLY 0 in every window (the canary can say no)", len(bad["canary"]) == 3 and all(v == 0.0 for v in bad["canary"]), str(bad["canary"]))
clean = S.run_continuous(C.CfC(w), seed=1001, K_ticks=3000, theta_deg=0, learn=False)
froz = S.run_continuous(C.CfC(w), seed=1001, K_ticks=3000, theta_deg=60, learn=False)
rc, rf = S.rate(clean["reach_ticks"], 2001, 3000), S.rate(froz["reach_ticks"], 2001, 3000)
print(f"(reaches/1k ticks 2001-3000: clean {rc:.1f}, 60-deg frozen {rf:.1f})")
check("the 60-degree rotation hurts the frozen unit (fewer reaches than clean)", rf < rc, f"{rf} vs {rc}")
check("recovery: no repair = 0, full repair = 1, rotation did not hurt = VOID",
      S.recovery(5, 5, 15) == 0.0 and S.recovery(15, 5, 15) == 1.0 and S.recovery(9, 9, 10) is None and S.recovery(5, 5, 9) is None)   # v2.3 min gap 5
check("v2.3: a real learning run has no broken-pipe window", res["pipe_broken_windows"] == 0)
check("v2.3: the 11-05 broken reward on a MOVING body is flagged as a broken PIPE (not a stall)", bad["pipe_broken_windows"] >= 1, str(bad["pipe_broken_windows"]))
class Still:
    def reset(self): pass
    def step(self, obs, dt): return {"act": [0.0, 0.0, 0.0], "conf": 0.5}
    def learn(self, *a): pass
    def decay(self, *a): pass
st = S.run_continuous(Still(), seed=1003, K_ticks=2000, theta_deg=60, learn=True)
check("v2.3: a body that never moves is a STALL, not a broken pipe", st["stall_windows"] == 2 and st["pipe_broken_windows"] == 0, str((st["stall_windows"], st["pipe_broken_windows"])))
print(f"test_continuous: {N[0] - len(FAILS)} passed, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)

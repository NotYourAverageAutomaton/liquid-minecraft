# Liquid shootout v2, GATE OFF (B1) RESULT (2026-12-20). Sim (bridge PASS vs the real body), frozen arms.
Run: b1.py 07c88ba8, sim.py 1aacaec1, arms.py 76c07240, arms_weights b672c14e (all pinned in README before the run); output B1-RESULT.json
5d4639e7. Test seeds 1-30 x rung-3 courses 0-3 (32 waypoints per seed), all 30 computed before any number was read. Runtime 15 s.
VERDICT BY THE RULE AS WRITTEN: INCONCLUSIVE (neither PASS nor KILL).
WHAT THE NUMBERS SAY, plainly: the frozen liquid unit is WORSE than both baselines trained the same way.
                           reach (mean of seeds)   path vs pursuit (median of seeds)
  A0 pursuit                     1.000                  1.00
  A1 stateless MLP               1.000                  1.13
  A2 fixed-tau RNN               0.976                  1.49
  A4 liquid (CfC), frozen        0.970                  1.76
  Paired A4 minus rival, 95% exact-t (df 29):  vs A1 reach -0.030 [-0.041, -0.020], path +0.63 [+0.57, +0.68]
                                               vs A2 reach -0.006 [-0.018, +0.005], path +0.24 [+0.20, +0.29]
READING: on waypoint steering, the network with NO memory steers best; more internal dynamics give longer paths (MLP < fixed-tau < liquid).
This fits rung 3's own clue (resetting the liquid unit's memory at each waypoint matched carrying it). The liquid part adds nothing frozen
here; it costs path length.
PLAN GAP, said (not fixed after the fact): v2 has PASS / KILL (equivalence) / INCONCLUSIVE and no "worse" branch, so a clearly worse arm reads
INCONCLUSIVE. The verdict is reported as the rule gives it; the direction is reported beside it. Any v3 adds a WORSE branch BEFORE its data.
CONSEQUENCE: terrain (rung 4) needs PASS on both gates, so it is OFF. GATE ON (B2, online learning under a 60 deg rotation) still asks a
different question (does liquid LEARN better online?) and runs next, with its tuning on seeds 1001-1010.
Limits: one simulated body (bridge-checked against the real one on reach and path); one course family; one training protocol (rung 2's).

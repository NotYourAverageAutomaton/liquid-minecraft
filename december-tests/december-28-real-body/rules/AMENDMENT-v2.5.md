# Liquid shootout v2, AMENDMENT v2.5 (2026-12-21), BEFORE any TEST seed (1-30) runs anywhere (step 3 not started)
Found while writing the step-3 scorer (score_step3.py); plan v2's GATE ON text leaves two cases open. Fixed now, before the data:
1. VERDICT ORDER: WORSE, then PASS, then KILL, then INCONCLUSIVE.
   - WORSE (v2.2: upper < 0 vs BOTH rivals) also meets KILL; it is reported as WORSE, the stronger finding.
   - PASS (lower > 0 vs BOTH) and KILL (upper < +0.05 vs EITHER) can both hold: a real gain that is under 5 points. It is reported as
     PASS with small_gain_flag = true, and every claim from it says "a gain under 5 points", never "liquid dynamics clearly help".
2. FEW SEEDS: if fewer than 3 seeds have a recovery for both A5 and a rival (VOIDs: broken pipe, or a rotation gap < 5 reaches/1k), there
   is no interval against that rival, so neither PASS nor WORSE can be reached; the verdict is KILL (if the other rival's interval says so)
   or INCONCLUSIVE (UNDERPOWERED), and the VOID counts are reported.
3. NO GRADE before all 450 cells (30 seeds x 5 arms x learn/frozen/clean) are present and valid (plan v2's "no look before all 30 are in").
Scorer: score_step3.py with test_score_step3.py (19/19: t quantiles = known values; every verdict reachable; each guard says NO).

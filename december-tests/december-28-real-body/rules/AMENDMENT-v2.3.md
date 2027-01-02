# Liquid shootout v2, AMENDMENT v2.3 (2026-12-20), from the TUNING run (seeds 1001-1010 only), BEFORE any TEST seed (1-30) runs
Tuning at 10k ticks (tune_results_10k.json, kit pinned b9037a3) showed three design faults; tuning data, not test data, so they are fixed now:
1. FLOOR AT 10k: every liquid-based arm (A4, A5, A3, and A2on) recovered EXACTLY 0.0 for all 16 configurations on all 10 tuning seeds
   (0 reaches in ticks 9,001-10,000 under 60 deg, learning or not). The real body crossed only at ~35k ticks at 60 deg (rung 2b), so a 10k
   window cannot discriminate, and "0 vs 0" would read as a KILL by an artefact. FIX: the PRIMARY window is ticks 59,001-60,000 (plan v2
   had 60k as report-only); 10k and 30k become report-only. Same recovery formula (v2.1).
2. THE CANARY CONFUSED A BROKEN REWARD WITH A STALLED BODY: 30-139 runs per arm were flagged, and the choice skipped them. A body that stops
   moving also has zero reward variance. FIX: VOID only when the reward PIPE is broken (reward identically 0 in a window WHILE the body
   moved >= 0.5 blocks in it); a window with no motion is a STALL, counted as measured (its reaches are what they are), and reported.
3. THE RATIO IS UNSTABLE WHEN THE ROTATION BARELY HURTS: A1on frozen 22.4 vs clean 27.7 reaches/1k (the stateless MLP is nearly
   rotation-proof); its recoveries spread -2.9 .. 0.83. FIX: min_gap 2 -> 5 reaches/1k for a seed to count (else VOID for that arm-seed);
   A1on stays a reference arm (GATE ON compares A5 with A2on and A3, plan v2).
4. NEW LEARNING BRIDGE, before re-tuning (the sim must be able to say NO for learning as it did for steering): A4 at rung 2b's real setting
   (lr 0.05, decay 3e-6, 60 deg) for 60k ticks on 4 seeds (1001-1004): PASS if on >= 3 of 4 seeds the rate in ticks 50,001-60,000 exceeds
   the frozen rotated rate by >= 2 reaches/1k (the real body crossed 4 of 4). FAIL: the sim does not learn like the body; GATE ON is not run
   in it until fixed.
Then re-tune at 60k (same 16 draws, already logged in tune_draws.json), then the 30 test seeds.

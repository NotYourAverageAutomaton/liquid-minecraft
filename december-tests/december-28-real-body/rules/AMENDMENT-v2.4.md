# Liquid shootout v2, AMENDMENT v2.4 (2026-12-20): GATE ON runs on the REAL BODY; TUNING moves to what the sim reproduces
Before any TEST seed runs anywhere.
WHY: the sim reproduces the body's LEARNING (the learned counter-rotation curve: -0.53 rad at 35k in both, ~-0.68 vs ~-0.70 at 60k; ROT-
SIM-vs-BODY.json) but NOT its REACHING (the sim body orbits). Tuning on bodies would be 800 runs x 50 min (~667 h): impossible.
1. TUNING OBJECTIVE (sim, seeds 1001-1010, 60 deg, 60k ticks, the same 16 logged draws per arm): the learned counter-rotation at 60k,
   measured as rung2.js rotEst on the action rows of the arm's readout (for A3: the angle of its 2x2 map), scored as closeness to the full
   correction: score = -| rot_60k - (-60 deg) |. Highest mean score over the 10 seeds = the arm's setting. A run with a broken reward pipe
   (v2.3) is excluded and counted.
   Check that the objective can say no, before using it: A4 at rung 2b's real setting must give rot_60k within +/- 0.05 rad of the body's
   (~-0.70); an all-zero learning rate must give |rot_60k| < 0.01.
2. TEST, on the BODIES only: recovery (v2.1) at ticks 59,001-60,000, seeds 1-30, the plan's GATE ON rule + the v2.2 WORSE branch.
   Each body passes its own frozen bridge first (rung 3 seeds 301-305, the sim bridge's tolerances). A sprinted clock counts only if it
   passes the parity proof (tick gap 1 on >= 99.9% of ticks; November's setting reproduces the body's rot curve +/- 0.03 rad and its first
   reach in 34-39k +/- 5k).
3. The JS arms and rules for the bodies are ports of the Python ones, each parity-tested under node (as cfc.py was: <= 1e-12).

# Liquid shootout v2, AMENDMENT v2.1 (2026-12-20), BEFORE any learning run (plan v2)
Why: plan v2 names GATE ON's measure "recovery fraction at 10k ticks" without a formula; v1 said "of the unlesioned rate". Fixed here, in the
sim, before any learning arm has run, so it cannot be chosen after the data.
- REACH RATE R = reaches per 1,000 ticks in the continuous rung-2 loop (rung2.js modeC: random targets within 7 blocks of the start, a reach
  tick does no update, reward = distance before acting minus distance after one tick (the 11-05 fix), learn() + decay() every other tick).
- For one seed and one arm, under the planted rotation theta (60 deg; 45 report-only), applied to the force output as rung2.js does:
    R_learn  = the arm's R in ticks 9,001-10,000 with learning ON;
    R_frozen = the SAME arm's R in ticks 9,001-10,000 with learning OFF (lr 0), same rotation, same targets (same seed);
    R_clean  = the same arm's R in ticks 9,001-10,000, learning OFF, NO rotation.
  RECOVERY = (R_learn - R_frozen) / (R_clean - R_frozen): the share of the rotation's damage that learning repaired by 10k ticks.
  If R_clean - R_frozen < 2 reaches per 1k (the rotation did not hurt), that seed is VOID for that arm (said, not dropped).
- GATE ON compares RECOVERY per seed, paired (A5 minus rival on the same seed), exact paired-t 95% interval, as plan v2.
- 30k / 60k windows report-only, same formula.
- Bridge checks for every learning run (plan v2): tick indices strictly increase; and the REWARD-VARIANCE CANARY: the variance of the reward
  over every 1,000-tick window is > 0, else the run is VOID (the 11-05 bug: reward was identically 0).

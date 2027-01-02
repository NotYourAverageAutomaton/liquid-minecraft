# Liquid shootout v2, AMENDMENT v2.2 (2026-12-20), BEFORE any learning arm is built or tuned
Why: plan v2 names A5's parts ("baseline-subtracted reward (r - r_bar), a decaying eligibility trace, Oja/L2 normalisation") and the tuning
budget (16 random configurations per arm on seeds 1001-1010) but not the formulas or the knob ranges. Fixed here, before any tuning run.
Only the readout Wout learns (as in rung 2); pre = the hidden state h, post = the action tanh(Wout h); r = the tick reward (11-05 fix).
- A4 (today's rule, rung 2): dW = lr * post (x) pre * sign(r * conf)  (rung-2a hebbian_dW), then Wout *= (1 - decay).
    knobs: lr in [0.005, 0.2] (log-uniform), decay in {0, 1e-6, 3e-6, 1e-5}.
- A5 (stabilised), on any arm:  r_bar <- (1 - beta) r_bar + beta r;  e <- lam e + post (x) pre;
    dW = lr * (r - r_bar) * e  -  lr * oja * (post^2)_i * Wout_ij   (Oja's term, per output row);
    knobs: lr in [0.005, 0.2] (log-uniform), beta in [0.001, 0.1] (log-uniform), lam in [0, 0.95] (uniform), oja in [0, 1] (uniform).
- A1-online, A2-online: EXACTLY A5's rule and knob ranges on the MLP / fixed-tau RNN.
- A3 (the linear re-map control): the FROZEN liquid unit's action a = (fx, fz) passes through a 2x2 map M (init = identity) before the body;
    M learns by A5's rule with pre = a, post = M a, same knob ranges. Only M's 4 weights learn.
- TUNING: per learning arm, 16 configurations drawn ONCE with seed 20261220 from the ranges above, each run on tuning seeds 1001-1010 under the
  60 deg rotation for 10k ticks; the configuration with the highest MEAN recovery (amendment v2.1) on those 10 seeds is that arm's setting.
  Tuning seeds never appear in the test (1-30). The draw and every tuning result are logged before the test runs.
- GATE ON verdict as plan v2 (A5 vs A2-online and vs A3), on test seeds 1-30, recovery at 10k ticks. ADDED BEFORE ITS DATA (the B1 gap):
  a WORSE branch: if against BOTH rivals the A5 difference's UPPER bound is < 0, the verdict is WORSE (reported as such).

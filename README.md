# liquid-minecraft

A small liquid (CfC / LTC-style) motor network that learns to walk and steer a Minecraft body with a local, three-factor, reward-modulated Hebbian rule: no backprop at run time. This repository holds the code and logs behind the claims on the NYAA Minecraft page.

The page these claims come from, with the pictures: <https://nyaa.nizbot.com/minecraft.html>

**Looking for the model?** It has its own home: [NizBot Walker 512](https://github.com/NotYourAverageAutomaton/nizbot-walker-512). This repository is its proving ground: the experiments, all the runs, and the ideas that lost.

**New: [the December tests](december-tests/).** We bent the walker's steering by 60 degrees. The old simple rule found the way back in 30 of 30 runs, our new one in none of 90. All 450 runs are in there.

Status: code, simulation logs and the real-body run captures are public. Recount every real-body claim with one command (Python 3, nothing to install): `python3 captures/check_claims.py`

## Claim -> evidence

| claim | evidence |
|---|---|
| In simulation, the learning controller reaches 0.8 vs 0.02 frozen and 0.12 with shuffled reward | `code/sim/lnn_hebbian_walk_sim.py`, `logs/sim/lnn_hebbian_walk_sim.stdout.txt` (seeded re-run: 0.79, CI 0.71-0.87; 0.02; 0.12) |
| Simulation cost per tick is small (the page says 110 us; this re-run measured 71 us) | same script and log |
| A weak error signal made it worse (under-shoot drift) | `code/sim/lnn_budget_test.py`, `logs/sim/lnn_budget_test.stdout.txt` |
| A smaller initial scale fixes the fragility: 8/8 learn, 6/8 re-adapt | `code/sim/lnn_rung1j_initstability.py`, `code/sim/lnn_rung1k_readapt_at_s01.py`, their logs |
| Real body, new courses: 96% vs 100%, paths 1.66x, memory reset matched | `code/realbody/rung3.js`, `run_rung3.sh`, `score_rung3.py`, `cfc.js`, `adapter.js`, `walkcfc_weights.json`; captures: `captures/new-courses-20261113`, run four more times in December: `captures/new-courses-repeat1..4-20261221` |
| Real body, 45-degree turns 4/4; 60-degree 8-21% | `code/realbody/rung2.js`, `score_rung2.py`; captures: `captures/twist45-20261105`, `captures/twist60-60k-20261105`, and the four shorter runs that showed no recovery: `captures/twist60-20k-after-fix-NULL-20261105` |

## Files

- `code/rule/rules.py`: the three-factor learning rule.
- `code/sim/`: pure-Python simulations (seeded, CPU, seconds each). `logs/sim/` holds their re-run output.
- `code/realbody/`: the controller port to a disposable Minecraft body (mineflayer), its runner and scorers, and the trained weights.

To run the real-body scripts you need your own Minecraft server; they read the RCON password from the `RCON_PASSWORD` environment variable and stop if it is missing.
- `captures/`: the real-body runs, one line per event, with a table from each claim to its folder and `check_claims.py`.

## Scrub

`SCRUB.md` lists every file that differs from the lab original, with both md5s and what was replaced (local paths, internal ids). Numbers were not touched.

## License

Free under GPL-3.0: use it, change it, sell it, and if you pass it on, pass it on under the same license. Want to use it in something closed? Write to us: nizbotlab@gmail.com

The full text is in `LICENSE`.

# The December tests: can a tiny network find its way back?

A tiny network steers a body in Minecraft. We twist its controls by 60 degrees and see whether it learns to reach its targets again.

Check our numbers, nothing to install but Python 3:

    python3 recount.py

It reads all 450 runs and counts ten of our numbers for December 28 again. If one doesn't come out, it says so.

## What came out

- **Our new rule: 90 runs, none found the way back.** The liquid network, the same one with a small correction on top, and a plain network with a fixed memory, 30 runs each.
- **Our new rule made a plain network without memory worse: 30 runs.** The twist hardly hurt it. Without learning it reached 24 targets in the last 50 seconds, with our rule 9.
- **Our old, simple rule: 30 runs, all of them did.** We hadn't set a pass mark for it, so we report it as seen and not as a pass.
- **The plain network without memory was faster all along:** 24 targets, twisted and without learning. Ours reached 18 after learning with the old rule, and 16 when nothing was twisted.
- **By the marks written before: no useful advantage** for the liquid network over its two rivals. All three ended at exactly zero, so this test doesn't show which of them learns better.

## What's here

| folder | what |
|---|---|
| `december-20-simulator` | The comparison without learning, on a simulated body: code, trained weights, result (`B1-RESULT.md`, `B1-RESULT.json`), and how the learning settings were chosen |
| `december-28-real-body/rules` | The rules, each written before the runs it's about |
| `december-28-real-body/code` | The program that ran the body, the networks, the two graders |
| `december-28-real-body/runs` | All 450 runs, one line per event, unchanged |

Run names: `29-A4-learn.jsonl` is seed 29, network A4, learning on.
`A4` = liquid network, old rule. `A5` = liquid network, new rule. `A2on` = plain network with a fixed memory, new rule. `A3` = a small corrector on top of the frozen liquid network, new rule. `A1on` = network without memory, new rule.
`learn` = twisted, learning on. `frozen` = twisted, learning off. `clean` = not twisted, learning off.
In the runs, `reach` is a target reached, `k` is the tick, 20 ticks are a second.

## More to run

    python3 december-28-real-body/code/score_step3.py december-28-real-body/runs     # the grader, as frozen before the runs
    cd december-20-simulator && python3 b1.py out.json                               # the simulator test again, under a minute
    cd december-28-real-body/code && node shootout2.js A4 learn 1 --ticks 3000 --mock   # one run on a stand-in body, without Minecraft

For a real body you need a Minecraft server of your own, mineflayer and rcon-client.

## What's missing

The scripts that started the runs in our lab, and our lab notes. In some files we cleaned the comments; `SCRUB.md` lists which, with the sums of the originals.
Some comments name files that lie in `code/realbody` of this repository (`rung2.js`, `rung3.js`, `score_rung3.py`, `trainexport_walkcfc.py`), and seven we don't publish: `arms_trace.js`, `bridge-nov2b.json`, `test_arms_parity.py`, `test_cfc_parity.py`, `test_shootout2.js`, `tune_results.json`, `tune_results_10k.json`.

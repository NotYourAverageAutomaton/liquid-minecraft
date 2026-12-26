# Real-body captures

One line per event, as the test body logged it. Recount every claim below with one command (Python 3, nothing to install):

    python3 captures/check_claims.py

| claim | folder |
|---|---|
| New courses: 96% of waypoints against 100% for the reference, within 10 points on all 5 seeds, paths 1.66x, memory reset did as well | `new-courses-20261113` |
| Same test run four more times: 95.0 to 96.25%. In two of the four, one seed (301) fell outside the 10 points | `new-courses-repeat1..4-20261221` |
| Steering: four of five pass marks. The fifth (learning) failed; a frozen copy, run afterwards, dropped the same way | `steering-20261105` |
| 45-degree twist: frozen network 0, learning network about 50 targets in the last 5,000 ticks, 4 of 4 repeats | `twist45-20261105` |
| 60-degree twist, 20,000 ticks: no recovery | `twist60-20k-after-fix-NULL-20261105` |
| 60-degree twist, 60,000 ticks: 8 to 21% of the untwisted rate | `twist60-60k-20261105`, rate from `frozen-by-twist-20261105` |

`twist60-20k-VOID-zero-reward-20261105` does not count: a bug made the reward zero, so nothing could be learned. It is here because we ran it.
The learning run in `steering-20261105` (`C_3e-6`, `C_1e-4`) has the same bug: its reward was zero except on the one tick after each reached target, so it says nothing about learning either.

File names: `liq` / `cfc` = the network, frozen; `learn` = learning on; `learn0` = learning on without weight decay (a check that the weights move);
`liqreset` = memory reset at each waypoint; `zero` = zeroed network; `pp` = reference controller; `nav` = the body's own path finder.
In the `steering` folder, `A` = reaching targets out and back, `C` = 20,000 ticks with learning on at two decay rates or frozen, `E` = safety stops and restart.
In the `frozen-by-twist` folder, `t30` means a 30-degree twist. `artifacts.md5` lists sums of the lab originals, before the clean-up described in `SCRUB.md`.
Left out: run scripts and the server's port list. The captures themselves are unchanged; `MD5SUMS` has their sums.

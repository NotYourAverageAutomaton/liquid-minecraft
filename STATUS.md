# Status

Test finished 2026-12-28. The liquid network showed no useful advantage over two rivals.

The question was whether it finds its way back better than a plain recurrent network of the same size and a small linear corrector, once its controls are twisted by 60 degrees. Read the answer with care: all three ended at exactly zero, so the test does not show which of them learns better. The whole entry, our own mistake included: https://nyaa.nizbot.com/minecraft.html

## What stood here before the test

A small liquid motor network, learning with a local three-factor rule (no backprop), steers a Minecraft body. Frozen, on new 8-waypoint courses it reached 96% of waypoints against 100% for a reference controller. Three limits: its paths were 1.66 times as long; resetting its memory at each waypoint did just as well, so there is no evidence yet that its memory helps; and at a planted 60-degree control twist, online learning recovered only 8 to 21% of its untwisted rate by 60,000 ticks (at 45 degrees it recovered well, 4 of 4). It is not connected to any language model yet.

Code, simulation logs and the real-body run captures are in this repo; one command, python3 captures/check_claims.py, recounts the real-body numbers.

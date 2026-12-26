#!/usr/bin/env python3
"""Recount every real-body claim from the capture files. Run: python3 captures/check_claims.py  (exit 1 if a claim does not come out)"""
import hashlib, json, pathlib, subprocess, sys
C = pathlib.Path(__file__).resolve().parent
bad = []

def say(ok, text, folder):
    print("OK  " if ok else "FAIL", text, "<-", folder)
    if not ok: bad.append(text)

def reaches(folder, arm, last):
    """targets reached in the last `last` ticks, one number per repeat"""
    out = []
    for f in sorted((C / folder).glob(f"{arm}_r?.jsonl")):
        rows = [json.loads(l) for l in f.open()]
        end = max(r["k"] for r in rows if r["ev"] == "tick")
        out.append(sum(r["ev"] == "reach" and r["k"] > end - last for r in rows))
    return out

def score(script, folder):
    return json.loads(subprocess.run([sys.executable, C.parent / "code/realbody" / script, C / folder], capture_output=True, text=True, check=True).stdout)

def off_decay(path, decay):
    """(targets reached, how far the final weights are from decay alone); reach ticks skip the decay"""
    rows = [json.loads(l) for l in path.open()]
    n = sum(r["ev"] == "reach" for r in rows)
    w = [r for r in rows if r["ev"] == "w"]
    return n, abs(w[-1]["wf"] / (w[0]["wf"] * (1 - decay) ** (w[-1]["k"] - n)) - 1)

lines = (C / "MD5SUMS").read_text().splitlines()
wrong = [l for l in lines if hashlib.md5((C / l[34:]).read_bytes()).hexdigest() != l[:32]]
say(lines and not wrong, f"{len(lines)} files match MD5SUMS", "MD5SUMS")
r = score("score_rung2.py", "steering-20261105")
c, still = r["C_3e-6"], r["C_frozen"]
rb1, rb2 = ([json.loads(l) for l in (C / "steering-20261105" / f"E_rb{i}.jsonl").open()] for i in (1, 2))
start = [next(x["wf"] for x in rows if x["ev"] == "w") for rows in (rb1, rb2)]
marks = {"transfer": r["A_verdict"] == "PASS", "speed": c["B_verdict"] == "PASS", "learning": c["C_verdict"] == "PASS", "heading": r["D"]["verdict"] == "PASS",
         "safety": r["E_nan"].startswith("PASS") and r["E_stall"].startswith("PASS") and start[0] == start[1]}
say([k for k, v in marks.items() if not v] == ["learning"], f"steering: {sum(marks.values())} of 5 pass marks, failed: learning (targets, first and last 5,000 ticks: "
    f"learning on {c['reach_first5k']} and {c['reach_last5k']}, frozen {still['reach_first5k']} and {still['reach_last5k']})", "steering-20261105")
void = [off_decay(f, 3e-6) for f in sorted((C / "twist60-20k-VOID-zero-reward-20261105").glob("learn_r?.jsonl"))]
say(len(void) == 4 and all(n == 0 and x < 1e-12 for n, x in void), "void runs: weights moved by decay alone, so the reward was zero on every tick", "twist60-20k-VOID-zero-reward-20261105")
n, x = off_decay(C / "steering-20261105/C_3e-6.jsonl", 3e-6)
say(n > 0 and 1e-6 < x < 0.01, f"steering, learning on: weights end {x:.2%} away from decay alone, with {n} targets reached", "steering-20261105")
for d in sorted(C.glob("new-courses-*")):
    r = score("score_rung3.py", d.name)
    p, near = r["pooled_reach"], len(r["B1_transfer"]["seeds_within_0.10"])
    text = (f"network {p['liq']:.2%}, reference {p['pp']:.0%}, memory reset {p['liqreset']:.2%}, zeroed {p['zero']:.2%}, "
            f"path {r['report']['path_ratio_liq_over_pp_median']:.2f}x, within 10 points on {near} of 5 seeds")
    first = d.name == "new-courses-20261113"
    say(text.startswith("network 96.25%, reference 100%, memory reset 97.50%") and "1.66x" in text and near == 5 if first else r["B1_transfer"]["pass"], text, d.name)
frozen, learn = (reaches("twist45-20261105", a, 5000) for a in ("cfc", "learn"))
say(frozen == [0] * 4 and len(learn) == 4 and 40 <= sum(learn) / 4 <= 60, f"45 degrees, last 5,000 ticks: frozen {frozen}, learning {learn}", "twist45-20261105")
frozen, learn = (reaches("twist60-20k-after-fix-NULL-20261105", a, 5000) for a in ("cfc", "learn"))
say(frozen == learn == [0] * 4, f"60 degrees, 20,000 ticks: frozen {frozen}, learning {learn} (no recovery)", "twist60-20k-after-fix-NULL-20261105")
straight = reaches("frozen-by-twist-20261105", "cfc_t0", 5000)
learn = reaches("twist60-60k-20261105", "learn", 10000)
share = [n / (2 * sum(straight) / len(straight)) for n in learn]
say(len(share) == 4 and f"{min(share):.0%} {max(share):.0%}" == "8% 21%", f"60 degrees, last 10,000 of 60,000 ticks: {learn} = {', '.join(f'{x:.0%}' for x in share)} of the untwisted rate {straight} per 5,000", "twist60-60k-20261105 and frozen-by-twist-20261105")
sys.exit(bool(bad))

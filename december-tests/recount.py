"""Recounts the numbers of our December 28 test from the 450 run files. Nothing to install: python3 recount.py
Exit 0 when every number comes out, 1 when one doesn't."""
import glob, json, os, statistics as st, sys
here = os.path.dirname(os.path.abspath(__file__)); R = {}; kick = {}
for p in glob.glob(os.path.join(sys.argv[1] if len(sys.argv) > 1 else here + "/december-28-real-body/runs", "*.jsonl")):
    rows = [json.loads(l) for l in open(p) if l.strip()]; s = rows[0]
    R[s["arm"], s["kind"], s["seed"]] = [r["k"] for r in rows if r["ev"] == "reach"]
last = lambda a, k, s: sum(59001 <= x <= 60000 for x in R[a, k, s]); S = range(1, 31); bad = 0
def t(what, got, want):
    global bad; ok = got == want; bad += not ok; print("ok " if ok else "NO ", what, "|", got, "" if ok else f"| the page says {want}")
if len(R) != 450: sys.exit(f"{len(R)} runs, 450 expected")
t("runs", len(R), 450)
t("improved rule, two networks, one of them also with a small correction on top: runs of 90 that reached anything in the last 1,000 ticks", sum(last(a, "learn", s) > 0 for a in ("A5", "A2on", "A3") for s in S), 0)
rec = [(last("A4", "learn", s) - last("A4", "frozen", s)) / (last("A4", "clean", s) - last("A4", "frozen", s)) for s in S]
t("older rule: runs of 30 that found the way back", sum(r > 0 for r in rec), 30)
t("older rule: weakest run, percent of the old rate", round(100 * min(rec)), 72)
t("older rule: on average at least the full old rate", sum(rec) / 30 >= 1, True)
t("older rule: first target, middle run, in hundreds of ticks", round(st.median(R["A4", "learn", s][0] for s in S) / 100), 153)
for k, w in (("clean", 28.2), ("frozen", 23.9), ("learn", 9.1)): t(f"network without memory, {k}: targets in the last 1,000 ticks", round(sum(last("A1on", k, s) for s in S) / 30, 1), w)
t("network without memory: seeds of 30 the twist hurt too little to measure", sum(last("A1on", "clean", s) - last("A1on", "frozen", s) < 5 for s in S), 12)
print("numbers that don't come out:", bad); sys.exit(bool(bad))

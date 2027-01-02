"""train_arms.py: train A1 (MLP) and A2 (fixed-tau RNN) by the verified trainexport protocol (test_train_parity) and export their weights
with each seed's training reach (a selection statistic, as for the liquid unit; NOT a gate outcome). Output: arms_weights.json."""
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import arms as A
g = A.rung2a_defs(); out = {}
for name, make in (("A1_mlp", lambda s: A.MLPArm(g, s)), ("A2_rnn", lambda s: A.RNNArm(g, s))):
    t0 = time.time(); rate, seed, L, allr = A.train_best(g, make)
    out[name] = {"seed": seed, "train_reach": rate, "per_seed_train_reach": allr, "hid": L.hid, "n_params": L.n_params(),
                 "Wx": L.Wx, "Wh": L.Wh, "Wout": L.Wout, "wconf": L.wconf, "sec": round(time.time() - t0, 1)}
    print(name, "seed", seed, "train reach", rate, "per seed", allr, f"{time.time() - t0:.0f}s", flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "arms_weights.json"), "w"))

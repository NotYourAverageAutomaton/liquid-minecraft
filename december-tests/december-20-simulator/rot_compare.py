"""rot_compare.py: the sim's learned counter-rotation (rung2.js rotEst on Wout vs its start), every 500 learn calls, A4 at rung 2b's
real setting (lr .05, decay 3e-6, 60 deg), seeds 1001-1004, to set beside the body's rot curve (our own count). Diagnosis only."""
import copy, json, math, os, sys
from multiprocessing import Pool
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import sim as S, cfc as C, rules as R

def rot_est(Wc, Wi):
    a = b = 0.0
    for j in range(len(Wc[0])):
        a += Wc[0][j] * Wi[0][j] + Wc[1][j] * Wi[1][j]; b += Wc[1][j] * Wi[0][j] - Wc[0][j] * Wi[1][j]
    return math.atan2(b, a)

class Rec(R.A4Rule):
    def __init__(self, *a):
        super().__init__(*a); self.W0 = copy.deepcopy(self.arm.Wout); self.n = 0; self.rot = []
    def learn(self, r, lr, conf):
        super().learn(r, lr, conf); self.n += 1
        if self.n % 500 == 0: self.rot.append(round(rot_est(self.arm.Wout, self.W0), 4))

def job(seed):
    c = Rec(C.CfC(S.weights()), 0.05, 3e-6); r = S.run_continuous(c, seed, K_ticks=60000, theta_deg=60, learn=True)
    return seed, c.rot, [sum(1 for k in r["reach_ticks"] if b < k <= b + 10000) for b in range(0, 60000, 10000)]

if __name__ == "__main__":
    with Pool(4) as p:
        res = p.map(job, [1001, 1002, 1003, 1004])
    for s, rot, blocks in res:
        print(s, "rot at 5k,10k..60k:", [rot[i] for i in range(9, len(rot), 10)], "reaches/10k", blocks)
    json.dump({str(s): {"rot_every_500": rot, "reaches_per_10k": b} for s, rot, b in res}, open(sys.argv[1], "w"))

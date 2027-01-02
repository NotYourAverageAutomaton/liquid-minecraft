"""arms.py (liquid shootout v2, 2026-12-20): the baseline arms, trained EXACTLY as the liquid unit was in rung 2
(trainexport_walkcfc.py: rung-2a defs md5 6d374fb0, Walk3D jump off, init s=0.3 scaled to s=0.1, 500 episodes of the 3-factor rule at
lr 0.05, best of seeds 1-8 by ev(100)). Equal parameter count within 10%: CfC 512, A1 MLP hid 51 = 510, A2 leaky RNN hid 18 = 504.
- A1 stateless MLP:     h = tanh(Wx obs)                                         (no memory, no time constant)
- A2 fixed-tau RNN:     h = (1 - a) h + a tanh(Wx obs + Wh h), a = 0.5 * dt       (the CfC with its gate FIXED at sig(0) = 0.5)
Both: act = tanh(Wout h), conf = sig(wconf . h), and the SAME learn() as the CfC (rung-2a hebbian_dW on Wout only), so a difference
between arms is the hidden dynamics, never the rule. step() returns (act, conf) for rung 2a's episode()/ev(); stepd() returns the dict form
used by sim.py."""
import hashlib, math, os, random
_HERE = os.path.dirname(os.path.abspath(__file__))

def rung2a_defs():
    src = open(os.path.join(_HERE, "lnn_rung2a_mcphysics.py")).read()
    assert hashlib.md5(src.encode()).hexdigest() == "6d374fb0d5a5dac3534d3865b6a17ab4", "rung-2a source md5 drift"
    g = {}; exec(src.split("t0=time.time()")[0], g); return g

class _Base:
    def _init(self, g, obs, hid, act, seed, recurrent):
        r = random.Random(seed); s = 0.3
        self.Wx = g["gauss_mat"](r, hid, obs, s); self.Wh = g["gauss_mat"](r, hid, hid, s) if recurrent else None
        self.Wout = g["gauss_mat"](r, act, hid, s); self.wconf = [r.gauss(0, s) for _ in range(hid)]
        self.hid = hid; self.g = g; self.reset()
        k = 0.1 / 0.3                                    # make_s01: scale the s=0.3 draws to s=0.1, as the liquid unit
        for M in ([self.Wx, self.Wout] + ([self.Wh] if recurrent else [])):
            for i in range(len(M)):
                for j in range(len(M[i])): M[i][j] *= k
        self.wconf = [w * k for w in self.wconf]
    def reset(self):
        self.h = [0.0] * self.hid
    def _out(self):
        g = self.g; act = g["tanh"](g["matvec"](self.Wout, self.h)); conf = g["sig"](g["dot"](self.wconf, self.h))
        self.pre = list(self.h); self.post = list(act); return act, conf
    def learn(self, reward, lr, conf):
        dW = self.g["hebbian_dW"](self.pre, self.post, reward, 1.0, conf)
        for i in range(len(self.Wout)):
            for j in range(len(self.Wout[0])): self.Wout[i][j] += lr * dW[i][j]
    def decay(self, d):
        for i in range(len(self.Wout)):
            for j in range(len(self.Wout[0])): self.Wout[i][j] *= (1 - d)
    def stepd(self, obs, dt):
        a, c = self.step(obs, dt); return {"act": a, "conf": c}
    def n_params(self):
        n = len(self.Wx) * len(self.Wx[0]) + len(self.Wout) * len(self.Wout[0]) + len(self.wconf)
        return n + (len(self.Wh) * len(self.Wh[0]) if self.Wh else 0)

class MLPArm(_Base):
    def __init__(self, g, seed, obs=6, hid=51, act=3):
        self._init(g, obs, hid, act, seed, recurrent=False)
    def step(self, obs, dt):
        self.h = self.g["tanh"](self.g["matvec"](self.Wx, obs)); return self._out()

class RNNArm(_Base):
    def __init__(self, g, seed, obs=6, hid=18, act=3):
        self._init(g, obs, hid, act, seed, recurrent=True)
    def step(self, obs, dt):
        g = self.g; a = 0.5 * dt
        cand = g["tanh"]([x + y for x, y in zip(g["matvec"](self.Wx, obs), g["matvec"](self.Wh, self.h))])
        self.h = [(1 - a) * h + a * c for h, c in zip(self.h, cand)]; return self._out()

def train_best(g, make, seeds=(1, 2, 3, 4, 5, 6, 7, 8), episodes=500, lr=0.05):
    """trainexport_walkcfc.py's protocol for any arm: train each seed, keep the best by ev(100, seed0 0, jump off). -> (rate, seed, arm, all)"""
    best = None; allr = {}
    for s in seeds:
        L = make(s)
        for e in range(episodes):
            g["episode"](L, g["Walk3D"](e, jumpon=False), True, lr)
        r, _ = g["ev"](L, 100, 0, jumpon=False); allr[s] = r
        if best is None or r > best[0]:
            best = (r, s, L)
    return best[0], best[1], best[2], allr

def cfc_s01(g, seed):
    """the liquid unit exactly as trainexport_walkcfc.make_s01 builds it."""
    c = g["CfC"](seed=seed); k = 0.1 / 0.3
    for M in (c.Wx, c.Wh, c.Wt, c.Wout):
        for i in range(len(M)):
            for j in range(len(M[i])): M[i][j] *= k
    c.wconf = [w * k for w in c.wconf]; return c

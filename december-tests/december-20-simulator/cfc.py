"""cfc.py (liquid shootout v2, 2026-12-20): Python port of cfc.js (the rung-2a CfC liquid unit used in rung 2/3 on the
real body). Same forward and same SIGN-credit Hebbian learn() on Wout, same decay(). Parity with cfc.js under node is tested
(test_cfc_parity.py) before any shootout arm counts."""
import math

def _sig(z): return 1.0 / (1.0 + math.exp(-z))
def _clip01(x): return max(0.0, min(1.0, x))
def _matvec(W, x): return [sum(Wi[j] * x[j] for j in range(len(x))) for Wi in W]

class CfC:
    def __init__(self, w):
        self.Wx, self.Wh, self.Wt = w["Wx"], w["Wh"], w["Wt"]
        self.Wout = [r[:] for r in w["Wout"]]; self.wconf = w["wconf"]; self.hid = w["arch"]["hid"]; self.reset()
    def reset(self):
        self.h = [0.0] * self.hid
    def step(self, obs, dt):
        g = [_sig(v) for v in _matvec(self.Wt, obs)]
        wx, wh = _matvec(self.Wx, obs), _matvec(self.Wh, self.h)
        cand = [math.tanh(v + wh[i]) for i, v in enumerate(wx)]
        self.h = [(1 - g[i] * dt) * hi + (g[i] * dt) * cand[i] for i, hi in enumerate(self.h)]
        act = [math.tanh(v) for v in _matvec(self.Wout, self.h)]
        c = sum(self.wconf[i] * self.h[i] for i in range(self.hid))
        self.pre, self.post = self.h[:], act[:]
        return {"act": act, "conf": _sig(c)}
    def learn(self, reward, lr, conf, active=1.0):
        eps = 1e-6; gain = reward * _clip01(active) * _clip01(conf); scale = gain / max(abs(gain), eps)
        for i in range(len(self.Wout)):
            for j in range(len(self.Wout[0])):
                self.Wout[i][j] += lr * (self.post[i] * self.pre[j]) * scale
    def decay(self, d):
        for i in range(len(self.Wout)):
            for j in range(len(self.Wout[0])):
                self.Wout[i][j] *= (1 - d)

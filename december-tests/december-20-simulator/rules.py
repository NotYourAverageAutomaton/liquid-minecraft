"""rules.py (2026-12-20): the GATE ON learning rules, exactly as AMENDMENT-v2.2.md fixes them, wrapped round any arm
that exposes Wout and stores pre (its hidden state) / post (its action) on each step (cfc.CfC, arms.MLPArm, arms.RNNArm).
- A5Rule: r_bar <- (1-beta) r_bar + beta r;  e <- lam e + post (x) pre;  dW = lr (r - r_bar) e - lr oja (post_i^2) W_ij.
- MapArm (A3): the FROZEN liquid unit's (fx, fz) through a 2x2 map M (init identity); M learns by A5Rule with pre = a, post = M a.
A4 is the arm's own learn() (rung 2's rule), so it needs no wrapper. learn() signature everywhere: learn(reward, lr, conf); decay(d)."""

class A5Rule:
    """Wraps an arm; step() passes through; learn() applies the stabilised rule to arm.Wout (the arm's own learn() is never called)."""
    def __init__(self, arm, lr, beta, lam, oja):
        self.arm, self.lr_fixed, self.beta, self.lam, self.oja = arm, lr, beta, lam, oja
        self.rbar = 0.0; self.e = [[0.0] * len(arm.Wout[0]) for _ in arm.Wout]
    def reset(self):
        self.arm.reset()
    def step(self, obs, dt):
        out = self.arm.step(obs, dt)
        return out if isinstance(out, dict) else {"act": out[0], "conf": out[1]}
    def learn(self, reward, lr_unused, conf):
        pre, post, W = self.arm.pre, self.arm.post, self.arm.Wout
        adv = reward - self.rbar; self.rbar = (1 - self.beta) * self.rbar + self.beta * reward
        for i in range(len(W)):
            for j in range(len(W[0])):
                self.e[i][j] = self.lam * self.e[i][j] + post[i] * pre[j]
                W[i][j] += self.lr_fixed * adv * self.e[i][j] - self.lr_fixed * self.oja * (post[i] ** 2) * W[i][j]
    def decay(self, d):
        pass                                    # A5 has no separate decay: Oja's term is its normaliser

class MapArm:
    """A3: a frozen liquid unit followed by a learnable 2x2 map on (fx, fz). Exposes Wout = M, pre = a, post = M a for A5Rule."""
    def __init__(self, liquid):
        self.liq = liquid; self.Wout = [[1.0, 0.0], [0.0, 1.0]]
    def reset(self):
        self.liq.reset()
    def step(self, obs, dt):
        r = self.liq.step(obs, dt); act = r["act"] if isinstance(r, dict) else r[0]; conf = r["conf"] if isinstance(r, dict) else r[1]
        a = [act[0], act[1]]; m = [self.Wout[0][0] * a[0] + self.Wout[0][1] * a[1], self.Wout[1][0] * a[0] + self.Wout[1][1] * a[1]]
        self.pre, self.post = a, m
        return {"act": [m[0], m[1]] + list(act[2:]), "conf": conf}
    def learn(self, *a, **k):
        raise AssertionError("MapArm learns only through A5Rule")
    def decay(self, d):
        pass

class A4Rule:
    """A4: the arm's OWN rung-2 rule (learn + decay), with lr and decay fixed by its tuned config. step() as A5Rule."""
    def __init__(self, arm, lr, decay):
        self.arm, self.lr_fixed, self.decay_fixed = arm, lr, decay
    def reset(self):
        self.arm.reset()
    def step(self, obs, dt):
        out = self.arm.step(obs, dt)
        return out if isinstance(out, dict) else {"act": out[0], "conf": out[1]}
    def learn(self, reward, lr_unused, conf):
        self.arm.learn(reward, self.lr_fixed, conf)
    def decay(self, d_unused):
        self.arm.decay(self.decay_fixed)

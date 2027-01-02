// arms.js (AMENDMENT-v2.4 item 3): JS ports of arms.py (A1 MLP, A2 fixed-tau RNN) and rules.py (A5Rule, A4Rule, MapArm) for
// the real-body runner. Parity with the Python versions is tested under node (test_arms_parity.py + arms_trace.js), <= 1e-12.
// Same interface as cfc.js: step(obs, dt) -> {act, conf}; learn(reward, lr, conf); decay(d); reset(). Wout is the only learned matrix.
const sig = z => 1 / (1 + Math.exp(-z)), tanh = Math.tanh
const matvec = (W, x) => W.map(r => { let s = 0; for (let j = 0; j < x.length; j++) s += r[j] * x[j]; return s })
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s }
const clip01 = x => Math.max(0, Math.min(1, x))
// rung-2a hebbian_dW (sign credit) as cfc.js learn(): dW_ij = post_i pre_j * sign(reward * active * conf)
function hebbSign(W, pre, post, reward, lr, conf, active = 1.0) {
  const eps = 1e-6, gain = reward * clip01(active) * clip01(conf), scale = gain / Math.max(Math.abs(gain), eps)
  for (let i = 0; i < W.length; i++) for (let j = 0; j < W[0].length; j++) W[i][j] += lr * (post[i] * pre[j]) * scale
}
class MLPArm {
  constructor(w) { this.Wx = w.Wx; this.Wout = w.Wout.map(r => r.slice()); this.wconf = w.wconf; this.hid = this.Wx.length; this.reset() }
  reset() { this.h = new Array(this.hid).fill(0) }
  step(obs, dt) {
    this.h = matvec(this.Wx, obs).map(tanh); const act = matvec(this.Wout, this.h).map(tanh)
    this.pre = this.h.slice(); this.post = act.slice(); return { act, conf: sig(dot(this.wconf, this.h)) }
  }
  learn(reward, lr, conf) { hebbSign(this.Wout, this.pre, this.post, reward, lr, conf) }
  decay(d) { for (const r of this.Wout) for (let j = 0; j < r.length; j++) r[j] *= (1 - d) }
}
class RNNArm extends MLPArm {
  constructor(w) { super(w); this.Wh = w.Wh }
  step(obs, dt) {
    const a = 0.5 * dt, wx = matvec(this.Wx, obs), wh = matvec(this.Wh, this.h)
    const cand = wx.map((v, i) => tanh(v + wh[i])); this.h = this.h.map((h, i) => (1 - a) * h + a * cand[i])
    const act = matvec(this.Wout, this.h).map(tanh); this.pre = this.h.slice(); this.post = act.slice()
    return { act, conf: sig(dot(this.wconf, this.h)) }
  }
}
class A5Rule {
  constructor(arm, lr, beta, lam, oja) { this.arm = arm; this.lr = lr; this.beta = beta; this.lam = lam; this.oja = oja; this.rbar = 0
    this.e = arm.Wout.map(r => r.map(() => 0)) }
  get Wout() { return this.arm.Wout }
  reset() { this.arm.reset() }
  step(obs, dt) { return this.arm.step(obs, dt) }
  learn(reward) {
    const pre = this.arm.pre, post = this.arm.post, W = this.arm.Wout, adv = reward - this.rbar
    this.rbar = (1 - this.beta) * this.rbar + this.beta * reward
    for (let i = 0; i < W.length; i++) for (let j = 0; j < W[0].length; j++) {
      this.e[i][j] = this.lam * this.e[i][j] + post[i] * pre[j]
      W[i][j] += this.lr * adv * this.e[i][j] - this.lr * this.oja * (post[i] ** 2) * W[i][j]
    }
  }
  decay() {}
}
class A4Rule {
  constructor(arm, lr, decay) { this.arm = arm; this.lr = lr; this.dec = decay }
  get Wout() { return this.arm.Wout }
  reset() { this.arm.reset() }
  step(obs, dt) { return this.arm.step(obs, dt) }
  learn(reward, _lr, conf) { this.arm.learn(reward, this.lr, conf) }
  decay() { this.arm.decay(this.dec) }
}
class MapArm {
  constructor(liquid) { this.liq = liquid; this.Wout = [[1, 0], [0, 1]] }
  reset() { this.liq.reset() }
  step(obs, dt) {
    const r = this.liq.step(obs, dt), a = [r.act[0], r.act[1]]
    const m = [this.Wout[0][0] * a[0] + this.Wout[0][1] * a[1], this.Wout[1][0] * a[0] + this.Wout[1][1] * a[1]]
    this.pre = a; this.post = m; return { act: [m[0], m[1], ...r.act.slice(2)], conf: r.conf }
  }
  learn() { throw new Error('MapArm learns only through A5Rule') }
  decay() {}
}
module.exports = { MLPArm, RNNArm, A5Rule, A4Rule, MapArm }

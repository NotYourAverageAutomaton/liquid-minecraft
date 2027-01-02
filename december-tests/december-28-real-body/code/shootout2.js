// shootout2.js (AMENDMENT-v2.4): GATE ON on a body. rung2.js modeC's loop (random targets within 7 blocks of the start,
// reach < 1.2 = a reach tick with no update, reward = distance before acting - after one tick (the 11-05 fix), learn + decay every
// tick that is not a reach tick (as rung2.js modeC: the header said 'every other tick', which was wrong), a stuck body (forward held,
// < 0.005 moved, 100 ticks) gets a new target AFTER the reward), with the shootout's arms.
// v1.3: every 500 ticks a report-only {ev:'rot', k, rot} = rung2.js's rotEst(Wout, Wout at start), so the LEARNING BRIDGE can be read
// against November's rot curve. It changes nothing a run does.
// Usage: node shootout2.js <arm A4|A5|A1on|A2on|A3> <kind learn|frozen|clean> <seed 1-30> [--ticks 60000] [--mock]
//   --mock = a stand-in body with the sim's physics (sim.py), for testing this file without Minecraft. Output: JSON lines (counts only).
// The arms' settings come ONLY from TUNED-SETTINGS.json (frozen 12-20). theta = 60 deg for learn/frozen, 0 for clean.
const fs = require('fs'), path = require('path'), crypto = require('crypto')
const HERE = __dirname
const { CfC } = require(path.join(HERE, 'cfc.js')); const A = require(path.join(HERE, 'arms.js'))
const W = JSON.parse(fs.readFileSync(path.join(HERE, 'walkcfc_weights.json'))), AW = JSON.parse(fs.readFileSync(path.join(HERE, 'arms_weights.json')))
// --tuned <file>: the settings file (default the FROZEN TUNED-SETTINGS.json). Only the LEARNING BRIDGE uses another one
// (bridge-nov2b.json: A4 at November's lr 0.05 / decay 3e-6); the start record names the file and its md5, so a run says which it used.
const TUNED_FILE = process.argv.includes('--tuned') ? process.argv[process.argv.indexOf('--tuned') + 1] : path.join(HERE, 'TUNED-SETTINGS.json')
const TUNED = JSON.parse(fs.readFileSync(TUNED_FILE))
const out = o => console.log(JSON.stringify(o)), md5 = f => crypto.createHash('md5').update(fs.readFileSync(path.join(HERE, f))).digest('hex')

function makeCtrl(arm, kind) {
  const net = arm === 'A1on' ? new A.MLPArm(AW.A1_mlp) : arm === 'A2on' ? new A.RNNArm(AW.A2_rnn) : new CfC(W)
  if (kind !== 'learn') return arm === 'A3' ? new A.MapArm(net) : net          // frozen / clean: the arm's network, no rule
  const c = TUNED[arm].cfg
  if (arm === 'A4') return new A.A4Rule(net, c.lr, c.decay)
  const base = arm === 'A3' ? new A.MapArm(net) : net
  return new A.A5Rule(base, c.lr, c.beta, c.lam, c.oja)
}
// rung2.js line 110, copied (rung2.js is frozen November code, not a module, so it cannot be required); test_shootout2 checks parity
// against the function text read from rung2.js itself.
function rotEst(Wc, Wi) { let a = 0, b = 0; for (let j = 0; j < Wc[0].length; j++) { a += Wc[0][j] * Wi[0][j] + Wc[1][j] * Wi[1][j]; b += Wc[1][j] * Wi[0][j] - Wc[0][j] * Wi[1][j] } return Math.atan2(b, a) }
// the LCG of rung2.js (JS doubles), seeded per test seed: fresh base 20261220 (rung 2b used 20261105)
function lcg(seed) { let s = 20261220 + 1000 * seed; return () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648 } }

// A stand-in body with sim.py's physics (FRICTION 0.546, walk 4.317 b/s, yaw snap, forward when |f| > 0.05).
class MockBody {
  constructor() { this.p = { x: 0.5, z: 0.5 }; this.v = { x: 0, z: 0 }; this.F = 0.546; this.A = (4.317 / 20) * (1 - 0.546) / 0.546; this.fwd = null }
  position() { return { x: this.p.x, z: this.p.z } }
  velocity() { return { x: this.v.x, z: this.v.z } }
  act(fx, fz) { this.fwd = Math.hypot(fx, fz) > 0.05 ? [fx / Math.hypot(fx, fz), fz / Math.hypot(fx, fz)] : null }
  clear() { this.fwd = null }
  async tick() {
    if (this.fwd) { this.v.x = this.F * (this.v.x + this.A * this.fwd[0]); this.v.z = this.F * (this.v.z + this.A * this.fwd[1]) }
    else { this.v.x *= this.F; this.v.z *= this.F }
    this.p.x += this.v.x; this.p.z += this.v.z; return 1                        // ticks advanced
  }
}

// The REAL body (rung2.js / rung3.js patterns): mineflayer bot on a LOCAL sandbox server, rcon tp to the start, controls through
// adapter.js actuate() (yaw snap + forward when |f| > 0.05, sprint never, as rung 3), tick = waitForTicks(1) with the physicsTick gap.
// Per body: BODY_PORT, RCON_PORT, BODY_NAME from the environment; RCON_PASSWORD from the environment (rung 3 / never in code;
// fail closed if missing). The server is bound to 127.0.0.1 and nothing here writes outside stdout.
class MineflayerBody {
  async init() {
    const mineflayer = require('mineflayer'), { Rcon } = require('rcon-client'); this.ad = require(path.join(HERE, 'adapter.js'))
    const pw = process.env.RCON_PASSWORD; if (!pw) { console.error('STOP: RCON_PASSWORD not set'); process.exit(2) }
    const port = Number(process.env.BODY_PORT || 25565), rport = Number(process.env.RCON_PORT || 25575), name = process.env.BODY_NAME || 'sbot'
    this.bot = mineflayer.createBot({ host: '127.0.0.1', port, username: name, auth: 'offline' }); this.phys = 0
    this.bot.on('physicsTick', () => { this.phys++ })
    const die = rec => { try { this.ad.clearControls(this.bot) } catch (_) {} ; console.log(JSON.stringify(rec)); setTimeout(() => process.exit(4), 300) }
    this.bot.on('error', e => die({ ev: 'ERR', msg: e.message })); this.bot.on('kicked', r => die({ ev: 'KICK', r: String(r) }))
    await new Promise(res => this.bot.once('spawn', res))
    this.rcon = await Rcon.connect({ host: '127.0.0.1', port: rport, password: pw })
    await this.bot.waitForTicks(10); await this.rcon.send(`tp ${name} 0.5 ~ 0.5`); await this.bot.waitForTicks(20); this.last = this.phys
  }
  position() { const p = this.bot.entity.position; return { x: p.x, z: p.z } }
  velocity() { const v = this.bot.entity.velocity; return { x: v.x, z: v.z } }
  act(fx, fz) { this.ad.actuate(this.bot, fx, fz, { thr: 0.05, sprintThr: 2 }) }
  clear() { this.ad.clearControls(this.bot) }
  async tick() { await this.bot.waitForTicks(1); const g = this.phys - this.last; this.last = this.phys; return g }
  async close() { this.clear(); await this.rcon.end() }
}

async function run(body, arm, kind, seed, K) {
  const ctrl = makeCtrl(arm, kind); ctrl.reset(); const rand = lcg(seed)
  const theta = kind === 'clean' ? 0 : 60 * Math.PI / 180, c = Math.cos(theta), sn = Math.sin(theta)
  const sp = body.position(), rnd = () => ({ x: sp.x + (rand() * 2 - 1) * 7, z: sp.z + (rand() * 2 - 1) * 7 })
  let tgt = rnd(), stuck = 0, win = { rew: [], moved: 0 }, lastK = 0, mono = true, gaps1 = 0, gapsN = 0
  const learn = kind === 'learn'
  const W0 = ctrl.Wout.map(r => r.slice()), rotOut = k => { if (k % 500 === 0) out({ ev: 'rot', k, rot: +rotEst(ctrl.Wout, W0).toFixed(4) }) }
  out({ ev: 'start', arm, kind, seed, ticks: K, theta_deg: kind === 'clean' ? 0 : 60, tuned: learn ? TUNED[arm].cfg : null,
        tuned_file: path.basename(TUNED_FILE),
        md5: { shootout2: md5('shootout2.js'), arms: md5('arms.js'), cfc: md5('cfc.js'), tuned: crypto.createHash('md5').update(fs.readFileSync(TUNED_FILE)).digest('hex') } })
  const closeWin = k => {
    const n = win.rew.length, m = n ? win.rew.reduce((a, b) => a + b, 0) / n : 0, v = n ? win.rew.reduce((a, b) => a + (b - m) ** 2, 0) / n : 0
    out({ ev: 'w', k, var: v, moved: +win.moved.toFixed(3), pipe_broken: v === 0 && win.moved >= 0.5 && learn, stall: win.moved < 0.5 }); win = { rew: [], moved: 0 }
  }
  for (let k = 1; k <= K; k++) {
    if (k <= lastK) mono = false; lastK = k
    const p = body.position(), dist = Math.hypot(tgt.x - p.x, tgt.z - p.z)
    if (dist < 1.2) {
      out({ ev: 'reach', k }); tgt = rnd(); body.clear(); const g = await body.tick(); g === 1 ? gaps1++ : gapsN++
      const q = body.position(); win.moved += Math.hypot(q.x - p.x, q.z - p.z); rotOut(k); if (k % 1000 === 0) closeWin(k); continue
    }
    const v = body.velocity(); let dx = tgt.x - p.x, dz = tgt.z - p.z
    if (dist > 5) { dx = dx * 5 / dist; dz = dz * 5 / dist }
    const r = ctrl.step([dx / 5, dz / 5, v.x / 5, v.z / 5, 0, 0], W.arch.dt)
    let fx = r.act[0], fz = r.act[1]; [fx, fz] = [c * fx - sn * fz, sn * fx + c * fz]
    if (!Number.isFinite(fx) || !Number.isFinite(fz)) { out({ ev: 'ALERT', reason: 'NAN', k }); return 3 }
    body.act(fx, fz); const g = await body.tick(); g === 1 ? gaps1++ : gapsN++
    const q = body.position(), mv = Math.hypot(q.x - p.x, q.z - p.z); win.moved += mv
    const reward = dist - Math.hypot(tgt.x - q.x, tgt.z - q.z)
    if (learn) { ctrl.learn(reward, 0, r.conf); ctrl.decay(0) }
    win.rew.push(reward)
    stuck = (Math.hypot(fx, fz) > 0.05 && mv < 0.005) ? stuck + 1 : 0
    if (stuck >= 100) { out({ ev: 'stuck', k }); tgt = rnd(); stuck = 0 }
    rotOut(k)
    if (k % 1000 === 0) closeWin(k)
  }
  body.clear(); out({ ev: 'done', ticks_monotonic: mono, gap1: gaps1, gapN: gapsN }); return 0
}

if (require.main === module) {
  const [arm, kind, seedS] = process.argv.slice(2), K = process.argv.includes('--ticks') ? Number(process.argv[process.argv.indexOf('--ticks') + 1]) : 60000
  if (!['A4', 'A5', 'A1on', 'A2on', 'A3'].includes(arm) || !['learn', 'frozen', 'clean'].includes(kind) || !(Number(seedS) >= 1)) {
    console.error('usage: node shootout2.js <A4|A5|A1on|A2on|A3> <learn|frozen|clean> <seed> [--ticks N] [--mock]'); process.exit(2) }
  if (process.argv.includes('--mock')) run(new MockBody(), arm, kind, Number(seedS), K).then(c => process.exit(c))
  else { const b = new MineflayerBody(); b.init().then(() => run(b, arm, kind, Number(seedS), K)).then(async c => { await b.close(); setTimeout(() => process.exit(c), 500) }) }
}
module.exports = { run, MockBody, MineflayerBody, makeCtrl, lcg, rotEst }

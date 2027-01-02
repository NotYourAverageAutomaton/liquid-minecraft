"""test_rules.py: the v2.2 rules do what the amendment says. Baseline: under a constant reward the advantage -> 0, so updates vanish.
Trace: lam 0 = only this tick's post x pre. Oja: with a steady positive advantage the readout norm stays BOUNDED with oja > 0 and GROWS
with oja = 0. A3: only the 2x2 map learns, the liquid unit's weights never move. Each rule runs inside the continuous loop with canary > 0."""
import copy, math, os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import cfc as C, sim as S, rules as R
FAILS = []; N = [0]
def check(name, ok, detail=""):
    N[0] += 1; print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok: FAILS.append(name)
w = S.weights(); obs = [0.3, -0.2, 0.01, 0.02, 0, 0]
def norm(W): return math.sqrt(sum(x * x for r in W for x in r))
a = R.A5Rule(C.CfC(w), lr=0.05, beta=0.2, lam=0.0, oja=0.0); deltas = []
for t in range(200):
    a.step(obs, 0.1); W0 = copy.deepcopy(a.arm.Wout); a.learn(1.0, None, 1.0); deltas.append(norm([[x - y for x, y in zip(r, q)] for r, q in zip(a.arm.Wout, W0)]))
check("baseline: under a constant reward the updates vanish (last << first)", deltas[-1] < 1e-6 * max(deltas[0], 1e-12) + 1e-9 or deltas[-1] < deltas[0] * 1e-3, f"{deltas[0]:.3g} -> {deltas[-1]:.3g}")
b = R.A5Rule(C.CfC(w), lr=0.05, beta=0.01, lam=0.0, oja=0.0); b.step(obs, 0.1); b.learn(0.5, None, 1.0)
check("trace with lam 0 = this tick's post x pre exactly", all(abs(b.e[i][j] - b.arm.post[i] * b.arm.pre[j]) < 1e-15 for i in range(len(b.e)) for j in range(len(b.e[0]))))
def grow(oja):
    x = R.A5Rule(C.CfC(w), lr=0.2, beta=1e-6, lam=0.5, oja=oja)
    for t in range(3000):
        x.step(obs, 0.1); x.learn(1.0, None, 1.0)
    return norm(x.arm.Wout)
n0, n1 = grow(0.0), grow(1.0)
print(f"(readout norm after 3000 steady positive updates: oja 0 -> {n0:.2f}, oja 1 -> {n1:.2f}; start {norm(w['Wout']):.2f})")
check("Oja bounds the readout: oja 1 stays far below oja 0 under the same steady reward", n1 < n0 / 2, f"{n1:.2f} vs {n0:.2f}")
liq = C.CfC(w); m = R.MapArm(liq); A3 = R.A5Rule(m, lr=0.05, beta=0.01, lam=0.5, oja=0.1); before = copy.deepcopy(liq.Wout)
res = S.run_continuous(A3, seed=1001, K_ticks=2000, theta_deg=60, learn=True)
check("A3: the 2x2 map moved off identity", m.Wout != [[1.0, 0.0], [0.0, 1.0]], str(m.Wout))
check("A3: the liquid unit's own weights never moved", liq.Wout == before)
for name, ctrl in (("A5 on CfC", R.A5Rule(C.CfC(w), 0.02, 0.01, 0.5, 0.1)), ("A4 on CfC", R.A4Rule(C.CfC(w), 0.05, 0.0)), ("A3", A3)):
    rr = S.run_continuous(ctrl, seed=1002, K_ticks=2000, theta_deg=60, learn=True)
    check(f"{name} runs in the continuous loop with canary > 0 and monotonic ticks", all(v > 0 for v in rr["canary"]) and rr["ticks_monotonic"], str(rr["canary"]))
print(f"test_rules: {N[0] - len(FAILS)} passed, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)

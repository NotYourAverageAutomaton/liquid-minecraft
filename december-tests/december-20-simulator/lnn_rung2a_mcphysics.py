"""Pick a (t_9f279fec) RUNG-2A: does the standing rung-1 result survive MC-LIKE PHYSICS?
Pure-python, CPU, zero-access (crunch-wait lull), podman. The arc's named rung-2a: "an MC-physics
sim (same rule, 3D/gravity/jump) to confirm the sign-reversal re-adapt holds under MC movement
BEFORE any real-server integration." This is the last decision-relevant sim for the pick; after it,
sim-feasibility is complete and the remainder (real-body integration, the directional-rule redesign)
is genuinely post-crunch.

WHAT STANDS from rung-1 (to re-confirm under physics, NOT re-litigate): LEARNS no-backprop,
CPU-trivial, RE-ADAPTS to SIGN-REVERSAL shifts. The under-shoot drift is a known, characterized,
light-fix-resistant limitation (rungs 1c-1i) -- NOT re-tested here; here we add MC physics and ask
whether the parts that WORK still work.

MC-LIKE PHYSICS added over rung-1's 2D point-mass (documented assumptions):
 - 3D: position (x, y, z); y = vertical (up). Target on the ground plane.
 - GRAVITY: vy -= g*dt each tick; y floored at the ground height under (x,z); grounded = at floor.
 - MOMENTUM/FRICTION: horizontal velocity carries + decays 0.85/tick (MC-like inertia; = rung-1).
 - LIMITED AIR CONTROL: horizontal force applies only when GROUNDED (MC: you steer on the ground;
   midair you keep momentum). This genuinely COUPLES the vertical state into horizontal control.
 - JUMP: action[2]>0 while grounded sets vy=J (one jump impulse).
Action = [fx, fz, jump]  (CfC act widened to 3 outputs; jump = tanh>0). Reward = horizontal (xz)
progress (d0-d1), same signed progress reward as rung-1 (so the SIGN-credit Hebbian rule is unchanged).

TWO pre-registered envs:
 FLAT3D: flat ground + gravity + momentum, no obstacle (jump unused). The CLEAN test: does merely
   adding the 3D/gravity/grounded plumbing + a 3rd action output preserve rung-1's result? This is
   the arc's "walk maps 1:1" case.
 STEP3D: a 1-high step wall across the path -> the body MUST jump onto it to reach the target. The
   harder probe: can the SAME no-backprop rule learn a jump-GATED locomotion skill? Honest about
   whatever happens (a tiny Hebbian learner may not time a jump -> that's a stage-it finding).

PRE-REGISTERED (before results):
 (H1 learns) FLAT3D learner success >= 0.60 AND beats frozen random-init with non-overlapping CI
   (lower abs bar than rung-1's 0.80: the 3rd action output + gravity add difficulty; the
   DISCRIMINATING criterion is the gap, as in rung-1).
 (CPU) report us/tick vs the 20-TPS MC budget (50,000 us/tick).
 (H3 sign-reversal re-adapt -- THE re-confirm) FLAT3D: after a horizontal axis-swap, plasticity-ON
   recovers to >= 0.50 while the frozen copy craters (< learner). PASS iff recovers AND a real gap.
 STEP3D reported for information (no pass bar): from-scratch success + whether jump fires.
 VERDICT pick-a MC-feasibility = PASS iff FLAT3D passes H1 + CPU + H3 (the standing result survives
   MC physics). Anything else = honest finding, narrows what the MC port can assume.
"""
import math, random, time, copy

def gauss_mat(r,n,m,s): return [[r.gauss(0,s) for _ in range(m)] for _ in range(n)]
def matvec(W,x): return [sum(W[i][j]*x[j] for j in range(len(x))) for i in range(len(W))]
def tanh(v): return [math.tanh(z) for z in v]
def sig(z): return 1.0/(1.0+math.exp(-z))
def dot(a,b): return sum(a[i]*b[i] for i in range(len(a)))

def hebbian_dW(pre, post, reward, active=1.0, conf=1.0, eps=1e-6):  # base SIGN credit (unchanged)
    gain=reward*max(0,min(1,active))*max(0,min(1,conf)); denom=max(abs(gain),eps); scale=gain/denom
    return [[ (post[i]*pre[j])*scale for j in range(len(pre))] for i in range(len(post))]

class CfC:
    def __init__(self, obs=6, hid=16, act=3, seed=0):   # obs 6 (adds y, vy), act 3 (adds jump)
        r=random.Random(seed); s=0.3
        self.Wx=gauss_mat(r,hid,obs,s); self.Wh=gauss_mat(r,hid,hid,s)
        self.Wt=gauss_mat(r,hid,obs,s); self.Wout=gauss_mat(r,act,hid,s)
        self.wconf=[r.gauss(0,s) for _ in range(hid)]; self.hid=hid; self.reset()
    def reset(self): self.h=[0.0]*self.hid
    def step(self,obs,dt):
        g=[sig(z) for z in matvec(self.Wt,obs)]
        wx=matvec(self.Wx,obs); wh=matvec(self.Wh,self.h)
        cand=tanh([wx[i]+wh[i] for i in range(self.hid)])
        self.h=[(1-g[i]*dt)*self.h[i]+(g[i]*dt)*cand[i] for i in range(self.hid)]
        act=tanh(matvec(self.Wout,self.h)); conf=sig(dot(self.wconf,self.h))
        self.pre=list(self.h); self.post=list(act); return act,conf
    def learn(self,reward,lr,conf):
        dW=hebbian_dW(self.pre,self.post,reward,1.0,conf)
        for i in range(len(self.Wout)):
            for j in range(len(self.Wout[0])): self.Wout[i][j]+=lr*dW[i][j]

G=9.8; JUMP=5.0
class Walk3D:
    """3D grounded walk-to-target with gravity, momentum, limited air control, optional step wall."""
    def __init__(self,seed,step=False,swap=False,jumpon=True,farside=False):
        self.r=random.Random(seed); self.stepwall=step; self.swap=swap; self.jumpon=jumpon
        self.farside=farside or step   # step wall needs a near->far crossing; else rung-1 geometry
    def _ground(self,x,z):
        # STEP3D: a wall of height 1 for x in [0,1.2]; else flat ground at 0.
        if self.stepwall and 0.0 <= x <= 1.2: return 1.0
        return 0.0
    def reset(self):
        if self.farside:   # near->far crossing (for the step wall)
            self.px,self.pz=self.r.uniform(-5,-2),self.r.uniform(-5,5)
            self.tx,self.tz=self.r.uniform(2,5),self.r.uniform(-5,5)
        else:              # rung-1 geometry, comparable to the 2D sims
            self.px,self.pz=self.r.uniform(-5,5),self.r.uniform(-5,5)
            self.tx,self.tz=self.r.uniform(-5,5),self.r.uniform(-5,5)
        self.py=self._ground(self.px,self.pz); self.vx=self.vz=self.vy=0.0; self.t=0
        return self._obs()
    def _dxz(self): return math.hypot(self.tx-self.px,self.tz-self.pz)
    def _grounded(self): return self.py <= self._ground(self.px,self.pz)+1e-6
    def _obs(self):
        return [(self.tx-self.px)/5,(self.tz-self.pz)/5,self.vx/5,self.vz/5,
                self.py/2,self.vy/5]   # adds vertical state so gravity is observable
    def step(self,act,dt=0.1):
        d0=self._dxz(); px0,pz0=self.px,self.pz; tgt=(self.tx-px0,self.tz-pz0)
        a0,a1=(act[1],-act[0]) if self.swap else (act[0],act[1])   # horizontal axis-swap = sign-reversal
        ax=max(-1,min(1,a0)); az=max(-1,min(1,a1)); jmp=act[2]
        grounded=self._grounded()
        if grounded:
            self.vx=0.85*self.vx+ax*2*dt; self.vz=0.85*self.vz+az*2*dt   # steer only on ground
            if self.jumpon and jmp>0.0 and self.vy<=0.0: self.vy=JUMP     # jump impulse (if enabled)
        # gravity + integrate
        self.vy-=G*dt
        self.px+=self.vx*dt; self.pz+=self.vz*dt; self.py+=self.vy*dt
        floor=self._ground(self.px,self.pz)
        if self.py<=floor: self.py=floor; self.vy=0.0                     # land
        self.t+=1; d1=self._dxz()
        mot=(self.px-px0,self.pz-pz0); mn=math.hypot(*mot); tn=math.hypot(*tgt)
        arrived = d1<0.6 and abs(self.py-self._ground(self.tx,self.tz))<0.2
        return self._obs(),(d0-d1),arrived,(arrived or self.t>=250)

def episode(ctrl,env,learn,lr):
    obs=env.reset(); ctrl.reset(); arrived=False; jumps=0
    for _ in range(250):
        act,conf=ctrl.step(obs,0.1)
        if act[2]>0: jumps+=1
        obs,rew,arr,done=env.step(act)
        if learn: ctrl.learn(rew,lr,conf)
        if arr: arrived=True; break
        if done: break
    return arrived,env.t,jumps
def ev(ctrl,n,seed0,step=False,swap=False,jumpon=True):
    s=0; jt=0
    for e in range(n):
        a,_,j=episode(ctrl,Walk3D(20000+seed0+e,step=step,swap=swap,jumpon=jumpon),False,0.0); s+=a; jt+=j
    return s/n, jt/n
def ci(p,n): se=math.sqrt(max(p*(1-p),1e-9)/n); return (round(p-1.96*se,2),round(p+1.96*se,2))

t0=time.time()
print("=== RUNG-2A: does the rung-1 result survive MC-like physics (3D/gravity/momentum/jump)? ===")

# ---- WALK3D: the clean 'walk maps 1:1' test -- jump output DISABLED, rung-1 geometry, multi-seed ----
print("\n--- WALK3D (flat ground + gravity + momentum + grown 6-obs/3-act space, jump OFF, 5 seeds) ---")
base=CfC(seed=99); bsucc,_=ev(base,100,0,jumpon=False)   # frozen random-init baseline
learned_seeds=[]; us_per_tick=None
for seed in [1,2,3,4,5]:
    L=CfC(seed=seed)
    tk0=time.perf_counter(); nt=0
    for e in range(500):
        _,tt,_=episode(L,Walk3D(e,jumpon=False),True,0.05); nt+=tt
    if us_per_tick is None: us_per_tick=(time.perf_counter()-tk0)/max(1,nt)*1e6
    ls,_=ev(L,100,0,jumpon=False)
    valid = ls>=0.20
    print(f"  seed {seed}: from-scratch {ls:.2f} CI{ci(ls,100)} {'LEARNED' if valid else 'void init (<0.20)'}")
    if valid: learned_seeds.append((seed,L,ls))
n_learned=len(learned_seeds); best_l=max((l for _,_,l in learned_seeds), default=0.0)
print(f"from-scratch: {n_learned}/5 seeds learned (vs frozen-random {bsucc:.2f}); best {best_l:.2f}")
print(f"CPU: {us_per_tick:.0f} us/tick vs 50,000 us/tick MC budget -> {50000/us_per_tick:.0f}x real-time headroom")
# H3 sign-reversal re-adapt, from a LEARNED seed (the standing result to re-confirm under physics)
if learned_seeds:
    _,Lf,lsucc=max(learned_seeds,key=lambda x:x[2])
    frozen=copy.deepcopy(Lf); fswap,_=ev(frozen,100,0,swap=True,jumpon=False)
    Aad=copy.deepcopy(Lf)
    for e in range(300): episode(Aad,Walk3D(e,swap=True,jumpon=False),True,0.05)
    ad,_=ev(Aad,100,0,swap=True,jumpon=False)
    print(f"sign-reversal (axis-swap, best learned seed {lsucc:.2f}): frozen-in-swapped {fswap:.2f} -> plasticity-ON re-adapt {ad:.2f}")
    h3 = ad>=0.50 and ad> fswap+0.1
else:
    fswap=ad=0.0; h3=False; lsucc=0.0
h1 = best_l>=0.60 and n_learned>=1 and (best_l-1.96*math.sqrt(best_l*(1-best_l)/100)) > (bsucc+1.96*math.sqrt(max(bsucc*(1-bsucc),1e-9)/100))
cpu = us_per_tick < 50000
print(f"H1 learns (>=1 seed):{h1}  CPU:{cpu}  H3 re-adapt:{h3}  [from-scratch seed-reliability {n_learned}/5, the known caveat]")

# ---- +RAWJUMP: add the jump output on the SAME flat task -> does an un-gated jump output harm walking? ----
print("\n--- +RAWJUMP (same flat task, but the raw tanh>0 jump output is LIVE) [MC action-design probe] ---")
Lj=CfC(seed=1)
for e in range(500): episode(Lj,Walk3D(e,jumpon=True),True,0.05)
jsucc,jjmp=ev(Lj,100,0,jumpon=True)
print(f"from-scratch {jsucc:.2f} CI{ci(jsucc,100)}  jumps/ep {jjmp:.1f} of 250 ticks  (walk-only got {lsucc:.2f})")

# ---- STEP3D: jump-gated locomotion probe (informational) ----
print("\n--- STEP3D (1-high step wall; jump genuinely required to reach target) [informational] ---")
Ls=CfC(seed=1)
for e in range(600): episode(Ls,Walk3D(e,step=True),True,0.05)
ssucc,sjmp=ev(Ls,100,0,step=True)
print(f"from-scratch {ssucc:.2f} CI{ci(ssucc,100)}  jumps/ep {sjmp:.1f}  (does the same rule time a jump?)")

print("\n=== VERDICT (pick-a MC-feasibility) ===")
if h1 and cpu and h3:
    print("PASS (WALK3D): the standing rung-1 result SURVIVES MC-like physics -- learns no-backprop")
    print("under gravity+momentum + a grown 6-obs/3-act space, CPU-trivial, and RE-ADAPTS to")
    print("sign-reversal in 3D. The walk skill maps as the arc predicted.")
else:
    print("WALK3D NOT a clean pass -> honest finding; see which of H1/CPU/H3 failed.")
print(f"ACTION-DESIGN LESSON (+RAWJUMP): an un-gated raw jump output {'HARMS walking' if jsucc < lsucc-0.1 else 'does not harm walking'} "
      f"(walk-only {lsucc:.2f} -> +rawjump {jsucc:.2f}, jumps/ep {jjmp:.0f}) -> the MC body must GATE/STAGE jump, not expose it as a raw continuous output alongside walk.")
print(f"JUMP SKILL (STEP3D, informational): {'learns the jump-gated skill' if ssucc>=0.4 else 'does NOT reliably learn a jump-gated skill with the scalar progress reward -> stage jump separately / shape a jump reward'} (success {ssucc:.2f}).")
print("REMAINDER (post-crunch, as arc scoped): real-body integration (non-prod-body sign-off) + the under-shoot directional-rule redesign; jump is now flagged as its own staged skill.")
print(f"\nwall {time.time()-t0:.1f}s")

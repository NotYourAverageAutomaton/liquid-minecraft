"""course.py: Python port of rung3.js makeCourse + limitTicks, reproducing JavaScript's DOUBLE arithmetic exactly (the LCG
runs in floats: s * 1103515245 overflows 2^53 in JS, so Python must use floats and fmod too, not exact ints). Parity with node is tested."""
import math
N_WP, REACH, WALK, STALL_TICKS, CARROT = 8, 1.2, 4.3, 40, 5

def make_course(seed, course, start=(0.5, 0.0, 0.5)):
    c = 99 if course == "straight" else int(course)
    s = math.fmod(float(seed) * 1000 + c * 7919 + 17, 2147483648.0)
    def r():
        nonlocal s
        s = math.fmod(s * 1103515245.0 + 12345.0, 2147483648.0); return s / 2147483648.0
    head = r() * 2 * math.pi; x, z = start[0], start[2]; wps = []
    for i in range(N_WP):
        turn = None
        if i > 0:
            mag = 0.0 if course == "straight" else r() * 180
            sign = -1 if r() < 0.5 else 1
            turn = mag; head += sign * mag * math.pi / 180
        ln = 4 + r() * 8
        x += ln * math.cos(head); z += ln * math.sin(head)
        wps.append({"i": i, "x": x, "y": start[1], "z": z, "len": ln, "turn": turn})
    return wps

def limit_ticks(ln):
    return max(60, math.ceil(3 * ln / WALK * 20))

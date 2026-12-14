"""Host-side tracking compensation, added to the position goal (joint degrees) before it is sent.

Each servo's position loop turns a goal offset into PWM roughly as  PWM% = 0.113 * (P/128) * ticks,
so a compensation value given in % PWM becomes a goal offset of
    ticks = pct / (0.113 * p_gain / 128),   deg = ticks * 360/4096
using that joint's p_gain from config.yaml. Everything here is in joint degrees, so the per-joint
sign in Arm.deg_to_ticks() handles direction (and the shoulder pair shares one goal).

Terms (each has its own enable flag):
    ff_fric = friction * tanh(v_cmd / v0)         Coulomb friction feedforward
    ff_vel  = kv * v_cmd                          velocity feedforward
    I      += ki * err * dt, frozen while |err| < deadband, clamped to +-i_clamp
    offset  = ff_fric + ff_vel + I
ff_fric is multiplied by a per-joint gain passed to step() (fric_gain: the reversal fade times FRIC_SCALE;
1 when not given). find_reversals() / fade_at() compute that fade from a planned velocity profile.
"""
import bisect
import math

PWM_UNIT_PCT = 0.113                 # % PWM per PWM unit (885 = 100 %)
DEG_PER_TICK = 360.0 / 4096


def pct_to_ticks(pct, p_gain):
    """% PWM -> position-error ticks that produce it at this P gain."""
    return pct / (PWM_UNIT_PCT * p_gain / 128.0)


def pct_to_deg(pct, p_gain):
    return pct_to_ticks(pct, p_gain) * DEG_PER_TICK


def find_reversals(ts, v, rev_min, window):
    """Reversal times of one joint from its planned velocity samples v at increasing times ts.
    A reversal is a sign change of v (zero samples in between are skipped; the crossing is interpolated, or
    the middle of the zero run) with |v| > rev_min somewhere within `window` s before the crossing and
    somewhere within `window` s after it. Sign changes where the joint is essentially stationary are left out."""
    out, j = [], None                      # j: index of the last non-zero sample
    n = len(v)
    for i in range(n):
        if v[i] == 0.0:
            continue
        if j is not None and (v[i] > 0) != (v[j] > 0):
            if i == j + 1:
                tc = ts[j] + (ts[i] - ts[j]) * v[j] / (v[j] - v[i])
            else:
                tc = 0.5 * (ts[j + 1] + ts[i - 1])
            a0, a1 = bisect.bisect_left(ts, tc - window), bisect.bisect_left(ts, tc)       # [tc - w, tc)
            b0, b1 = bisect.bisect_right(ts, tc), bisect.bisect_right(ts, tc + window)     # (tc, tc + w]
            before = any(abs(v[k]) > rev_min for k in range(a0, a1))
            after = before and any(abs(v[k]) > rev_min for k in range(b0, b1))
            if after:
                out.append(tc)
        j = i
    return out


def fade_at(t, revs, window):
    """Fade factor at time t: 0 at each reversal time in revs (sorted), rising linearly to 1 at `window` s
    away; overlapping fades take the minimum (= the nearest reversal). 1 with no reversals."""
    if not revs:
        return 1.0
    k = bisect.bisect_left(revs, t)
    d = min(abs(t - revs[m]) for m in (k - 1, k) if 0 <= m < len(revs))
    return min(1.0, d / window)


class Compensator:
    def __init__(self, cfg, use_fric=False, use_vel=False, use_i=False, joints=None):
        self.use_fric, self.use_vel, self.use_i = bool(use_fric), bool(use_vel), bool(use_i)
        self.v0 = float(cfg["compensation"]["v0_dps"])
        if self.v0 <= 0:
            raise ValueError("compensation v0_dps must be > 0")
        self.names = list(joints or cfg["joints"].keys())
        self.par = {}
        for n in self.names:
            j = cfg["joints"][n]
            p = j["p_gain"]
            self.par[n] = {
                "fric_deg": pct_to_deg(float(j["friction_pct"]), p),                 # deg
                "kv_deg": pct_to_deg(float(j["kv_pct_per_dps"]), p),                 # deg per deg/s
                "ki": float(j["ki_per_s"]),                                          # 1/s
                "clamp_deg": float(j["i_clamp_ticks"]) * DEG_PER_TICK,
                "deadband_deg": float(j["i_deadband_ticks"]) * DEG_PER_TICK,
            }
        self.reset()

    @property
    def active(self):
        return self.use_fric or self.use_vel or self.use_i

    def reset(self):
        """Zero the integrators. Call at every torque_on."""
        self.I = {n: 0.0 for n in self.names}
        self.i_frozen = False        # True: no integration (park, lowering onto the table)
        self.i_scale = 1.0           # the integral term is applied times this (faded to 0 when parking)

    def step(self, cmd_deg, v_cmd_dps, meas_deg, dt, fric_gain=None):
        """cmd_deg, v_cmd_dps, meas_deg: {joint: value}; dt: s since the last step (passed in);
        fric_gain: {joint: factor} the friction term is multiplied by (None = 1).
        Returns ({joint: offset_deg}, {joint: {"ff_fric", "ff_vel", "i_term", "err_deg"}})."""
        offsets, terms = {}, {}
        for n in self.names:
            p = self.par[n]
            v = float(v_cmd_dps[n])
            err = float(cmd_deg[n]) - float(meas_deg[n])
            ff_fric = p["fric_deg"] * math.tanh(v / self.v0) if self.use_fric else 0.0
            if fric_gain is not None:
                ff_fric *= fric_gain[n]
            ff_vel = p["kv_deg"] * v if self.use_vel else 0.0
            if self.use_i and not self.i_frozen and dt > 0 and abs(err) >= p["deadband_deg"]:
                c = p["clamp_deg"]
                self.I[n] = min(max(self.I[n] + p["ki"] * err * dt, -c), c)
            i_term = self.I[n] * self.i_scale if self.use_i else 0.0
            offsets[n] = ff_fric + ff_vel + i_term
            terms[n] = {"ff_fric": ff_fric, "ff_vel": ff_vel, "i_term": i_term, "err_deg": err}
        return offsets, terms


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from robot.kinematics import load_config

    cfg = load_config()
    J = ["yaw", "shoulder", "elbow", "wrist"]
    z = {n: 0.0 for n in J}
    failed = 0

    def check(name, ok, detail=""):
        global failed
        print(f"  {'PASS' if ok else 'FAIL'}  {name} {detail}")
        failed += not ok

    # 1. % PWM -> ticks at P 850
    t = pct_to_ticks(1.0, 850)
    check("1 % PWM at P 850 = 1.33 ticks", abs(t - 1.33) < 0.005, f"({t:.4f})")

    # 2. friction term follows the sign of v_cmd
    c = Compensator(cfg, use_fric=True)
    for v in (+5.0, -5.0, +0.1, -0.1):
        _, tr = c.step(z, {n: v for n in J}, z, 0.016)
        ok = all(math.copysign(1, tr[n]["ff_fric"]) == math.copysign(1, v) and tr[n]["ff_fric"] != 0 for n in J)
        check(f"friction sign follows v_cmd = {v:+g}", ok,
              "(" + ", ".join(f"{n} {tr[n]['ff_fric']:+.3f}" for n in J) + " deg)")
    _, tr = c.step(z, z, z, 0.016)
    check("friction term is 0 at v_cmd = 0", all(tr[n]["ff_fric"] == 0 for n in J))

    # 3. integrator stops at its clamp (both signs)
    for e in (+2.0, -2.0):
        c = Compensator(cfg, use_i=True)
        for _ in range(2000):                                   # 32 s of a 2 deg error
            off, tr = c.step({n: e for n in J}, z, z, 0.016)
        clamp = {n: c.par[n]["clamp_deg"] for n in J}
        check(f"integrator stops at its clamp (err {e:+g} deg)",
              all(abs(tr[n]["i_term"] - math.copysign(clamp[n], e)) < 1e-12 for n in J),
              f"(I = {tr['yaw']['i_term']:+.4f}, clamp {clamp['yaw']:.4f} deg = 30 ticks)")

    # 4. deadband freezes the integrator
    c = Compensator(cfg, use_i=True)
    c.step({n: 0.5 for n in J}, z, z, 0.016)                    # wind up a little
    before = dict(c.I)
    small = 0.5 * DEG_PER_TICK                                  # half a tick, inside the 1-tick deadband
    for _ in range(500):
        c.step({n: small for n in J}, z, z, 0.016)
    check("deadband freezes the integrator", c.I == before, f"(I stayed {before['yaw']:.5f} deg)")

    # 5. flags off -> exactly zero offset; dt is used as passed (dt = 0 -> no integration)
    c = Compensator(cfg)
    off, _ = c.step({n: 3.0 for n in J}, {n: 9.0 for n in J}, z, 0.016)
    check("all flags off -> offsets exactly 0", all(off[n] == 0.0 for n in J))
    c = Compensator(cfg, use_i=True)
    c.step({n: 3.0 for n in J}, z, z, 0.0)
    check("dt = 0 -> integrator unchanged", all(c.I[n] == 0.0 for n in J))
    c.step({n: 3.0 for n in J}, z, z, 0.1)
    ki = c.par["yaw"]["ki"]
    check("integrator uses the dt passed in", abs(c.I["yaw"] - ki * 3.0 * 0.1) < 1e-12,
          f"({c.I['yaw']:.4f} = ki {ki:g} * 3 deg * 0.1 s)")
    c.i_frozen = True
    before = dict(c.I)
    c.step({n: 3.0 for n in J}, z, z, 0.1)
    check("frozen integrator does not change", c.I == before)
    c.i_scale = 0.25
    _, tr = c.step({n: 3.0 for n in J}, z, z, 0.1)
    check("i_scale scales the applied term", abs(tr["yaw"]["i_term"] - 0.25 * c.I["yaw"]) < 1e-12)
    c.reset()
    check("reset() zeroes the integrator", all(v == 0.0 for v in c.I.values()))

    # 6. reversal detection and fade
    dt_ = 0.004
    ts = [k * dt_ for k in range(501)]                           # 2 s
    vs = [10 * math.cos(math.pi * t) for t in ts]                # crosses 0 at 0.5 s and 1.5 s, |v| up to 10
    rv = find_reversals(ts, vs, 0.3, 0.15)
    check("reversals found at the sign changes of a moving joint", len(rv) == 2
          and abs(rv[0] - 0.5) < 1e-3 and abs(rv[1] - 1.5) < 1e-3, f"({', '.join(f'{r:.4f}' for r in rv)} s)")
    check("stationary joint (|v| <= REV_MIN_DPS) -> no reversals",
          find_reversals(ts, [0.2 * math.cos(9 * t) for t in ts], 0.3, 0.15) == [])
    stop_go = [5.0 if t < 0.5 else (0.0 if t < 0.9 else -5.0) for t in ts]
    rv = find_reversals(ts, stop_go, 0.3, 0.15)
    check("stop, then reverse after a 0.4 s pause -> no reversal (no motion within 0.15 s of the crossing)",
          rv == [], f"({rv})")
    rv = find_reversals(ts, [5.0 if t < 0.5 else (0.0 if t < 0.56 else -5.0) for t in ts], 0.3, 0.15)
    check("short stop between opposite motions -> one reversal mid-stop", len(rv) == 1 and abs(rv[0] - 0.53) < 0.005,
          f"({rv})")
    check("one-sided motion (moves, then stops) -> no reversal", find_reversals(ts, [max(0.0, 5 - 10 * t) for t in ts],
                                                                               0.3, 0.15) == [])
    check("fade 0 at a reversal, linear to 1 at FRIC_FADE_S",
          fade_at(0.5, [0.5], 0.15) == 0 and abs(fade_at(0.575, [0.5], 0.15) - 0.5) < 1e-12
          and fade_at(0.65, [0.5], 0.15) == 1 and fade_at(0.3, [0.5], 0.15) == 1 and fade_at(0.3, [], 0.15) == 1)
    check("overlapping fades take the minimum", abs(fade_at(0.56, [0.5, 0.6], 0.15) - 0.04 / 0.15) < 1e-12
          and abs(fade_at(0.55, [0.5, 0.6], 0.15) - 0.05 / 0.15) < 1e-12)
    c = Compensator(cfg, use_fric=True)
    _, t1 = c.step(z, {n: 2.0 for n in J}, z, 0.016)
    _, t2 = c.step(z, {n: 2.0 for n in J}, z, 0.016, fric_gain={n: 0.25 for n in J})
    _, t3 = c.step(z, {n: 2.0 for n in J}, z, 0.016, fric_gain={n: 1.0 for n in J})
    check("fric_gain scales only the friction term; gain 1 = unchanged",
          all(abs(t2[n]["ff_fric"] - 0.25 * t1[n]["ff_fric"]) < 1e-15 and t3[n]["ff_fric"] == t1[n]["ff_fric"] for n in J))

    print("COMPENSATION TESTS " + ("PASSED" if not failed else f"FAILED ({failed})"))
    sys.exit(1 if failed else 0)

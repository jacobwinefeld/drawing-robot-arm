"""Hardware driver for the 4-DOF drawing arm (Dynamixel MX-28AR, Protocol 2.0, U2D2).

Joints: yaw (ID1), shoulder (ID2 + ID3, same goal via sync write), elbow (ID4), wrist (ID5).
deg = ref_deg + sign * (ticks - ref_tick) * 360/4096, and the inverse.

Usage:
    with Arm() as arm:              # opens the port, pings every ID
        print(arm.read_deg())
        arm.torque_on()             # holds current pose, no jump
        arm.write_deg({"elbow": -90})
    # leaving the block: 3 s "support the arm" warning, torque off, port closed
"""
import time
from dynamixel_sdk import (PortHandler, PacketHandler, GroupSyncRead, GroupSyncWrite,
                           COMM_SUCCESS)
from .kinematics import load_config

# MX-28 (Protocol 2.0) control table
ADDR_DRIVE_MODE = 10                            # EEPROM; bit0 reverse, bit2 time-based profile
ADDR_PWM_LIMIT = 36                             # EEPROM, 2 bytes; 885 = 100 %; set at connect from config
ADDR_GOAL_PWM = 100                             # RAM, 2 bytes; set = PWM Limit in torque_on()
ADDR_MAX_POS, ADDR_MIN_POS = 48, 52             # EEPROM, read only here
ADDR_TORQUE, ADDR_HW_ERR = 64, 70
ADDR_D_GAIN, ADDR_I_GAIN, ADDR_P_GAIN = 80, 82, 84   # RAM, 2 bytes each (Position PID)
ADDR_PROF_ACC, ADDR_PROF_VEL = 108, 112
ADDR_GOAL = 116
ADDR_PWM, ADDR_LOAD, ADDR_VEL, ADDR_POS = 124, 126, 128, 132   # RAM, read only: 2, 2, 4, 4 bytes
STATE_ADDR, STATE_LEN = ADDR_PWM, 12            # one contiguous block 124..135 per servo

PWM_PCT_RANGE = (10, 100)                       # allowed config pwm_limit_pct
GAIN_MAX = 4000                                 # sanity limit for P and D (table allows 0..16383)
PWM_FULL = 885                                  # Present PWM: 885 = 100 %
LOAD_UNIT = 0.1                                 # Present Load: 0.1 % per unit
VEL_UNIT_RPM = 0.229                            # Present Velocity: 0.229 rpm per unit

TICKS_PER_REV = 4096
RETRIES = 3
WARN_SECONDS = 3


def _s32(v): return v - (1 << 32) if v > 0x7FFFFFFF else v
def _s16(v): return v - (1 << 16) if v > 0x7FFF else v


class ArmError(RuntimeError):
    pass


class Arm:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.joints = self.cfg["joints"]                       # name -> settings
        self.ids = [i for j in self.joints.values() for i in j["ids"]]
        s = self.cfg["serial"]
        self.ph = PortHandler(s["port"])
        if not (self.ph.openPort() and self.ph.setBaudRate(int(s["baud"]))):
            raise ArmError(f"could not open {s['port']} at {s['baud']}")
        self.pk = PacketHandler(float(s["protocol"]))
        self.torque_is_on = False
        self.last_cmd_ticks = {}                               # id -> last goal sent (ticks)
        self.last_cmd_deg = {}                                 # joint -> last goal sent (deg)
        try:
            for i in self.ids:
                model, res, err = self.pk.ping(self.ph, i)
                self._check(i, res, err, "ping")
            self.reg_limits = {i: (_s32(self._rd(i, ADDR_MIN_POS, 4)), _s32(self._rd(i, ADDR_MAX_POS, 4)))
                               for i in self.ids}
            for i in self.ids:
                e = self._rd(i, ADDR_HW_ERR, 1)
                if e:
                    raise ArmError(f"ID{i} hardware error status 0x{e:02X}; power-cycle first")
            self._pwm_pending = not self._apply_pwm_limits()
        except Exception:
            self.ph.closePort()
            raise
        self._sr = GroupSyncRead(self.ph, self.pk, STATE_ADDR, STATE_LEN)   # PWM, load, vel, pos
        for i in self.ids:
            self._sr.addParam(i)
        self._sw = GroupSyncWrite(self.ph, self.pk, ADDR_GOAL, 4)

    # ---------- low level ----------
    def _check(self, i, res, err, what):
        if res != COMM_SUCCESS or err:
            raise ArmError(f"ID{i} {what}: {self.pk.getTxRxResult(res)} {self.pk.getRxPacketError(err)}")

    def _rd(self, i, addr, n):
        f = {1: self.pk.read1ByteTxRx, 2: self.pk.read2ByteTxRx, 4: self.pk.read4ByteTxRx}[n]
        for _ in range(RETRIES):
            v, res, err = f(self.ph, i, addr)
            if res == COMM_SUCCESS:
                break
        self._check(i, res, err, f"read {addr}")
        return v

    def _wr(self, i, addr, n, v):
        f = {1: self.pk.write1ByteTxRx, 2: self.pk.write2ByteTxRx, 4: self.pk.write4ByteTxRx}[n]
        for _ in range(RETRIES):
            res, err = f(self.ph, i, addr, v)
            if res == COMM_SUCCESS:
                break
        self._check(i, res, err, f"write {addr}")

    # ---------- conversion ----------
    def ticks_to_deg(self, joint, ticks):
        j = self.joints[joint]
        return j["ref_deg"] + j["sign"] * (ticks - j["ref_tick"]) * 360.0 / TICKS_PER_REV

    def deg_to_ticks(self, joint, deg):
        j = self.joints[joint]
        return round(j["ref_tick"] + j["sign"] * (deg - j["ref_deg"]) * TICKS_PER_REV / 360.0)

    # ---------- reading ----------
    def read_state(self):
        """Full state of every servo (ID3 included) in ONE GroupSyncRead of addresses 124..135 ->
        {id: {"pos": ticks, "vel": raw (0.229 rpm/unit), "load_pct": %, "pwm_pct": %}}.
        Values are in each servo's own direction (ID3 is in reverse mode)."""
        for _ in range(RETRIES):
            res = self._sr.txRxPacket()
            if res == COMM_SUCCESS and all(self._sr.isAvailable(i, STATE_ADDR, STATE_LEN) for i in self.ids):
                g = self._sr.getData
                return {i: {"pos": _s32(g(i, ADDR_POS, 4)),
                            "vel": _s32(g(i, ADDR_VEL, 4)),
                            "load_pct": _s16(g(i, ADDR_LOAD, 2)) * LOAD_UNIT,
                            "pwm_pct": _s16(g(i, ADDR_PWM, 2)) * 100.0 / PWM_FULL}
                        for i in self.ids}
        raise ArmError(f"sync read failed: {self.pk.getTxRxResult(res)}")

    @staticmethod
    def state_ticks(state):
        """read_state() result -> {id: ticks}, no bus traffic."""
        return {i: s["pos"] for i, s in state.items()}

    def read_ticks(self):
        """All servo positions -> {id: ticks} (same single sync read as read_state)."""
        return self.state_ticks(self.read_state())

    def read_deg(self, ticks=None):
        """{joint: degrees}. A multi-servo joint reads from its first ID."""
        ticks = ticks or self.read_ticks()
        return {n: self.ticks_to_deg(n, ticks[j["ids"][0]]) for n, j in self.joints.items()}

    def state_deg_avg(self, state):
        """read_state() result -> {joint: degrees}, a multi-servo joint as the AVERAGE of its IDs.
        ID3's Present Position is already in ID2's tick convention (reverse mode + matched homing
        offset; the logger's d = pos2 - pos3 stays ~0), so raw ticks are averaged, then converted."""
        return {n: self.ticks_to_deg(n, sum(state[i]["pos"] for i in j["ids"]) / len(j["ids"]))
                for n, j in self.joints.items()}

    # ---------- writing ----------
    def check_goal(self, joint, deg):
        """Angle -> ticks, or raise if outside the config angle limits or any servo's limit registers."""
        j = self.joints[joint]
        if not (j["min_deg"] <= deg <= j["max_deg"]):
            raise ArmError(f"{joint} goal {deg:.2f} deg outside config limits [{j['min_deg']}, {j['max_deg']}]")
        t = self.deg_to_ticks(joint, deg)
        for i in j["ids"]:
            lo, hi = self.reg_limits[i]
            if not (lo <= t <= hi):
                raise ArmError(f"{joint} goal {deg:.2f} deg = {t} ticks outside ID{i} position limits [{lo}, {hi}]")
        return t

    def _sync_write_ticks(self, id_ticks):
        self._sw.clearParam()
        for i, t in id_ticks.items():
            self._sw.addParam(i, list(int(t).to_bytes(4, "little", signed=True)))
        res = self._sw.txPacket()
        if res != COMM_SUCCESS:
            raise ArmError(f"sync write failed: {self.pk.getTxRxResult(res)}")
        self.last_cmd_ticks.update({i: int(t) for i, t in id_ticks.items()})

    def write_deg(self, goals, offsets=None):
        """{joint: deg} -> one GroupSyncWrite. Every goal is range-checked first (before any offset);
        nothing is sent if any fails. offsets {joint: deg} (host compensation) are then added and the
        result is CLAMPED to the config and register limits instead of raising. The shoulder goal
        goes to both ID2 and ID3. last_cmd_deg keeps the goals WITHOUT offsets; last_cmd_ticks keeps
        what was actually sent (so hold_command() holds the arm where it is).
        Returns {joint: deg actually sent}."""
        if not self.torque_is_on:
            raise ArmError("torque is off (goals are overwritten by the firmware); call torque_on() first")
        id_ticks, sent = {}, {}
        for joint, deg in goals.items():
            t = self.check_goal(joint, deg)
            j = self.joints[joint]
            off = offsets.get(joint, 0.0) if offsets else 0.0
            if off:
                g = min(max(deg + off, j["min_deg"]), j["max_deg"])
                lo = max(self.reg_limits[i][0] for i in j["ids"])
                hi = min(self.reg_limits[i][1] for i in j["ids"])
                t = min(max(self.deg_to_ticks(joint, g), lo), hi)
            for i in j["ids"]:
                id_ticks[i] = t
            sent[joint] = self.ticks_to_deg(joint, t)
        self._sync_write_ticks(id_ticks)
        self.last_cmd_deg.update({j: float(d) for j, d in goals.items()})
        return sent

    # ---------- gains (Position PID, RAM) ----------
    def _gains_cfg(self, joint):
        j = self.joints[joint]
        if "p_gain" not in j or "d_gain" not in j:
            raise ArmError(f"config.yaml joint '{joint}' needs p_gain and d_gain")
        return j["p_gain"], j["d_gain"]

    @staticmethod
    def _check_gains(joint, p, d):
        for name, v in (("P", p), ("D", d)):
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= GAIN_MAX:
                raise ArmError(f"{joint} {name} gain {v!r} refused: must be an integer 0..{GAIN_MAX}")

    def _write_gains(self, joint, p, d):
        """P, I = 0, D to every ID of the joint, then read all three back and verify."""
        for i in self.joints[joint]["ids"]:
            self._wr(i, ADDR_D_GAIN, 2, d)
            self._wr(i, ADDR_I_GAIN, 2, 0)                  # always 0: the host will integrate
            self._wr(i, ADDR_P_GAIN, 2, p)
        got = self.read_gains(self.joints[joint]["ids"])
        for i, pid in got.items():
            if pid != (p, 0, d):
                raise ArmError(f"ID{i} ({joint}) gain readback (P, I, D) = {pid} != {(p, 0, d)}")

    def set_gains(self, joint, p, d):
        """Set Position P and D on all of the joint's IDs (I forced to 0) and verify by readback."""
        if joint not in self.joints:
            raise ArmError(f"unknown joint {joint!r}")
        self._check_gains(joint, p, d)
        self._write_gains(joint, p, d)

    def read_gains(self, ids=None):
        """{id: (p, i, d)} read back from each servo."""
        return {i: (self._rd(i, ADDR_P_GAIN, 2), self._rd(i, ADDR_I_GAIN, 2), self._rd(i, ADDR_D_GAIN, 2))
                for i in (ids or self.ids)}

    def read_pwm_limits(self):
        """{id: PWM Limit raw units} (0.113 %/unit, 885 = 100 %)."""
        return {i: self._rd(i, ADDR_PWM_LIMIT, 2) for i in self.ids}

    def pwm_limit_cfg(self):
        """{id: raw PWM Limit} from config pwm_limit_pct (rounded down, so never above the %).
        Refuses values outside PWM_PCT_RANGE."""
        lo, hi = PWM_PCT_RANGE
        out = {}
        for n, j in self.joints.items():
            pct = j.get("pwm_limit_pct")
            if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not lo <= pct <= hi:
                raise ArmError(f"config.yaml {n} pwm_limit_pct {pct!r} refused: must be {lo}..{hi} %")
            for i in j["ids"]:
                out[i] = int(pct * PWM_FULL / 100)
        return out

    def _apply_pwm_limits(self):
        """Make each servo's PWM Limit (EEPROM) match config: write only where it differs, only with
        that servo's torque off, then read back. One line per servo. Returns False if any servo
        could not be written because its torque was on (retried in torque_on)."""
        want = self.pwm_limit_cfg()
        ok = True
        for i in self.ids:
            old = self._rd(i, ADDR_PWM_LIMIT, 2)
            new = want[i]
            if old == new:
                print(f"  ID{i} PWM Limit OK ({old}, {old * 100 / PWM_FULL:.1f} %)")
                continue
            if self._rd(i, ADDR_TORQUE, 1):
                print(f"  ID{i} PWM Limit {old} differs from config {new} but torque is on; not written yet")
                ok = False
                continue
            self._wr(i, ADDR_PWM_LIMIT, 2, new)
            got = self._rd(i, ADDR_PWM_LIMIT, 2)
            if got != new:
                raise ArmError(f"ID{i} PWM Limit readback {got} != {new}")
            print(f"  ID{i} PWM Limit {old} ({old * 100 / PWM_FULL:.1f} %) -> {got} ({got * 100 / PWM_FULL:.1f} %)")
        return ok

    def read_goal_pwm(self):
        """{id: Goal PWM raw} (RAM 100)."""
        return {i: self._rd(i, ADDR_GOAL_PWM, 2) for i in self.ids}

    def set_profile(self, velocity, accel):
        """Profile Acceleration + Velocity (RAM, addresses 108..115) on every servo in ONE sync write,
        so all servos (and the shoulder pair in particular) switch to identical values together.
        Velocity-based mode: 0.229 rpm / 214.6 rev/min^2 units. Time-based mode (Drive Mode bit2):
        velocity = total move time in ms, accel = ramp time in ms. 0 = no profile."""
        sw = GroupSyncWrite(self.ph, self.pk, ADDR_PROF_ACC, 8)
        data = list(int(accel).to_bytes(4, "little")) + list(int(velocity).to_bytes(4, "little"))
        for i in self.ids:
            sw.addParam(i, data)
        res = sw.txPacket()
        if res != COMM_SUCCESS:
            raise ArmError(f"profile sync write failed: {self.pk.getTxRxResult(res)}")

    def read_profiles(self):
        """{id: (drive_mode, profile_velocity, profile_accel)} read back from each servo."""
        return {i: (self._rd(i, ADDR_DRIVE_MODE, 1), self._rd(i, ADDR_PROF_VEL, 4), self._rd(i, ADDR_PROF_ACC, 4))
                for i in self.ids}

    def set_time_profile(self, enable):
        """Set/clear Drive Mode bit2 (time-based profile) on every servo, keeping the other bits
        (bit0 = reverse, so ID3 stays reversed). EEPROM: written only where the bit actually
        changes, and only with torque off. Returns {id: drive_mode}."""
        dm = {i: self._rd(i, ADDR_DRIVE_MODE, 1) for i in self.ids}
        new = {i: (v | 0x04) if enable else (v & ~0x04) for i, v in dm.items()}
        if any(new[i] != dm[i] for i in self.ids):
            if self.any_torque_on():
                raise ArmError("Drive Mode can only be changed with torque off")
            for i in self.ids:
                if new[i] != dm[i]:
                    self._wr(i, ADDR_DRIVE_MODE, 1, new[i])
            dm = {i: self._rd(i, ADDR_DRIVE_MODE, 1) for i in self.ids}
            if dm != new:
                raise ArmError(f"Drive Mode readback {dm} != {new}")
        return dm

    def recover_bus(self):
        """Ctrl-C (or the play button's Stop) in the middle of a transfer leaves the SDK's busy flag set,
        so every later packet fails with "Port is in use", plus stale bytes in the input buffer.
        Clear both before talking to the servos again (park, hold, torque off)."""
        self.ph.is_using = False
        try:
            self.ph.ser.reset_input_buffer()
        except Exception:
            pass

    def hold_command(self):
        """Stop streaming and hold: re-send the LAST COMMANDED goals (never the measured position,
        which under gravity would lock in the sag). Safe to call after Ctrl-C interrupted a transfer."""
        if not self.last_cmd_ticks:
            return
        self.recover_bus()
        self._sync_write_ticks(dict(self.last_cmd_ticks))

    # ---------- torque ----------
    def any_torque_on(self):
        return any(self._rd(i, ADDR_TORQUE, 1) for i in self.ids)

    def torque_on(self, profile_velocity=None, profile_accel=None):
        """Hold the current pose: refuse if anything is outside its limits, write Position P / I = 0 / D
        from config.yaml to every servo and verify them, set Goal PWM = PWM Limit and verify it,
        set goal = current position,
        enable torque, then re-send the goals (MX-28 overwrites Goal Position while torque is off).
        Profile values default to config.yaml `motion`; pass 0, 0 when streaming trajectories.
        This is the ONLY place a measurement becomes a command. Returns the held pose
        {joint: deg}, which is also stored in last_cmd_deg; interpolate from that, not from reads."""
        ticks = self.read_ticks()
        hold = {}
        for n, j in self.joints.items():
            t = ticks[j["ids"][0]]                          # shared goal for multi-servo joints
            deg = self.ticks_to_deg(n, t)
            for i in j["ids"]:
                lo, hi = self.reg_limits[i]
                if not (lo <= ticks[i] <= hi):
                    raise ArmError(f"ID{i} ({n}) at {ticks[i]} ticks is outside its limits [{lo}, {hi}]; move it in range first")
            if not (j["min_deg"] - 1 <= deg <= j["max_deg"] + 1):
                raise ArmError(f"{n} at {deg:.1f} deg is outside config limits [{j['min_deg']}, {j['max_deg']}]; move it in range first")
            for i in j["ids"]:
                hold[i] = t
        gains = {n: self._gains_cfg(n) for n in self.joints}  # refuse bad config before writing anything
        for n, (p, d) in gains.items():
            self._check_gains(n, p, d)
        m = self.cfg.get("motion", {})
        self.set_profile(m.get("profile_velocity", 20) if profile_velocity is None else profile_velocity,
                         m.get("profile_accel", 10) if profile_accel is None else profile_accel)
        for n, (p, d) in gains.items():                    # P, I = 0, D on every servo, verified
            self._write_gains(n, p, d)
        if self._pwm_pending:                              # torque was on at connect; it's off now
            if not self._apply_pwm_limits():
                raise ArmError("PWM Limit could not be set from config (torque on); call torque_off() first")
            self._pwm_pending = False
        limit = self.read_pwm_limits()                     # Goal PWM = PWM Limit, or the new limit
        for i in self.ids:                                 # isn't applied (Goal PWM keeps its old value)
            self._wr(i, ADDR_GOAL_PWM, 2, limit[i])
        got = self.read_goal_pwm()
        if got != limit:
            raise ArmError(f"Goal PWM readback {got} != PWM Limit {limit}")
        self._sync_write_ticks(hold)                        # goal = current position
        for i in self.ids:
            self._wr(i, ADDR_TORQUE, 1, 1)
        self.torque_is_on = True
        self._sync_write_ticks(hold)                        # again, now that torque is on it sticks
        for i, t in hold.items():
            g = _s32(self._rd(i, ADDR_GOAL, 4))
            if g != t:
                self.torque_off(warn=False)
                raise ArmError(f"ID{i} goal readback {g} != {t}; torque turned off")
        self.last_cmd_deg = {n: self.ticks_to_deg(n, hold[j["ids"][0]]) for n, j in self.joints.items()}
        return dict(self.last_cmd_deg)

    def torque_off(self, warn=True):
        """3 s 'support the arm' warning (Ctrl-C skips it), then torque off on every servo and verify."""
        if warn:
            print(f"Torque off in {WARN_SECONDS} s, support the arm (Ctrl-C = off now)")
            try:
                time.sleep(WARN_SECONDS)
            except KeyboardInterrupt:
                pass
        self.recover_bus()                                # Ctrl-C may have interrupted a transfer
        still_on = []
        for i in self.ids:
            for _ in range(5):
                self.ph.is_using = False
                try:
                    self.pk.write1ByteTxRx(self.ph, i, ADDR_TORQUE, 0)
                    v, res, _ = self.pk.read1ByteTxRx(self.ph, i, ADDR_TORQUE)
                    if res == COMM_SUCCESS and v == 0:
                        break
                except Exception as e:
                    print(f"  ID{i} torque-off attempt failed: {e}")
            else:
                still_on.append(i)
        self.torque_is_on = False
        self.last_cmd_ticks, self.last_cmd_deg = {}, {}   # firmware overwrites goals while off
        if still_on:
            print(f"!!! COULD NOT CONFIRM TORQUE OFF ON {still_on}, CUT SERVO POWER !!!")
        else:
            print("Torque off confirmed on all servos")

    def close(self):
        self.ph.closePort()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.torque_off(warn=self.torque_is_on)       # warning only if it was holding
        finally:
            self.close()
        return False                                      # don't swallow exceptions

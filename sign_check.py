"""Sign check: torque OFF, move each joint by hand in its positive direction, and the
joint's sign in config.yaml is set from whether its ticks went up (+1) or down (-1)."""
import re
import select
import signal
import sys
import time

from robot.driver import Arm
from robot.kinematics import CONFIG_PATH, load_config

MIN_DELTA = 20                    # ticks a joint must move to count (~1.8 deg)
REFRESH = 0.1                     # live display refresh period, s
ORDER = ["yaw", "shoulder", "elbow", "wrist"]
POSITIVE = {
    "yaw": "turn left, seen from above",
    "shoulder": "raise the upper arm",
    "elbow": "counterclockwise, seen from the robot's right side",
    "wrist": "counterclockwise, seen from the robot's right side",
}


def _sigterm(*_): raise KeyboardInterrupt   # play-button Stop -> same cleanup as Ctrl-C
signal.signal(signal.SIGTERM, _sigterm)


def live_line(arm):
    ticks = arm.read_ticks()
    deg = arm.read_deg(ticks)
    t = " ".join(f"ID{i}:{ticks[i]:5d}" for i in arm.ids)
    a = " ".join(f"{n} {deg[n]:+7.2f}" for n in ORDER)
    return ticks, f"{t} | {a}"


def wait_enter_live(arm):
    """Show a live line until Enter is pressed; return the ticks at that moment."""
    while True:
        ticks, line = live_line(arm)
        print("\r" + line + "   ", end="", flush=True)
        if select.select([sys.stdin], [], [], REFRESH)[0]:
            sys.stdin.readline()
            print()
            return arm.read_ticks()


def write_signs(signs):
    """Replace only the `sign:` values inside each joint block, keeping comments and layout."""
    lines = CONFIG_PATH.read_text().splitlines(keepends=True)
    in_joints, joint, done = False, None, set()
    for k, line in enumerate(lines):
        if re.match(r"^\S", line):                       # top-level key
            in_joints = line.startswith("joints:")
            joint = None
            continue
        m = re.match(r"^  (\w+):\s*(#.*)?$", line)
        if in_joints and m:
            joint = m.group(1)
            continue
        m = re.match(r"^(\s+sign:\s*)([+-]?\d+)(.*)$", line.rstrip("\n"))
        if in_joints and joint in signs and m:
            new, rest = f"{signs[joint]:d}", m.group(3)
            grow = len(new) - len(m.group(2))
            if grow > 0 and rest.startswith(" " * (grow + 1)):
                rest = rest[grow:]                       # keep the comment column aligned
            elif grow < 0:
                rest = " " * -grow + rest
            lines[k] = f"{m.group(1)}{new}{rest}\n"
            done.add(joint)
    missing = set(signs) - done
    if missing:
        raise RuntimeError(f"could not find sign entries for {missing} in {CONFIG_PATH}")
    CONFIG_PATH.write_text("".join(lines))


def main():
    with Arm() as arm:
        arm.torque_off(warn=arm.any_torque_on())          # warn only if something is holding
        print("\nTorque is OFF. Live: raw ticks per ID | joint angles with the CURRENT signs.\n")
        signs = {}
        for n in ORDER:
            j = arm.joints[n]
            ids = j["ids"]
            while True:
                print(f"[{n}] Hold still, then press Enter to record the starting point.")
                before = wait_enter_live(arm)
                print(f"[{n}] Move joint {n} slightly in its POSITIVE direction ({POSITIVE[n]}), "
                      f"then press Enter.")
                after = wait_enter_live(arm)
                deltas = {i: after[i] - before[i] for i in ids}
                d = deltas[ids[0]]
                if abs(d) < MIN_DELTA:
                    print(f"  moved only {d:+d} ticks (need {MIN_DELTA}); try again, a bit further.\n")
                    continue
                if len(ids) > 1 and any(abs(deltas[i] - d) > MIN_DELTA / 2 for i in ids[1:]):
                    print(f"  WARNING: shoulder servos disagree: {deltas} (check reverse mode/offset)")
                others = [i for i in arm.ids if i not in ids and abs(after[i] - before[i]) >= MIN_DELTA]
                if others:
                    print(f"  note: other servos also moved: {[(i, after[i] - before[i]) for i in others]}")
                signs[n] = 1 if d > 0 else -1
                print(f"  {n}: ticks {'+' if d > 0 else ''}{d} -> sign {signs[n]:+d}\n")
                break

        write_signs(signs)
        arm.cfg = load_config()
        arm.joints = arm.cfg["joints"]
        print(f"Wrote signs to {CONFIG_PATH}: {signs}")
        print("\nCheck: move each joint in its positive direction; its angle should go UP. "
              "Press Enter to finish.")
        wait_enter_live(arm)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")

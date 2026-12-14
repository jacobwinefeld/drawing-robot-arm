"""Record calibration points: torque stays OFF; you put the pen tip on each printed crosshair by hand.

Points are visited in snake order (row by row, alternating direction). While waiting, one live line
shows the FK tip and its distance to the target. Then type a key and press Enter:
    Enter = record     s = skip     u = redo the previous point     q = save and quit
Recording averages N_AVG sync reads (angles with the shoulder as the ID2/ID3 average, plus raw ticks
of every ID so the fit can re-convert with trial zero offsets). The CSV is rewritten after every point."""
import csv
import select
import signal
import sys
import time
from datetime import datetime

import numpy as np

from robot.driver import Arm
from robot.kinematics import fk, base_to_paper, surface_z, ROOT

# ---------------- settings ----------------
XS = [20, 60, 100, 140, 180, 220, 260]           # crosshair columns, paper X (mm)
YS = [20, 60, 100, 140, 180]                     # crosshair rows, paper Y (mm)
N_AVG = 10                                       # sync reads averaged per point
WARN_MM = 20                                     # FK error above this -> probably the wrong crosshair
LIVE_HZ = 10                                     # live display rate while waiting
# ------------------------------------------

ORDER = ["yaw", "shoulder", "elbow", "wrist"]


def _sigterm(*_): raise KeyboardInterrupt   # play-button Stop -> same clean exit as Ctrl-C
signal.signal(signal.SIGTERM, _sigterm)


def snake(xs, ys):
    pts = []
    for r, Y in enumerate(ys):
        row = xs if r % 2 == 0 else xs[::-1]
        pts += [(float(X), float(Y)) for X in row]
    return pts


def tip(th):
    """Joint angles -> (paper X, Y, height above the surface)."""
    x0, y0, z0 = fk(*th)[0]
    X, Y, _ = base_to_paper(x0, y0, z0)
    return X, Y, z0 - surface_z(X, Y)


def wait_key(arm, target, prompt):
    """Live FK line until a line is typed; returns it (lower-case, stripped)."""
    print(prompt)
    while True:
        t0 = time.time()
        st = arm.read_state()
        d = arm.state_deg_avg(st)
        X, Y, h = tip([d[n] for n in ORDER])
        e = np.hypot(X - target[0], Y - target[1])
        print(f"\r  tip X {X:7.1f} Y {Y:7.1f} h {h:+6.1f} | {e:6.1f} mm from target   ", end="", flush=True)
        if select.select([sys.stdin], [], [], max(0.0, 1.0 / LIVE_HZ - (time.time() - t0)))[0]:
            line = sys.stdin.readline()
            print()
            if line == "":                                     # stdin closed
                return "q"
            return line.strip().lower()


def record(arm):
    """Average N_AVG sync reads -> (angles [deg], {id: mean ticks})."""
    angs, ticks = [], {i: [] for i in arm.ids}
    for _ in range(N_AVG):
        st = arm.read_state()
        d = arm.state_deg_avg(st)
        angs.append([d[n] for n in ORDER])
        for i in arm.ids:
            ticks[i].append(st[i]["pos"])
    spread = np.ptp(np.array(angs), axis=0).max()
    if spread > 0.5:
        print(f"  NOTE: the arm moved during the {N_AVG} reads ({spread:.2f} deg); hold it still")
    return list(np.mean(angs, axis=0)), {i: float(np.mean(v)) for i, v in ticks.items()}


def save(path, ids, recs):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "X_target_mm", "Y_target_mm"] + [f"{n}_deg" for n in ORDER]
                   + [f"id{i}_ticks" for i in ids] + ["timestamp"])
        for k in sorted(recs):
            r = recs[k]
            w.writerow([k, r["X"], r["Y"]] + [round(a, 5) for a in r["th"]]
                       + [round(r["ticks"][i], 2) for i in ids] + [r["ts"]])


def main():
    pts = snake(XS, YS)
    out = ROOT / "data" / f"calib_points_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(exist_ok=True)
    recs = {}                                                  # point index -> record
    arm = Arm()                                                # never enables torque
    try:
        if arm.any_torque_on():
            arm.torque_off(warn=True)                          # 3 s support-the-arm warning
        print(f"Torque OFF. {len(pts)} points, snake order. Saving to {out}")
        print("Keys + Enter:  (just Enter) record   s skip   u redo previous   q save and quit\n")
        k = 0
        while k < len(pts):
            X, Y = pts[k]
            key = wait_key(arm, (X, Y), f"Point {k + 1} of {len(pts)}: go to ({X:g}, {Y:g})")
            if key == "q":
                break
            if key == "s":
                recs.pop(k, None)
                save(out, arm.ids, recs)
                print(f"  skipped ({X:g}, {Y:g})")
                k += 1
                continue
            if key == "u":
                if k == 0:
                    print("  already at the first point")
                    continue
                k -= 1
                recs.pop(k, None)
                save(out, arm.ids, recs)
                print(f"  redo point {k + 1} ({pts[k][0]:g}, {pts[k][1]:g})")
                continue
            if key != "":
                print(f"  unknown key {key!r}")
                continue
            th, ticks = record(arm)
            recs[k] = {"X": X, "Y": Y, "th": th, "ticks": ticks, "ts": datetime.now().isoformat(timespec="seconds")}
            save(out, arm.ids, recs)
            Xm, Ym, h = tip(th)
            err = np.hypot(Xm - X, Ym - Y)
            print(f"  recorded: FK tip ({Xm:.1f}, {Ym:.1f}), h {h:+.1f} mm, error {err:.1f} mm "
                  f"(dX {Xm - X:+.1f}, dY {Ym - Y:+.1f})")
            if err > WARN_MM:
                print(f"  !!! error over {WARN_MM} mm: you may be on the wrong crosshair")
                ans = input("  Redo this point? [y/N] ").strip().lower()
                if ans == "y":
                    recs.pop(k, None)
                    save(out, arm.ids, recs)
                    continue
            k += 1
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        save(out, arm.ids, recs)
        arm.close()
        print(f"\n{len(recs)} of {len(pts)} points saved to {out}")


if __name__ == "__main__":
    main()

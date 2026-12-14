"""Live forward kinematics: torque stays OFF; move the arm by hand and watch where the pen tip is.
One line at ~10 Hz: joint angles | FK tip in base frame | tip in the paper frame
(origin near-left corner, X along the long edge to the robot's right, Y away from the robot)."""
import signal
import sys
import time

from robot.driver import Arm
from robot.kinematics import fk, base_to_paper, surface_z, surface_desc

RATE_HZ = 10                      # display rate
ORDER = ["yaw", "shoulder", "elbow", "wrist"]


def _sigterm(*_): raise KeyboardInterrupt   # play-button Stop -> same clean exit as Ctrl-C
signal.signal(signal.SIGTERM, _sigterm)


def main():
    arm = Arm()                   # opens the port and pings every ID; never enables torque
    try:
        if arm.any_torque_on():   # make sure nothing is holding (3 s support-the-arm warning)
            arm.torque_off(warn=True)
        print(f"Surface: {surface_desc()}; h = mm above it")
        print("Torque OFF. Move the arm by hand. Ctrl+C to stop.\n")
        period = 1.0 / RATE_HZ
        while True:
            t0 = time.time()
            deg = arm.read_deg()
            th = [deg[n] for n in ORDER]
            (x0, y0, z0), _ = fk(*th)
            X, Y, _ = base_to_paper(x0, y0, z0)           # paper frame
            line = ("th " + " ".join(f"{a:+7.2f}" for a in th)
                    + f" | base {x0:+7.1f} {y0:+7.1f} {z0:+7.1f}"
                    + f" | paper X {X:+7.1f} Y {Y:+7.1f} h {z0 - surface_z(X, Y):+6.1f}")
            print("\r" + line + "  ", end="", flush=True)
            time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        print()
        arm.close()
        print("Port closed.")


if __name__ == "__main__":
    main()

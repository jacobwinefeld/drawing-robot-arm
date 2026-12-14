"""Servo state check: torque on holding the current pose (goal = present position, gains from config.yaml),
print read_gains() and read_state() for every ID once a second for DURATION s, then torque off with
the 3 s support-the-arm warning. No commanded motion."""
import signal
import time

from robot.driver import Arm

DURATION = 5.0                    # s of holding + printing
PERIOD = 1.0                      # s between prints


def _sigterm(*_): raise KeyboardInterrupt   # play-button Stop -> same cleanup as Ctrl-C
signal.signal(signal.SIGTERM, _sigterm)


def print_state(arm, t):
    st = arm.read_state()
    print(f"t = {t:4.1f} s   d = ID2 - ID3 = {st[2]['pos'] - st[3]['pos']:+d} ticks")
    for i, s in st.items():
        print(f"  ID{i}  pos {s['pos']:5d}  vel {s['vel']:+5d} ({s['vel'] * 0.229:+6.2f} rpm)  "
              f"load {s['load_pct']:+6.1f} %  pwm {s['pwm_pct']:+6.2f} %")


def main():
    with Arm() as arm:                                # leaving: warning (if holding), torque off, port closed
        try:
            if arm.any_torque_on():
                arm.torque_off(warn=True)
            held = arm.torque_on()                    # goal = present position, then torque; gains verified
            print("Torque ON, holding: " + "  ".join(f"{n} {a:+.2f}" for n, a in held.items()))
            print("Gains (P, I, D):")
            for i, pid in arm.read_gains().items():
                print(f"  ID{i}  {pid}")
            t0 = time.monotonic()
            while (t := time.monotonic() - t0) < DURATION:
                print_state(arm, t)
                time.sleep(max(0.0, PERIOD - (time.monotonic() - t0 - t)))
            print_state(arm, time.monotonic() - t0)
        except KeyboardInterrupt:
            print("\nCtrl+C")
        finally:
            if arm.torque_is_on:
                arm.hold_command()                    # re-send the held (commanded) goal, nothing new


if __name__ == "__main__":
    main()

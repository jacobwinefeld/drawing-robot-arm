"""Motion / pen parameters: config.yaml `params`, updated by a script's OVERRIDES dict.

    P = params.load(OVERRIDES)          # prints "KEY: config value -> override value" per override
    P.HOVER, P.SPEED, ...               # every key of config params
    P.TIME_BASED, P.COMP                # derived (not settable)

An OVERRIDES key that is not in config params raises KeyError (so a typo can't be silently ignored).
LEAD_MM (default null) is an alias: when set it gives LEAD_IN_MM and LEAD_OUT_MM that value, except one that
the OVERRIDES set explicitly.
"""
from types import SimpleNamespace

from robot.kinematics import load_config

DERIVED = ("TIME_BASED", "COMP")


class Params(SimpleNamespace):
    def items(self):
        """(key, value) of the config keys, in config order (derived values left out)."""
        return [(k, getattr(self, k)) for k in self._keys]

    def header(self):
        """One line for the log header: KEY=value ... (commas would split the CSV comment; none here)."""
        return " ".join(f"{k}={v}" for k, v in self.items())


def load(overrides=None, cfg=None, quiet=False):
    cfg = cfg or load_config()
    base = dict(cfg["params"])
    overrides = dict(overrides or {})
    bad = [k for k in overrides if k not in base]
    if bad:
        raise KeyError(f"OVERRIDES key(s) {bad} not in config.yaml params (typo?); "
                       f"known keys: {', '.join(base)}")
    if not quiet:
        for k, v in overrides.items():
            print(f"{k}: {base[k]} -> {v}")
    vals = {**base, **overrides}
    if vals.get("LEAD_MM") is not None:            # alias: sets LEAD_IN_MM and LEAD_OUT_MM (an explicit override wins)
        for k in ("LEAD_IN_MM", "LEAD_OUT_MM"):
            if k not in overrides:
                vals[k] = vals["LEAD_MM"]
        if not quiet:
            print(f"LEAD_MM {vals['LEAD_MM']} (alias) -> LEAD_IN_MM {vals['LEAD_IN_MM']}, LEAD_OUT_MM {vals['LEAD_OUT_MM']}")
    p = Params(**vals)
    p._keys = list(base)
    p.overrides = overrides
    p.TIME_BASED = p.SMOOTH_MS > 0 or p.SEG_MM > 0       # SEG_MM profiles are in ms, so they need bit2 too
    p.COMP = bool(p.USE_FF_FRIC or p.USE_FF_VEL or p.USE_I)   # any goal offsets at all
    return p

"""Edit config.yaml in place, keeping its comments and layout (calibration writes).

set_scalar(text, ["joints", "yaw", "ref_deg"], 0.123) replaces one value, keeping the comment.
set_block(text, ["paper"], "surface", lines) replaces/adds a nested block at the end of a section.
backup() copies config.yaml to config_backup_<timestamp>.yaml first.
"""
import re
import shutil
from datetime import datetime

from .kinematics import CONFIG_PATH, ROOT

_KEY = re.compile(r"^(\s*)([A-Za-z0-9_]+):(.*)$")


def _walk(lines):
    """Yield (index, indent, key path) for every 'key:' line."""
    stack = []
    for k, ln in enumerate(lines):
        m = _KEY.match(ln)
        if not m:
            continue
        indent, key = len(m.group(1)), m.group(2)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        yield k, indent, [s[1] for s in stack] + [key], m
        stack.append((indent, key))


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}" if abs(v) >= 1e-4 or v == 0 else f"{v:.6e}"
    return str(v)


def set_scalar(text, keys, value):
    lines = text.split("\n")
    for k, indent, path, m in _walk(lines):
        if path == keys:
            rest = m.group(3)
            mm = re.match(r"^(\s*)(\S+)(\s*)(#.*)?$", rest)
            if not mm:
                raise ValueError(f"{'.'.join(keys)}: cannot parse {lines[k]!r}")
            new = fmt(value)
            pad = max(1, len(mm.group(2)) + len(mm.group(3)) - len(new)) if mm.group(4) else 0
            lines[k] = (f"{m.group(1)}{m.group(2)}:{mm.group(1) or ' '}{new}"
                        + (" " * pad + mm.group(4) if mm.group(4) else ""))
            return "\n".join(lines)
    raise KeyError(".".join(keys))


def set_block(text, parent, key, block_lines):
    """Replace (or append at the end of `parent`) the nested block `parent.key`."""
    lines = text.split("\n")
    entries = list(_walk(lines))
    par = [e for e in entries if e[2] == parent]
    if not par:
        raise KeyError(".".join(parent))
    p_idx, p_indent = par[0][0], par[0][1]
    child_indent = " " * (p_indent + 2)
    end = len(lines)                                     # end of the parent section
    for k in range(p_idx + 1, len(lines)):
        ln = lines[k]
        if ln.strip() and not ln.startswith(" " * (p_indent + 1)) and not ln.lstrip().startswith("#"):
            end = k
            break
    old = [e for e in entries if e[2] == parent + [key]]
    if old:                                              # drop the old block
        a = old[0][0]
        b = a + 1
        while b < end and (not lines[b].strip() or len(lines[b]) - len(lines[b].lstrip()) > len(child_indent)):
            b += 1
        del lines[a:b]
        end -= b - a
    while end > p_idx + 1 and not lines[end - 1].strip():
        end -= 1                                         # insert before trailing blank lines
    new = [child_indent + key + ":"] + [child_indent + "  " + ln for ln in block_lines]
    lines[end:end] = new
    return "\n".join(lines)


def backup():
    dst = ROOT / f"config_backup_{datetime.now():%Y%m%d_%H%M%S}.yaml"
    shutil.copy2(CONFIG_PATH, dst)
    return dst


def read():
    return CONFIG_PATH.read_text()


def write(text):
    import yaml
    yaml.safe_load(text)                                 # refuse to write a file that doesn't parse
    CONFIG_PATH.write_text(text)

"""
Top / bottom rotor thrust AND torque analysis.

Run it from inside your OpenFOAM case folder:
    python rotor_thrust_analysis.py
or point it at a case:
    python rotor_thrust_analysis.py path/to/case

Thrust comes from force*.dat, torque from moment*.dat, found in
<case>/postProcessing/<functionObject>/<time>/ (latest time dir is used).
Top vs bottom is decided from the function-object name (top/upper,
bottom/bot/lower).

Output: one figure of thrust error (solid) and torque error (dotted) vs
revolution, showing both rotors.
"""
import os
import re
import sys
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
RPM = 5000
THRUST_COL = 2          # column in force*.dat  (0 = time, 1 = x, 2 = y, 3 = z)
TORQUE_COL = 2          # column in moment*.dat (same layout)

T_REV = 60 / RPM
CASE_DIR = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()


# ---------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------
def time_key(folder):
    try:
        return float(os.path.basename(folder))
    except ValueError:
        return -1.0


def find_rotor_files(case_dir):
    """Return {function object: {'force': path, 'moment': path}} (latest time dir)."""
    base = os.path.join(case_dir, "postProcessing")
    found = {}
    for obj_dir in sorted(glob.glob(os.path.join(base, "*"))):
        time_dirs = [d for d in glob.glob(os.path.join(obj_dir, "*")) if os.path.isdir(d)]
        if not time_dirs:
            continue
        latest = max(time_dirs, key=time_key)
        force = sorted(glob.glob(os.path.join(latest, "force*.dat")))
        moment = sorted(glob.glob(os.path.join(latest, "moment*.dat")))
        if force or moment:
            found[os.path.basename(obj_dir)] = {
                "force": force[0] if force else None,
                "moment": moment[0] if moment else None,
            }
    if not found:
        sys.exit(f"No force/moment files found under {base}. "
                 "Run this from the case folder or pass the case path.")
    return found


def pick_rotors(found):
    top = bottom = None
    for obj in sorted(found):
        if re.search(r"top|upper", obj.lower()) and top is None:
            top = obj
        elif re.search(r"bot|lower", obj.lower()) and bottom is None:
            bottom = obj

    rest = [o for o in sorted(found) if o not in (top, bottom)]
    if bottom is None and rest:
        bottom = rest.pop(0)
    if top is None and rest:
        top = rest.pop(0)

    rotors = {}
    if bottom:
        rotors["Bottom"] = found[bottom]
    if top:
        rotors["Top"] = found[top]
    return rotors


# ---------------------------------------------------------------
# Data loading (handles OpenFOAM's ( ) brackets)
# ---------------------------------------------------------------
def load_column(path, col):
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.lstrip().startswith("#") or not line.strip():
                continue
            rows.append([float(x) for x in line.replace("(", " ").replace(")", " ").split()])
    data = np.array(rows)
    return data[:, 0], data[:, col]


# ---------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------
def analyse(time, values, label):
    """Revolution-by-revolution stats; columns are prefixed with `label`."""
    rows = []
    t, i, t_end = T_REV, 0, time[-1]

    while t < t_end:
        t_beg = t - T_REV
        mask = (time >= t_beg) & (time <= t)
        if mask.any():
            seg = values[mask]
            mean = np.mean(seg)
            rows.append({
                "Revolution": i + 1,
                "Period": f"{t_beg:.3f}-{t:.3f}",
                f"Average {label}": mean,
                f"{label} Amplitude": np.max(seg - mean),
            })
            i += 1
        t += T_REV

    df = pd.DataFrame(rows)
    for col in [f"Average {label}", f"{label} Amplitude"]:
        df[f"{col} Error (%)"] = df[col].pct_change() * 100
    return df


# ---------------------------------------------------------------
# Run
# ---------------------------------------------------------------
print(f"Case: {CASE_DIR}")
rotors = pick_rotors(find_rotor_files(CASE_DIR))

print("Files used:")
for name, f in rotors.items():
    for kind, path in f.items():
        shown = os.path.relpath(path, CASE_DIR) if path else "NOT FOUND"
        print(f"  {name:6s} {kind:6s} -> {shown}")

pd.set_option("display.max_rows", None)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)

tables = {}
for name, f in rotors.items():
    if not f["force"] or not f["moment"]:
        sys.exit(f"{name} rotor is missing a force or moment file.")

    t_f, thrust = load_column(f["force"], THRUST_COL)
    t_m, torque = load_column(f["moment"], TORQUE_COL)

    th = analyse(t_f, thrust, "Thrust")
    tq = analyse(t_m, torque, "Torque")
    tables[name] = th.merge(tq.drop(columns="Period"), on="Revolution", how="outer")

    print(f"\n===== {name} rotor =====")
    print(tables[name])

# ---------------------------------------------------------------
# Plot: thrust error (solid) and torque error (dotted) in one figure
# ---------------------------------------------------------------
colors = {"Bottom": "blue", "Top": "red"}

plt.figure()
for name, df in tables.items():
    x = df["Revolution"].to_numpy()
    plt.plot(x, df["Average Thrust Error (%)"].to_numpy(),
             color=colors[name], linestyle="-", label=f"{name} rotor - Thrust")
    plt.plot(x, df["Average Torque Error (%)"].to_numpy(),
             color=colors[name], linestyle=":", label=f"{name} rotor - Torque")

plt.xlabel("Revolution")
plt.ylabel("Relative Error (%)")
plt.title("Relative Thrust and Torque Error vs Revolution")
plt.legend()
plt.grid(True)
plt.show()

"""
Sectional thrust of several OpenFOAM cases on ONE graph (dots, one colour per case, no bars).

Place this file in the parent directory that contains the case folders and run it from there:
    python compareCases.py

For every case and every rotor in ROTORS:
  * if <case>/postProcessing/SectionalLoading_<rotor>/segment_forces.csv already exists, it is
    READ and nothing is recomputed (set FORCE_RECOMPUTE = True to redo it);
  * otherwise sectionalLoading.py is run for that case/patch (up to its plotting section, the
    script itself is not modified) and the same segment_forces.csv is written there.
The mean thrust of every segment over time is then drawn for all cases on shared axes.

sectionalLoading.py is only needed when something has to be computed. It is taken from this
folder, or else from inside the first case folder that has it.
"""
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ------------------------------- User settings -------------------------------
CASE_NAMES = None             # None = auto-detect folders matching CASE_GLOB that contain constant/
CASE_GLOB = "case*"           # used for auto-detection (sorted by the number in the name)
CASE_LABELS = None            # legend names, e.g. ["Case 1", "Case 2", ...]; None = folder names

ROTORS = {                    # rotor name -> patch name(s) of sectionalLoading.py
    "bottom": ["wallsBottom"],
    "top": ["wallsTop"],    # un-comment to add the top rotor as a second panel (same axes limits)
}
OUTPUT_PATTERN = "SectionalLoading_{rotor}"   # per-case folder in <case>/postProcessing/
FORCE_RECOMPUTE = False       # True: ignore existing segment_forces.csv and recompute

SCRIPT_NAME = "sectionalLoading.py"
COMPARE_NAME = "cases_sectional_thrust"       # output name prefix (.png, .eps, .csv)

PLOT_ALL_TIMESTEPS = False    # True: also draw every timestep as small faint dots per case
CONNECT_DOTS = True           # thin line of the same colour through the dots (False = dots only)
MARKER_SIZE = 5
LINE_WIDTH = 1.0
USE_LATEX = True              # falls back to plain text if LaTeX is not installed
ZOOM = True                  # attach a magnified plot next to each main plot
ZOOM_SEG = (65, 80)          # segment range of the magnified plot
ZOOM_Y = {"top": (0.04, 0.10),       # thrust range (N) of the magnified plot, per rotor
          "bottom": (0.025, 0.085)}    # thrust range (N) of the magnified plot
SHOW_FIGURE = False
PLOT_ORDER = ["top", "bottom"]   # rows from top to bottom of the figure (upstream rotor first)
# -----------------------------------------------------------------------------

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()


def _natural_key(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def _is_case(p):
    return p.is_dir() and (p / "constant").is_dir()


def find_case(name):
    for root in (HERE, HERE.parent):
        if _is_case(root / name):
            return root / name
    raise SystemExit(f"Case '{name}' (with a constant/ folder) not found in {HERE} or {HERE.parent}.")


if CASE_NAMES is None:
    found = sorted([p for p in HERE.glob(CASE_GLOB) if _is_case(p)], key=_natural_key)
    CASE_NAMES = [p.name for p in found]
    if not CASE_NAMES:
        raise SystemExit(f"No case folders matching '{CASE_GLOB}' (with constant/) found in {HERE}.")
print("Cases: " + ", ".join(CASE_NAMES))

labels = CASE_LABELS or CASE_NAMES
if len(labels) != len(CASE_NAMES):
    raise SystemExit(f"CASE_LABELS has {len(labels)} entries but there are {len(CASE_NAMES)} cases "
                     f"({CASE_NAMES}).")

_compute_src = None


def compute_source():
    """Source of sectionalLoading.py cut before its plotting section (loaded once, on demand)."""
    global _compute_src
    if _compute_src is None:
        path = None
        for cand in [HERE / SCRIPT_NAME] + [find_case(n) / SCRIPT_NAME for n in CASE_NAMES]:
            if cand.exists():
                path = cand
                break
        if path is None:
            raise SystemExit(f"{SCRIPT_NAME} not found in {HERE} or in any case folder "
                             f"(needed because some results are not computed yet).")
        print(f"Using {path}")
        src = path.read_text(encoding="utf-8")
        cut = src.find("# ---------------- Pass 2")
        if cut < 0:
            raise SystemExit(f"Could not find the 'Pass 2' marker in {path}.")
        _compute_src = (src[:cut], path)
    return _compute_src


def run_case(case_dir, patches, out_name):
    """Run sectionalLoading.py (compute part) for one case/patch; returns its namespace."""
    code, path = compute_source()
    code, n1 = re.subn(r"^PATCH_NAMES\s*=.*$", f"PATCH_NAMES = {patches!r}", code, flags=re.M)
    code, n2 = re.subn(r"^OUTPUT_NAME\s*=.*$", f"OUTPUT_NAME = {out_name!r}", code, flags=re.M)
    if n1 != 1 or n2 != 1:
        raise SystemExit("Could not find the PATCH_NAMES / OUTPUT_NAME lines in sectionalLoading.py.")
    ns = {"__name__": "__main__", "__file__": str(case_dir / SCRIPT_NAME)}
    exec(compile(code, str(path), "exec"), ns)
    return ns


def from_csv(csv_path):
    df = pd.read_csv(csv_path)
    piv = df.pivot(index="timestep", columns="segment", values="Thrust").sort_index()
    allt = piv.to_numpy()
    return {
        "all": allt,
        # plain mean over the stored steps (equals the angle-weighted mean for uniform spacing)
        "mean": allt.mean(axis=0),
        "n_seg": allt.shape[1],
        "s_min": float(df["s_in"].min()), "s_max": float(df["s_out"].max()),
        "mean_total": float(allt.mean(axis=0).sum()),
        "source": "csv",
    }


# data[rotor][case] = dict(...)
data = {rotor: {} for rotor in ROTORS}
for name in CASE_NAMES:
    case_dir = find_case(name)
    for rotor, patches in ROTORS.items():
        out_name = OUTPUT_PATTERN.format(rotor=rotor)
        csv_path = case_dir / "postProcessing" / out_name / "segment_forces.csv"
        print("\n" + "=" * 90 + f"\n  {name} / {rotor} ({patches})\n" + "=" * 90)
        if csv_path.exists() and not FORCE_RECOMPUTE:
            print(f"Existing results found, not recomputing:\n  {csv_path}")
            data[rotor][name] = from_csv(csv_path)
            continue
        try:
            ns = run_case(case_dir, patches, out_name)
        except SystemExit as e:
            print(f"!! {name}/{rotor} skipped: {e}")
            continue
        all_thrust = np.array([r["thrust"] for r in ns["results"]])
        data[rotor][name] = {
            "all": all_thrust,
            "mean": ns["wmean"](all_thrust),          # angle-weighted, as in sectionalLoading.py
            "n_seg": ns["N_SEG"],
            "s_min": ns["S_MIN"], "s_max": ns["S_MAX"],
            "mean_total": ns["mean_thrust"],
            "source": "computed",
        }
        del ns

if not any(data[r] for r in data):
    raise SystemExit("No case could be processed.")

n_segs = {d["n_seg"] for r in data.values() for d in r.values()}
if len(n_segs) != 1:
    raise SystemExit(f"Cases use different numbers of segments: {n_segs}")
N_SEG = n_segs.pop()
seg_x = np.arange(N_SEG) + 0.5


# ------------------------------- Plot -------------------------------
def latex_ok():
    if shutil.which("latex") is None or shutil.which("dvipng") is None:
        return False
    try:
        with matplotlib.rc_context({"text.usetex": True}):
            f = plt.figure(figsize=(1, 1))
            f.text(0.5, 0.5, r"$y/R$")
            f.canvas.draw()
            plt.close(f)
        return True
    except Exception:
        return False


use_latex = bool(USE_LATEX) and latex_ok()
if USE_LATEX and not use_latex:
    print("LaTeX not available: using plain text mode.")
if use_latex:
    RC = {"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
          "font.size": 18, "axes.labelsize": 18, "legend.fontsize": 16,
          "xtick.labelsize": 16, "ytick.labelsize": 16}
else:
    RC = {"text.usetex": False, "font.size": 12, "axes.labelsize": 13}


def esc(t):
    return t.replace("_", r"\_") if use_latex else t


colors = plt.get_cmap("tab10")(np.arange(len(CASE_NAMES)) % 10)    # same colour per case in every panel
suffix = "_".join(ROTORS)
out_dir = HERE / "postProcessing" / COMPARE_NAME
out_dir.mkdir(parents=True, exist_ok=True)

vals = [(d["all"] if PLOT_ALL_TIMESTEPS else d["mean"]) for r in data.values() for d in r.values()]
ymin = min(0.0, min(v.min() for v in vals)) * 1.05
ymax = max(0.0, max(v.max() for v in vals)) * 1.05

# rows follow PLOT_ORDER; any rotor not listed is appended at the bottom
plot_rotors = [r for r in PLOT_ORDER if r in ROTORS] + [r for r in ROTORS if r not in PLOT_ORDER]
n_pan = len(plot_rotors)
n_col = 2 if ZOOM else 1
ratios = [2.2, 1.0] if ZOOM else [1.0]


def draw(ax, rotor, ms):
    for idx, name in enumerate(CASE_NAMES):
        d = data[rotor].get(name)
        if d is None:
            continue
        col = colors[idx]
        if PLOT_ALL_TIMESTEPS:
            for row in d["all"]:
                ax.plot(seg_x, row, linestyle="None", marker="o", markersize=ms * 0.4,
                        color=col, alpha=0.25, zorder=2, label="_nolegend_")
        ax.plot(seg_x, d["mean"], marker="o", markersize=ms, markerfacecolor=col,
                markeredgecolor=col, color=col, linestyle="-" if CONNECT_DOTS else "None",
                linewidth=LINE_WIDTH, zorder=3, label=esc(labels[idx]))
    ax.grid(False)


with matplotlib.rc_context(RC):
    fig, axes = plt.subplots(n_pan, n_col, figsize=(8 + (4.5 if ZOOM else 0), 5.5 * n_pan),
                             gridspec_kw={"width_ratios": ratios}, squeeze=False)
    mains = [axes[i][0] for i in range(n_pan)]
    for ax in mains[1:]:
        ax.sharey(mains[0])
    for i, rotor in enumerate(plot_rotors):
        ax = mains[i]
        draw(ax, rotor, MARKER_SIZE)
        ax.set_xlabel(f"Segment number (0 and {N_SEG}: rotor tips)")
        ax.set_xlim(0, N_SEG)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(np.arange(0, N_SEG + 1, 5))
        ax.set_ylabel("Segment thrust (N)")
        ax.set_title(f"Sectional thrust, {rotor} rotor (time-averaged)")
        ax.legend(ncol=1)
        if ZOOM:
            zy = ZOOM_Y[rotor]
            ax.add_patch(Rectangle((ZOOM_SEG[0], zy[0]), ZOOM_SEG[1] - ZOOM_SEG[0], zy[1] - zy[0],
                                   fill=False, ls="--", lw=1.1, ec="k", zorder=5))
            az = axes[i][1]
            draw(az, rotor, MARKER_SIZE * 1.3)
            az.set_xlim(*ZOOM_SEG)
            az.set_ylim(*zy)
            az.set_xticks(np.arange(ZOOM_SEG[0], ZOOM_SEG[1] + 1, 5))
            az.set_xlabel("Segment number")
            az.set_title(f"Zoom: segments {ZOOM_SEG[0]}-{ZOOM_SEG[1]}")
            for sp in az.spines.values():             # same dashed frame as the box on the main plot
                sp.set_linestyle("--")
    fig.tight_layout()

    png = out_dir / f"{COMPARE_NAME}_{suffix}.png"
    try:
        fig.savefig(png, dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / f"{COMPARE_NAME}_{suffix}.eps", bbox_inches="tight")
    except OSError:
        png = out_dir / f"{COMPARE_NAME}_{suffix}_{int(time.time())}.png"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        print("Output file locked; saved under a new name.")
    if SHOW_FIGURE:
        plt.show()
    plt.close(fig)

# Table of the plotted values
df = pd.DataFrame({"segment": np.arange(1, N_SEG + 1)})
for rotor in ROTORS:
    for name in CASE_NAMES:
        if name in data[rotor]:
            df[f"{rotor}_{name}_mean_thrust_N"] = data[rotor][name]["mean"]
csv_out = out_dir / f"{COMPARE_NAME}_{suffix}.csv"
try:
    df.to_csv(csv_out, index=False)
except OSError:
    csv_out = out_dir / f"{COMPARE_NAME}_{suffix}_{int(time.time())}.csv"
    df.to_csv(csv_out, index=False)

print("\nSummary (mean total thrust of the patch):")
for rotor in ROTORS:
    for name in CASE_NAMES:
        d = data[rotor].get(name)
        if d:
            print(f"  {rotor:<7} {name:<10} {d['mean_total']:8.4f} N   "
                  f"s = [{d['s_min']:+.4f}, {d['s_max']:+.4f}] m   ({d['source']})")
print(f"\nSaved: {png} (+ .eps)\n       {csv_out}")
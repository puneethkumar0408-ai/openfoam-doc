# ============================================================
# COMBINED FIGURE PER ROTOR:  vorticity (top)  +  sectional thrust (bottom)
#
# Both panels share the same horizontal axis, s/R = z'/R (spanwise, rotor
# frame), with identical width, so segments and vortices line up. A second
# axis on top of the thrust panel gives the segment number.
#
# Inputs:
#   1) sectional loading, one per rotor: postProcessing/<dir>/segment_forces.csv
#      - if one already exists it is reused (not recomputed);
#      - otherwise sectionalLoading.py (in the case folder) is run for that
#        rotor, with its own PATCH_NAMES / OUTPUT_NAME for the run.
#   2) rotating-plane vorticity samples already made, per rotor (vtk_dir):
#        <vtk_dir>/<time>/<SURFACE>.vtk   (never re-sampled here)
#
# Output: postProcessing/SectionalThrust_Vorticity_RotorFrame/<frame>/ (new
# folder and file names; earlier results are never written to).
#
# Skipping: any combined PNG that already exists is skipped, and so is a
# video that exists when no new frame was made (set OVERWRITE = True to redo).
# Times present in only one of the two data sets are skipped with a message.
#
# Keep refVorPlot.py (= vorticity_rotframe.py) in the same folder; its
# functions are reused.
# ============================================================
import matplotlib
matplotlib.use("Agg")

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

try:                               # your renamed copy first
    import refVorPlot as vr
except ImportError:                # original file name
    import vorticity_rotframe as vr

# ---------------- Settings ----------------
try:
    CASE_DIR = Path(__file__).resolve().parent
except NameError:
    CASE_DIR = Path.cwd()
POST_DIR = CASE_DIR / "postProcessing"

SURFACE = "planeX003"
OMEGA = 523.59                     # rad/s, same value as in the other scripts

# frame name -> settings
#   omega       : rotor angular velocity about +y [rad/s]
#   loading_dir : OUTPUT_NAME used by sectionalLoading.py for that rotor
#   flip_s      : True if segment 0 (tip at s = S_MIN) lies at NEGATIVE z' ...
#                 see note below
ROTORS = {
    "top": dict(
        omega=+OMEGA, flip_s=False,
        patch_names=["wallsTop"],                 # blade patch for sectionalLoading.py
        loading_dirs=["topRotor_force_plots",     # existing results are searched in order,
                      "SectionalLoading_top"],    # the LAST name is created if none has a CSV
        vtk_dir=POST_DIR / "samplePlane_top",     # rotating-plane vorticity samples
    ),
    "bottom": dict(
        omega=-OMEGA, flip_s=False,
        patch_names=["wallsBottom"],              # <-- SET to your bottom-rotor patch name
        loading_dirs=["bottomRotor_force_plots", "SectionalLoading_bottom"],
        vtk_dir=POST_DIR / "samplePlane_bottom",
    ),
}
# Path of your sectional-loading script. None = search automatically (this
# folder, its parent, then any *ectional*.py there). Or set it explicitly, e.g.
#   SECTIONAL_SCRIPT = Path("/mnt/e/path/to/sectionalLoading.py")
SECTIONAL_SCRIPT = None
RUN_SECTIONAL_IF_MISSING = True    # run sectionalLoading.py when no segment_forces.csv exists
# Horizontal position used for a segment: x = s / R  (flip_s False)  or  -s / R
# (flip_s True). s is measured along the blade from the hub, which sits at the
# origin, and the blade is assumed to lie along z' in the rotor frame (angle
# +/-90 deg in the "Rotor tip-to-tip axis" printout of sectionalLoading.py at
# the first time). If the thrust bars look mirrored against the vortices, set
# flip_s = True.

COMPONENT = "x"                    # vorticity component of the rotor frame
ROTATE_COMPONENTS = True
SHADING, BLEND = "blend", 0.1
SMOOTH_PASSES, SMOOTH_STRENGTH = 3, 0.5   # 3 passes @ 0.5
USE_LATEX = True

T_MIN, T_MAX = None, None
TIME_TOL = 1e-9                    # s, tolerance when matching thrust and vorticity times
GUIDE_EVERY = 10                   # dotted guide line every N segments in both panels (0 = off)

SHOW_BARS = True
BAR_COLOR, BAR_EDGE, BAR_EDGE_WIDTH = "#bdd7e7", "#2171b5", 1.0
MEAN_LINE_WIDTH = 1.2

FIG_SIZE = (9.0, 10.4)               # px at DPI 150 must be even (video)
DPI = 150
MAKE_VIDEO = True
FPS = 5
OVERWRITE = False                  # False: skip existing PNG / MP4

# Results go into their own new folder, with their own file-name prefix, so
# nothing generated earlier can be overwritten. Change RESULTS_NAME / PREFIX
# to start a fresh set (e.g. after changing settings).
RESULTS_NAME = "SectionalThrust_Vorticity_RotorFrame"
FILE_PREFIX = "vorticity_thrust"
OUTPUT_ROOT = POST_DIR / RESULTS_NAME

# Folders / names written by the earlier scripts: never used for output here.
PROTECTED = {"Vorticity_Plots", "Vorticity_Plots_RotFrame", "samplePlane",
             "samplePlane_top", "samplePlane_bottom",
             "topRotor_force_plots", "bottomRotor_force_plots"}
if RESULTS_NAME in PROTECTED:
    raise SystemExit(f"RESULTS_NAME '{RESULTS_NAME}' is used by an earlier "
                     f"result set; choose a new name.")


# ---------------- Sectional thrust data ----------------
def find_loading_csv(loading_dirs):
    """First existing segment_forces.csv among the candidate folders."""
    for name in loading_dirs:
        folder = POST_DIR / name
        csv = folder / "segment_forces.csv"
        if csv.is_file():
            return csv
        alts = sorted(folder.glob("segment_forces_*.csv"),
                      key=lambda p: p.stat().st_mtime)
        if alts:
            return alts[-1]
    return None


def locate_sectional_script():
    if SECTIONAL_SCRIPT is not None:
        p = Path(SECTIONAL_SCRIPT)
        if p.is_file():
            return p
        raise FileNotFoundError(f"SECTIONAL_SCRIPT = {p} does not exist.")
    me = Path(__file__).resolve().name if "__file__" in globals() else ""
    searched = []
    for folder in (CASE_DIR, CASE_DIR.parent):
        exact = folder / "sectionalLoading.py"
        searched.append(str(exact))
        if exact.is_file():
            return exact
        hits = [h for h in sorted(folder.glob("*ectional*.py")) if h.name != me]
        if hits:
            print(f"  Using {hits[0]} as the sectional-loading script")
            return hits[0]
    raise FileNotFoundError(
        "sectionalLoading.py not found. Looked for it (and *ectional*.py) in: "
        + ", ".join(sorted({str(Path(x).parent) for x in searched}))
        + ". Copy it there or set SECTIONAL_SCRIPT at the top of this script.")


def ask_thrust_target(frame, default):
    """Ask for the thrust target [N] of this rotor, every run. Enter keeps the
    value found in sectionalLoading.py (also used when no keyboard is attached)."""
    hint = f" [Enter = {default}]" if default is not None else ""
    while True:
        try:
            raw = input(f"  Thrust target for the {frame} rotor in N{hint}: ").strip()
        except EOFError:
            raw = ""
        if not raw:
            if default is not None:
                return default
            print("  A number is required.")
            continue
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
        print("  Please enter a positive number, e.g. 2.829")


def run_sectional_loading(patch_names, output_name, frame="rotor"):
    """Run sectionalLoading.py for one rotor, with PATCH_NAMES / OUTPUT_NAME /
    THRUST_TARGET replaced (the file on disk is not modified)."""
    script = locate_sectional_script()
    src = script.read_text()
    m = re.search(r"^THRUST_TARGET\s*=\s*([^\s#]+)", src, flags=re.M)
    if not m:
        raise RuntimeError(f"Could not find the THRUST_TARGET line in {script.name}")
    target = ask_thrust_target(frame, m.group(1))
    src = re.sub(r"^(THRUST_TARGET\s*=\s*)[^\s#]+", lambda mm: mm.group(1) + repr(target),
                 src, count=1, flags=re.M)
    src, n1 = re.subn(r"^PATCH_NAMES\s*=.*$", f"PATCH_NAMES = {list(patch_names)!r}",
                      src, count=1, flags=re.M)
    src, n2 = re.subn(r"^OUTPUT_NAME\s*=.*$", f"OUTPUT_NAME = {output_name!r}",
                      src, count=1, flags=re.M)
    if not (n1 and n2):
        raise RuntimeError(f"Could not find PATCH_NAMES / OUTPUT_NAME lines in {script.name}")
    fake_file = str(CASE_DIR / "sectionalLoading.py")
    runner = ("import sys; exec(compile(sys.stdin.read(), %r, 'exec'), "
              "{'__file__': %r, '__name__': '__main__'})" % (fake_file, fake_file))
    print(f"  Running sectionalLoading.py (patch {list(patch_names)}, "
          f"output postProcessing/{output_name}) ...")
    subprocess.run([sys.executable, "-c", runner], input=src, text=True,
                   check=True, cwd=str(CASE_DIR))


def ensure_loading(cfg, frame):
    """Return the path of segment_forces.csv, generating it if needed."""
    csv = find_loading_csv(cfg["loading_dirs"])
    if csv is not None:
        print(f"  Sectional loading found, skipping its calculation: {csv}")
        return csv
    if not RUN_SECTIONAL_IF_MISSING:
        raise FileNotFoundError(
            f"No segment_forces.csv in {cfg['loading_dirs']} (RUN_SECTIONAL_IF_MISSING is False)")
    run_sectional_loading(cfg["patch_names"], cfg["loading_dirs"][-1], frame)
    csv = find_loading_csv(cfg["loading_dirs"])
    if csv is None:
        raise FileNotFoundError("sectionalLoading.py finished but wrote no segment_forces.csv")
    return csv


def load_loading(csv):
    """Read segment_forces.csv written by sectionalLoading.py."""
    csv = Path(csv)
    df = pd.read_csv(csv)
    times, thrust = [], []
    for t, sub in df.groupby("time"):
        sub = sub.sort_values("segment")
        times.append(float(t))
        thrust.append(sub["Thrust"].to_numpy())
    first = df[df["time"] == df["time"].min()].sort_values("segment")
    edges = np.append(first["s_in"].to_numpy(), first["s_out"].to_numpy()[-1])
    return dict(times=np.array(times), thrust=np.array(thrust),
                s_edges=edges, n_seg=len(first), csv=csv)


def nearest_index(times, t):
    k = int(np.argmin(np.abs(times - t)))
    return k if abs(times[k] - t) <= TIME_TOL else None


# ---------------- Text mode ----------------
use_latex = bool(USE_LATEX)
if use_latex:
    try:
        vr.check_latex()
        plt.rcParams["text.latex.preamble"] = r"\usepackage{bm}"
    except Exception as exc:
        print(f"LaTeX not available ({exc}); using plain text.")
        use_latex = False
plt.rcParams["text.usetex"] = use_latex


# ---------------- Plot function (embedded copy) ----------------
# Same as plot_sampled_plane() in the latest refVorPlot.py / vorticity_rotframe.py,
# with the extra `external=(fig, ax, cax)` option used for the combined figure.
# It is embedded so the script works with ANY version of refVorPlot.py: the
# function is re-bound to that module's namespace (smooth_field, CMAP, XLIM, ...).
import types

def _plot_vorticity_impl(filename, scalar_name="vorticity", save_path=None,
                       show=True, use_latex=True, dpi=300, time_label=None,
                       shading="gouraud", blend=0.3,
                       smooth_passes=0, smooth_strength=0.5,
                       omega_s=0.0, time_value=0.0, frame_name=None,
                       component="x", rotate_components=True,
                       rotor_fixed_plane=True, external=None):
    """Plot one component of the vorticity, seen from a rotating frame,
    on a sampled plane (x = const, fixed in the lab frame).

    omega_s           : frame angular velocity about +y [rad/s]
                        (+523.59 top rotor, -523.59 bottom rotor, 0 = lab frame)
    time_value        : simulation time [s] (sets the rotation angle)
    frame_name        : text for the title, e.g. "top rotor frame"
    component         : "x", "y" or "z" of the frame vorticity
    rotate_components : True  -> components in the rotor basis (x', y', z'),
                                 as in RotationalSlice.py
                        False -> only the -2*Omega shift, lab axes kept
                        (the y component is the same either way)

    rotor_fixed_plane : True -> the file was sampled on a plane that rotates
                        with the rotor (x' = const in the rotor frame; made by
                        rotating_plane_sampling.py). Points are rotated into
                        the rotor frame, p' = R_y(-omega_s*t) p, so the plane
                        is plotted flat in (z', y).
                        False -> static lab plane, lab coordinates.

    external          : None -> create, save and close its own figure.
                        (fig, ax, cax) -> draw onto those axes (colourbar in
                        cax) and return without saving; used by
                        combined_sectional_vorticity.py.

    Horizontal axis: OpenFOAM z / R   (labelled y/R, as in the earlier script)
    Vertical axis  : OpenFOAM y / R   (labelled z/R)

    shading:
      "flat"    - one colour per triangle (cell data is always drawn this way
                  unless shading == "blend")
      "gouraud" - smooth interpolation (point data only)
      "blend"   - opaque flat layer + Gouraud layer drawn with alpha = blend.
                  blend = 0 -> fully flat, blend = 1 -> fully Gouraud.
                  Works for both point data and cell data (cell data is
                  averaged to the points for the Gouraud layer).

    smooth_passes / smooth_strength:
      Neighbour-averaging noise reduction applied to the data before plotting.
      new = (1 - strength) * old + strength * mean(neighbours), repeated
      `smooth_passes` times (0 = off). Same setting should be used for every
      frame of a video.
    """
    filename = Path(filename)
    if save_path is None:
        save_path = filename.with_suffix(".png")
    save_path = Path(save_path)
    blend = float(np.clip(blend, 0.0, 1.0))

    mesh = pv.read(str(filename))

    # Find the field (case-insensitive, e.g. "vorticity" / "Vorticity")
    def find_array(data):
        for name in data.keys():
            if name.lower() == scalar_name.lower():
                return name
        return None

    # Prefer cell data (true cell values, sharpest); otherwise point data
    cell_name = find_array(mesh.cell_data)
    point_name = find_array(mesh.point_data)
    if cell_name is None and point_name is None:
        raise KeyError(
            f"'{scalar_name}' not found in {filename.name}. "
            f"Point arrays: {list(mesh.point_data.keys())}, "
            f"cell arrays: {list(mesh.cell_data.keys())}"
        )
    use_cell = cell_name is not None

    comp_index = {"x": 0, "y": 1, "z": 2}[component.lower()]

    def frame_component(arr):
        w = vorticity_in_rotor_frame(arr, omega_s, time_value,
                                     rotate_components)
        return w[:, comp_index]

    # Triangulated surface (cutting planes are usually triangles already)
    tri = mesh if mesh.is_all_triangles else mesh.triangulate()
    pts = np.asarray(tri.points)
    faces = np.asarray(tri.faces).reshape(-1, 4)[:, 1:]

    cell_values = None    # one value per triangle
    point_values = None   # one value per point
    if use_cell:
        cell_values = frame_component(tri.cell_data[cell_name])
        if shading == "blend":
            # Average cell values onto the points for the Gouraud layer
            tri_pd = tri.cell_data_to_point_data()
            point_values = frame_component(tri_pd.point_data[cell_name])
    else:
        point_values = frame_component(tri.point_data[point_name])

    # Noise reduction on the full surface (before cropping to the window)
    if smooth_passes > 0 and smooth_strength > 0:
        if cell_values is not None:
            cell_values = smooth_field(cell_values, faces, len(pts), "cell",
                                       smooth_passes, smooth_strength)
        if point_values is not None:
            point_values = smooth_field(point_values, faces, len(pts), "point",
                                        smooth_passes, smooth_strength)

    if rotor_fixed_plane:
        th = -omega_s * time_value
        pts = pts @ np.array([[np.cos(th), 0.0, np.sin(th)],
                              [0.0,        1.0, 0.0],
                              [-np.sin(th), 0.0, np.cos(th)]]).T
    h = pts[:, 2] / R          # horizontal: z' / R
    v = pts[:, 1] / R          # vertical  : y / R

    # Keep only triangles that touch the plotted window (+ margin);
    # nothing visible is removed.
    pad_x = 0.05 * (XLIM[1] - XLIM[0])
    pad_y = 0.05 * (YLIM[1] - YLIM[0])
    inside = (
        (h >= XLIM[0] - pad_x) & (h <= XLIM[1] + pad_x)
        & (v >= YLIM[0] - pad_y) & (v <= YLIM[1] + pad_y)
    )
    keep = inside[faces].any(axis=1)
    faces = faces[keep]
    if cell_values is not None:
        cell_values = cell_values[keep]

    # Per-triangle values for the flat layer
    if cell_values is not None:
        flat_values = cell_values
    else:
        flat_values = point_values[faces].mean(axis=1)

    if shading == "blend":
        mode = f"blend {blend:.2f} ({'cell' if use_cell else 'point'} data)"
    elif use_cell:
        mode = "cell data, flat"
    else:
        mode = "point data, " + shading
    if smooth_passes > 0 and smooth_strength > 0:
        mode += f", smoothed {smooth_passes}x @ {smooth_strength:.2f}"
    print(f"  Points: {len(pts)}  Triangles plotted: {len(faces)}  ({mode})")

    triang = Triangulation(h, v, faces)

    plt.rcParams["text.usetex"] = use_latex
    comp_sym = component.lower() + ("'" if rotate_components else "")
    frame_txt = f" ({frame_name})" if frame_name else ""
    if use_latex:
        check_latex()
        plt.rcParams["text.latex.preamble"] = r"\usepackage{bm}"
        cbar_label = (r"\textbf{Vorticity $\boldsymbol{\omega_{" + comp_sym
                      + r"}}$ [1/s]}")
        title = r"\textbf{Vorticity Field" + frame_txt + r"}"
        if time_label is not None:
            title = (r"\textbf{Vorticity Field" + frame_txt
                     + r", $t = " + time_label + r"$ s}")
    else:
        cbar_label = rf"Vorticity $\omega_{{{comp_sym}}}$ [1/s]"
        title = "Vorticity Field" + frame_txt
        if time_label is not None:
            title += f", t = {time_label} s"

    if external is None:
        fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        cax = None
    else:
        fig, ax, cax = external

    flat_kwargs = dict(cmap=CMAP, vmin=VMIN, vmax=VMAX, edgecolors="face",
                       linewidth=0.0, antialiased=False)

    if shading == "blend":
        # Opaque flat layer underneath
        pcm = ax.tripcolor(triang, facecolors=flat_values, **flat_kwargs)
        # Partially transparent Gouraud layer on top
        if blend > 0:
            ax.tripcolor(triang, point_values, shading="gouraud",
                         cmap=CMAP, vmin=VMIN, vmax=VMAX, alpha=blend)
    elif use_cell or shading == "flat":
        pcm = ax.tripcolor(triang, facecolors=flat_values, **flat_kwargs)
    else:
        pcm = ax.tripcolor(triang, point_values, shading="gouraud",
                           cmap=CMAP, vmin=VMIN, vmax=VMAX)

    if cax is not None:
        cbar = fig.colorbar(pcm, cax=cax)
    else:
        cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label(cbar_label, fontsize=15)
    cbar.ax.tick_params(labelsize=15)

    # NOTE: horizontal axis is OpenFOAM z/R, vertical is OpenFOAM y/R;
    # labels are intentionally swapped to match the earlier script.
    ax.set_xlabel("y/R", fontsize=15)
    ax.set_ylabel("z/R", fontsize=15)
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.tick_params(labelsize=14)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    if external is None:
        fig.tight_layout()
        fig.savefig(save_path, dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)
    del mesh, tri, pts, faces, triang, flat_values, point_values, cell_values
    gc.collect()


_NEEDED = ["smooth_field", "vorticity_in_rotor_frame", "check_latex", "CMAP", "VMIN",
           "VMAX", "XLIM", "YLIM", "R", "pv", "Triangulation", "plt", "np", "gc",
           "Path"]
_missing = [n for n in _NEEDED if not hasattr(vr, n)]
if _missing:
    raise SystemExit(f"{Path(vr.__file__).name} lacks {_missing}; use the "
                     f"latest refVorPlot.py / vorticity_rotframe.py from this conversation.")
plot_vorticity = types.FunctionType(_plot_vorticity_impl.__code__, vr.__dict__,
                                    "plot_vorticity", _plot_vorticity_impl.__defaults__,
                                    _plot_vorticity_impl.__closure__)


# ---------------- One combined figure ----------------
def make_combined(vtk_file, t_value, t_name, frame, cfg, load, k, out_png):
    s_edges = load["s_edges"]
    n_seg = load["n_seg"]
    s_mid = 0.5 * (s_edges[:-1] + s_edges[1:])
    ds = np.diff(s_edges)
    sign = -1.0 if cfg["flip_s"] else 1.0
    x_seg = sign * s_mid / vr.R
    width = ds / vr.R

    thrust_all = load["thrust"]
    mean_thrust = thrust_all.mean(axis=0)
    ymin = min(0.0, thrust_all.min()) * 1.05
    ymax = max(0.0, thrust_all.max()) * 1.05

    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 0.035],
                  height_ratios=[1.45, 1.0], left=0.11, right=0.92,
                  top=0.86, bottom=0.07, hspace=0.10, wspace=0.03)
    ax_vor = fig.add_subplot(gs[0, 0])      # vorticity on TOP (colourbar beside it)
    cax = fig.add_subplot(gs[0, 1])
    ax_thr = fig.add_subplot(gs[1, 0])      # sectional thrust at the BOTTOM

    # ---- top: vorticity (rotor frame, rotor-fixed plane) ----
    plot_vorticity(
        filename=vtk_file, scalar_name="vorticity", show=False,
        use_latex=use_latex, time_label=None, shading=SHADING, blend=BLEND,
        smooth_passes=SMOOTH_PASSES, smooth_strength=SMOOTH_STRENGTH,
        omega_s=cfg["omega"], time_value=t_value,
        frame_name=f"{frame} rotor frame", component=COMPONENT,
        rotate_components=ROTATE_COMPONENTS, rotor_fixed_plane=True,
        external=(fig, ax_vor, cax),
    )
    ax_vor.set_title("")               # one figure title instead
    ax_vor.set_xlabel("")              # x label / numbers live on the thrust panel
    ax_vor.tick_params(labelbottom=False)

    # ---- bottom: sectional thrust ----
    if SHOW_BARS:
        ax_thr.bar(x_seg, thrust_all[k], width=width, color=BAR_COLOR,
                   edgecolor=BAR_EDGE, linewidth=BAR_EDGE_WIDTH, zorder=1,
                   label="segment thrust")
    ax_thr.plot(x_seg, thrust_all[k], "o", ms=2, color="k", zorder=3)
    ax_thr.plot(x_seg, mean_thrust, ":", lw=MEAN_LINE_WIDTH, color="k",
                zorder=4, label="mean over time")
    ax_thr.set_ylim(ymin, ymax)
    ax_thr.set_ylabel("Segment thrust (N)", fontsize=15)
    ax_thr.tick_params(labelsize=14)
    ax_thr.set_xlabel("y/R", fontsize=15)
    ax_thr.legend(loc="upper right", fontsize=12)
    for spine in ax_thr.spines.values():
        spine.set_linewidth(1.2)

    # segment number on a second axis above the vorticity panel (top of figure)
    def to_seg(x):
        return (sign * np.asarray(x) * vr.R - s_edges[0]) \
            / (s_edges[-1] - s_edges[0]) * n_seg

    def from_seg(n):
        return sign * (np.asarray(n) / n_seg * (s_edges[-1] - s_edges[0])
                       + s_edges[0]) / vr.R

    sec = ax_vor.secondary_xaxis("top", functions=(to_seg, from_seg))
    sec.set_xlabel("Segment number", fontsize=15)
    sec.set_xticks(np.arange(0, n_seg + 1, 10))
    sec.tick_params(labelsize=14)

    # identical horizontal range and width for both panels
    ax_thr.set_xlim(vr.XLIM)
    ax_vor.set_xlim(vr.XLIM)

    # dotted guide lines at segment boundaries, same x in both panels
    if GUIDE_EVERY:
        for n in range(0, n_seg + 1, GUIDE_EVERY):
            xg = float(from_seg(n))
            if vr.XLIM[0] <= xg <= vr.XLIM[1]:
                for ax in (ax_thr, ax_vor):
                    ax.axvline(xg, color="0.45", lw=0.6, ls=":", zorder=5,
                               alpha=0.8)

    fig.suptitle(rf"{frame.capitalize()} rotor, $t = {t_name}$ s",
                 fontsize=16, fontweight="bold", y=0.975)
    fig.savefig(out_png, dpi=DPI)      # no bbox_inches: all frames same size
    plt.close(fig)


# ---------------- Main ----------------
if __name__ == "__main__":
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for frame, cfg in ROTORS.items():
        print(f"\n=== {frame} rotor (omega = {cfg['omega']:+.2f} rad/s) ===")
        try:
            load = load_loading(ensure_loading(cfg, frame))
        except (FileNotFoundError, subprocess.CalledProcessError, RuntimeError) as exc:
            print(f"  SKIPPED (sectional loading unavailable): {exc}")
            continue
        print(f"  Thrust data: {load['csv']}  ({len(load['times'])} times, "
              f"{load['n_seg']} segments)")

        vtk_dir = cfg["vtk_dir"]
        items = vr.find_sampled_files(vtk_dir, SURFACE, T_MIN, T_MAX)
        if not items:
            found = sorted(d.name for d in POST_DIR.iterdir() if d.is_dir())
            print(f"  SKIPPED: no {SURFACE}.vtk files in {vtk_dir}.\n"
                  f"  Folders in postProcessing: {found}\n"
                  f"  Set vtk_dir (and SURFACE) to where your vorticity planes are.")
            continue

        out_dir = OUTPUT_ROOT / frame
        out_dir.mkdir(parents=True, exist_ok=True)
        frames, n_new = [], 0
        for t_value, t_name, vtk_file in items:
            k = nearest_index(load["times"], t_value)
            if k is None:
                print(f"  t = {t_name}: no matching thrust time, skipped")
                continue
            out_png = out_dir / f"{FILE_PREFIX}_{frame}_t{t_name}.png"
            frames.append(out_png)
            if out_png.exists() and not OVERWRITE:
                print(f"  t = {t_name}: exists, skipping")
                continue
            print(f"  t = {t_name}: plotting")
            make_combined(vtk_file, t_value, t_name, frame, cfg, load, k,
                          out_png)
            n_new += 1

        if MAKE_VIDEO and frames:
            video = out_dir / f"{FILE_PREFIX}_{frame}.mp4"
            if video.exists() and n_new == 0 and not OVERWRITE:
                print(f"  Video exists, skipping: {video.name}")
            else:
                vr.make_video(frames, video, fps=FPS)

    print("\nDone. Output in:", OUTPUT_ROOT)

"""
Time-averaged velocity on two Y-normal planes, 2 cm downstream of each rotor, to show swirl recovery
of a coaxial contra-rotating pair.

Run from the parent directory that contains the case folders:
    python swirlPlanes.py

For every case (auto-detected "case*" folders with a constant/ directory) it
  1. finds the rotor centre height (y) and diameter D from the rotor patches (wallsTop / wallsBottom),
  2. cuts the mesh with the plane  y = y_rotor + PLANE_SIDE * PLANE_OFFSET  for each rotor,
  3. for every selected time directory, samples U on a fixed regular grid (1.5 D wide) on each plane
     (needed because the mesh rotates: averaging has to be done on a fixed grid, not cell by cell),
  4. averages the grids over time and plots both planes side by side:
     colour = in-plane velocity magnitude sqrt(Ux^2 + Uz^2) (the swirl), arrows = (Ux, Uz),
  5. writes into <case>/postProcessing/<OUTPUT_NAME>/ :
        swirl_planes.png / .eps      the figure
        swirl_planes_data.npz        the averaged grids (re-used on the next run, see FORCE_RECOMPUTE)
        swirl_summary.csv            disc-averaged numbers incl. the swirl recovery

The OpenFOAM file reader of sectionalLoading.py is re-used (it is not modified and must be found in
this folder or inside a case folder). The case has to be reconstructed (not decomposed).
"""
import fnmatch
import gc
import gzip
import itertools
import json
import re
import shutil
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.tri import Triangulation, LinearTriInterpolator

# ------------------------------- User settings -------------------------------
CASE_NAMES = None             # None = auto-detect folders matching CASE_GLOB that contain constant/
CASE_GLOB = "case*"           # e.g. "case[2-5]" to restrict to case2..case5
CASE_LABELS = None            # figure titles, e.g. ["Case 1", "Case 2", "Case 3", "Case 4"]; None = folder names

ROTOR_PATCHES = {"top": "wallsTop", "bottom": "wallsBottom"}   # rotor name -> patch name
PLANE_OFFSET = 0.02           # m, distance of each plane from the rotor centre
PLANE_SIDE = -1               # -1: plane on the -Y side of the rotor (downstream if thrust is +Y), +1: on the +Y side
HUB_XZ = (0.0, 0.0)           # rotor axis position (x, z), as hub_x, hub_z in sectionalLoading.py
PLOT_HALF_WIDTH_D = 0.75      # plot window = +-0.75 D around the axis, i.e. 1.5 D wide in x and z
NGRID = 301                   # grid points per direction

QUANTITY = "inplane"          # "inplane" = sqrt(Ux^2+Uz^2) | "Ux" | "Uz" | "Uy"
CLIM = None                   # (vmin, vmax) in m/s; None = automatic, SAME for all cases and both planes
SHOW_VECTORS = True           # arrows of the in-plane velocity (Ux, Uz)
VECTOR_COUNT = 16             # arrows per direction
CMAP = "viridis"              # signed quantities automatically use a diverging map
VIEW_FROM = "+Y"              # "+Y": looking down at the rotors (z axis points down on the page); "-Y": from below

# Which time directories (same logic as sectionalLoading.py)
TIME_MIN = None
TIME_MAX = None
TIME_STRIDE = 1
LAST_N_STEPS = 36             # last N times (36 = one 180 deg period in your setup); None = all
INCLUDE_ZERO = False
U_NAME = "U"

OUTPUT_NAME = "SwirlPlanes"   # folder inside <case>/postProcessing/
FORCE_RECOMPUTE = False       # False: reuse swirl_planes_data.npz if the settings are unchanged
SCRIPT_NAME = "sectionalLoading.py"
USE_LATEX = True              # falls back to plain text if LaTeX is not installed
SHOW_FIGURE = False
# -----------------------------------------------------------------------------

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()

# ----------------------------- case discovery ---------------------------------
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
    CASE_NAMES = [p.name for p in sorted((p for p in HERE.glob(CASE_GLOB) if _is_case(p)), key=_natural_key)]
    if not CASE_NAMES:
        raise SystemExit(f"No case folders matching '{CASE_GLOB}' (with constant/) found in {HERE}.")
LABELS = CASE_LABELS or CASE_NAMES
if len(LABELS) != len(CASE_NAMES):
    raise SystemExit(f"CASE_LABELS has {len(LABELS)} entries but there are {len(CASE_NAMES)} cases ({CASE_NAMES}).")
print("Cases: " + ", ".join(CASE_NAMES))

# ------------------- OpenFOAM reader taken from sectionalLoading.py -------------------
def load_reader():
    path = None
    for cand in [HERE / SCRIPT_NAME] + [find_case(n) / SCRIPT_NAME for n in CASE_NAMES]:
        if cand.exists():
            path = cand
            break
    if path is None:
        raise SystemExit(f"{SCRIPT_NAME} not found in {HERE} or in any case folder (its file reader is needed).")
    src = path.read_text(encoding="utf-8")
    i0 = src.find("_WS = re.compile")
    i1 = src.find("Case handling")
    i1 = src.rfind("# =====", 0, i1) if i1 > 0 else -1
    if i0 < 0 or i1 < i0:
        raise SystemExit(f"Could not find the file-reader section in {path}.")
    ns = dict(fnmatch=fnmatch, gzip=gzip, itertools=itertools, re=re, shutil=shutil, time=time,
              lru_cache=lru_cache, Path=Path, np=np, pd=pd, plt=plt)
    exec(compile(src[i0:i1], str(path), "exec"), ns)
    print(f"File reader from {path}")
    return ns


RD = load_reader()
FoamFile, FoamCase = RD["FoamFile"], RD["FoamCase"]
_points, _owner, _boundary = RD["_points"], RD["_owner"], RD["_boundary"]
_patch_faces, face_geometry, _mtime = RD["_patch_faces"], RD["face_geometry"], RD["_mtime"]

# --------------------------------- mesh handling ---------------------------------
_topo_cache, _plan_cache, _neigh_cache = {}, {}, {}


def _neighbour(path):
    key = (str(path), _mtime(path))
    if key not in _neigh_cache:
        _neigh_cache.clear()
        ff = FoamFile(path)
        _neigh_cache[key] = ff.read_list(ff.pos0, 1, is_label=True)[0].ravel()
    return _neigh_cache[key]


def get_topology(case, tname):
    fpath, opath, npath = (case.mesh_file(tname, n) for n in ("faces", "owner", "neighbour"))
    key = (str(fpath), _mtime(fpath), str(opath), _mtime(opath), str(npath), _mtime(npath))
    if key not in _topo_cache:
        if len(_topo_cache) >= 2:
            _topo_cache.pop(next(iter(_topo_cache)))
        owner = _owner(str(opath), _mtime(opath))
        neigh = _neighbour(npath)
        counts, flat = _patch_faces(str(fpath), _mtime(fpath), 0, len(owner))
        offs = np.concatenate([[0], np.cumsum(counts)])
        # int32 labels halve the memory of the big face arrays (meshes below 2e9 points/cells)
        _topo_cache[key] = (key, counts, offs, flat.astype(np.int32), owner.astype(np.int32),
                            neigh.astype(np.int32))
    return _topo_cache[key]


def rotor_geometry(case, tname):
    """Rotor centre height y_c (area-weighted) and radius R (largest distance from the axis) per rotor."""
    ppath, fpath = case.mesh_file(tname, "points"), case.mesh_file(tname, "faces")
    bpath = case.mesh_file(tname, "boundary")
    pts = _points(str(ppath), _mtime(ppath))
    bnd = _boundary(str(bpath), _mtime(bpath))
    out = {}
    for rotor, pname in ROTOR_PATCHES.items():
        if pname not in bnd:
            raise SystemExit(f"Patch '{pname}' not found in {bpath}. Available: {list(bnd)}")
        start, n = bnd[pname]
        counts, flat = _patch_faces(str(fpath), _mtime(fpath), start, n)
        Sf, Cf = face_geometry(pts, counts, flat)
        area = np.linalg.norm(Sf, axis=1)
        yc = float((area * Cf[:, 1]).sum() / area.sum())
        P = pts[np.unique(flat)]
        R = float(np.hypot(P[:, 0] - HUB_XZ[0], P[:, 2] - HUB_XZ[1]).max())
        out[rotor] = (yc, R)
    return out


def build_plan(pts, topo, y0, half):
    """Intersection of the mesh with the plane y = y0 (inside the plot window): points, edge weights,
    the cell->point averaging incidence and a Delaunay triangulation. Re-used for a static mesh."""
    _, counts, offs, flat, owner, neigh = topo
    starts = offs[:-1]
    npts = len(pts)
    below = pts[:, 1] <= y0
    bf = below[flat]                                   # bool per face vertex (1 byte instead of 8)
    cand = np.flatnonzero(np.logical_or.reduceat(bf, starts) & ~np.logical_and.reduceat(bf, starts))
    del bf
    ea, eb = [], []
    cc = counts[cand]
    for k in np.unique(cc):
        P = flat[starts[cand[cc == k]][:, None] + np.arange(k)[None, :]]
        ea.append(P.ravel())
        eb.append(np.roll(P, -1, axis=1).ravel())
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    key = np.unique(np.minimum(ea, eb).astype(np.int64) * npts + np.maximum(ea, eb))
    ea, eb = key // npts, key % npts
    ya, yb = pts[ea, 1] - y0, pts[eb, 1] - y0
    cr = ((ya <= 0) & (yb > 0)) | ((yb <= 0) & (ya > 0))
    ea, eb, ya, yb = ea[cr], eb[cr], ya[cr], yb[cr]
    t = ya / (ya - yb)
    X = pts[ea] + t[:, None] * (pts[eb] - pts[ea])
    keep = (np.abs(X[:, 0] - HUB_XZ[0]) <= 1.3 * half) & (np.abs(X[:, 2] - HUB_XZ[1]) <= 1.3 * half)
    ea, eb, t, X = ea[keep], eb[keep], t[keep], X[keep]
    if len(X):
        _, ui = np.unique(np.round(X[:, [0, 2]] * 1e9).astype(np.int64), axis=0, return_index=True)
        ea, eb, t, X = ea[ui], eb[ui], t[ui], X[ui]
    if len(X) < 10:
        raise RuntimeError(f"The plane y = {y0:.4f} m cuts the mesh at only {len(X)} points inside the plot window "
                           f"(plane outside the domain?).")
    # cell -> point averaging, only for the end points of the cut edges
    E = np.unique(np.concatenate([ea, eb]))
    loc = np.full(npts, -1, dtype=np.int64)
    loc[E] = np.arange(len(E))
    isE = loc >= 0
    F2 = np.flatnonzero(np.logical_or.reduceat(isE[flat], starts))
    nint = len(neigh)
    pl, ci = [], []
    c2 = counts[F2]
    for k in np.unique(c2):
        sel = F2[c2 == k]
        P = loc[flat[starts[sel][:, None] + np.arange(k)[None, :]]]
        ok = P >= 0
        pl.append(P[ok])
        ci.append(np.broadcast_to(owner[sel][:, None], P.shape)[ok])
        inn = sel < nint
        Pi = P[inn]
        ok = Pi >= 0
        pl.append(Pi[ok])
        ci.append(np.broadcast_to(neigh[sel[inn]][:, None], Pi.shape)[ok])
    pl, ci = np.concatenate(pl), np.concatenate(ci)
    tri = Triangulation(X[:, 0], X[:, 2])
    return {"pl": pl, "ci": ci, "cnt": np.bincount(pl, minlength=len(E)), "nE": len(E),
            "ea": loc[ea], "eb": loc[eb], "t": t, "tri": tri, "tf": tri.get_trifinder()}


def get_plan(pts, topo, ppath, y0, half):
    key = (str(ppath), _mtime(ppath), topo[0], round(y0, 9))
    if key not in _plan_cache:
        if len(_plan_cache) >= 4:
            _plan_cache.pop(next(iter(_plan_cache)))
        _plan_cache[key] = build_plan(pts, topo, y0, half)
    return _plan_cache[key]


def sample_plane(plan, U, Xg, Zg):
    """U (ncell,3) -> (3, NG, NG) on the grid (NaN outside the cut)."""
    Upt = np.column_stack([np.bincount(plan["pl"], weights=U[plan["ci"], k], minlength=plan["nE"])
                           for k in range(3)]) / plan["cnt"][:, None]
    vals = (1 - plan["t"])[:, None] * Upt[plan["ea"]] + plan["t"][:, None] * Upt[plan["eb"]]
    return np.stack([LinearTriInterpolator(plan["tri"], vals[:, k], trifinder=plan["tf"])(Xg, Zg)
                     .filled(np.nan) for k in range(3)])


def read_U(case, tname, ncell):
    ff = FoamFile(case.field_file(tname, U_NAME))
    kind, data = ff.internal(3)
    if kind == "uniform":
        return np.tile(data, (ncell, 1))
    if kind == "nonuniform":
        return data
    raise SystemExit(f"Cannot read internalField of {U_NAME} at time {tname}.")


def select_times(case):
    sel = []
    for v, n in case.all_times:
        if v == 0 and not INCLUDE_ZERO:
            continue
        if (TIME_MIN is not None and v < TIME_MIN) or (TIME_MAX is not None and v > TIME_MAX):
            continue
        if case.field_file(n, U_NAME) is None:
            continue
        sel.append(n)
    sel = sel[::max(1, int(TIME_STRIDE))]
    return sel[-int(LAST_N_STEPS):] if LAST_N_STEPS is not None else sel


def free_memory():
    """Drop all cached mesh data (otherwise the previous case stays in RAM while the next one loads)."""
    _topo_cache.clear()
    _plan_cache.clear()
    _neigh_cache.clear()
    for nm in ("_points", "_owner", "_boundary", "_patch_faces", "_geometry"):
        if nm in RD and hasattr(RD[nm], "cache_clear"):
            RD[nm].cache_clear()
    gc.collect()


# ------------------------------- per-case computation -------------------------------
def process_case(name):
    case_dir = find_case(name)
    out_dir = case_dir / "postProcessing" / OUTPUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    case = FoamCase(case_dir)
    times = select_times(case)
    if not times:
        raise SystemExit(f"No time directories with '{U_NAME}' in {case_dir}.")
    sig = json.dumps({"times": times, "off": PLANE_OFFSET, "side": PLANE_SIDE, "ng": NGRID,
                      "half": PLOT_HALF_WIDTH_D, "patches": ROTOR_PATCHES, "hub": HUB_XZ}, sort_keys=True)
    npz = out_dir / "swirl_planes_data.npz"
    if npz.exists() and not FORCE_RECOMPUTE:
        z = np.load(npz, allow_pickle=False)
        if str(z["signature"]) == sig:
            print(f"{name}: settings unchanged, using {npz.name}")
            return {"D": float(z["D"]), "R": float(z["R"]), "rotors": list(ROTOR_PATCHES),
                    "yc": {r: float(z[f"yc_{r}"]) for r in ROTOR_PATCHES},
                    "y0": {r: float(z[f"y0_{r}"]) for r in ROTOR_PATCHES},
                    "U": {r: z[f"U_{r}"] for r in ROTOR_PATCHES}, "gx": z["gx"], "gz": z["gz"],
                    "out_dir": out_dir, "n_steps": len(times)}
        print(f"{name}: settings changed, recomputing")

    geo = rotor_geometry(case, times[-1])
    R = max(g[1] for g in geo.values())
    D = 2 * R
    half = PLOT_HALF_WIDTH_D * D
    gx = HUB_XZ[0] + np.linspace(-half, half, NGRID)
    gz = HUB_XZ[1] + np.linspace(-half, half, NGRID)
    Xg, Zg = np.meshgrid(gx, gz)
    y0 = {r: geo[r][0] + PLANE_SIDE * PLANE_OFFSET for r in ROTOR_PATCHES}
    print(f"{name}: D = {D:.4f} m, " + ", ".join(f"{r} rotor y = {geo[r][0]:.4f} -> plane y = {y0[r]:.4f}"
                                                   for r in ROTOR_PATCHES))
    ys = sorted(geo[r][0] for r in geo)
    if len(ys) == 2 and abs(ys[1] - ys[0]) < PLANE_OFFSET * 1.5:
        print(f"  Warning: the rotors are only {abs(ys[1] - ys[0]) * 100:.1f} cm apart: the plane of one rotor "
              f"may lie inside the other one.")

    acc = {r: np.zeros((3, NGRID, NGRID)) for r in ROTOR_PATCHES}
    cnt = {r: np.zeros((NGRID, NGRID)) for r in ROTOR_PATCHES}
    t0 = time.time()
    for i, tname in enumerate(times):
        ppath = case.mesh_file(tname, "points")
        pts = _points(str(ppath), _mtime(ppath))
        topo = get_topology(case, tname)
        U = read_U(case, tname, int(topo[4].max()) + 1)
        for r in ROTOR_PATCHES:
            s = sample_plane(get_plan(pts, topo, ppath, y0[r], half), U, Xg, Zg)
            ok = np.isfinite(s[0])
            acc[r][:, ok] += s[:, ok]
            cnt[r][ok] += 1
        print(f"  time {tname} ({i + 1}/{len(times)})  {time.time() - t0:.0f} s", end="\r")
    print()
    Uavg = {r: np.where(cnt[r] > 0, acc[r] / np.maximum(cnt[r], 1), np.nan) for r in ROTOR_PATCHES}
    np.savez_compressed(npz, signature=sig, D=D, R=R, gx=gx, gz=gz,
                        **{f"U_{r}": Uavg[r] for r in ROTOR_PATCHES},
                        **{f"yc_{r}": geo[r][0] for r in ROTOR_PATCHES},
                        **{f"y0_{r}": y0[r] for r in ROTOR_PATCHES})
    return {"D": D, "R": R, "rotors": list(ROTOR_PATCHES), "yc": {r: geo[r][0] for r in geo}, "y0": y0,
            "U": Uavg, "gx": gx, "gz": gz, "out_dir": out_dir, "n_steps": len(times)}


def disc_metrics(res, rotor):
    gx, gz, U = res["gx"] - HUB_XZ[0], res["gz"] - HUB_XZ[1], res["U"][rotor]
    dx, dz = np.meshgrid(gx, gz)
    r = np.hypot(dx, dz)
    m = (r <= res["R"]) & np.isfinite(U[0])
    uth = (dz * U[0] - dx * U[2]) / np.maximum(r, 1e-12)      # + = counter-clockwise seen from +Y
    return {"mean_inplane": float(np.mean(np.hypot(U[0], U[2])[m])),
            "mean_Utheta": float(np.mean(uth[m])),
            "mean_abs_Utheta": float(np.mean(np.abs(uth[m]))),
            "mean_Uy": float(np.mean(U[1][m]))}


def quantity(U):
    return {"inplane": lambda U: np.hypot(U[0], U[2]), "Ux": lambda U: U[0],
            "Uz": lambda U: U[2], "Uy": lambda U: U[1]}[QUANTITY](U)


# ------------------------------------ run ------------------------------------
results = {}
for name in CASE_NAMES:
    print("\n" + "=" * 90 + f"\n  {name}\n" + "=" * 90)
    try:
        results[name] = process_case(name)
    except (SystemExit, RuntimeError) as e:
        print(f"!! {name} skipped: {e}")
    free_memory()

if not results:
    raise SystemExit("No case could be processed.")

signed = QUANTITY != "inplane"
if CLIM is not None:
    vmin, vmax = CLIM
else:
    vmax = max(float(np.nanpercentile(np.abs(quantity(res["U"][r])), 99.5))
               for res in results.values() for r in res["rotors"])
    vmin = -vmax if signed else 0.0

# ----------------------------------- plotting -----------------------------------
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
RC = ({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": 16,
       "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.titlesize": 15}
      if use_latex else {"text.usetex": False, "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11})
QLABEL = {"inplane": r"In-plane velocity $\sqrt{U_x^2+U_z^2}$ (m/s)", "Ux": r"$U_x$ (m/s)",
          "Uz": r"$U_z$ (m/s)", "Uy": r"$U_y$ (m/s)"}[QUANTITY]
side_word = "below" if PLANE_SIDE < 0 else "above"
cm = f"{PLANE_OFFSET * 100:g}"


def esc(t):
    return t.replace("_", r"\_") if use_latex else t


def save_fig(fig, path, **kw):
    try:
        fig.savefig(path, **kw)
    except OSError:
        alt = path.with_name(f"{path.stem}_{int(time.time())}{path.suffix}")
        fig.savefig(alt, **kw)
        print(f"  {path.name} locked; saved as {alt.name}")


rows_all = []
for name, label in zip(CASE_NAMES, LABELS):
    if name not in results:
        continue
    res = results[name]
    D = res["D"]
    xg, zg = (res["gx"] - HUB_XZ[0]) / D, (res["gz"] - HUB_XZ[1]) / D
    with matplotlib.rc_context(RC):
        fig, axes = plt.subplots(1, len(res["rotors"]), figsize=(6.2 * len(res["rotors"]) + 1.2, 5.6),
                                 sharex=True, sharey=True, squeeze=False)
        im = None
        step = max(1, NGRID // VECTOR_COUNT)
        for ax, rotor in zip(axes[0], res["rotors"]):
            U = res["U"][rotor]
            im = ax.pcolormesh(xg, zg, quantity(U), shading="auto", cmap=("RdBu_r" if signed else CMAP),
                               vmin=vmin, vmax=vmax, rasterized=True)
            if SHOW_VECTORS:
                sl = slice(step // 2, None, step)
                qx, qz = xg[sl], zg[sl]
                ux, uz = np.ma.masked_invalid(U[0][sl, sl]), np.ma.masked_invalid(U[2][sl, sl])
                spacing = (xg[1] - xg[0]) * step
                scale = max(abs(vmin), abs(vmax)) / (1.3 * spacing)     # same arrow scale in every panel/case
                ax.quiver(qx, qz, ux, uz, angles="xy", scale_units="xy", scale=scale, pivot="mid",
                          width=0.0030, color="k", alpha=0.8)
            ax.add_patch(Circle((0, 0), 0.5, fill=False, ls="-", lw=2.4, ec="k", alpha=0.6))   # rotor tips (r = D/2)
            ax.add_patch(Circle((0, 0), 0.5, fill=False, ls="--", lw=1.2, ec="w"))
            ax.set_aspect("equal")
            ax.set_xlim(xg[0], xg[-1])
            ax.set_ylim(zg[0], zg[-1])
            if VIEW_FROM == "+Y":
                ax.invert_yaxis()
            ax.set_xlabel(r"$x/D$")
            ax.set_title(f"{rotor.capitalize()} rotor: plane {cm} cm {side_word}"
                         + (rf" ($y={res['y0'][rotor]:.3f}$ m)" if use_latex else f" (y = {res['y0'][rotor]:.3f} m)"))
        axes[0][0].set_ylabel(r"$z/D$")
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
        cb.set_label(QLABEL)
        fig.suptitle(f"{esc(label)}: time-averaged ({res['n_steps']} steps)")
        png = res["out_dir"] / "swirl_planes.png"
        save_fig(fig, png, dpi=300, bbox_inches="tight")
        save_fig(fig, res["out_dir"] / "swirl_planes.eps", bbox_inches="tight")
        if SHOW_FIGURE:
            plt.show()
        plt.close(fig)

    met = {r: disc_metrics(res, r) for r in res["rotors"]}
    rows = []
    for r in res["rotors"]:
        rows.append({"case": name, "rotor": r, "plane_y_m": res["y0"][r], "rotor_y_m": res["yc"][r],
                     "D_m": D, **{f"disc_{k}": v for k, v in met[r].items()}})
    first, last = res["rotors"][0], res["rotors"][-1]
    if first != last:
        rec = 100 * (1 - met[last]["mean_inplane"] / met[first]["mean_inplane"])
        for row in rows:
            row["swirl_recovery_pct_" + f"{last}_vs_{first}"] = rec
    pd.DataFrame(rows).to_csv(res["out_dir"] / "swirl_summary.csv", index=False)
    rows_all += rows
    print(f"{name}: saved {png}")

print("\nDisc-averaged (r <= D/2) values on the planes, time-averaged:")
print(f"{'case':<10}{'rotor':<8}{'mean |U_xz| (m/s)':>20}{'mean U_theta (m/s)':>22}{'mean U_y (m/s)':>17}")
for row in rows_all:
    print(f"{row['case']:<10}{row['rotor']:<8}{row['disc_mean_inplane']:>20.3f}{row['disc_mean_Utheta']:>22.3f}"
          f"{row['disc_mean_Uy']:>17.3f}")
for name in CASE_NAMES:
    rr = [r for r in rows_all if r["case"] == name]
    if len(rr) == 2:
        key = [k for k in rr[1] if k.startswith("swirl_recovery")][0]
        print(f"  {name}: in-plane (swirl) velocity drops by {rr[1][key]:.1f} % from the first to the last plane")
print("(U_theta > 0: counter-clockwise rotation seen from +Y)")

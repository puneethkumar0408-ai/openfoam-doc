# ============================================================
# Sample OpenFOAM on a plane that ROTATES WITH THE ROTOR.
#
# In the rotor frame the plane is x' = X0 (fixed). In the lab frame, at time t:
#     p' = R p,  R = R_y(theta),  theta = -omega_s * t   (as in RotationalSlice.py)
#     x' = e_x . (R p) = (R^T e_x) . p
#     normal_lab = R^T e_x = (cos(theta), 0, sin(theta))
#     point_lab  = X0 * normal_lab
# One plane per frame (top: +omega, bottom: -omega) and per time.
#
# For each frame it rewrites system/samplePlane_<frame> for every time and runs
#     postProcess -func samplePlane_<frame> -time <t>
# Output: postProcessing/samplePlane_<frame>/<t>/<SURFACE>.vtk
# (read by vorticity_rotframe.py).
#
# Run from the case folder, with the OpenFOAM environment loaded (WSL/Linux).
# Requires the `vorticity` field to exist at each time
# (postProcess -func vorticity), as before.
# ============================================================
import subprocess
from pathlib import Path
import numpy as np

CASE_DIR = Path(__file__).resolve().parent
OMEGA = 523.59                       # same value as the solver / vorticity_rotframe.py
FRAMES = {"top": +OMEGA, "bottom": -OMEGA}
X0 = 0.0                            # plane position: SET TO MATCH YOUR planeX003
SURFACE = "planeX003"
FIELDS = "vorticity"
T_MIN, T_MAX = None, None
SKIP_EXISTING = True


def time_dirs():
    out = []
    for d in CASE_DIR.iterdir():
        if d.is_dir():
            try:
                t = float(d.name)
            except ValueError:
                continue
            if (T_MIN is not None and t < T_MIN) or (T_MAX is not None and t > T_MAX):
                continue
            out.append((t, d.name))
    return sorted(out)


def write_dict(path, point, normal):
    path.write_text(f"""FoamFile
{{
    version 2.0;
    format  ascii;
    class   dictionary;
    object  {path.name};
}}

type            surfaces;
libs            ("libsampling.so");
writeControl    writeTime;
fields          ({FIELDS});
interpolationScheme cell;
surfaceFormat   vtk;
interpolate     false;

surfaces
(
    {SURFACE}
    {{
        type            cuttingPlane;
        planeType       pointAndNormal;
        pointAndNormalDict
        {{
            point           ({point[0]:.10g} {point[1]:.10g} {point[2]:.10g});
            normal          ({normal[0]:.10g} {normal[1]:.10g} {normal[2]:.10g});
        }}
        interpolate     false;
    }}
);
""")


for frame, omega_s in FRAMES.items():
    func = f"samplePlane_{frame}"
    for t, name in time_dirs():
        if SKIP_EXISTING and (CASE_DIR / "postProcessing" / func / name).is_dir():
            print(f"[{frame}] t={name}: exists, skipping")
            continue
        theta = -omega_s * t
        normal = np.array([np.cos(theta), 0.0, np.sin(theta)])
        point = X0 * normal
        write_dict(CASE_DIR / "system" / func, point, normal)
        print(f"[{frame}] t={name}: theta={np.degrees(theta):.3f} deg")
        subprocess.run(["postProcess", "-func", func, "-time", name,
                        "-case", str(CASE_DIR)], check=True)

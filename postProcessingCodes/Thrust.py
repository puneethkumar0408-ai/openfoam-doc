import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Load data
# ============================================================


from pathlib import Path

# 1. Define the current file path first (This fixes the error)
current_file_path = Path(__file__).resolve()

# 2. Get the parent directory
current_dir_path = current_file_path.parent

# 3. Build your OpenFOAM data paths
file_both = current_dir_path / "postProcessing" / "forces" / "0" / "force.dat"
file_top = current_dir_path / "postProcessing" / "forcesTop" / "0" / "force.dat"
file_bottom = current_dir_path / "postProcessing" / "forcesBottom" / "0" / "force.dat"



data_top = np.loadtxt(file_top, comments="#")
data_bottom = np.loadtxt(file_bottom, comments="#")
data_both = np.loadtxt(file_both, comments="#")


# ============================================================
# Extract time and thrust
# ============================================================

time_top = data_top[:, 0]
thrust_top = data_top[:, 2]       # Fy

time_bottom = data_bottom[:, 0]
thrust_bottom = data_bottom[:, 2] # Fy

time_both = data_both[:, 0]
thrust_both = data_both[:, 2]     # Fy


# ============================================================
# Convergence interval
# ============================================================

t_start = 0.6
t_end = 1.0


mask_top = (time_top >= t_start) & (time_top <= t_end)
mask_bottom = (time_bottom >= t_start) & (time_bottom <= t_end)
mask_both = (time_both >= t_start) & (time_both <= t_end)

# Converged values = average over 0.6–1.0 s
conv_top = np.mean(thrust_top[mask_top])
conv_bottom = np.mean(thrust_bottom[mask_bottom])
conv_both = np.mean(thrust_both[mask_both])

# Maximum and minimum over the converged interval
max_top = np.max(thrust_top)
min_top = np.min(thrust_top)

max_bottom = np.max(thrust_bottom)
min_bottom = np.min(thrust_bottom)

max_both = np.max(thrust_both)
min_both = np.min(thrust_both)


# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(figsize=(11, 7))

ax.plot(
    time_top,
    thrust_top,
    linewidth=1.5,
    label="Top Rotor"
)

ax.plot(
    time_bottom,
    thrust_bottom,
    linewidth=1.5,
    label="Bottom Rotor"
)

ax.plot(
    time_both,
    thrust_both,
    linewidth=1.8,
    label="Both Rotors"
)

ax.set_xlabel("Time (s)", fontsize=12)
ax.set_ylabel("Thrust (N)", fontsize=12)

ax.set_title(
    "Thrust vs Time – Coaxial Counter-Rotating Rotors - 0.25D",
    fontsize=14
)

ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)


# ============================================================
# Statistics table
# ============================================================

table_data = [
    [
        "Top Rotor",
        f"{conv_top:.3f}",
        f"{max_top:.3f}",
        f"{min_top:.3f}"
    ],
    [
        "Bottom Rotor",
        f"{conv_bottom:.3f}",
        f"{max_bottom:.3f}",
        f"{min_bottom:.3f}"
    ],
    [
        "Both Rotors",
        f"{conv_both:.3f}",
        f"{max_both:.3f}",
        f"{min_both:.3f}"
    ]
]

table = ax.table(
    cellText=table_data,
    colLabels=[
        "Configuration",
        "Converged (N)",
        "Maximum (N)",
        "Minimum (N)"
    ],
    cellLoc="center",
    colLoc="center",
    bbox=[0.47, 0.70, 0.51, 0.20]
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.1, 1.2)


# ============================================================
# Save and show
# ============================================================

plt.tight_layout()

plt.savefig(
    "coaxial_rotors_thrust_vs_time.png",
    dpi=300,
    bbox_inches="tight"
)
print(file_top)

plt.show()
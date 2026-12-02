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
file_both = current_dir_path / "postProcessing" / "forces" / "0" / "moment_0.dat"
file_top = current_dir_path / "postProcessing" / "forcesTop" / "0" / "moment_0.dat"
file_bottom = current_dir_path / "postProcessing" / "forcesBottom" / "0" / "moment_0.dat"


data_top = np.loadtxt(file_top, comments="#")
data_bottom = np.loadtxt(file_bottom, comments="#")
data_both = np.loadtxt(file_both, comments="#")


# ============================================================
# Extract time and moment
# ============================================================

time_top = data_top[:, 0]
moment_top = data_top[:, 2]       # My

time_bottom = data_bottom[:, 0]
moment_bottom = data_bottom[:, 2] # My

time_both = data_both[:, 0]
moment_both = data_both[:, 2]     # My


# ============================================================
# Convergence interval
# ============================================================

t_start = 0.6
t_end = 1.0

mask_top = (time_top >= t_start) & (time_top <= t_end)
mask_bottom = (time_bottom >= t_start) & (time_bottom <= t_end)
mask_both = (time_both >= t_start) & (time_both <= t_end)


# ============================================================
# Statistics
# ============================================================

# Converged value: average over 0.6–1.0 s
conv_top = np.mean(moment_top[mask_top])
conv_bottom = np.mean(moment_bottom[mask_bottom])
conv_both = np.mean(moment_both[mask_both])

# Maximum and minimum: entire simulation
max_top = np.max(moment_top)
min_top = np.min(moment_top)

max_bottom = np.max(moment_bottom)
min_bottom = np.min(moment_bottom)

max_both = np.max(moment_both)
min_both = np.min(moment_both)


# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(figsize=(11, 7))

ax.plot(
    time_top,
    moment_top,
    linewidth=1.5,
    label="Top Rotor"
)

ax.plot(
    time_bottom,
    moment_bottom,
    linewidth=1.5,
    label="Bottom Rotor"
)

ax.plot(
    time_both,
    moment_both,
    linewidth=1.8,
    label="Both Rotors"
)

ax.set_xlabel("Time (s)", fontsize=12)
ax.set_ylabel("Moment (N·m)", fontsize=12)

ax.set_title(
    "Moment vs Time – Coaxial Counter-Rotating Rotors - 0.25D",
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
        f"{conv_top:.4f}",
        f"{max_top:.4f}",
        f"{min_top:.4f}"
    ],
    [
        "Bottom Rotor",
        f"{conv_bottom:.4f}",
        f"{max_bottom:.4f}",
        f"{min_bottom:.4f}"
    ],
    [
        "Both Rotors",
        f"{conv_both:.4f}",
        f"{max_both:.4f}",
        f"{min_both:.4f}"
    ]
]

table = ax.table(
    cellText=table_data,
    colLabels=[
        "Configuration",
        "Converged (N·m)",
        "Maximum (N·m)",
        "Minimum (N·m)"
    ],
    cellLoc="center",
    colLoc="center",
    bbox=[0.43, 0.70, 0.55, 0.20]
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.1, 1.2)


# ============================================================
# Show plot
# ============================================================

plt.tight_layout()
plt.show()
plt.close()
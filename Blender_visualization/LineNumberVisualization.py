import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

"""
Visualizes 2D line numbers of each camera in a 2D coordinate file.

Inputs:
- path: a CSV/.txt file with 2D coordinates, camera labels, and line numbers

Outputs:
- A plot of line numbers within each camera.
"""

path = "/Volumes/FILIPOVO/Reconstructions_Lab/Cross-sets/BS-25-2/coordinates/BS_25_2_2d.txt"

# Read the CSV file into a DataFrame, skipping blank or malformed lines
df = pd.read_csv(path, names=["camera_name", "x_coord", "y_coord", "marker_label", "lineNumber"],
                 skip_blank_lines=True)

df["lineNumber"] = df["lineNumber"].astype(str)  # treat as string to keep labels consistent

# Group the data by camera/image name
groups = df.groupby("camera_name")
print(f"Found {len(groups)} unique images:", groups.groups.keys())

for cam_name, group in groups:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    plt.title(f"Camera: {cam_name}")

    line_ids = group["lineNumber"].unique()
    colors = cm.get_cmap('tab10', len(line_ids))

    ax.scatter(group["x_coord"], group["y_coord"], marker='o', s=20, color='black')

    # Plot each line in different color
    for i, ((line_id), line_df) in enumerate(group.groupby(["lineNumber"])):
        ax.plot(
            line_df["x_coord"],
            line_df["y_coord"],
            marker='o',
            linewidth=1.5,
            color=colors(i),
            label=f"Photo {cam_name} Line {line_id}"
        )

        # Compute line centroid to place label
        x_mean = line_df["x_coord"].mean()
        y_mean = line_df["y_coord"].mean()
        ax.text(x_mean, y_mean, f"{line_id}", fontsize=9, color='red',
                ha='center', va='center', bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.5))

# Set axis limits to the image resolution
    ax.set_xlim(0, 6240)
    ax.set_ylim(0, 4160)
    # Invert y-axis so 0 is at top (if needed to match image coords)
    ax.invert_yaxis()

    ax.set_xlabel("X (pixel)")
    ax.set_ylabel("Y (pixel)")
    ax.legend(loc="upper right", fontsize=8, title="Lines", title_fontsize='9', frameon=True, ncol=2)

    # Show plot (or save to file)
    plt.show()

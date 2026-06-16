import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

"""
Inputs:
- Grouped_csv: File with grouped 3D coordinates.

Outputs:
- A 3D plot of the points, colored according to groups.
"""

Grouped_csv = "/Volumes/FILIPOVO/Reconstructions_Lab/Cross-sets/Finished/PESB2/coordinates/PESB2_2D_outcloud_grouped.txt"

df = pd.read_csv(Grouped_csv, names=["marker_label", "x", "y", "z", "camera_name", "line_number", "group_id"])

line_to_group = {}

# Generate a new column with group IDs
def get_group_id(row):
    key = f"{row['camera_name']}_{row['line_number']}"
    return line_to_group.get(key, None)  # returns None if not found

df['group_id'] = df.apply(get_group_id, axis=1)

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')    

group_ids = df["group_id"].dropna().unique()
colors = cm.get_cmap('tab20', len(group_ids))

for i, ((group_id), group_df) in enumerate(df.groupby(["group_id"])):
        ax.scatter(
            group_df["x"], 
            group_df["y"],
            group_df["z"], 
            s=5, 
            color=colors(i % 20), 
            label=f"Group {group_id}"
        )
        # Add label at the centroid
        cx, cy, cz = group_df[["x", "y", "z"]].mean()
        ax.text(cx, cy, cz, f"{group_id}", fontsize=9, color='black')

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title(f"Line Groups")
ax.view_init(elev=75, azim=-50)
plt.tight_layout()
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import csv

""" This script enables users to take 3D coordinates from Metashape, and combine them into groups.
Each group represents one bounding surface, and users should create multiple group files if a traced line
is a part of multiple bounding surfaces.

Inputs:
- original_path: A file of 3D coordinates extracted from a DOM in Agisoft Metashape.
- grouping_path: A group file with sorted line_ids.
- output_path: Desired location of the output grouped 3D coordinate file.

Outputs:
- A file containing the 3D coordinates with associated group numbers. Each group number represents a set of 3D points
    that belong to a single feature/bounding surface.

Group file construction:
There should be two headers:

group_id,line_ids
1,"DSCF0403_1,DSCF0320_1,DSCF0376_1,DSCF0339_4,DSCF0339_3,DSCF0339_2"
2,"DSCF0320_2,DSCF0376_2,DSCF0376_4,DSCF0339_5"

"""
# Paths
original_path = "/Volumes/FILIPOVO/Reconstructions_Lab/MarsImages/williams_outcrop/williams_2D_3D_Zup.txt"
grouping_path = "/Volumes/FILIPOVO/Reconstructions_Lab/MarsImages/williams_outcrop/Williams_groups_pt2.txt"
output_path = "/Volumes/FILIPOVO/Reconstructions_Lab/MarsImages/williams_outcrop/williams_3D_Zup_grouped_pt2.txt"

# Load the original 3D coordinates
df = pd.read_csv(original_path, names=["marker_label", "x", "y", "z", "camera_name", "line_number"])

# Unpack the groups file

line_to_group = {}

with open(grouping_path, newline='') as f:
    reader = csv.reader(f, skipinitialspace=True)
    header = next(reader)

    new_format = (len(header) == 2 and header[0].strip().lower() == "group_id")

    if new_format:
        # header is: group_id,line_ids
        for row in reader:
            if not row:
                continue
            group_id = str(row[0]).strip()
            ids_field = row[1] if len(row) > 1 else ""
            if ids_field:
                # split the quoted list: "DSCF2179_1,DSCF2198_2" -> ["DSCF2179_1","DSCF2198_2"]
                for item in ids_field.split(","):
                    item = item.strip()
                    if item:
                        line_to_group[item] = group_id

    else:
        for row in reader:
            group_id = row[0]
            for item in row[1:]:
                if item.strip():
                    line_to_group[item.strip()] = group_id


# Generate a new column with group IDs
def get_group_id(row):
    key = f"{row['camera_name']}_{row['line_number']}"
    return line_to_group.get(key, None)


df['group_id'] = df.apply(get_group_id, axis=1)

# Save to the 'grouped' csv
df.to_csv(output_path, index=False)
print(f"Saved grouped CSV to: {output_path}")

# Plot the 3D points with group labels to visually verify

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
    # Add a label at the centroid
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

# Utilities For Measurement Pipeline

# importations
import numpy as np
import pandas as pd
import csv
from numpy.linalg import norm

"""PREPARATION OF DATA FOR MEASUREMENT"""

""" Manually create a CSV with order of image/camera numbers within each group.
Place group numbers in first column, and line numbers in the second column
(in quotes).
    Example: group_id,line_ids
    2,"DSCF9352_14,DSCF9352_12,DSCF9352_11"

Example 3D coordinate:
DSCF9432__crossbeds_1_248,-2.307919,0.252983,-0.025946,DSCF9432,1,18

Where:
DSCF9432 is the camera
1 is the line_id
248 is the individual point number
and 18 is the group this point is assigned to

Definitions:

Camera: The term for an image aligned in Agisoft Metashape Professional.
    Pixels in this image can be mapped onto points in the dense point cloud.

Line_id: Images traced in Adobe Illustrator may be separated into multiple
    different lines, each depicting a section of one or multiple cross-set
    boundaries. When coordinates are extracted from these tracings, each
    line vector has its corresponding line_id.
    Example: the image/camera labeled DSCF9352 may have many traced lines,
    and points in the 14th line would have DSCF9352_14 as its line_id

Group_id: The number of the cross-set bounding surface, which is made up of
    manually ordered line_ids. Group_ids can be changed when a different
    ordering of cross-set bounding surfaces is needed for a measurement
    (e.g., when the boundary forks)
"""


def unpack_measurement_data(CSV_path, group_csv, group_1, group_2):
    """
    Unpacks and prepares measurement data from CSV files for the reduced
    pipeline. Creates ordered dataframes based off of the input group_ids
    that the user seeks to measure.

    Inputs:
    - CSV_path: path to the .txt or CSV file that contains grouped
        3D coordinates
    - group_csv: path to the .txt or CSV file with the grouped
        camera line_ids
    - group_1, group_2: group_ids (strings)

    Outputs:
    - df: cleaned dataframe with all point data
    - group_df: dataframe with group ordering info
    - manual_order: dict mapping group_ids to ordered line_ids
    - group_1_df, group_2_df: filtered dataframes for each group
    - x1, y1, z1, x2, y2, z2: coordinate arrays for each group
    """

    # Read the CSV files
    df = pd.read_csv(CSV_path)
    group_df = pd.read_csv(group_csv)

    # Clean up group_id column
    df = df[df["group_id"].notna()]  # Removes NaNs
    df["group_id"] = df["group_id"].astype(float).astype(int).astype(str)

    # Create camera_line_id column
    df["camera_line_id"] = df["camera_name"].astype(str) + "_" + df["line_number"].astype(str)

    # Read manual order from the groups CSV
    manual_order = {}
    with open(group_csv, newline='') as f:
        reader = csv.reader(f)
        next(reader) # Skip header

        for row in reader:
            group_id = row[0].strip()
            line_ids = row[1].split(",")
            line_ids = [item.strip() for item in line_ids if item.strip()]
            manual_order[group_id] = line_ids

    # Print diagnostic info
    print("Unique group IDs:", df["group_id"].unique())
    print("Manual order keys:", list(manual_order.keys()))
    print(f"Group {group_1} lines:", manual_order[group_1])
    print(f"Group {group_2} lines:", manual_order[group_2])

    # Filter dataframes by group
    group_1_df = df[df["group_id"].astype(str) == group_1].copy()
    group_2_df = df[df["group_id"].astype(str) == group_2].copy()

    # Sort groups based on manual order
    group_1_df = group_1_df.sort_values(
        by="camera_line_id",
        key=lambda x: x.map(lambda y: manual_order[group_1].index(y) if y in manual_order[group_1] else -1)
    )
    group_2_df = group_2_df.sort_values(
        by="camera_line_id",
        key=lambda x: x.map(lambda y: manual_order[group_2].index(y) if y in manual_order[group_2] else -1)
    )

    # Print point counts, for reference
    print(f"Group {group_1} points: {len(group_1_df)}")
    print(f"Group {group_2} points: {len(group_2_df)}")

    # Extract coordinates
    x1 = group_1_df["x"].to_numpy()
    y1 = group_1_df["y"].to_numpy()
    z1 = group_1_df["z"].to_numpy()

    x2 = group_2_df["x"].to_numpy()
    y2 = group_2_df["y"].to_numpy()
    z2 = group_2_df["z"].to_numpy()

    return (df, group_df, manual_order,
            group_1_df, group_2_df,
            x1, y1, z1, x2, y2, z2)


""" Establishing variables for window/plane stitching."""


def pca_strike_general(X, Y, Z, up_axis):

    """ Establishes a general strike and center point
    along a segment or the entire outcrop, using
    Singular Value Decomposition (SVD) analysis (i.e., PCA)"""

    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    Z = np.asarray(Z, float)
    P = np.column_stack([X, Y, Z])
    ctr3 = P.mean(axis=0)

    axis_idx = {'x': 0, 'y': 1, 'z': 2}
    up_i = axis_idx[up_axis]
    horiz = [i for i in (0, 1, 2) if i != up_i]  # two horizontal axes
    P2 = P[:, horiz] - ctr3[horiz]  # center in horizontal plane

    U2, S, Vt = np.linalg.svd(P2, full_matrices=False)
    v2 = Vt[0] / (norm(Vt[0]) + 1e-12)  # principal direction in 2D

    v3 = np.zeros(3, float)  # lift back to 3D (zero the up component)
    v3[horiz[0]] = v2[0]
    v3[horiz[1]] = v2[1]

    az_deg = (np.degrees(np.arctan2(v2[1], v2[0])) + 360.0) % 360.0
    return v3, float(az_deg), ctr3, S, Vt


def vertical_plane(v3, center3, up_axis):

    """ Calculates a vertical plane to a segment, using the established
    strike direction"""

    axis_idx = {'x': 0, 'y': 1, 'z': 2}
    e_up = np.zeros(3)
    e_up[axis_idx[up_axis]] = 1.0
    n = np.cross(v3 / (norm(v3)+1e-12), e_up)
    n = n / (norm(n) + 1e-12)
    a, b, c = n
    d = -float(np.dot(n, center3))
    return a, b, c, d


def fit_vertical_plane_union(x, y, z, up_axis):

    """ Calculates the strike and fits a plane to the target points,
    combining the pca_strike_general and verticale_plane functions"""
    v3, az_deg, ctr3, _, _ = pca_strike_general(x, y, z, up_axis)
    a, b, c, d = vertical_plane(v3, ctr3, up_axis)
    return (a, b, c, d), v3, az_deg, ctr3

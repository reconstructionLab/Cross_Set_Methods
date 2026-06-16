# Utilities For Measurement Pipeline

#importations
import numpy as np, math
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from matplotlib.patches import Patch
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
from scipy.spatial import KDTree
from scipy.interpolate import interp1d
from scipy.interpolate import UnivariateSpline
from scipy.interpolate import splprep, splev
from scipy.interpolate import PchipInterpolator, Akima1DInterpolator, CubicSpline
import csv
import openpyxl
from openpyxl import load_workbook
from numpy.linalg import svd, norm
from openpyxl.styles import numbers
from openpyxl import Workbook, load_workbook
import os

"""DATA PREPARATION"""

"""Manually create a CSV with order of photo numbers within each group. Remember to put group ID in first column,
and line numbers in the second column in quotes.
 Example: group_id,line_ids
 2,"DSCF9352_14,DSCF9352_12,DSCF9352_11"
"""

def unpack_measurement_data(CSV_path, group_csv, group_1, group_2):
    """
    Unpacks and prepares measurement data from CSV files for the reduced pipeline.
    
    Inputs:
        - CSV_path: path to the .txt or CSV file that contains grouped
            3D coordinates
        - group_csv: path to the .txt or CSV file with the grouped
            camera line_numbers
        - group_1, group_2: group id's (strings)
    
    Returns:
        - df: cleaned DataFrame with all point data
        - group_df: DataFrame with group ordering info
        - manual_order: dict mapping group IDs to ordered line IDs
        - group_1_df, group_2_df: filtered DataFrames for each group
        - x1, y1, z1, x2, y2, z2: coordinate arrays for each group
    """
    
    # Read the CSV files
    df = pd.read_csv(CSV_path)
    group_df = pd.read_csv(group_csv)
    
    # Clean up group_id column
    df = df[df["group_id"].notna()]  # Remove NaNs
    df["group_id"] = df["group_id"].astype(float).astype(int).astype(str)
    
    # Create camera_line_id column
    df["camera_line_id"] = df["camera_name"].astype(str) + "_" + df["line_number"].astype(str)
    
    # Read manual order from group CSV
    manual_order = {}
    with open(group_csv, newline='') as f:
        reader = csv.reader(f)
        next(reader)
        
        for row in reader:
            group_id = row[0].strip()
            line_ids = row[1].split(",")
            line_ids = [item.strip() for item in line_ids if item.strip()]
            manual_order[group_id] = line_ids
    
    # Check that the file is being read correctly
    print("Unique group IDs:", df["group_id"].unique())
    print("Manual order keys:", list(manual_order.keys()))
    print(f"Group {group_1} lines:", manual_order[group_1])
    print(f"Group {group_2} lines:", manual_order[group_2])
    
    # Filter by groups
    group_1_df = df[df["group_id"].astype(str) == group_1].copy()
    group_2_df = df[df["group_id"].astype(str) == group_2].copy()
    
    # Sort groups based on the manual order
    group_1_df = group_1_df.sort_values(
        by="camera_line_id",
        key=lambda x: x.map(lambda y: manual_order[group_1].index(y) if y in manual_order[group_1] else -1)
    )
    group_2_df = group_2_df.sort_values(
        by="camera_line_id", 
        key=lambda x: x.map(lambda y: manual_order[group_2].index(y) if y in manual_order[group_2] else -1)
    )
    
    # Print the number of points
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


""" Establishing variables for stitching."""


def pca_strike_general(X, Y, Z, up_axis):
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    Z = np.asarray(Z, float)
    P = np.column_stack([X, Y, Z])
    ctr3 = P.mean(axis=0)

    axis_idx = {'x': 0, 'y': 1, 'z': 2}
    up_i = axis_idx[up_axis]
    horiz = [i for i in (0, 1, 2) if i != up_i]
    P2 = P[:, horiz] - ctr3[horiz]

    U2, S, Vt = np.linalg.svd(P2, full_matrices=False)
    v2 = Vt[0] / (norm(Vt[0]) + 1e-12)

    v3 = np.zeros(3, float)
    v3[horiz[0]] = v2[0]
    v3[horiz[1]] = v2[1]

    az_deg = (np.degrees(np.arctan2(v2[1], v2[0])) + 360.0) % 360.0
    return v3, float(az_deg), ctr3, S, Vt


def vertical_plane_from_strike_general(v3, center3, up_axis):
    axis_idx = {'x': 0, 'y': 1, 'z': 2}
    e_up = np.zeros(3)
    e_up[axis_idx[up_axis]] = 1.0
    n = np.cross(v3 / (norm(v3)+1e-12), e_up)
    n = n / (norm(n) + 1e-12)
    a, b, c = n
    d = -float(np.dot(n, center3))
    return a, b, c, d


def fit_vertical_plane_union(x, y, z, up_axis):
    v3, az_deg, ctr3, _, _ = pca_strike_general(x, y, z, up_axis)
    a, b, c, d = vertical_plane_from_strike_general(v3, ctr3, up_axis)
    return (a, b, c, d), v3, az_deg, ctr3


""" SPLINE FITTING FUNCTIONS: separated into functions that order points, and
then the actual spline fitting."""


def process_group_spline(group_df, manual_line_order, data_type="real",
                         smoothing=0.01, n_eval=1000, k=3, knn_k=5):
    """
    Complete pipeline for processing a group of points into a smooth spline.
    
    Parameters:
        group_df: DataFrame with point data for the group
        manual_line_order: list of line IDs in manual order
        data_type: "synthetic" or "real" - determines KNN ordering method
        smoothing: smoothing factor for spline fitting
        n_eval: number of evaluation points for spline
        k: spline order (3=cubic)
        knn_k: k parameter for KNN ordering
    
    Returns:
        P_ordered: (N,3) ordered 3D points
        S_smooth: (n_eval,3) smooth spline points
        u_eval: (n_eval,) spline parameter values
        spl_tck: spline representation tuple
    """
    
    # Step 1: Concatenate lines with manual order and PC1 orientation
    P_concat = concatenate_lines_with_orientation(group_df, manual_line_order)
    
    if P_concat is None:
        return None, None, None, None
    
    # Step 2: Apply KNN reordering based on data type
    if data_type == "synthetic":
        P_ordered = order_points_nearest_neighbor(P_concat, k=knn_k)
    elif data_type == "real":
        P_ordered = order_points_nearest_neighbor_forward(P_concat, k=knn_k)
    else:
        raise ValueError("data_type must be 'synthetic' or 'real'")
    
    # Step 3: Fit smooth spline
    S_smooth, u_eval, spl_tck = fit_smooth_spline_3D(
        P_ordered,
        smoothing=smoothing,
        n_eval=n_eval,
        k=k
    )
    
    return P_ordered, S_smooth, u_eval, spl_tck


# ordering:


def order_line_by_pc1(df_line):

    """Conducts a PCA analysis to find the dominant
    direction of points within each camera."""

    P = df_line[["x", "y", "z"]].to_numpy()

    if len(P) < 2:
        return P

    C = P - P.mean(axis=0)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    v = Vt[0]
    t = C @ v
    idx = np.argsort(t)

    return P[idx]


def concatenate_lines_with_orientation(group_df, manual_line_order):

    """Separates the points by camera and reorders them by camera order and by the
    PC1 direction using Singular Value Decomposition (SVD)
    component within each camera. Points are then concatenated into
    a manual order to ensure continuity between adjacent segments."""

    ordered_blocks = []
    prev_last_point = None

    for line_id in manual_line_order:
        df_line = group_df[group_df["camera_line_id"] == line_id]

        if len(df_line) == 0:
            continue

        P = order_line_by_pc1(df_line)

        # Flip if needed to maintain continuity
        if prev_last_point is not None:
            dist_start = np.linalg.norm(P[0] - prev_last_point)
            dist_end = np.linalg.norm(P[-1] - prev_last_point)

            if dist_end < dist_start:
                P = P[::-1]

        ordered_blocks.append(P)
        prev_last_point = P[-1]

    if not ordered_blocks:
        return None

    return np.vstack(ordered_blocks)


def order_points_nearest_neighbor(P, k=10):

    """MEANT FOR SYNTHETIC DATA.
    Uses K nearest-neighbor (KNN) analysis to order of points
    where the manual order may confuse the spline. Selects the next
    closest unvisited point to the current one, and prefers points in
    the same direction as the previous step. However, if no suitable
    neighbor is found it falls back to the closest unvisited point,
    which can cause loops in real-world data with jumps/gaps."""

    P = np.asarray(P)
    N = len(P)

    tree = cKDTree(P)

    visited = np.zeros(N, dtype=bool)
    order = []

    current = np.argmin(P[:,0])
    prev_vec = None

    for _ in range(N):

        order.append(current)
        visited[current] = True

        dists, idx = tree.query(P[current], k=k)

        # ensure iterable
        idx = np.atleast_1d(idx)

        candidate = None

        for i in idx:

            if visited[i]:
                continue

            vec = P[i] - P[current]

            if prev_vec is not None:
                if np.dot(vec, prev_vec) < 0:
                    continue

            candidate = i
            break

        # fallback if no neighbor found
        if candidate is None:

            remaining = np.where(~visited)[0]

            if len(remaining) == 0:
                break

            dists = np.linalg.norm(P[remaining] - P[current], axis=1)
            candidate = remaining[np.argmin(dists)]

        prev_vec = P[candidate] - P[current]
        current = candidate

    return P[order]


def order_points_nearest_neighbor_forward(P, k=10):

    """ MEANT FOR REAL-WORLD/NOISY DATA
    Uses KNN to order points, but computes a general PCA on all
    points and forces the order to jump to the next point along the PC1
    direction. This prevents looping and backtracking in real-world data."""

    P = np.asarray(P)
    N = len(P)

    # compute global PCA direction
    C = P - P.mean(axis=0)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    pc1 = Vt[0]

    # coordinate points along PC1
    t = C @ pc1

    # start from the upstream endpoint
    current = np.argmin(t)

    tree = cKDTree(P)

    visited = np.zeros(N, dtype=bool)
    order = []

    prev_vec = None

    for _ in range(N):

        order.append(current)
        visited[current] = True

        dists, idx = tree.query(P[current], k=k)
        idx = np.atleast_1d(idx)

        candidate = None

        for i in idx:

            if visited[i]:
                continue

            vec = P[i] - P[current]

            # enforce local forward motion
            if prev_vec is not None and np.dot(vec, prev_vec) < 0:
                continue

            # enforce global forward motion
            if t[i] <= t[current]:
                continue

            candidate = i
            break

        # If no ideal nearest point is found, jump forward along PC1 only
        if candidate is None:

            remaining = np.where(~visited)[0]

            if len(remaining) == 0:
                break

            forward = remaining[t[remaining] > t[current]]

            if len(forward) == 0:
                break

            dists = np.linalg.norm(P[forward] - P[current], axis=1)
            candidate = forward[np.argmin(dists)]

        prev_vec = P[candidate] - P[current]
        current = candidate

    return P[order]

# Spline fitting:


def fit_smooth_spline_3D(P, smoothing=0.0, n_eval=1000, k=3):
    """
    Fits a parametric 3D smoothing spline.

    Parameters:

    P: (N,3) ordered 3D points
    smoothing (float): smoothing factor, s
    n_eval (int): number of spline evaluation points
    k (int): spline order (3 = cubic)

    Returns:

    S (n_eval,3): evaluated spline
    u_eval (n_eval,): parameter values
    tck (tuple): spline representation
    """

    if len(P) < 4:
        return None, None, None

    # Remove consecutive duplicate points
    keep = [0]
    for i in range(1, len(P)):
        if not np.allclose(P[i], P[keep[-1]]):
            keep.append(i)
    P = P[keep]

    if len(P) < 4:
        return None, None, None

    # Arc-length parameterization
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = s_cum[-1]
    u = s_cum / L if L > 0 else s_cum

    # Fit smoothing spline
    tck, u_out = splprep(
        [P[:,0], P[:,1], P[:,2]],
        u=u,
        s=smoothing,
        k=k
    )

    u_eval = np.linspace(0, 1, n_eval)
    S_eval = np.array(splev(u_eval, tck)).T

    return S_eval, u_eval, tck


""" Three-dimensional data method. Very robust for synthetic datasets,
and less robust but still capable of measuring real-world data. However,
it is unable to adjust for different lengths of spline and does not allow for
even sampling across the cross-set length. Data are skewed towards well-sampled
sections of the point cloud."""


def measure_height_k_nearest_mean(l1, l2, k, up_axis='z'):

    """ *** notes ***
    Could edit to gaussian weighted local k-nearest average instead of just
    average l1, l2 are np arrays of shape (N, 3) and (M,3) respectively
    l1 and l2 are lines in 3D space (projected onto point cloud from traced 2D
    images)
    This function makes N + M measurements of the instantaneous height
    between l1 and l2, using the mean of k-nearest points in both l1 and l2.
    nearest = nearest in x-y space, regardless of z axis
    Assumes dip = 0, or that the l1 and l2 coordinates have been rotated
    such that dip = 0
    makes one measurement per point in l1 and one per point in l2
    (in case there are gaps in one line that are covered by the other) """

    axis_idx = {'x': 0, 'y': 1, 'z': 2}
    if isinstance(up_axis, str):
        up_i = axis_idx[up_axis.lower()]
    elif isinstance(up_axis, int) and up_axis in [0, 1, 2]:
        up_i = up_axis
    else:
        raise ValueError("up_axis must be one of 'x', 'y', 'z', or 0/1/2")

    N = l1.shape[0]
    M = l2.shape[0]

    # make array to store heights which will be returned
    heights = np.zeros(N+M)

    # calculate xy distances from each point in l1 to all other points in l1
    # and all points in l2
    for i in range(N+M):
        # measurements for points in l1
        if i < N:
            l1_dists = np.sum((l1[:, :2] - l1[i, :2])**2, axis=1)
            l2_dists = np.sum((l2[:, :2] - l1[i, :2])**2, axis=1)
            ref_point = l1[i]
        # measurements for points in l2
        else:
            l1_dists = np.sum((l1[:, :2] - l2[i-N, :2])**2, axis=1)
            l2_dists = np.sum((l2[:, :2] - l2[i-N, :2])**2, axis=1)
            ref_point = l2[i-N]

        # get inds of k nearest points in l1 and l2
        l1_inds = np.argpartition(l1_dists, k-1)[:k]
        l2_inds = np.argpartition(l2_dists, k-1)[:k]

        # average vertical values by up_axis index
        l1_vertical = np.mean(l1[l1_inds, up_i])
        l2_vertical = np.mean(l2[l2_inds, up_i])

        heights[i] = np.abs(l1_vertical - l2_vertical)

    return heights


""" WINDOW SEGMENTATION. These functions take in the smooth splines, and then
fit windows to the data. The azimuth angle is adjustable in the parameters
cell."""


def compute_tangent_and_azimuth(tck, up_axis, n_eval=1000):

    """Computes both tangent and the azimuth along the chosen spline."""

    u_eval = np.linspace(0, 1, n_eval)

    # Compute the first derivative
    dxyz = np.array(splev(u_eval, tck, der=1)).T

    # Normalize the tangents
    T = dxyz / (np.linalg.norm(dxyz, axis=1, keepdims=True) + 1e-12)

    # Horizontal projection (for azimuth)
    axis_idx = {'x':0,'y':1,'z':2}
    up_i = axis_idx[up_axis]
    horiz = [i for i in range(3) if i != up_i]

    Th = T.copy()
    Th[:, up_i] = 0
    Th = Th / (np.linalg.norm(Th, axis=1, keepdims=True) + 1e-12)

    az = np.degrees(np.arctan2(
        Th[:, horiz[1]],
        Th[:, horiz[0]]
    ))

    az = (az + 360) % 360

    return u_eval, T, az


def segment_spline_by_azimuth(S, azimuth, threshold_deg=30, min_points=5):

    """Segments the spline based on a threshold azimuth angle. If this azimuth
    angle is exceeded and the previous segment has the minimum number of points
    (to avoid minor noise), starts a new segment. Returns a list of segments."""

    segments = []
    start = 0

    # Start with the first point's azimuth as reference.
    ref_az = azimuth[0]

    def ang_diff(a, b):
        diff = np.abs(a - b)
        return np.minimum(diff, 360 - diff)

    for i in range(1, len(azimuth)):

        if ang_diff(azimuth[i], ref_az) > threshold_deg:

            # Only split if the segment long enough
            if i - start >= min_points:
                segments.append((start, i))
                start = i
                ref_az = azimuth[i]

    segments.append((start, len(azimuth)))

    return segments


def fit_vertical_planes_from_segments(S, segments, T, up_axis):

    """Fits a vertical plane (or window) to each segment. Calculates
    the strike direction of the plane by averaging the horizontal tangents.
    Computes plane normal using the up-axis vector to ensure verticality,
    and fits the plane to the segment center."""

    planes = []

    axis_idx = {'x': 0, 'y': 1, 'z': 2}
    up_i = axis_idx[up_axis]

    for (i0, i1) in segments:

        S_seg = S[i0:i1]
        T_seg = T[i0:i1]

        # Average horizontal tangent
        Th = T_seg.copy()
        Th[:, up_i] = 0
        v = Th.mean(axis=0)
        v = v / (norm(v) + 1e-12)

        # Vertical plane normal
        e_up = np.zeros(3)
        e_up[up_i] = 1.0

        n = np.cross(v, e_up)
        n = n / (norm(n) + 1e-12)

        center = S_seg.mean(axis=0)

        planes.append({
            "segment": (i0, i1),
            "strike": v,
            "normal": n,
            "point": center
        })

    return planes


def segment_spline_windows(choice_group, S1_smooth, S2_smooth, spl1, spl2, P1,
                           P2, group_1, group_2, up_axis, azimuth_threshold=45,
                           min_seg_length=5, visualize=True):
    """
    Complete window segmentation pipeline for spline-based azimuth filtering.

    Inputs:
        - choice_group: "1" or "2" - which group's spline to segment
        - S1_smooth, S2_smooth: smooth spline arrays for both groups
        - spl1, spl2: spline tck tuples for both groups
        - P1, P2: original point arrays for both groups (not the KNN ordered,
            since those are meant for the spline-fitting only)
        - group_1, group_2: group id's, from the parameters cell
        - up_axis: 'x', 'y', or 'z' indicating vertical axis of the model
        - azimuth_threshold: degree threshold for segment splitting
        - min_seg_length: minimum points diverging past the azimuth threshold
            before a new segment can be added by the function
        - visualize: whether or not to show plots

    Returns:
        - window_planes: a list of window plane dicts
        - segments: list of (start, end) segment indices
        - u_eval: spline parameter values
        - az_active: azimuth values along spline
        - S_active: active spline array
        - P_active: active point array
        - group_label: active group id
    """

    # Helper functions
    def compute_tangent_and_azimuth(tck, up_axis, n_eval=1000):
        """Computes both tangent and the azimuth along the chosen spline."""
        u_eval = np.linspace(0, 1, n_eval)

        # Compute the first derivative
        dxyz = np.array(splev(u_eval, tck, der=1)).T

        # Normalize the tangents
        T = dxyz / (np.linalg.norm(dxyz, axis=1, keepdims=True) + 1e-12)

        # Horizontal projection (for azimuth)
        axis_idx = {'x': 0, 'y': 1, 'z': 2}
        up_i = axis_idx[up_axis]
        horiz = [i for i in range(3) if i != up_i]

        Th = T.copy()
        Th[:, up_i] = 0
        Th = Th / (np.linalg.norm(Th, axis=1, keepdims=True) + 1e-12)

        az = np.degrees(np.arctan2(
            Th[:, horiz[1]],
            Th[:, horiz[0]]
        ))

        az = (az + 360) % 360

        return u_eval, T, az

    def segment_spline_by_azimuth(S, azimuth, threshold_deg=30, min_points=5):

        """Segments the spline based on a threshold azimuth angle. If this
        azimuth angle is exceeded and the previous segment has the minimum
        number of points (to avoid minor noise), starts a new segment.
        Returns a list of segments."""

        segments = []
        start = 0
        ref_az = azimuth[0]

        def ang_diff(a, b):
            diff = np.abs(a - b)
            return np.minimum(diff, 360 - diff)

        for i in range(1, len(azimuth)):
            if ang_diff(azimuth[i], ref_az) > threshold_deg:
                if i - start >= min_points:
                    segments.append((start, i))
                    start = i
                    ref_az = azimuth[i]

        segments.append((start, len(azimuth)))
        return segments

    def fit_vertical_planes_from_segments(S, segments, T, up_axis):

        """Fits a vertical plane (or window) to each segment. Calculates
        the strike direction of the plane by averaging the horizontal tangents.
        Computes plane normal using the up-axis vector to ensure verticality,
        and fits the plane to the segment center."""

        planes = []

        axis_idx = {'x': 0, 'y': 1, 'z': 2}
        up_i = axis_idx[up_axis]

        for (i0, i1) in segments:
            S_seg = S[i0:i1]
            T_seg = T[i0:i1]

            # Average horizontal tangent
            Th = T_seg.copy()
            Th[:, up_i] = 0
            v = Th.mean(axis=0)
            v = v / (norm(v) + 1e-12)

            # Vertical plane normal
            e_up = np.zeros(3)
            e_up[up_i] = 1.0

            n = np.cross(v, e_up)
            n = n / (norm(n) + 1e-12)

            center = S_seg.mean(axis=0)

            planes.append({
                "segment": (i0, i1),
                "strike": v,
                "normal": n,
                "point": center
            })

        return planes

    def plot_vertical_plane(ax, strike, center, up_axis,
                            ext_along=1.0, ext_up=0.5, alpha=0.25):
        axis_idx = {'x': 0, 'y': 1, 'z': 2}
        up_i = axis_idx[up_axis]

        e_up = np.zeros(3)
        e_up[up_i] = 1.0

        u = strike
        w = e_up

        s = np.linspace(-ext_along, ext_along, 10)
        t = np.linspace(-ext_up, ext_up, 10)
        Sg, Tg = np.meshgrid(s, t)

        XX = center[0] + Sg*u[0] + Tg*w[0]
        YY = center[1] + Sg*u[1] + Tg*w[1]
        ZZ = center[2] + Sg*u[2] + Tg*w[2]

        ax.plot_surface(XX, YY, ZZ, alpha=alpha)

    # Select the active spline based on choice_group
    if choice_group == "1":
        S_active = S1_smooth
        spl_active = spl1
        P_active = P1
        group_label = group_1
    elif choice_group == "2":
        S_active = S2_smooth
        spl_active = spl2
        P_active = P2
        group_label = group_2
    else:
        raise ValueError("choice_group must be '1' or '2'")

    # Compute tangents and azimuth
    u_eval, T_active, az_active = compute_tangent_and_azimuth(spl_active, up_axis)

    # Segment by azimuth
    segments = segment_spline_by_azimuth(
        S_active, az_active,
        threshold_deg=azimuth_threshold,
        min_points=min_seg_length
    )

    # Fit vertical planes
    planes = fit_vertical_planes_from_segments(S_active, segments, T_active, up_axis)

    if visualize:
        # First figure: 3D spline with planes
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Raw points
        ax.scatter(P_active[:, 0], P_active[:, 1], P_active[:, 2], s=6, alpha=0.2)

        # Spline colored by segment
        cmap = cm.get_cmap('turbo', len(segments))
        for i, (i0, i1) in enumerate(segments):
            S_seg = S_active[i0:i1]
            ax.plot(S_seg[:, 0], S_seg[:, 1], S_seg[:, 2], linewidth=3, color=cmap(i))

        # Plot planes
        for i, plane in enumerate(planes):
            plot_vertical_plane(ax, plane["strike"], plane["point"], up_axis,
                                ext_along=0.8, ext_up=0.3)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title("Spline-Based Azimuth Window Segmentation")
        plt.show()

        # Second figure: azimuth along spline
        fig2, ax2 = plt.subplots(figsize=(12, 4))
        ax2.plot(u_eval, az_active, color='lightgray', lw=1, label='azimuth')

        cmap2 = cm.get_cmap('turbo', len(segments))
        for idx, (i0, i1) in enumerate(segments):
            ax2.plot(u_eval[i0:i1], az_active[i0:i1], color=cmap2(idx), lw=2)
            ax2.scatter(u_eval[i0:i1], az_active[i0:i1], color=cmap2(idx), s=8)

        for (i0, i1) in segments:
            ax2.axvline(u_eval[i0], color='k', ls=':', alpha=0.4)

        ax2.axhline(azimuth_threshold, color='red', ls='--',
                    label=f'threshold ±{azimuth_threshold}°')
        ax2.axhline(360 - azimuth_threshold, color='red', ls='--')

        ax2.set_xlabel('Spline parameter $u$')
        ax2.set_ylabel('Azimuth (degrees)')
        ax2.set_title(f'Azimuth along spline group {choice_group} with segmented regions')
        ax2.legend(loc='upper right')
        plt.tight_layout()
        plt.show()

        # Third figure: 3D spline colored by segments
        fig3 = plt.figure(figsize=(10, 8))
        ax3 = fig3.add_subplot(111, projection='3d')

        cmap3 = cm.get_cmap('turbo', len(segments))
        for idx, (i0, i1) in enumerate(segments):
            S_seg = S_active[i0:i1]
            ax3.plot(S_seg[:, 0], S_seg[:, 1], S_seg[:, 2], color=cmap3(idx), linewidth=3)
            ax3.scatter(S_seg[:, 0], S_seg[:, 1], S_seg[:, 2], color=cmap3(idx), s=10, alpha=0.9)

        for (i0, i1) in segments:
            p = S_active[i0]
            ax3.scatter(p[0], p[1], p[2], color='k', s=30)

        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        ax3.set_title(f'3D spline {choice_group} with segments color-coded by azimuth')
        plt.tight_layout()
        plt.show()

    # Convert to a window format
    window_planes = []
    for i, plane in enumerate(planes):
        i0, i1 = plane["segment"]
        u_left = u_eval[i0]
        u_right = u_eval[i1 - 1]

        window_planes.append({
            "name": f"Win_{i+1}",
            "strike": plane["strike"],
            "normal": plane["normal"],
            "point": plane["point"],
            "u_interval": (u_left, u_right)
        })

    return window_planes, segments, u_eval, az_active, S_active, P_active, group_label


""" STITCHING. Here, functions build a union point cloud and axis,
so that the planes can be stitched together along one continuous axis."""


def stitch_spline_segments(P1, P2, P_union, up_axis, v_union, ctr_union,
                           spl_active, window_planes, _axis_idx,
                           group_1, group_2, visualize=True):
    """
    Projects the 3D points onto the 2D spline-based planes ('windows')
    Stitches these windows together to produce a geometrically accurate
    2D representation of the cross-set.

    Parameters:
        P1, P2: (N,3) and (M,3) point arrays for the two groups
        P_union: union of P1 and P2
        up_axis: 'x', 'y', or 'z' indicating vertical axis
        v_union: principal direction vector from union plane fitting
        ctr_union: center point from union plane fitting
        spl_active: spline representation (tck tuple) for active group
        window_planes: list of window plane dicts with strike, normal, point, u_interval
        _axis_idx: dict mapping 'x'/'y'/'z' to axis indices (0/1/2)
        group_1, group_2: group identifiers (for labels)
        visualize: bool, whether to show plots

    Returns:
        segments: list of dicts with keys 'name', 'u', 'v', 'group'
    """

    # Helper functions
    def unit(v):
        v = np.asarray(v, float)
        n = norm(v)
        return v / (n + 1e-12)

    def horizontalize_3d(v: np.ndarray, up_axis: str) -> np.ndarray:
        """Zeros the up-axis component."""
        out = np.array(v, float, copy=True)
        out[..., _axis_idx[up_axis]] = 0.0
        return out

    def up_vector(up_axis: str) -> np.ndarray:
        i = _axis_idx[up_axis]
        e = np.zeros(3, float); e[i] = 1.0
        return e

    def u_along_dir(P, U, O):
        return (P - O) @ unit(U)

    def project_points_to_plane(P, n, P0):
        """Orthogonally projects points (P) to plane with normal n through P0."""
        n = np.asarray(n, float)
        n = n / (norm(n) + 1e-12)
        v = P - P0
        d = v @ n
        return P - np.outer(d, n)

    # Build union point cloud
    n1 = len(P1)
    n2 = len(P2)
    gid_union = np.r_[np.full(n1, 1, dtype=int),
                      np.full(n2, 2, dtype=int)]

    # Compute a global strike direction
    U_global = unit(horizontalize_3d(v_union, up_axis))
    V_up = up_vector(up_axis)
    O_global = ctr_union.astype(float)
    v0 = float(O_global @ V_up)

    # Establish a global u coordinate for the stitching axis
    u_global = u_along_dir(P_union, U_global, O_global)

    # Sort points from left to right
    order = np.argsort(u_global)
    P_sorted = P_union[order]
    gid_sorted = gid_union[order]
    u_sorted = u_global[order]

    # Dense sampling of spline
    u_sample = np.linspace(0, 1, 2000)
    S_sample = np.array(splev(u_sample, spl_active)).T

    tree = cKDTree(S_sample)
    dist, idx = tree.query(P_union)

    # Spline parameter assigned to each union point
    u_point = u_sample[idx]
    u_point_sorted = u_point[order]

    segments = []
    cum_extra = 0.0
    eps = 1e-12

    # Sort windows by spline parameter
    W_sorted = sorted(window_planes, key=lambda w: w["u_interval"][0])

    for W in W_sorted:
        u_left, u_right = W["u_interval"]
        buffer = 0.000

        mask = (u_point_sorted >= u_left + buffer) & \
            (u_point_sorted < u_right - buffer)

        if not np.any(mask):
            continue

        P_seg = P_sorted[mask]
        g_seg = gid_sorted[mask]
        u_seg_global = u_sorted[mask]

        n_loc = W["normal"]
        P_loc = W["point"]
        U_loc = unit(horizontalize_3d(W["strike"], up_axis))

        # Project points to the local plane
        C = project_points_to_plane(P_seg, n_loc, P_loc)
        v = (C @ V_up) - v0

        # Local strike coordinate
        l = u_along_dir(C, U_loc, P_loc)

        # Stitch endpoints using global ordering
        u_left_global = np.min(u_seg_global)
        u_right_global = np.max(u_seg_global)

        u_seg_spline = u_point_sorted[mask]

        l_left = l[np.argmin(u_seg_spline)]
        l_right = l[np.argmax(u_seg_spline)]

        if (l_right - l_left) < 0:
            U_loc = -U_loc
            l = -l

        # Monotone stitching
        denom = (u_right_global - u_left_global)
        if abs(denom) < eps:
            alpha = np.zeros_like(u_seg_global)
        else:
            alpha = (u_seg_global - u_left_global) / denom

        # Ensure windows are oriented correctly
        s_start = cum_extra
        l_min = np.min(l)
        l_max = np.max(l)

        s = s_start + (l - l_min)
        cum_extra += (l_max - l_min)

        for gval in np.unique(g_seg):
            m = (g_seg == gval)
            segments.append({
                "name": W["name"],
                "u": s[m],
                "v": v[m],
                "group": int(gval),
            })

    if visualize:
        # Plot each window for diagnostics
        n_win = len(W_sorted)
        ncols = 3
        nrows = int(np.ceil(n_win / ncols))

        fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows))
        axes = np.atleast_1d(axes).flatten()

        for ax, W in zip(axes, W_sorted):
            u_left, u_right = W["u_interval"]
            mask = (u_point_sorted >= u_left) & (u_point_sorted <= u_right)

            if not np.any(mask):
                ax.set_title(f"{W['name']} (no points)")
                ax.axis("off")
                continue

            P_seg = P_sorted[mask]
            g_seg = gid_sorted[mask]

            n_loc = W["normal"]
            P_loc = W["point"]
            U_loc = unit(horizontalize_3d(W["strike"], up_axis))

            C = project_points_to_plane(P_seg, n_loc, P_loc)

            l = u_along_dir(C, U_loc, P_loc)
            v = (C @ V_up) - v0

            for gval in np.unique(g_seg):
                m = (g_seg == gval)
                ax.plot(l[m], v[m], '.', ms=3, label=f"G{gval}")

            ax.set_title(W["name"])
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, ls=":")
            ax.legend(fontsize=7)

        # Hide unused axes
        for ax in axes[n_win:]:
            ax.axis("off")

        plt.suptitle("Raw Projection in Each Local Plane")
        plt.tight_layout()
        plt.show()

        # Plot the final stitched profile
        plt.figure(figsize=(12, 6))

        group_styles = {
            1: dict(marker='.', ms=3, ls=''),
            2: dict(marker='.', ms=3, ls=''),
        }

        plotted = set()

        for seg in segments:
            gid = seg["group"]
            style = group_styles.get(gid, dict(marker='.', ms=3, ls=''))
            label = f"Group {gid}" if gid not in plotted else None
            plt.plot(seg["u"], seg["v"], label=label, **style)
            plotted.add(gid)

        plt.gca().set_aspect("equal", adjustable="box")
        plt.grid(True, ls=":")
        plt.xlabel("s (stitched strike)")
        plt.ylabel(f"v (vertical +{up_axis.upper()})")
        plt.title("Stitched 2D Cross-Section")
        plt.legend()
        plt.show()

    return segments


""" 2D spline fitting and initial thickness measurement step."""


def remove_s_duplicates(s, v, tol=1e-9):

    """Average points with virtually identical s to remove seam duplicates."""

    if len(s) == 0:
        return s, v
    s = np.asarray(s, float); v = np.asarray(v, float)
    s_out, v_out = [s[0]], [v[0]]
    acc_v, acc_n = v[0], 1
    for i in range(1, len(s)):
        if abs(s[i] - s_out[-1]) <= tol:
            acc_v += v[i]; acc_n += 1
            v_out[-1] = acc_v / acc_n
        else:
            s_out.append(s[i])
            v_out.append(v[i])
            acc_v, acc_n = v[i], 1
    return np.asarray(s_out), np.asarray(v_out)


def collect_group_points(segments):

    """Creates sorted s and v arrays from stitched segments.
    Removes duplicate points along s."""

    by_group = {}
    for seg in segments:
        g = int(seg["group"])
        by_group.setdefault(g, ([], []))
        by_group[g][0].append(np.asarray(seg["u"], float))
        by_group[g][1].append(np.asarray(seg["v"], float))
    out = {}
    for g, (Ss, Vs) in by_group.items():
        if not Ss:
            continue
        s = np.concatenate(Ss)
        v = np.concatenate(Vs)
        ord_ = np.argsort(s)
        s, v = s[ord_], v[ord_]
        s, v = remove_s_duplicates(s, v, tol=1e-9)
        out[g] = {"s": s, "v": v}
    return out


def linear_interpolation(s_sorted, v_sorted, fill_mode="nan"):
    """Returns an interpolated function:
    f(x) = piecewise-linear(s_sorted, v_sorted)"""

    if len(s_sorted) == 0:
        # empty: always NaN
        return lambda x: np.full_like(np.asarray(x, float), np.nan, dtype=float)
    if len(s_sorted) == 1:
        # degenerate: constant
        c = float(v_sorted[0])
        return lambda x: np.full_like(np.asarray(x, float), c, dtype=float)
    if fill_mode == "clamp":
        left_val, right_val = float(v_sorted[0]), float(v_sorted[-1])
    else:  # "nan"
        left_val, right_val = np.nan, np.nan
    xp = s_sorted.copy()
    fp = v_sorted.copy()

    def f(x):
        x = np.asarray(x, float)
        return np.interp(x, xp, fp, left=left_val, right=right_val)
    return f


def sample_spline_2d(f, domain, n=1200):

    """Samples across the spline function along its domain,
    and filters out NaNs."""
    s0, s1 = domain
    if not (np.isfinite(s0) and np.isfinite(s1)) or s1 <= s0:
        return np.empty((0, 2))
    s = np.linspace(s0, s1, n)
    v = f(s)
    m = np.isfinite(v)
    return np.column_stack([s[m], v[m]])


def crop_splines_by_axis(p1, p2, axis="x", min_val=None, max_val=None, sync_pairs=True):

    """Crops splines to a shared range along the 'x' axis (same as s). This is useful
    where one spline is much longer, as you don't need to measure thickness where there
    is no cross-set."""

    ax = 0 if str(axis).lower() == "x" else 1
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)

    if not sync_pairs:
        def _mask(P):
            m = np.ones(len(P), dtype=bool)
            if min_val is not None:
                m &= P[:, ax] >= min_val
            if max_val is not None:
                m &= P[:, ax] <= max_val
            return m
        return p1[_mask(p1)], p2[_mask(p2)]

    lo = min_val if min_val is not None else max(p1[:, ax].min(), p2[:, ax].min())
    hi = max_val if max_val is not None else min(p1[:, ax].max(), p2[:, ax].max())
    m1 = (p1[:, ax] >= lo) & (p1[:, ax] <= hi)
    m2 = (p2[:, ax] >= lo) & (p2[:, ax] <= hi)
    return p1[m1], p2[m2]


def _unique_sorted_1d(s, v, eps=1e-12):

    """Sorts by s (again), just to prevent any interpolation issues."""

    idx = np.argsort(s)
    s = np.asarray(s, float)[idx]
    v = np.asarray(v, float)[idx]
    keep = np.concatenate(([True], s[1:] > s[:-1] + eps))
    return s[keep], v[keep]


def find_first_intersection(u, thickness):
    thickness = np.asarray(thickness)

    for i in range(len(thickness) - 1):
        t1, t2 = thickness[i], thickness[i+1]

        # check if segment crosses zero
        if t1 == 0:
            return u[i], i
        if t1 * t2 < 0:
            # linear interpolation for better accuracy
            alpha = abs(t1) / (abs(t1) + abs(t2))
            u_cross = u[i] * (1 - alpha) + u[i+1] * alpha
            return u_cross, i + 1

    return None, None


def crop_at_first_intersection(u, thickness, P_resampled, Q_resampled):
    u_cross, idx = find_first_intersection(u, thickness)

    if idx is None:
        return u, thickness, P_resampled, Q_resampled

    return (
        u[:idx],
        thickness[:idx],
        P_resampled[:idx],
        Q_resampled[:idx]
    )


def thickness_from_sv(P, Q, n_eval=600, plot=True, title_prefix="",
                      label1="Group 1", label2="Group 2",
                      color1="C0", color2="C1",
                      up_axis="z"):

    """
    Compute thickness along the shared grid, using v (AKA up_axis).
    Produces stats, u_grid, and thickness variables that are called upon later
    """

    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    if len(P) < 2 or len(Q) < 2:
        raise ValueError("Need at least two points in each spline.")

    s1, v1 = P[:, 0], P[:, 1]
    s2, v2 = Q[:, 0], Q[:, 1]
    s1, v1 = _unique_sorted_1d(s1, v1)
    s2, v2 = _unique_sorted_1d(s2, v2)

    s_min = max(s1.min(), s2.min())
    s_max = min(s1.max(), s2.max())
    if not (s_max > s_min):
        raise ValueError("No overlap in s between the two splines.")

    u_grid = np.linspace(s_min, s_max, n_eval)
    v1u = np.interp(u_grid, s1, v1)
    v2u = np.interp(u_grid, s2, v2)
    thickness = v2u - v1u  # signed Δv (Group2 - Group1)

    stats = dict(
        mean=float(np.nanmean(thickness)),
        max=float(np.nanmax(thickness)),
        std=float(np.nanstd(thickness)),
        cov=float(np.nanstd(thickness) / (np.nanmean(thickness) if np.nanmean(thickness)!=0 else np.nan))
    )

    if plot:
        try:
            lbl1 = f"G{group_1}"
            lbl2 = f"G{group_2}"
        except NameError:
            lbl1, lbl2 = "Group 1", "Group 2"

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))

        # original sampled curves
        ax1.plot(P[:, 0], P[:, 1], ".", ms=2.5, alpha=0.6, color="C0", label=f"{label1} points")
        ax1.plot(Q[:, 0], Q[:, 1], ".", ms=2.5, alpha=0.6, color="C1", label=f"{label2} points")

        # resampled on shared s-grid
        ax1.plot(u_grid, v1u, "-", lw=2, color=color1, label=f"{lbl1} (u-grid)")
        ax1.plot(u_grid, v2u, "-", lw=2, color=color2, label=f"{lbl2} (u-grid)")

        ax1.set_aspect('equal', adjustable='box')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlabel("s (stitched strike)")
        ax1.set_ylabel(f"v (vertical, +{up_axis.upper()})")
        ax1.set_title((title_prefix + " " if title_prefix else "") + "Splines resampled on shared s-grid")
        ax1.legend(loc='best')

        ax2.plot(u_grid, thickness, lw=2, color="tab:purple", label="Thickness = v2 - v1")
        ax2.set_xlabel("s (shared)")
        ax2.set_ylabel("Thickness (Δv)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='best')
        plt.tight_layout()
        plt.show()

    return dict(u_grid=u_grid, thickness=thickness,
                S1_resampled=np.column_stack([u_grid, v1u]),
                S2_resampled=np.column_stack([u_grid, v2u]),
                stats=stats)


def build_and_measure_splines(
    segments,
    group_1,
    group_2,
    spline_mode="nan",
    n_sample=1200,
    n_eval=600,
    plot=True,
    up_axis="z"
):
    """
    Collects stitched points, and fits linear splines
    to enable continuous measurement.
    Resamples these splines, crops them to ensure extra length
    does not skew the measurement, and then computes thickness.
    """

    # collect data
    group_data = collect_group_points(segments)

    gid1 = int(group_1)
    gid2 = int(group_2)

    available = sorted(group_data.keys())

    if {gid1, gid2}.issubset(group_data.keys()):
        k1, k2 = gid1, gid2
    elif {1, 2}.issubset(group_data.keys()):
        k1, k2 = 1, 2
    else:
        k1, k2 = available[:2]

    label_map = {k1: gid1, k2: gid2}

    # Build a spline
    def build_spline_for_key(k):
        s = group_data.get(k, {}).get("s", np.array([]))
        v = group_data.get(k, {}).get("v", np.array([]))
        f = linear_interpolation(s, v, fill_mode=spline_mode)
        dom = (float(np.min(s)), float(np.max(s))) if len(s) else (np.nan, np.nan)
        return f, dom

    spline_top, dom_top = build_spline_for_key(k1)
    spline_bottom, dom_bottom = build_spline_for_key(k2)

    colors = {k1: "#62c6bf", k2: "#9a72aa"}

    # resample
    spline1_2d = sample_spline_2d(spline_top, dom_top, n=n_sample)
    spline2_2d = sample_spline_2d(spline_bottom, dom_bottom, n=n_sample)

    # crop the spline
    spline1_2d, spline2_2d = crop_splines_by_axis(
        spline1_2d, spline2_2d, axis="x", sync_pairs=True
    )

    # thickness outputs
    out = thickness_from_sv(
        spline1_2d,
        spline2_2d,
        n_eval=n_eval,
        plot=plot,
        title_prefix=f"G{group_1} vs G{group_2}",
        label1=f"G{group_1}",
        label2=f"G{group_2}",
        color1=colors[k1],
        color2=colors[k2],
        up_axis=up_axis
    )

    # return a structure compatible with the notebook
    return {
        "spline_top": spline_top,
        "spline_bottom": spline_bottom,
        "dom_top": dom_top,
        "dom_bottom": dom_bottom,
        "spline1_2d": spline1_2d,
        "spline2_2d": spline2_2d,
        "u_grid": out["u_grid"],
        "thickness": out["thickness"],
        "stats": out["stats"],
        "S1_resampled": out["S1_resampled"],
        "S2_resampled": out["S2_resampled"]
    }


""" Filtering Function """


def filter_thickness_jaggedness(
    out,
    k2=30.0,
    k2bottom=0.01,
    end_buffer_frac=0.005,
    min_run_frac=0.01,
    plot=True,
    color1="C0",
    color2="C1"
):
    """
    Filters jagged regions in thickness signal using curvature thresholds.

    Inputs:
    - out : dict
        Output from thickness_from_sv (must contain u_grid, thickness, S1_resampled, S2_resampled)
    - k2 : float
        Upper curvature threshold
    - k2bottom : float
        Lower curvature threshold
    - min_run_frac : float
        Minimum contiguous valid run length (fraction of total length)
    - plot : bool
        Option to generate diagnostic plots
    - color1, color2 : str
        Colors for plotting

    Outputs:
    - returns a dict with:
        valid_mask, u_grid, thickness,
        S1, S2,
        stats_kept (or None if insufficient data)
    """

    # --- unpack ---
    u_grid = out["u_grid"]
    thickness = out["thickness"]
    S1 = out["S1_resampled"]
    S2 = out["S2_resampled"]

    # --- derivatives ---
    d1 = np.gradient(thickness, u_grid)
    d2 = np.gradient(d1, u_grid)

    eps = 1e-12
    b2 = np.median(np.abs(d2)) + eps

    invalid = (np.abs(d2) / b2 > k2) | (np.abs(d2) / b2 < k2bottom)
    valid = ~invalid

    N = len(u_grid)

    # option to trim the ends
    # end_buffer = max(1, int(end_buffer_frac * N))
    # valid[:end_buffer] = False
    # valid[-end_buffer:] = False

    # remove runs that are super short
    def drop_short_runs(mask, min_len):
        m = mask.copy()
        i = 0
        while i < len(m):
            if m[i]:
                j = i
                while j < len(m) and m[j]:
                    j += 1
                if (j - i) < min_len:
                    m[i:j] = False
                i = j
            else:
                i += 1
        return m

    valid = drop_short_runs(valid, max(1, int(min_run_frac * N)))

    if plot:

        segs_all = np.stack([S1, S2], axis=1)
        segs_valid = segs_all[valid]
        segs_invalid = segs_all[~valid]

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

        ax1.plot(u_grid, thickness, lw=2, label='Thickness')
        ax1.fill_between(u_grid, thickness.min(), thickness.max(),
                         where=~valid, step='mid', alpha=0.12, label='Excluded')
        ax1.set_ylabel('Thickness')
        ax1.set_title('Thickness vs s (derivative-based filtering)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(u_grid, np.abs(d2)/b2, lw=1.5, label='|d2| / median(|d2|)')
        ax2.axhline(k2, color='r', ls='--', label=f'k2={k2}')
        ax2.axhline(k2bottom, color='orange', ls='--', label=f'k2bottom={k2bottom}')
        ax2.set_ylabel('Curvature score')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        ax3.plot(S1[:, 0], S1[:, 1], lw=1.5, color=color1, label='Spline 1')
        ax3.plot(S2[:, 0], S2[:, 1], lw=1.5, color=color2, label='Spline 2')

        if len(segs_valid):
            ax3.add_collection(LineCollection(segs_valid, colors='tab:green',
                                              linewidths=1.8, alpha=0.8, label='Kept'))
        if len(segs_invalid):
            ax3.add_collection(LineCollection(segs_invalid, colors='tab:red',
                                              linewidths=1.8, alpha=0.6, label='Excluded'))

        ax3.set_aspect('equal', adjustable='datalim')
        ax3.set_title('Resampled splines with kept/excluded samples')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        plt.tight_layout()
        plt.show()

    # information about the kept region
    stats_kept = None

    if valid.sum() >= 4:
        u_keep = u_grid[valid]
        uq = np.linspace(u_keep.min(), u_keep.max(), 100)

        def interp_u(u_src, pts_src, u_query):
            idx = np.argsort(u_src)
            u_src = u_src[idx]
            pts_src = pts_src[idx]
            xqi = np.interp(u_query, u_src, pts_src[:, 0])
            yqi = np.interp(u_query, u_src, pts_src[:, 1])
            return np.column_stack([xqi, yqi])

        S1q = interp_u(u_grid[valid], S1[valid], uq)
        S2q = interp_u(u_grid[valid], S2[valid], uq)

        n = np.array([0.0, 1.0])
        proj_q = np.dot(S2q - S1q, n)

        mean_th = np.abs(proj_q).mean()
        max_th = np.abs(proj_q).max()
        std_th = np.abs(proj_q).std()
        cv_th = std_th / mean_th if mean_th != 0 else np.inf

        stats_kept = dict(mean=mean_th, max=max_th, std=std_th, cov=cv_th)

    return {
        "valid_mask": valid,
        "u_grid": u_grid,
        "thickness": thickness,
        "S1": S1,
        "S2": S2,
        "stats_kept": stats_kept
    }


""" FINAL MEASUREMENT STEP!! Choose whether to measure on valid regions only,
or on the full pchip spline extent."""


def measure_thickness_final(
    out,
    valid_mask,
    group_1,
    group_2,
    N_measurements=200,
    mode="full_extent",  # "valid_only" or "full_extent"
    interp_kind="pchip",
    allow_extrap=False,
    plot=True,
    color1="C0",
    color2="C1"
):
    """
    Final thickness measurement step.

    Parameters
    out : dict
        Output from thickness_from_sv
    valid_mask : array
        Boolean mask from filtering step
    N_measurements : int
        Number of measurements
    mode : str
        "valid_only" or "full_extent"
    interp_kind : str
        "pchip", "akima", or "cubic"
    allow_extrap : bool
    plot : bool

    Returns: dict with stats + u_even + thickness
    """

    u_grid = out["u_grid"]
    S1 = out["S1_resampled"]
    S2 = out["S2_resampled"]

    n = np.array([0.0, 1.0])

    def interp_u(u_src, pts_src, u_query):
        idx = np.argsort(u_src)
        u_src = u_src[idx]
        pts_src = pts_src[idx]
        xqi = np.interp(u_query, u_src, pts_src[:, 0])
        yqi = np.interp(u_query, u_src, pts_src[:, 1])
        return np.column_stack([xqi, yqi])

    # Option 1: measure only the valid sections
    if mode == "valid_only":

        intervals_idx = []
        i = 0
        while i < len(u_grid):
            if valid_mask[i]:
                j = i
                while j < len(u_grid) and valid_mask[j]:
                    j += 1
                intervals_idx.append((i, j))
                i = j
            else:
                i += 1

        if not intervals_idx:
            raise RuntimeError("No valid intervals after filtering.")

        lengths = [u_grid[j-1] - u_grid[i] for (i, j) in intervals_idx]
        total_len = sum(max(1e-12, L) for L in lengths)

        counts = [max(2, int(round(N_measurements * (L / total_len)))) for L in lengths]

        while sum(counts) > N_measurements:
            k = np.argmax(counts)
            if counts[k] > 2:
                counts[k] -= 1
            else:
                break

        while sum(counts) < N_measurements:
            k = np.argmax(lengths)
            counts[k] += 1

        S1q_list, S2q_list, uq_list = [], [], []

        for (i0, i1), n_i in zip(intervals_idx, counts):
            u_seg = u_grid[i0:i1]
            if len(u_seg) < 2:
                continue
            uq = np.linspace(u_seg.min(), u_seg.max(), n_i)
            S1q_list.append(interp_u(u_seg, S1[i0:i1], uq))
            S2q_list.append(interp_u(u_seg, S2[i0:i1], uq))
            uq_list.append(uq)

        S1q = np.vstack(S1q_list)
        S2q = np.vstack(S2q_list)
        u_even = np.concatenate(uq_list)

        proj = np.dot(S2q - S1q, n)

    # Option 2: measure the full extent, with splines interpolated through
    # invalid sections

    elif mode == "full_extent":

        u_valid = u_grid[valid_mask]
        S1_valid = S1[valid_mask]
        S2_valid = S2[valid_mask]

        if len(u_valid) < 4:
            raise RuntimeError("Too few valid points to refit.")

        idx = np.argsort(u_valid)
        u_valid = u_valid[idx]
        S1_valid = S1_valid[idx]
        S2_valid = S2_valid[idx]

        def fit_parametric(uv, pts, kind):
            if kind == "pchip":
                x_spl = PchipInterpolator(uv, pts[:, 0], extrapolate=allow_extrap)
                y_spl = PchipInterpolator(uv, pts[:, 1], extrapolate=allow_extrap)
            elif kind == "akima":
                x_spl = Akima1DInterpolator(uv, pts[:, 0])
                y_spl = Akima1DInterpolator(uv, pts[:, 1])
                x_spl.extrapolate = allow_extrap
                y_spl.extrapolate = allow_extrap
            elif kind == "cubic":
                x_spl = CubicSpline(uv, pts[:, 0], extrapolate=allow_extrap)
                y_spl = CubicSpline(uv, pts[:, 1], extrapolate=allow_extrap)
            else:
                raise ValueError("Unknown interpolator")

            return x_spl, y_spl

        x1_spl, y1_spl = fit_parametric(u_valid, S1_valid, interp_kind)
        x2_spl, y2_spl = fit_parametric(u_valid, S2_valid, interp_kind)

        u_min = max(u_grid.min(), u_valid.min()) if not allow_extrap else u_grid.min()
        u_max = min(u_grid.max(), u_valid.max()) if not allow_extrap else u_grid.max()

        u_even = np.linspace(u_min, u_max, N_measurements)

        S1q = np.column_stack([x1_spl(u_even), y1_spl(u_even)])
        S2q = np.column_stack([x2_spl(u_even), y2_spl(u_even)])

        proj = np.dot(S2q - S1q, n)

        invalid = ~valid_mask
        bad_spans = []
        i = 0
        while i < len(u_grid):
            if invalid[i]:
                j = i
                while j < len(u_grid) and invalid[j]:
                    j += 1
                bad_spans.append((u_grid[i], u_grid[j-1]))
                i = j
            else:
                i += 1

        # (1) XY

        fig, ax = plt.subplots(figsize=(12, 6))
        #ax.plot(S1[:,0], S1[:,1], color='C0', lw=1.0, alpha=0.4, label=f'Spline {group_1} (original u-grid)')
        #ax.plot(S2[:,0], S2[:,1], color='C1', lw=1.0, alpha=0.4, label=f'Spline {group_2} (original u-grid)')

        # dense refit curves
        uu_dense = np.linspace(u_valid.min(), u_valid.max(), 600)
        ax.plot(x1_spl(uu_dense), y1_spl(uu_dense), color=color1, lw=2.0,
                label=f'Spline {group_1}' if group_1 else 'Spline 1')

        ax.plot(x2_spl(uu_dense), y2_spl(uu_dense), color=color2, lw=2.0,
                label=f'Spline {group_2}' if group_2 else 'Spline 2')

        # draw measurement segments along n
        step_vis = max(1, len(u_even)//N_measurements)
        for p1, p2 in zip(S1q[::step_vis], S2q[::step_vis]):
            dv = p2 - p1
            mag = np.dot(dv, n)
            p2n = p1 + mag * n
            ax.plot([p1[0], p2n[0]], [p1[1], p2n[1]], color='gray', alpha=0.5, lw=0.8)

        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('Stitched Strike')
        ax.set_ylabel('Z')
        ax.grid(True, alpha=0.3)
        #ax.legend(loc='best')
        #ax.set_title(f'{N_measurements} Measurements Across Splines {group_1} and {group_2}')
        plt.tight_layout()
        plt.show()

        # (2) Thickness vs u, shading previously invalid zones
        fig, ax = plt.subplots(figsize=(10, 4))
        # original thickness on u_grid for context
        orig_proj = np.dot(S2 - S1, n)
        ax.plot(u_grid, orig_proj, color='k', lw=1.0, alpha=0.3, label='Original thickness (u-grid)')
        # refit thickness on even grid
        ax.plot(u_even, proj, color='C2', lw=2.0, label='Refit thickness (across full domain)')
        # shade invalid regions (where original mask was False)
        for a, b in bad_spans:
            ax.axvspan(a, b, color='red', alpha=0.08)
        ax.set_xlabel('u (baseline)')
        ax.set_ylabel('Thickness along n')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title('Thickness vs baseline with gap-filled refit')
        plt.tight_layout()
        plt.show()

    else:
        raise ValueError("mode must be 'valid_only' or 'full_extent'")

    proj_abs = np.abs(proj)

    mean_th = proj_abs.mean()
    max_th = proj_abs.max()
    std_th = proj_abs.std()
    cv_th = std_th / mean_th if mean_th != 0 else np.inf

    return {
        "u_even": u_even,
        "thickness": proj,
        "mean": mean_th,
        "max": max_th,
        "std": std_th,
        "cv": cv_th
    }

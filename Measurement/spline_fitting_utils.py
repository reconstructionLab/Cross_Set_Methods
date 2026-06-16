# importations
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev


""" SPLINE FITTING FUNCTIONS: separated into functions that order points, and
then the actual spline fitting."""


def process_group_spline(group_df, manual_line_order, data_type="real",
                         smoothing=0.01, n_eval=1000, k=3, knn_k=5):
    """
    Complete pipeline for fitting a smooth spline to a group of 3D points.
    This function is meant to create a spline that can be used for assigning
    window segments that capture bends in the outcrop. It does not capture
    the true cross-set boundaries.

    If you are using completely continuous, evenly spaced datasets,
    choose "synthetic"

    If you are using datasets with gaps due to tracing or
    variation in point cloud density, choose "real"

    Inputs:
    - group_df: dataframe with point data for the group_id
    - manual_line_order: list of line_ids in manual order
    - data_type: "synthetic" or "real" - determines KNN ordering method
    - smoothing: smoothing factor for spline fitting
    - n_eval: number of evaluation points for the spline
    - k: spline order (3 = cubic)
    - knn_k: k parameter for KNN ordering (does not affect results much)

    Outputs:
    - P_ordered: (N,3) ordered 3D points
    - S_smooth: (n_eval,3) smooth spline points
    - u_eval: (n_eval,) spline parameter values
    - spl_tck: spline representation tuple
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

    """Separates the points by camera and reorders them by camera order and by
    the PC1 direction using Singular Value Decomposition (SVD)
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

    """ MEANT FOR SYNTHETIC DATA.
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

    current = np.argmin(P[:, 0])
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

        """ If no ideal nearest point is found, jump forward along PC1 only.
        This prevents the spline from wildly looping back when it reaches gaps
        in the data, or when it reaches the end of the 3D point cloud."""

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

    Inputs:
    - P: (N,3) ordered 3D points
    - smoothing (float): smoothing factor, s
    - n_eval (int): number of spline evaluation points
    - k (int): spline order (3 = cubic)

    Outputs:
    - S (n_eval,3): evaluated spline
    - u_eval (n_eval,): parameter values
    - tck (tuple): spline representation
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
        [P[:, 0], P[:, 1], P[:, 2]],
        u=u,
        s=smoothing,
        k=k
    )

    u_eval = np.linspace(0, 1, n_eval)
    S_eval = np.array(splev(u_eval, tck)).T

    return S_eval, u_eval, tck

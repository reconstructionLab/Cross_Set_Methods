# importations
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.interpolate import splev
from numpy.linalg import norm

""" STITCHING. Here, functions build a union point cloud and axis,
so that the planes can be stitched together along one continuous axis."""


def stitch_spline_segments(P1, P2, P_union, up_axis, v_union, ctr_union,
                           spl_active, window_planes, axis_idx,
                           group_1, group_2, visualize=True):
    """
    Projects the 3D points onto the 2D spline-based planes ('windows')
    Stitches these windows together to produce a geometrically accurate
    2D representation of the cross-set.

    Inputs:
        - P1, P2: (N,3) and (M,3) point arrays for the two groups
        - P_union: union array of P1 and P2
        - up_axis: 'x', 'y', or 'z' indicates vertical measurement axis
        - v_union: principal direction vector from the fit_vertical_plane_union
            function
        - ctr_union: centerpoint from fit_vertical_plane_union
            function
        - spl_active: spline representation (tck tuple) for active group
        - window_planes: list of window plane dicts with strike, normal, point,
            u_interval
        - axis_idx: dict mapping 'x'/'y'/'z' to axis indices (0/1/2)
        - group_1, group_2: group identifiers (for labeling)
        - visualize: choose whether to show plots

    Returns:
        segments: list of dicts with keys 'name', 'u', 'v', 'group'
    """

    # Helper functions
    def unit(v):
        " Normalizes a vector, so that there are no scaling issues."
        v = np.asarray(v, float)
        n = norm(v)
        return v / (n + 1e-12)

    def horizontalize_3d(v: np.ndarray, up_axis: str) -> np.ndarray:
        """ Zeros the up-axis component, so that dip does not affect
        strike direction."""
        out = np.array(v, float, copy=True)
        out[..., axis_idx[up_axis]] = 0.0
        return out

    def up_vector(up_axis: str) -> np.ndarray:
        """ Produces a vector for the up direction. """
        i = axis_idx[up_axis]
        e = np.zeros(3, float)
        e[i] = 1.0
        return e

    def u_along_dir(P, U, O):
        """ Identifies how far along the
        strike direction a point is located.
        (P: points, U: direction vector, O: origin)"""
        return (P - O) @ unit(U)

    def project_points_to_plane(P, n, P0):
        """
        Orthogonally projects points (P) to plane with normal n through P0.
        """
        n = np.asarray(n, float)
        n = n / (norm(n) + 1e-12)
        v = P - P0
        d = v @ n
        return P - np.outer(d, n)

    # Build union point cloud, keeping track to which group each point belongs
    n1 = len(P1)
    n2 = len(P2)
    gid_union = np.r_[np.full(n1, 1, dtype=int),
                      np.full(n2, 2, dtype=int)]

    # Compute a global strike direction (x axis), origin, and vertical
    U_global = unit(horizontalize_3d(v_union, up_axis))
    V_up = up_vector(up_axis)
    O_global = ctr_union.astype(float)
    v0 = float(O_global @ V_up)

    # Assign each point a position along strike
    u_global = u_along_dir(P_union, U_global, O_global)

    # Sort points from left to right
    order = np.argsort(u_global)
    P_sorted = P_union[order]
    gid_sorted = gid_union[order]

    # Dense sampling of spline
    u_sample = np.linspace(0, 1, 2000)
    S_sample = np.array(splev(u_sample, spl_active)).T

    tree = cKDTree(S_sample)
    dist, idx = tree.query(P_union)

    # Spline parameter assigned to each union point
    # (so that we can stitch across the same axis)
    u_point = u_sample[idx]
    u_point_sorted = u_point[order]

    segments = []
    cum_extra = 0.0

    # Sort windows by position along spline
    W_sorted = sorted(window_planes, key=lambda w: w["u_interval"][0])

    for W in W_sorted:
        u_left, u_right = W["u_interval"]
        buffer = 0.000

        # select the points in the window
        mask = (u_point_sorted >= u_left + buffer) & \
            (u_point_sorted < u_right - buffer)

        if not np.any(mask):
            continue

        P_seg = P_sorted[mask]
        g_seg = gid_sorted[mask]

        # Establish a local coordinate system
        n_loc = W["normal"]
        P_loc = W["point"]
        U_loc = unit(horizontalize_3d(W["strike"], up_axis))

        # Project points to the local plane
        C = project_points_to_plane(P_seg, n_loc, P_loc)

        # height relative to global reference
        v = (C @ V_up) - v0

        # Calculate position along strike
        l = u_along_dir(C, U_loc, P_loc)

        # Stitch endpoints using global ordering
        u_seg_spline = u_point_sorted[mask]

        l_left = l[np.argmin(u_seg_spline)]
        l_right = l[np.argmax(u_seg_spline)]

        """ Ensure that left to right always increases even if local strike is
        flipped, so that the stitching is in the right direction. """
        if (l_right - l_left) < 0:
            U_loc = -U_loc
            l = -l

        # Ensure windows are oriented correctly
        s_start = cum_extra
        l_min = np.min(l)
        l_max = np.max(l)

        # Take in the first window, then add the length of the next window.
        # Keep increasing length, and windows are stitched end-to-end on s.
        s = s_start + (l - l_min)
        cum_extra += (l_max - l_min)

        # Segregate points by group value again, but this time they share a
        # coordinate system
        for gval in np.unique(g_seg):
            m = (g_seg == gval)
            segments.append({
                "name": W["name"],
                "u": s[m],
                "v": v[m],
                "group": int(gval),
            })

    if visualize:
        # Plot each window for visual checks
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

        # Hide the unused axes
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

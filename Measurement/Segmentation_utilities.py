# importations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.interpolate import splev
from numpy.linalg import norm


""" WINDOW SEGMENTATION. These functions take in the smooth splines, and then
fit windows to the data. The azimuth angle is adjustable in the parameters
cell."""


def compute_tangent_and_azimuth(tck, up_axis, n_eval=1000):

    """Computes the spline tangent and its azimuth along the chosen spline."""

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

    """ Segments the spline based on a threshold azimuth angle. If this azimuth
    angle is exceeded and the previous segment has the minimum number of points
    (to avoid over-assignment of windows as a result of minor noise),
    starts a new segment. Returns a list of segments.
    """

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
        - choice_group: "1" or "2". Make the choice on which group's spline to
            segment. It may be more useful to segment the more continuous,
            shorter, or densely sampled spline.
        - S1_smooth, S2_smooth: smooth spline arrays for both groups
        - spl1, spl2: spline tck tuples for both groups
        - P1, P2: original point arrays for both groups (not the KNN ordered,
            since those are meant for the spline-fitting only)
        - group_1, group_2: group id's, from the parameters cell
        - up_axis: 'x', 'y', or 'z' indicating vertical axis of the model
            along which measurements are made in later steps.
        - azimuth_threshold: degree threshold for segment splitting
        - min_seg_length: minimum points diverging past the azimuth threshold
            before a new segment can be added by the function
        - visualize: option to show plots for visual checks.

    Outputs:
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

        """ Segments the spline based on a threshold azimuth angle. If this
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

        """ Fits a vertical plane (i.e., window) to each segment. Calculates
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

        """ Takes in strike and the center point from the fitted
        windows, and plots a representative plane in the figure."""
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
            ax.plot(S_seg[:, 0], S_seg[:, 1], S_seg[:, 2], linewidth=3,
                    color=cmap(i))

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

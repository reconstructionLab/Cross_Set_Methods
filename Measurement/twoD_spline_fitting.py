# importations
import numpy as np
import matplotlib.pyplot as plt

""" 2D spline fitting and initial thickness measurement step."""


def remove_s_duplicates(s, v, tol=1e-9):

    """Average points with virtually identical s to remove seam duplicates."""

    if len(s) == 0:
        return s, v
    s = np.asarray(s, float)
    v = np.asarray(v, float)
    s_out, v_out = [s[0]], [v[0]]
    acc_v, acc_n = v[0], 1
    for i in range(1, len(s)):
        if abs(s[i] - s_out[-1]) <= tol:
            acc_v += v[i]
            acc_n += 1
            v_out[-1] = acc_v / acc_n
        else:
            s_out.append(s[i])
            v_out.append(v[i])
            acc_v, acc_n = v[i], 1
    return np.asarray(s_out), np.asarray(v_out)


def collect_group_points(segments):

    """ Creates sorted s and v arrays from stitched segments.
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
    f(x) = piecewise-linear(s_sorted, v_sorted)
    This interpolates among points, so that there is a continuous sampling
    along the extent of the group."""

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


def crop_splines_by_axis(p1, p2, axis="x", min_val=None, max_val=None,
                         sync_pairs=True):

    """
    Crops splines to a shared range along the 'x' axis (same as s).
    This is useful where one spline is much longer than the other,
    as there is no need to measure thickness where there is no cross-set.
    """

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

    """ Optional function. Identifies the first point where the splines
    intersect, based on where thickness goes to 0."""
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

    """ Optional function that can end the spline extent once the first
    intersection is reached. Does not account for whether the cross-set in
    question is actually behind this first intersection. In such cases, it
    may be beneficial to manually add a s_min or s_max when defining u_grid
    in thickness_from_sv()."""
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
    Compute thickness along the shared grid, using v (i.e., the up_axis).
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
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))

        # original sampled curves
        ax1.plot(P[:, 0], P[:, 1], ".", ms=2.5, alpha=0.6, color="C0", label=f"{label1} points")
        ax1.plot(Q[:, 0], Q[:, 1], ".", ms=2.5, alpha=0.6, color="C1", label=f"{label2} points")

        # resampled on shared s-grid
        ax1.plot(u_grid, v1u, "-", lw=2, color=color1, label=f"{label1} (u-grid)")
        ax1.plot(u_grid, v2u, "-", lw=2, color=color2, label=f"{label2} (u-grid)")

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
    Collects stitched points and fits linear splines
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

    # build splines
    def build_spline_for_key(k):
        """Builds a 2D interpolated spline for both groups."""
        s = group_data.get(k, {}).get("s", np.array([]))
        v = group_data.get(k, {}).get("v", np.array([]))
        f = linear_interpolation(s, v, fill_mode=spline_mode)
        dom = (float(np.min(s)), float(np.max(s))) if len(s) else (np.nan, np.nan)
        return f, dom

    spline_top, dom_top = build_spline_for_key(k1)
    spline_bottom, dom_bottom = build_spline_for_key(k2)

    # colors
    colors = {k1: "#62c6bf", k2: "#9a72aa"}

    # resample
    spline1_2d = sample_spline_2d(spline_top, dom_top, n=n_sample)
    spline2_2d = sample_spline_2d(spline_bottom, dom_bottom, n=n_sample)

    # crop splines
    spline1_2d, spline2_2d = crop_splines_by_axis(
        spline1_2d, spline2_2d, axis="x", sync_pairs=True
    )

    # calculate thickness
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

    # returns values that the next steps take in.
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

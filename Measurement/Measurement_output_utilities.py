# importations
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator, Akima1DInterpolator, CubicSpline

""" FINAL MEASUREMENT STEP!! Choose whether to measure on valid regions only,
or on the full pchip spline extent."""


def measure_thickness_final(out, valid_mask, group_1, group_2,
                            N_measurements=200, mode="full_extent",
                            interp_kind="pchip", allow_extrap=False,
                            plot=True, color1="C0", color2="C1"):
    """
    Final thickness measurement step.

    Inputs:
    - out : dict
        Output from thickness_from_sv
    - valid_mask : array
        Boolean mask from filtering step
    - N_measurements : int
        Number of measurements (e.g., 100)
    - mode : str
        "valid_only" or "full_extent", choice of whether to measure only valid
        regions, or to interpolate between them to measure across the entire
        cross-set extent.
    - interp_kind : str
        "pchip", "akima", or "cubic"
    - allow_extrap : bool
    - plot : bool

    Returns: dict with stats + u_even + thickness
    """

    u_grid = out["u_grid"]
    S1 = out["S1_resampled"]
    S2 = out["S2_resampled"]

    n = np.array([0.0, 1.0])

    # interpolation helper
    def interp_u(u_src, pts_src, u_query):
        """ Sorts points and linearly interpolates x and y independently"""
        idx = np.argsort(u_src)
        u_src = u_src[idx]
        pts_src = pts_src[idx]
        xqi = np.interp(u_query, u_src, pts_src[:, 0])
        yqi = np.interp(u_query, u_src, pts_src[:, 1])
        return np.column_stack([xqi, yqi])

    # MODE 1: valid regions only
    if mode == "valid_only":

        """
        Ensures continuous sampling only on valid regions of the cross-set
        """

        intervals_idx = []
        i = 0

        # Find continuous runs of valid values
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

        # Calculate interval lengths
        lengths = [u_grid[j-1] - u_grid[i] for (i, j) in intervals_idx]
        total_len = sum(max(1e-12, L) for L in lengths)

        # Distribute measurements proportionally
        counts = [max(2, int(round(N_measurements * (L / total_len)))) for L in lengths]

        # Ensure that the amount of samples measured matches the intended value.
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

    # MODE 2: full extent, with a refit spline
    elif mode == "full_extent":

        """ For a more 'true' continuous sample that captures the full shape
        of the cross-set geometry, we can fit interpolate in between regions
        that have been filtered out."""

        # Only use valid points
        u_valid = u_grid[valid_mask]
        S1_valid = S1[valid_mask]
        S2_valid = S2[valid_mask]

        if len(u_valid) < 4:
            raise RuntimeError("Too few valid points to refit.")

        # Sort the valid points
        idx = np.argsort(u_valid)
        u_valid = u_valid[idx]
        S1_valid = S1_valid[idx]
        S2_valid = S2_valid[idx]

        def fit_parametric(uv, pts, kind):
            
            """ Fits a parametric spline of the user's choice to the valid
            data. The authors find pchip to most accurately interpolate
            cross-set geometry."""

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

        # Define a domain, unless extrapolation creates new ranges.
        u_min = max(u_grid.min(), u_valid.min()) if not allow_extrap else u_grid.min()
        u_max = min(u_grid.max(), u_valid.max()) if not allow_extrap else u_grid.max()

        # Uniform sampling
        u_even = np.linspace(u_min, u_max, N_measurements)

        # Evaluate splines
        S1q = np.column_stack([x1_spl(u_even), y1_spl(u_even)])
        S2q = np.column_stack([x2_spl(u_even), y2_spl(u_even)])

        # Compute thickness vertically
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

        if plot:
            fig, ax = plt.subplots(figsize=(12, 6))
            # ax.plot(S1[:,0], S1[:,1], color='C0', lw=1.0, alpha=0.4, label=f'Spline {group_1} (original u-grid)')
            # ax.plot(S2[:,0], S2[:,1], color='C1', lw=1.0, alpha=0.4, label=f'Spline {group_2} (original u-grid)')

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
            # ax.set_title(f'{N_measurements} Measurements Across Splines {group_1} and {group_2}')
            plt.tight_layout()
            plt.show()

            # Thickness along u, shading previously invalid zones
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

    # Statistics that can then be exported into an excel file.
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

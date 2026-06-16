# importations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

""" Filtering Function """


def filter_thickness_jaggedness(out, k2=30.0, k2bottom=0.01,
                                #end_buffer_frac=0.005,
                                min_run_frac=0.01, plot=True,
                                color1="C0",
                                color2="C1"):
    """
    Filters jagged regions in thickness signal using curvature thresholds.

    Inputs:
    - out: dict
        Output from thickness_from_sv (must contain u_grid, thickness,
        S1_resampled, S2_resampled)
    - k2: float
        Upper curvature threshold
    - k2bottom: float
        Lower curvature threshold
    - min_run_frac: float
        Minimum contiguous valid run length (fraction of total length)
    - plot: bool
        Whether to generate diagnostic plots
    - color1, color2: str
        Colors for spline plotting

    Outputs:
    dict with:
        valid_mask, u_grid, thickness,
        S1, S2,
        stats_kept (or None if insufficient data)
    """

    # unpack inputs
    u_grid = out["u_grid"]
    thickness = out["thickness"]
    S1 = out["S1_resampled"]
    S2 = out["S2_resampled"]

    # calculate derivatives
    d1 = np.gradient(thickness, u_grid)
    d2 = np.gradient(d1, u_grid)

    eps = 1e-12
    b2 = np.median(np.abs(d2)) + eps

    # Establish invalid sections based on second derivative (comment out k2bottom section if unwanted)
    invalid = (np.abs(d2) / b2 > k2) | (np.abs(d2) / b2 < k2bottom)
    valid = ~invalid

    N = len(u_grid)

    """ Optional addition for trimming the ends of spline sections before
    measuring. This is not needed for the case studies presented here, but
    may be useful to prevent noise in other instances."""
    # end_buffer = max(1, int(end_buffer_frac * N))
    # valid[:end_buffer] = False
    # valid[-end_buffer:] = False

    # remove short runs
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

    # plotting
    if plot:

        segs_all = np.stack([S1, S2], axis=1)
        segs_valid = segs_all[valid]
        segs_invalid = segs_all[~valid]

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10),
                                            sharex=True)

        ax1.plot(u_grid, thickness, lw=2, label='Thickness')
        ax1.fill_between(u_grid, thickness.min(), thickness.max(),
                         where=~valid, step='mid', alpha=0.12, label='Excluded')
        ax1.set_ylabel('Thickness')
        ax1.set_title('Thickness vs s (derivative-based filtering)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(u_grid, np.abs(d2)/b2, lw=1.5, label='|d2| / median(|d2|)')
        ax2.axhline(k2, color='r', ls='--', label=f'k2={k2}')
        #ax2.axhline(k2bottom, color='orange', ls='--', label=f'k2bottom={k2bottom}')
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

    # Stats of the kept region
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

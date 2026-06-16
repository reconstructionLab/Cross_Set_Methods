import numpy as np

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

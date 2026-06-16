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
import Utilities
from data_preparation import unpack_measurement_data
from Segmentation_utilities import segment_spline_windows
from data_preparation import fit_vertical_plane_union
from Window_stitching import stitch_spline_segments
from twoD_spline_fitting import build_and_measure_splines
from Filtering_2D_utilities import filter_thickness_jaggedness
from Measurement_output_utilities import measure_thickness_final
from spline_fitting_utils import process_group_spline

""" This is the version for full .txt files constructed according to the coordinate extraction
and blender visualization folders.
Use Computation.py for testing synthetic cross-sets in Synthetic_test_measurement.ipynb"""

def compute_crossset_thicknesses_2D(N_measurements, CSV_path, group_csv, group_1_id="1", group_2_id="2", up_axis="z",
                                    azimuth_threshold=45,
                                    smoothing_factor=0.1, knn_3D=5,
                                    min_seg_length=5, choice_group="2",
                                    color1="#62c6bf", color2="#9a72aa",
                                    measurement_mode="full_extent",
                                    data_type="real"):

    """ 
    Full measurement pipeline for taking in two lines within a 3D point cloud, and projecting them
    onto 2D planes for accurate geometric analysis. Fits multiple planes to the bounding surface based
    on its curvature, assigning a new plane when points deviate from the azimuth_threshold of a segment
    for more than the min_seg_length of points.

    Inputs:
    - group_1 & group_2: two traced groups in a pointcloud that the user wishes to measure
    - azimuth_threshold: if the points in a group diverge from this threshold for longer than the minimum
        segment length, this creates a new plane for these points onto which they will then be projected
    - min_seg_length: minimum amount of points whose azimuth diverges more than the azimuth threshold from
        the previous segment before a new segment is started
    - choice_group: Choose which bounding surface (group 1 or group 2) should have planes fit to it, and along
        which the union 2D axis will be established. It is best to pick the bounding surface that most accurately
        captures the outcrop surface
    - smoothing_factor: affects the smoothness of the 3D spline fit to the groups in the point cloud
    - colors: if plotting=true for a section, the plots will use these colors for the corresponding groups
    - measurement_mode: dictates whether you measure the entire length of a spline ("full_extent"), where
        sections that are filtered out for jaggedness are interpolated for to create a complete section, or
        "valid_only" where the filtered gaps remain unmeasured, with only a partial spline. We recommend using "full_extent",
        as that represents the true geometry of a cross-set in most cases.
    - data_type: choice between real and synthetic. Real data uses knn ordering that forces the spline to go
        forward along the PC1 direction of the pointcloud, to prevent looping or deformation of the spline
        when there is a gap in the point cloud.

    Outputs:
    - Full_mean_th: Mean set thickness along the full length of the cross-set.
    - Full_max_th: Maximum set thickness from across the full length of the cross-set.
    - Full_std_th: Standard deviation of set thickness.
    - Full_cv_th: The Coefficient of variation of set thickness CV(dst) measured along the entire length of the cross-set.
    """
    # Step 1: Unpacking and preparing measurement data

    """ REMEMBER: Manually create a CSV with order of photo numbers within each group.
    Remember to put group ID in first column, and line numbers in the second column in quotes.
    Example: group_id,line_ids
    2,"DSCF9352_14,DSCF9352_12,DSCF9352_11" """

    (df, group_df, manual_order, group_1_df, group_2_df, x1, y1, z1, x2, y2, z2) = unpack_measurement_data(CSV_path, group_csv, group_1_id, group_2_id)
    
    # Build point arrays
    P1 = np.column_stack([x1, y1, z1])
    P2 = np.column_stack([x2, y2, z2])

    x1, y1, z1 = P1[:, 0], P1[:, 1], P1[:, 2]
    x2, y2, z2 = P2[:, 0], P2[:, 1], P2[:, 2]

    print(P1.shape)
    print(P2.shape)

    # Step 2: Fitting a smooth spline to the points

    # Process Group 1
    P1_knnordered, S1_smooth, u1, spl1 = process_group_spline(
        group_1_df,
        manual_order[group_1_id],
        data_type=data_type,  # Use "synthetic" for synthetic datasets
        smoothing=smoothing_factor,
        n_eval=1000,
        knn_k=knn_3D
    )

    # Process Group 2
    P2_knnordered, S2_smooth, u2, spl2 = process_group_spline(
        group_2_df,
        manual_order[group_2_id],
        data_type=data_type,  # Use "synthetic" for synthetic datasets
        smoothing=smoothing_factor,
        n_eval=1000,
        knn_k=knn_3D
    )

    Vis_step2 = False

    if Vis_step2 is True:
        # Visualization
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(P1[:, 0], P1[:, 1], P1[:, 2],
                   color='blue', alpha=0.3, s=6,
                   label=f'Group {group_1_id} Points')

        ax.scatter(P2[:, 0], P2[:, 1], P2[:, 2],
                   color='red', alpha=0.3, s=6,
                   label=f'Group {group_2_id} Points')

        if S1_smooth is not None:
            ax.plot(S1_smooth[:, 0], S1_smooth[:, 1], S1_smooth[:, 2],
                    color='cyan', linewidth=2,
                    label=f'Group {group_1_id} Smooth Spline')

        if S2_smooth is not None:
            ax.plot(S2_smooth[:, 0], S2_smooth[:, 1], S2_smooth[:, 2],
                    color='magenta', linewidth=2,
                    label=f'Group {group_2_id} Smooth Spline')

        # Set equal aspect ratio and scale for all axes
        all_data = np.concatenate([P1, P2])
        max_range = np.array([all_data[:, 0].max()-all_data[:, 0].min(),
                              all_data[:, 1].max()-all_data[:, 1].min(),
                              all_data[:, 2].max()-all_data[:, 2].min()]).max() / 2.0

        mid_x = (all_data[:, 0].max()+all_data[:, 0].min()) * 0.5
        mid_y = (all_data[:, 1].max()+all_data[:, 1].min()) * 0.5
        mid_z = (all_data[:, 2].max()+all_data[:, 2].min()) * 0.5

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D Parametric Smooth Splines')
        ax.legend()
        plt.show()

    # Step 3: Call the combined window segmentation function
    window_planes, segments, u_eval, az_active, S_active, P_active, group_label = segment_spline_windows(
        choice_group=choice_group,
        S1_smooth=S1_smooth,
        S2_smooth=S2_smooth,
        spl1=spl1,
        spl2=spl2,
        P1=P1,
        P2=P2,
        group_1=group_1_id,
        group_2=group_2_id,
        up_axis=up_axis,
        azimuth_threshold=azimuth_threshold,
        min_seg_length=min_seg_length,
        visualize=False
    )

    #print(f"Built {len(window_planes)} spline-based windows.")

    # Axis index mapping
    axis_idx = {'x': 0, 'y': 1, 'z': 2}

    # Combine the two groups for union plane fitting
    Xc = np.r_[x1, x2]
    Yc = np.r_[y1, y2]
    Zc = np.r_[z1, z2]

    # Step 4: Fit union plane
    (aU, bU, cU, dU), v_union, az_union, ctr_union = fit_vertical_plane_union(Xc, Yc, Zc, up_axis)

    # Set active spline based on choice_group
    if choice_group == "1":
        spl_active = spl1
    elif choice_group == "2":
        spl_active = spl2
    else:
        raise ValueError("choice_group must be '1' or '2'")

    # Step 5: Execute the stitching function

    # Build union point cloud
    P_union = np.vstack([P1, P2])

    # Call the stitching function
    segments = stitch_spline_segments(
        P1, P2, P_union, up_axis, v_union, ctr_union,
        spl_active, window_planes, axis_idx,
        group_1_id, group_2_id,
        visualize=False
    )

    # Step 6: Build 2D splines

    result = build_and_measure_splines(
        segments,
        group_1_id,
        group_2_id,
        spline_mode="nan",
        n_sample=1200,
        n_eval=600,
        plot=False,
        up_axis=up_axis
    )

    # Step 7: Filter the 2D splines

    filtered = filter_thickness_jaggedness(
        result,
        k2=30.0,
        k2bottom=0.01,
        plot=False,
        color1=color1,
        color2=color2
    )

    valid_mask = filtered["valid_mask"]

    out = measure_thickness_final(
        result,
        valid_mask,
        group_1_id,
        group_2_id,
        N_measurements=N_measurements,
        mode=measurement_mode,  # or "valid_only"
        plot=False,
        color1=color1,
        color2=color2
    )

    Full_mean_th = out["mean"]
    Full_max_th = out["max"]
    Full_std_th = out["std"]
    Full_cv_th = out["cv"]

    #print("Mean Thickness:", Full_mean_th)
    #print("Max Thickness:", Full_max_th)
    #print("Standard Deviation:", Full_std_th)
    #print("CV:", Full_cv_th)

    return Full_mean_th, Full_max_th, Full_std_th, Full_cv_th

# Measurement Workflow and Individual Functions

This folder contains the core workflow that measures thickness between two sets of 3D coordinates along an outcrop surface/geometric feature. 

Inputs: a file of 3D coordinates and a corresponding file of group numbers.
Outputs: a set of thickness measurements along the full target extent.

This workflow accounts for differential weathering and differences in density across a 3D point cloud. It additionally filters for jitter and noise that missed rays occasionally produce.

## Pipeline Files

These files combine all utility files to run the measurement of two surfaces in one full sweep. Users can use single functions such as compute_crossset_thicknesses_2D to run a measurement with optional visualization plots. Jupyter notebooks such as Measurement_Pipeline.ipynb and Reduced_Pipeline.ipynb offer a more hands-on approach, providing insights into every step of the process at various levels of depth. See the Utilities section below for more in-depth descriptions.

### Full_Function.py

These files provide a single function that takes in a group file and 3D coordinate file, and returns measurements of CV(dst), maximum thickness, and mean thickness.

Full_Function takes in traced image coordinates in 3D point files, and requires a groups file to establish manual order along points and their cameras.

### Computation.py

This function contains the same steps as Full_Function.py, but takes in a point array instead of .txt/CSV files for unpacking of group numbers. We use Computation.py to test the measurement pipeline on synthetic features.

### Reduced_Pipeline.ipynb

An expanded version of Full_Function.py, with built-in visualization steps. Provides a step-by-step run of the workflow, but uses imported utilities.

### Measurement_Pipeline.ipynb

Here, each step has separate cells for full visualization of their associated code. Measurement_Pipeline.ipynb does not import utilities.

## Utilities (in order)

Each utility file consists of a single set of functions that fulfill a step in the measurement workflow.

**In-depth function descriptions are available within each utility file**

### 1. data_preparation.py

Takes in CSV/.txt files of 3D coordinates and their ordered groups, unpacking the data according to the group_id of interest. Sets up arrays that the next steps can use to fit splines to the data. Additionally, functions within this file calculate strike along the outcrop as a whole.

### 2. spline_fitting_utils.py

Takes in two sets of bounding surface points and fits 3D splines to their extents. These splines capture the shape of the outcrop along each boundary. Choose "real" for points files that contain some noise due to outcrop weathering or misprojected rays. "real" is more useful for real-world data that will contain some inherent point-cloud noise. Choose "synthetic" for a synthetic array of points that is inherently ordered.

No_manual_order_splines is a simplified version of spline_fitting_utils.py that takes in synthetic, ordered point arrays without needing to unpack a .txt/csv file.

### 3. Segmentation_utilities.py

This file calculates the azimuth of a selected spline along its length. It then fits vertical planes along the strike of each section of spline where point azimuths that do not exceed a chosen azimuth threshold from the start of the segment. Once a sufficient number of points along the spline diverge from the starting azimuth of the previous segment, this function begins a new plane (i.e., window) that now provides a perspective onto a new section/bend in the surface.

Users can manually select the spline that best captures the shape of an outcrop.

### 4. Window_stitching.py

This function projects all 3D bounding surface points onto their respective 2D 'windows'. It then stitches each window together along a union strike direction. This step maps the 3D surface onto a 2D cross-section that captures curves along differentially weathered outcrops.

### 5. twoD_spline_fitting.py

Fits a linear spline to the 2D data in order to preserve the true shape of the feature and enable measurement along its full extent.

### 6. Filtering_2D_utilities.py

Sometimes, misprojections in the Agisoft Metashape workflow or noise from the projection 3D back to 2D will introduce jaggedness to the 2D feature. To account for these noisy artifacts, this function plots the thickness along the length of spline and filters for large changes in the second derivative of this thickness plot.

### 7. Measurement_output_utilities.py

This function extracts the mean thickness, maximum thickness, the standard devation of thickness, and CV of the set thickness between two groups of points. These metrics are essential to our case studies, but users can easily adapt this final measurement step to analyze other metrics.

## Testing and Alternate Measurement Approaches

### Synthetic_test_measurement.ipynb

Here, we test the 3D workflow on synthetic cross-sets of various shapes and sizes. We test for various curve frequencies, curve amplitudes, mean thickness values, CV values, point cloud noise, gaps in the point cloud, and bounding surface off-set.

### test_measurement_code.ipynb

This notebook tests the 3D measurement workflow against extreme geometries. Workers are unlikely to observe in the field. However, these edge cases show that the greatest limitation of this workflow are gaps in data, where linear interpolation does not account for changes in thickness lost within the gap.

### Alternate 3D Measurement Approach

This function enables direct measurement of thickness by measuring the vertical difference between points matched through K Nearest Neighbor ordering in 3D space. This approach works well for measuring features where the bounding surfaces are equal lengths and follow a mostly flat surface. However, since this approach simply matches points that are closest to each other in 3D space, it does not account of differential weathering, bounding surfaces of uneven lengths, and noise or variable point density throughout the point cloud.
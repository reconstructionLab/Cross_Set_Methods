# Cross_Set_Analysis
This repository contains a complete workflow for the measurement of three-dimensional (3D) sedimentary structures.
The 3D workflow utilizes Adobe Illustrator, Agisoft Metashape Professional, and Blender.

Here, we structure the workflow to specifically measure the thickness of cross-sets, but users may easily adapt the workflow to various other 3D structures, with applications in the field of sedimentary geology and beyond.

## Folders:

Here, we provide a brief description of the folders in this repository. For detailed descriptions of the steps and processes within each folder, we provide separate markdown files within each folder. We additionally include in-depth function descriptions within each function.

### 1. Coordinate_Extraction_and_Processing:

Functions in this folder enable the extraction of a feature's 3D coordinates from a set of 2D images, using an associated 3D digital outcrop model (DOM). Users can extract 2D coordinates from traced illustrator images, and project them onto a DOM in Agisoft Metashape to extract 3D coordinates. They can then reimport those markers to check that the rays projected correctly. 

One unresolved issue: the code works perfectly on landscape-only images, but is unable to process tracings on portrait images along with landscape. ***I can fix this later(?)***

### 2. Blender_visualization:

Blender enables users to visualize 3D coordinates and analyze their associated cameras (i.e., the images aligned through Agisoft Metashape). The camera order and the numbering of individual traced lines within each camera is essential for the construction of a group_csv file that orders points into groups for measurement. To ensure flexibility in which bounding surface users can measure, users must construct manual .txt/CSV files with the groupings of their choice (as lines sometimes split when cross-sets taper out). The files in this folder additionally output a sorted 3D coordinate .txt/csv that is ready for the measurement functions.

### 3. Measurement:

This folder contains the full measurement workflow, along with its associated utility files. Users may choose to use a single measurement function, or break the pipeline into individual steps with visual checks. We additionally include functions that test the workflow against synthetic outcrops with extreme geometries.

### 4. Plotting/Data_Analysis

Here, we examine cross-set data from the Willwood Formation (WY, USA) and Gale Crater (Mars). Plotting_barcharts.ipynb additionally provides sample plots that visualize data from the measurement workflow.

## Coordinate file formatting (also found in subfolders)

We construct .txt files to store coordinates, but the functions are also able to read CSV files with the same structure.

1. 2D coordinate files:

Format:
'camera_label, x, y, marker_label, line_number'

where:
**camera_label** = he name of the source image, with this label serving as an identifier that Agisoft Metashape can use to relate traces features to the 3D point cloud
**x,y** = 2D feature coordinates
**marker_label** = the label of each individual coordinate
**line_number** = the identification number of each separate connected component within the traced image. If the tracings touch, the code considers them as one line/component.

2. 3D coordinate files:

We store these coordinates in the file format:
'marker_label, x, y, z, camera_label, line_number'

3. Coordinate grouping files:

Format:
group_id,line_ids
1,"DSCF0403_1,DSCF0320_1,DSCF0376_1,DSCF0339_4,DSCF0339_3,DSCF0339_2"
2,"DSCF0320_2,DSCF0376_2,DSCF0376_4,DSCF0339_5"

In 'DSCF0339_5', 'DSCF0339' represents the camera_label, and '5' is the line_number within that camera. Here, Group 1 consists of 6 traced lines that belong to 4 separate images. The image 'DSCF0339' has 3 traced lines that we join together into a single cross-set boundary.

A single group may contain multiple traced lines from separate cameras. The individual line_ids should follow the other they appear on the outcrop. For example, here, DSCF0403_1 would be the first line along the outcrop, followed by DSCF0320_1 along the outcrop strike. The measurement workflow depends on the ability to call on these group numbers and the order of lines in the group to accurately follow the outcrop surface and measure between two continuous groups.

Since traced lines may fork and tie into other surfaces, we construct multiple group files per outcrop, so that we can measure between all possible bounding surfaces. For example, we may reassign the three traced lines belonging to DSCF0339 in Group 1 to new groups, as DSCF0399 likely captures multiple bounding surfaces.
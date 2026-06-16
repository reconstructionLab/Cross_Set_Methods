# Blender Visualization and Group Processing:

This group of files takes a file of 3D coordinates that correspond to features on a DOM, and enables the visualization and classification of these coordinates into separate groups that facilitate measurement.

## Setting up Group Files:

We construct group files using the following format:

group_id,line_ids
1,"DSCF0403_1,DSCF0320_1,DSCF0376_1,DSCF0339_4,DSCF0339_3,DSCF0339_2"
2,"DSCF0320_2,DSCF0376_2,DSCF0376_4,DSCF0339_5"

A single group may contain multiple traced lines from separate cameras. The individual line_ids should follow the order they appear in along the outcrop. Here, for example, DSCF0403_1 would be the first line along the outcrop, followed by DSCF0320_1 along the outcrop strike. When the measurement workflow calls on these group numbers, it requires on the order of lines in the group to accurately follow the outcrop surface.

Traced lines may fork and tie into other surfaces, and we therefore construct multiple group files per outcrop to enable measurements between all possible bounding surfaces.

## Files:

### 1. Blender_Marker_Import.py

Takes a CSV/.txt file of 3D coordinates and imports them onto a Blender model as markers. Users should export a decimated model and texture from Agisoft Metashape. A misalignment between the coordinate systems of Blender and Agisoft Metashape may necessitate a rotation of the DOM to fit the marker points in Blender (usually as simple as a 90 degree rotation to have x = 0). Once a user imports these markers, they can order them to construct grouped coordinate files to enable measurement along continuous surfaces.

### 2. Create_Group_LineCSV.py

Takes an unsorted file of 3D coordinates and sorts the coordinates according to the input group file (group_csv). Outputs a file where each coordinate has an associated group number.

### 3. Grouped_Lines_Import.py

Same as Blender_Marker_Import.py, but imports grouped coordinate files.

### 4. 3D_group_visualization.py and 5. LineNumberVisualization.py

These helper files enable users to double-check/visualize 2D or 3D groups and line numbers without opening Blender.
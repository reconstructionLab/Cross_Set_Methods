# Coordinate Extraction and Processing

This folder handles the extraction of two-dimensional (2D) feature coordinates from traced images, and translates them into the three-dimensional (3D) coordinate system of a digital outcrop model (DOM). We also include sample coordinate files that can help illuminate the setup of the workflow and ensure that all code runs smoothly.

## Before Starting:

- Construct a DOM in Agisoft Metashape Professional (add reference points --> align photos --> optimize cameras --> build a dense point cloud --> build a model)

- Use the 'filter photos by point' tool to select metashape-aligned photos that capture the feature(s) of interest.

- Using the pencil tool, trace the target feature(s) in Adobe Illustrator

- Hide the original image layer, leaving just the traced lines visible.

- Export the traced lines as a .TIFF file. Select 'export with artboards' to ensure the TIFF dimensions match the original photo dimensions. These dimensions are crucial to ensuring that Agisoft Metashape can accurately match 2D tracing pixels to their corresponding 3D point cloud coordinates.

- Assemble all .TIFF tracing files into a single folder

## Files:

### 1. Export_2D_from_TIFFs.py

This file skeletonizes tracings and extracts two-dimensional (2D) coordinates of the feature(s) in each image.

The 2D coordinate file format is:

'camera_label, x, y, marker_label, line_number'

where:

**camera_label** = the name of the source image, or 'camera'. The camera_label serves as an identifier that Agisoft Metashape uses to match traced features to the 3D point cloud

**x,y** = coordinates of each point along a 2D tracing

**marker_label** = the label of each individual coordinate

**line_number** = the identfication number of each separate connected component within a traced image. If the tracings touch, the code considers them as one line/component.


### 2. 3D_coordinate_extraction.py

This file takes a 2D coordinate file and projects the coordinates through their source cameras in Agisoft Metashape. By projecting a ray from the 2D pixel in each camera, this file finds the three-dimensional (3D) coordinate that corresponds to each pixel in the dense point cloud of the DOM.

We store these coordinates an the file format:
'marker_label, x, y, z, camera_label, line_number'

### 3. import_markers.py

Reads the 3D coordinate file and projects the markers onto the Metashape DOM for visual verification.

### 4. Rotating_Model.ipynb

If the DOM requires a spatial orientation, this file enables users to manually place markers in Metashape along strike and dip, extract their coordinates, and then transform the model according to the strike and dip.

## Sample Coordinate Files

We include files containing the coordinates from all points within a single camera (i.e., an image aligned in Agisoft Metashape Professional): DSCF9423. The 2D and 3D files pertain to functions performed by Export_2D_from_TIFFs.py and 3D_coordinate_extraction.py. The sample groups file and sample grouped 3D points file pertain to funtion in the Blender_visualization folder.
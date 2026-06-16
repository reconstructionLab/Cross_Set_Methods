import os
import glob
import numpy as np
from skimage import io, measure
from skimage.color import rgb2gray

"""
Inputs:

- directory_to_search: A path to a folder containing all the traced .TIFF files.
- suffix: an identifier with a .TIFF file name that for which extract_points searchers within the folder.
- output_file: file path for resultant 2D coordinate file.

Output:

- A file of 2D coordinates corresponding to the traced features in each Illustrator-derived .TIFF image.

Make sure that illustrator files are saved with artboards in exact PIXEL dimensions, and in 72 DPI.
The illustrator/TIFF file MUST be in RGB color mode, otherwise rgb2gray will return an error.
Additionally, make sure that there is no anti-aliasing in the images, as this will affect the skeletonization process.
"""

def extract_points(directory_to_search, suffix, output_file):

    """
    Extracts skeleton points from all TIFF images in the given directory with a specific suffix
    (the suffix here is "_crossbeds") and outputs a file with corresponding camera names.

    Automatically matches camera labels by removing the suffix from filenames.
    Processes each skeletonized image and extracts (x, y) coordinates.
    Downsamples points to every 5th pixel in each connected component (this is adjustable).

    Output format:
    'camera_label, x, y, marker_label, line_number'
    """

    # Find all .tif files in the directory
    tiff_files = glob.glob(os.path.join(directory_to_search, f'*{suffix}.tif'))
    print(f"Found {len(tiff_files)} matching files: {tiff_files}")

    with open(output_file, 'wt') as f_out:
        for image_path in tiff_files:
            # Extract base camera name by removing "_crossbeds.tif"
            camera_name = os.path.basename(image_path).replace(suffix + ".tif", "")
            print(f"Processing {image_path} → Camera Label: {camera_name}")

            # Load image
            image = io.imread(image_path)

            # Automatically compute scale based on TIFF vs original dimensions
            tiff_height, tiff_width = image.shape[:2]
            
            # These are the photo widths of the camera that we use in this study:
            #original_width = 6240
            #original_height = 4160

            print(f"{camera_name}: TIFF size = ({tiff_width}, {tiff_height})")

            # Convert to grayscale if needed
            if image.ndim == 3:
                image = rgb2gray(image)

            # Convert to binary image (foreground = pixels < 255 for uint8, < 1.0 for floats)
            binary_image = image < (255 if image.dtype == np.uint8 else 1.0)

            print(f"{camera_name}: Binary image nonzero = {np.sum(binary_image)}")

            # Skeletonize the image
            from skimage.morphology import thin
            skeleton = thin(binary_image)

            print(f"{camera_name}: Skeleton nonzero = {np.sum(skeleton)}")

            # Label connected components
            labeled_image = measure.label(skeleton, connectivity=2)
            regions = measure.regionprops(labeled_image)

            # Extract and write points
            for comp_idx, region in enumerate(regions, start=1):
                subsampled_coords = region.coords[::5]  # Downsample every 5th point (changed to 2 for Prow Outcrop)

                for point_idx, (y, x) in enumerate(subsampled_coords, start=1):
                    marker_label = f"{camera_name}_{suffix}_{comp_idx}_{point_idx}"
                    f_out.write(f"{camera_name},{x},{y},{marker_label},{comp_idx}\n")

            print(f"{camera_name}: image shape = {image.shape}, max_x = {np.max(subsampled_coords[:,1])}, max_y = {np.max(subsampled_coords[:,0])}")

            import matplotlib.pyplot as plt

            # At the end of processing a file, check if the tracings look right in an image of choice
            if "NLB_493997800RZS_F0491876NCAM00256D1" in camera_name:
                y_vals = [y for y, x in subsampled_coords]
                x_vals = [x for y, x in subsampled_coords]
                plt.imshow(image, cmap='gray')
                plt.scatter(x_vals, y_vals, s=2, c='red')
                plt.imshow(skeleton, cmap='gray')
                plt.scatter(x_vals, y_vals, s=2, c='cyan')
                plt.title(f"{camera_name} trace check")
                plt.show()

    print(f"Output saved to {output_file}")

# Run the function with automatic camera matching
directory_to_search = "/Volumes/FILIPOVO/Reconstructions_Lab/MarsImages/Prow_Outcrop/Tracing_TIFFs"
suffix = "_crossbeds"
output_file = os.path.expanduser("/Volumes/FILIPOVO/Reconstructions_Lab/MarsImages/Prow_outcrop/Prow_2D.txt")

extract_points(directory_to_search, suffix, output_file)

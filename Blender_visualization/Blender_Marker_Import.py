import bpy
import csv

""" Import the 3D markers into Blender to enable simple visualization of tracings and the construction of
group-order files for measurement.

Inputs:
- csv_file_path: A file containing 3D feature coordinates."""

# Path to the CSV/.txt file
csv_file_path = '/Volumes/FILIPOVO/Reconstructions_Lab/MarsImages/Prow_Outcrop/coordinates/Prow_3D_Zup.txt'

# Clear existing marker objects
for obj in bpy.context.scene.objects:
    if obj.type == 'EMPTY' and obj.name.startswith("DSCF"):
        bpy.data.objects.remove(obj, do_unlink=True)

# Read the CSV (format: marker_label, x, y, z, camera_name, line_number
with open(csv_file_path, newline='') as csvfile:
    reader = csv.reader(csvfile)

    for row in reader:
        if len(row) != 6:
            print(f"Skipping malformed row: {row}")
            continue

        label, x_str, y_str, z_str, camera_name, line_number = row

        try:
            x, y, z = float(x_str), float(y_str), float(z_str)

            # Swap Y and Z if Metashape/Blender alignment mismatch
            # Example for Y-up to Z-up:
            # location = (x, z, y)
            location = (x, y, z)

            # create a sphere for visualization purposes
            empty = bpy.data.objects.new(label, None)
            empty.empty_display_type = 'SPHERE'
            empty.empty_display_size = 0.01  # Adjust size
            empty.location = location
            bpy.context.collection.objects.link(empty)

        except ValueError as e:
            print(f"Skipping row due to error: {row} -> {e}")

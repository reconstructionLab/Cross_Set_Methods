import bpy
import csv

"""
Imports the grouped markers into Blender through the Blender console.
Viewing the grouped markers may be helpful in deciding which groups to measure.

Inputs:
- csv_file_path: File with grouped 3D coordinates.
"""
# Path to the CSV/.txt file
csv_file_path = "/Volumes/FILIPOVO/Reconstructions_Lab/MarsImages/Prow_Outcrop/coordinates/Prow_3D_Zup_grouped.txt"
# Clear existing marker objects
for obj in bpy.context.scene.objects:
    if obj.type == 'EMPTY' and obj.name.startswith("DSCF"):
        bpy.data.objects.remove(obj, do_unlink=True)

# Read the coordinate file (format: label, x, y, z, camera_name, line_number, group_id)
with open(csv_file_path, newline='') as csvfile:
    reader = csv.reader(csvfile)

    for row in reader:
        if len(row) != 7:
            print(f"Skipping malformed row: {row}")
            continue

        label, x_str, y_str, z_str, camera_name, line_number, group_id = row

        try:
            x, y, z = float(x_str), float(y_str), float(z_str)

            # May need to switch axes of the model in Blender to match
            # the marker locations. This is purely visual and does not affect measurement.
            location = (x, y, z)

            # create a sphere for visualization
            object_name = f"{label}_group{group_id}"
            empty = bpy.data.objects.new(object_name, None)
            empty.empty_display_type = 'SPHERE'
            empty.empty_display_size = 0.1  # Adjust the size
            empty.location = location
            bpy.context.collection.objects.link(empty)

        except ValueError as e:
            print(f"Skipping row due to error: {row} -> {e}")
            
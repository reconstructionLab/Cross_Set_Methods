"""
After extracting 2D coordinates using Export_2D_from_TIFFs.py, run this file in the Metashape console to
extract the 3D coordinates corresponding to each traced pixel in an image (i.e., camera) that has been
aligned in Metashape.

Input file format:
'camera_label, x, y, marker_label, component_index'

Output file format:
'marker_label, x-world_coord, y-world_coord, z-world_coord, camera_label, line_number'

We project rays onto the dense point cloud to prevent rays from hitting a wrong surface and
returning incorrect coordinates. When a ray misses a the point cloud, it returns no coordinates.
This allows use to interpolate gaps in the point cloud using our measurement workflow.

Alternatively, users can choose to project onto the surface mesh, which returns precise marker locations
without missing markers in areas with low point density. However these coordinates may have high errors
(up to multiple centimeters off in some test cases).
"""

import Metashape, os

def read_2D_export_3D(chunk, path):

    """
    Inputs:
    - chunk: Metashape chunk object containing the 3D model and cameras.
    - path: path to a file of 2D coordinates

    Outputs:
    - marker_label: Label of the specific marker.
    - x-world_coord: X-coordinate in the world space.
    - y-world_coord: Y-coordinate in the world space.
    - z-world_coord: Z-coordinate in the world space.
    - camera_label: Camera that should be used to project markers.
    - lineNumber: Tracing line number from the input file
        (Users can traces multiple lines/features in one image)
    """

    if not path or not os.path.isfile(path):
        print("Invalid path, script aborted")
        return 0
    if not chunk or not chunk.point_cloud:
        print("Empty document or missing point cloud, script aborted")
        return 0

    cameras = [camera for camera in chunk.cameras if camera.transform and camera.type == Metashape.Camera.Type.Regular]
    if not cameras:
        print("No aligned cameras found, script aborted")
        return 0

    surface = chunk.point_cloud  # or the metashape-generated model mesh
    crs = chunk.crs
    T = chunk.transform.matrix

    with open(path, "rt") as input_file, open(os.path.splitext(path)[0] + "_outcloud.txt", "wt") as output:
        subsample_factor = 1  # Adjustable

        lines = input_file.readlines()
        lines = lines[::subsample_factor]  # Keep only every Nth point

        for line in lines:
            if len(line.strip()) < 4:
                continue  # Skip empty or malformed lines


            print(f"[INFO] Processing line: {line.strip()}")
            try:
                parts = line.strip().split(",", 4)
                if len(parts) != 5:
                    print(f"Skipping malformed line: {line.strip()} -> Incorrect number of elements")
                    continue

                camera_name, x_coord, y_coord, marker_label, lineNumber = parts
                x_coord, y_coord = float(x_coord), float(y_coord)

            except ValueError as e:
                print(f"Skipping malformed line: {line.strip()} -> {e}")
                continue  # Skip this line and move to the next

            for camera in cameras:

                input_label = os.path.splitext(camera_name)[0].lower()
                camera_label = os.path.splitext(camera.label)[0].lower()
                if input_label == camera_label:
                    print(f"Found matching camera: {camera.label}")

                    marker = chunk.addMarker()
                    ray_origin = camera.unproject(Metashape.Vector([x_coord, y_coord, 0]))
                    ray_target = camera.unproject(Metashape.Vector([x_coord, y_coord, 1]))

                    print(f"Ray Origin: {ray_origin}, Ray Target: {ray_target}")

                    print(f"Casting ray from {ray_origin} to {ray_target}")

                    print(f"Image dimensions: {camera.sensor.width} x {camera.sensor.height}")
                    print(f"Input pixel: ({x_coord}, {y_coord})")

                    pickedPoint = surface.pickPoint(ray_origin, ray_target)

                    if pickedPoint:
                        print(f"Picked point at {pickedPoint}")
                    else:
                        print(f"Ray missed the surface!")

                    if pickedPoint is not None:
                        vector = T.mulp(pickedPoint)
                        if crs:
                            coord = crs.project(vector)
                        else:
                            coord = vector  # Local model space
                        # Different label system to avoid marker dublication
                        marker.label = marker_label
                        marker.projections[camera] = Metashape.Marker.Projection(Metashape.Vector([x_coord,y_coord]), True)
                        marker.reference.location = coord
                        marker.reference.enabled = True

                        # Output file format:
                        output.write(f"{marker.label},{coord.x:.6f},{coord.y:.6f},{coord.z:.6f},{camera_name},{lineNumber}\n")
                        print(f"Marker '{marker.label}' saved at ({coord.x}, {coord.y}, {coord.z})")

                        if pickedPoint:
                            dist = (pickedPoint - ray_origin).norm()
                            # Check if point distance is reasonable
                            print(f"Distance from ray origin to picked point: {dist:.2f}")

                    else:
                        print(f"No valid point found for {input_label} at ({x_coord}, {y_coord})")

                    chunk.remove(marker)  # Remove marker after processing

                    break  # Move to the next line

    print("Script finished successfully")
    return 1


# Run the function with the path to the file with 2D coordinates
chunk = Metashape.app.document.chunk
path = "/mnt/fastProcessing/temp_photogrammetry/Set_Coords_and_Blends/Williams_Outcrop/williams_2D.txt"

if os.path.exists(path):
    read_2D_export_3D(chunk, path)
else:
    print(f"Error: File {path} not found.")

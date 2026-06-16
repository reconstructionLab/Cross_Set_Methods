import Metashape
import csv

""" Import the 3D coordinates from 3D_coordinate_extraction.py to visually verify marker locations. """

csv_path = "/mnt/fastProcessing/temp_photogrammetry/Set_Coords_and_Blends/Prow_Outcrop/coordinates/Prow_2D_3D_Zup.txt"
doc = Metashape.app.document
chunk = doc.chunk

sampling = 5  # Set to 1 for no downsampling, or set to a number such as 5 for downsampling
COORD_LIMIT = 1e5

def is_reasonable(coord):
    return all(abs(c) < COORD_LIMIT for c in coord)

with open(csv_path, newline='') as csvfile:
    reader = csv.reader(csvfile)

    for i, row in enumerate(reader):
        if len(row) < 6:
            continue

        if i % sampling != 0:
            continue
        
        # read WGS84/world coords from 3D code
        label = row[0].strip()
        x, y, z = map(float, row[1:4])
        camera_name = row[4].strip()

        # Translate WGS84/world coordinates to local coordinates
        if chunk.crs:
            point_local = chunk.crs.unproject(Metashape.Vector([x, y, z,]))
        else:
            point_local = Metashape.Vector([x, y, z])

        # Translate local coordinate to internal chunk coordinates
        T_inv = chunk.transform.matrix.inv()
        point_chunk = T_inv.mulp(point_local)

        coord = Metashape.Vector([x, y, z])

        if not is_reasonable(coord):
            print(f"Skipping out-of-bounds point: {label} at {coord}")
            continue

        marker = chunk.addMarker()
        marker.label = label
        marker.reference.location = coord
        marker.reference.enabled = True

        for camera in chunk.cameras:

            if not camera.transform:
                continue

            projected = camera.project(point_chunk)
            if projected:
                width, height = camera.sensor.width, camera.sensor.height
                if 0 <= projected.x < width and 0 <= projected.y < height:
                    marker.projections[camera] = Metashape.Marker.Projection(projected, True)

        print(f"Added marker {label} at {x:.2f}, {y:.2f}, {z:.2f}")

# Coordinate swap in case there is a needed fix due to the camera's coordinate system
#print("Before Swap:", row[1:4])
#y, x, z = map(float, row[1:4])
#print("Swapped:", x, y, z)

print(f"Marker import complete with sampling = {sampling}")

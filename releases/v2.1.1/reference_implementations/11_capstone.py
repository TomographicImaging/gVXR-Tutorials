#!/usr/bin/env python3
"""Capstone exercise: reference implementation for the "What's New in gVXR 2.1.1" tutorial (whats-new.md)."""

import numpy as np
import matplotlib.pyplot as plt
from gvxrPython3 import gvxr

# Steps 1 and 2: import the XTekCT geometry (source, detector, spectrum), then load the CAD model
gvxr.createOpenGLContext()
gvxr.loadXtekct("../data/test.xtekct")
gvxr.clearFiltration()
gvxr.setVoltage(200, "kV")

gvxr.loadMeshFile("sample", "../data/Al-part/11-Flanc arr.stl", "mm")
gvxr.setElement("sample", "Al")
gvxr.setColour("sample", 0.8, 0.8, 0.8, 1)
gvxr.addPolygonMeshAsInnerSurface("sample")

# Move the sample in the FOV of the beam
gvxr.applySOD("sample", gvxr.getBestSOD("sample", "mm"), "mm")

print("SOD:", gvxr.getSOD("root", "mm"), "mm")
print("SDD:", gvxr.getSDD("mm"), "mm")

# Steps 3 and 4: explore the scene and adjust SOD/ODD interactively
gvxr.computeXRayImage()
gvxr.displayScene()

print("Right mouse button: rotate the sample")
print("S + arrows / mouse: move the source")
print("D + arrows / mouse: move the detector")
print("Close the window to continue.")

gvxr.renderLoop()

# Step 5: validate positions using bounding-box queries
bbox = gvxr.getNodeAndChildrenBoundingBox("root", "mm")
print("Sample bounding box:", bbox, "mm")

source_position = gvxr.getSourcePosition("mm")
detector_position = gvxr.getDetectorPosition("mm")

for name, position in [("Sample centre", gvxr.getNodeAndChildrenBoundingBoxCenter("root", "mm")),
                       ("Source", source_position),
                       ("Detector", detector_position)]:
    inside = gvxr.isPointInNodeAndChildrenBoundingBox(*position, "mm", "root")
    print(f"{name} {list(position)} inside the sample's bounding box: {inside}")

# The source and detector must be outside of the sample
assert not gvxr.isPointInNodeAndChildrenBoundingBox(*source_position, "mm", "root")
assert not gvxr.isPointInNodeAndChildrenBoundingBox(*detector_position, "mm", "root")

# Steps 6 and 7: silhouettes and screenshots from multiple viewpoints
silhouettes = []
screenshots = []
angles = [0, 45, 90, 135]

# rotateNode rotates around the origin of the node's local frame, and this frame may already be
# rotated (e.g. if the sample was rotated with the mouse in the viewer). To rotate the sample
# around the centre of its bounding box and about a world axis, the centre and the axis must be
# expressed in the local frame of the sample.
centre = np.array(gvxr.getNodeAndChildrenBoundingBoxCentre("sample", "mm"))  # In world coordinates
world_matrix = np.array(gvxr.getNodeWorldTransformationMatrix("sample")).reshape(-1)  # Column-major
local_origin = world_matrix[12:15]  # Translation part
local_rotation = world_matrix.reshape(4, 4).T[:3, :3]  # Rotation part

pivot = local_rotation.T @ (centre - local_origin)
axis = local_rotation.T @ np.array(gvxr.getDetectorUpVector())  # Vertical axis, same as the CT acquisition
initial_pose = gvxr.getLocalTransformationMatrix("sample")
print("Centre of rotation:", centre, "mm")

for angle in angles:
    # Local transformations are composed in the local frame:
    # the last call is applied first to the vertices
    gvxr.translateNode("sample", *pivot, "mm")      # 3. Put the centre back to its place
    gvxr.rotateNode("sample", angle, *axis)         # 2. Rotate around the origin
    gvxr.translateNode("sample", *(-pivot), "mm")   # 1. Bring the centre of the sample to the origin

    silhouettes.append(np.array(gvxr.computeSilhouette("sample"), dtype=np.uint8))
    gvxr.displayScene()
    screenshots.append(np.array(gvxr.takeScreenshot()))

    gvxr.setLocalTransformationMatrix("sample", initial_pose)  # Always restore the initial pose

plt.figure(figsize=(16, 8))
for i, angle in enumerate(angles):
    plt.subplot(2, len(angles), i + 1)
    plt.title(f"Silhouette at {angle} deg")
    plt.imshow(silhouettes[i], cmap="gray")
    plt.axis("off")
    plt.subplot(2, len(angles), len(angles) + i + 1)
    plt.title(f"Screenshot at {angle} deg")
    plt.imshow(screenshots[i])
    plt.axis("off")
plt.show()

# Step 8: process data directly from memory (no intermediate file written)
from cil.processors import TransmissionAbsorptionConverter
from cil.recon import FDK
from cil.utilities.display import show2D
from gvxrPython3.cil.gVXRDataReader import gVXRDataReader

gvxr.hideWindow()

number_of_projections = 180
rotation_centre = gvxr.getNodeAndChildrenBoundingBoxCenter("root", "mm")
gvxr.computeCTAcquisition("",  # An empty path: the projections stay in the main memory
                          "",
                          number_of_projections,
                          0, True, 360,
                          0,
                          *rotation_centre, "mm",
                          *gvxr.getDetectorUpVector())

# The default rotation centre is [0, 0, 0], in our case we use the centre of the bounding box
data = gVXRDataReader(rotation_axis_position=rotation_centre).read()
data = TransmissionAbsorptionConverter(white_level=data.max())(data)

ig = data.geometry.get_ImageGeometry()
reconstruction = FDK(data, ig).run()

show2D([data, reconstruction], title=["Projection (in memory)", "FDK reconstruction (in memory)"])

gvxr.destroy()

#!/usr/bin/env python3
"""Comparing silhouettes and L-buffer images: reference implementation for the "What's New in gVXR 2.1.1" tutorial (whats-new.md)."""

from sys import getsizeof
import numpy as np
import matplotlib.pyplot as plt # Plotting
from gvxrPython3 import gvxr # Simulate X-ray images

gvxr.createOpenGLContext()
gvxr.hideWindow()

gvxr.setSourcePosition(-40.0,  0.0, 0.0, "cm")
gvxr.usePointSource()
gvxr.setMonoChromaticPerPixelAtSDD(0.08, "MeV", 1000)

gvxr.setDetectorPosition(10.0, 0.0, 0.0, "cm")
gvxr.setDetectorUpVector(0, 0, -1)
gvxr.setDetectorNumberOfPixels(640, 320)
gvxr.setDetectorPixelSize(0.5, 0.5, "mm")

# Set the sample
cylinder_radius_in_mm = 20.0
cylinder_height_in_mm = 20.0
sphere_radius_in_mm = 15.0

gvxr.makeCylinder(
        "cylinder",
        150,
        cylinder_height_in_mm,
        cylinder_radius_in_mm,
        "mm")

gvxr.makeSphere("sphere",
        50,
        50,
        sphere_radius_in_mm,
        "mm")

# Change the colours
gvxr.setColour("cylinder", 1, 0, 0, 1)
gvxr.setColour("sphere", 0, 1, 0, 1)

# translate parts of the sample.
cylinder_position = [0.0, 20.0, 0.0]
sphere_position = [80, 0, 20]

gvxr.translateNode("cylinder", *cylinder_position, "mm")
gvxr.translateNode("sphere", *sphere_position, "mm")

gvxr.setElement("cylinder", "Si");
gvxr.setElement("sphere", "Fe");

gvxr.addPolygonMeshAsInnerSurface("cylinder");
gvxr.addPolygonMeshAsInnerSurface("sphere");

# Compute the silhouette of the cylinder and convert it into a NumPy array
cylinder_silhouette = np.array(gvxr.computeSilhouette("cylinder"), dtype=np.uint8)

# Compute the silhouette of the sphere and convert it into a NumPy array
sphere_silhouette = np.array(gvxr.computeSilhouette("sphere"), dtype=np.uint8)

# Compute the path length of the X-rays through the cylinder and convert it into a NumPy array
cylinder_l_buffer = np.array(gvxr.computePathLength("cylinder"), dtype=np.single)

# Compute the path length of the X-rays through the cylinder and convert it into a NumPy array
sphere_l_buffer = np.array(gvxr.computePathLength("sphere"), dtype=np.single)

print("Size of silhouette:", getsizeof(cylinder_silhouette))
print("Size of path length:", getsizeof(cylinder_l_buffer))

# Visualise the resulting image.
plt.figure(figsize=(10, 10))
plt.subplot(221)
plt.title("Cylinder path length")
plt.imshow(cylinder_l_buffer, cmap="gray")
plt.colorbar()
plt.subplot(222)
plt.title("Sphere path length")
plt.imshow(sphere_l_buffer, cmap="gray")
plt.colorbar()

plt.subplot(223)
plt.title("Cylinder silhouette")
plt.imshow(cylinder_silhouette, cmap="gray")
plt.colorbar()

plt.subplot(224)
plt.title("Sphere silhouette")
plt.imshow(sphere_silhouette, cmap="gray")
plt.colorbar()

plt.show()

# Convert binary images (0 or 255) to boolean masks
mask1 = cylinder_silhouette == 255
mask2 = sphere_silhouette == 255

# Combine using bit flags
combined = mask1.astype(np.uint8) | (mask2.astype(np.uint8) << 1)

# Visualise the resulting image.
plt.figure()
plt.imshow(combined)
plt.colorbar()
plt.show()

gvxr.destroy()

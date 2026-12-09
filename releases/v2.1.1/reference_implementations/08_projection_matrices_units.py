#!/usr/bin/env python3
"""Projection matrices with explicit units: reference implementation for the "What's New in gVXR 2.1.1" tutorial (whats-new.md)."""
import os.path

from matplotlib import pyplot as plt
from gvxrPython3 import gvxr # Simulate X-ray images

output_path = "../output_data/Step08-projection_matrices"
os.makedirs(output_path, exist_ok=True)

gvxr.createOpenGLContext()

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
percent_sphere_volume = 0.025
sphere_radius_in_mm = 2.0

gvxr.makeSpheresInCylinder(
        "cylinder",
        150,
        cylinder_radius_in_mm,
        cylinder_height_in_mm,
        "spheres",
        40,
        40,
        sphere_radius_in_mm,
        percent_sphere_volume,
        "mm");

# Change the colours
gvxr.setColour("cylinder", 1, 0, 0, 1)
gvxr.setColour("spheres", 0, 1, 0, 1)

# Rotate the sample. The spheres are within the cylinder, only rotate the later.
gvxr.rotateNode("cylinder", 90, 1, 0, 0);

gvxr.applySOD("cylinder", gvxr.getBestSOD("cylinder", "mm"), "mm")

gvxr.setElement("cylinder", "Si");
gvxr.setElement("spheres", "Fe");

gvxr.addPolygonMeshAsInnerSurface("cylinder");
gvxr.addPolygonMeshAsInnerSurface("spheres");

gvxr.computeXRayImage();

gvxr.setWindowSize(512, 256)
gvxr.renderLoop()

aspect_ratio = gvxr.getWindowSize()[0] / gvxr.getWindowSize()[1]

# zNear = 10 mm
# zFar = 600 mm
gvxr.perspective(60.0, aspect_ratio, 10.0, 600.0, "mm")
gvxr.displayScene()
screenshot_mm = gvxr.takeScreenshot()

# zNear = 1 cm
# zFar = 60 cm
gvxr.perspective(60.0, aspect_ratio, 1.0, 60.0, "cm")
gvxr.displayScene()
screenshot_cm = gvxr.takeScreenshot()

# zNear = 0.01 m
# zFar = 0.6 m
gvxr.perspective(60.0, aspect_ratio, 0.01, 0.6, "m")
gvxr.displayScene()
screenshot_m = gvxr.takeScreenshot()

gvxr.destroy()

plt.figure(figsize=(10, 5))
plt.subplot(131)
plt.title("zNear = 10 mm, zFar = 600 mm")
plt.imshow(screenshot_mm)
plt.subplot(132)
plt.title("zNear = 1 cm, zFar = 60 cm")
plt.imshow(screenshot_cm)
plt.subplot(133)
plt.title("zNear = 0.01 m, zFar = 0.6 m")
plt.imshow(screenshot_m)
plt.savefig(os.path.join(output_path, "screenshots.png"), bbox_inches="tight")
plt.show()

#!/usr/bin/env python3
"""Navigating a scene with the new camera system: reference implementation for the "What's New in gVXR 2.1.1" tutorial (whats-new.md)."""

import numpy as np
from gvxrPython3 import gvxr # Simulate X-ray images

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
gvxr.displayScene()

print("Navigate the scene:")
print("  Right mouse button = rotate the sample")
print("  Middle mouse button = pan the view")
print("  Mouse wheel = zoom in and out")
print("  S + arrows / mouse = source")
print("  D + arrows / mouse = detector")
print("  R = reset the view and geometry")

gvxr.renderLoop()

gvxr.destroy()

#!/usr/bin/env python3
"""Built-in help: reference implementation for the "What's New in gVXR 2.1.1" tutorial (whats-new.md)."""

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

# Dark background
gvxr.setWindowBackGroundColour(0.0, 0.0, 0.0)
gvxr.displayScene()

print("Press H to hide/show the help message.")
print("Dark background: note the colour of the text in the help message.")
print("Close the window to continue.")

gvxr.renderLoop()

# Bright background
gvxr.setWindowBackGroundColour(1.0, 1.0, 1.0)
gvxr.displayScene()

print("Bright background: how did the colour of the text in the help message change?")
print("Close the window to finish.")

gvxr.renderLoop()
gvxr.destroy()

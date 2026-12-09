#!/usr/bin/env python3
"""Importing an XTekCT geometry: reference implementation for the "What's New in gVXR 2.1.1" tutorial (whats-new.md)."""

from gvxrPython3 import gvxr # Simulate X-ray images

gvxr.createOpenGLContext()

# Load the XTekCT file
gvxr.loadXtekct("../../../data/test.xtekct")



# Set the sample
cylinder_radius_in_mm = 20.0
cylinder_height_in_mm = 20.0
percent_sphere_volume = 0.025
sphere_radius_in_mm = 2.0

gvxr.makeSpheresInCylinder(
        "cylinder",
        50,
        cylinder_radius_in_mm,
        cylinder_height_in_mm,
        "spheres",
        20,
        20,
        sphere_radius_in_mm,
        percent_sphere_volume,
        "mm");

# Change the colours
gvxr.setColour("cylinder", 1, 0, 0, 1)
gvxr.setColour("spheres", 0, 1, 0, 1)

gvxr.setElement("cylinder", "Si");
gvxr.setElement("spheres", "Fe");

gvxr.addPolygonMeshAsInnerSurface("cylinder");
gvxr.addPolygonMeshAsInnerSurface("spheres");

print("SOD", gvxr.getSOD("root", "mm"), "mm")
# SrcToObject=152.818

print("SDD", gvxr.getSDD("mm"), "mm")
# SrcToDetector=1404.023

print("Number of detector pixels:", gvxr.getDetectorNumberOfPixels())
# DetectorPixelsX=512
# DetectorPixelsY=512

print("Detector pixel pitch:", gvxr.getDetectorPixelSpacing("mm"))
# DetectorPixelSizeX=0.8
# DetectorPixelSizeY=0.8

print("White level:", gvxr.getWhiteLevel())
# WhiteLevel=60000

# [Xrays]
print("Tube voltage:", gvxr.getVoltage("kV"), "kV")
# XraykV=125

# [CTPro]
print("Filter material:", gvxr.getFiltrationMaterial())
print("Filter thickness:", gvxr.getFiltrationThickness("mm"))
# Filter_ThicknessMM=0.500
# Filter_Material=Tin

gvxr.computeXRayImage();
gvxr.displayScene()

gvxr.renderLoop()
gvxr.destroy()

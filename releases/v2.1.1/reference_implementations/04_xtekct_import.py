#!/usr/bin/env python3
#
# Copyright (c) 2026-present, Prof Franck P. Vidal (franck.vidal@stfc.ac.uk),
# UK Research and Innovation, All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

##
# ********************************************************************************
#
#   @file       04_xtekct_import.py
#
#   @brief      Importing an XTekCT geometry.
#               Reference implementation for the "What's New in gVXR 2.1.1"
#               tutorial (see whats-new.md).
#
#   @version    1.0
#
#   @date       09/12/2026
#
#   @author     Prof Franck P. Vidal
#
#   License
#   Apache License, Version 2.0.
#
#   For details on use and redistribution please refer
#   to http://www.apache.org/licenses/LICENSE-2.0
#
#   Copyright
#   (c) by Prof Franck P. Vidal (franck.vidal@stfc.ac.uk),
#   UK Research and Innovation, 2026-present, version 1.0,
#   Apache License, Version 2.0
#
# ********************************************************************************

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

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
#   @file       05_bounding_box_queries.py
#
#   @brief      Bounding-box queries.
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

gvxr.destroy()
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
sphere_radius_in_mm = 2.0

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


root_centre = gvxr.getNodeAndChildrenBoundingBoxCenter("root", "mm")
cylinder_centre = gvxr.getNodeAndChildrenBoundingBoxCenter("cylinder", "mm")
sphere_centre = gvxr.getNodeAndChildrenBoundingBoxCenter("sphere", "mm")

print("Bounding box centre of whole sample:", root_centre, "mm")
print("Bounding box centre of cylinder:", cylinder_centre, "mm")
print("Bounding box centre of sphere:", sphere_centre, "mm")
print()

root_bbox = gvxr.getNodeAndChildrenBoundingBox("root", "mm")
cylinder_bbox = gvxr.getNodeAndChildrenBoundingBox("cylinder", "mm")
sphere_bbox = gvxr.getNodeAndChildrenBoundingBox("sphere", "mm")

print("Bounding box of whole sample:", root_bbox, "mm")
print("Bounding box of cylinder:", cylinder_bbox, "mm")
print("Bounding box of sphere:", sphere_bbox, "mm")
print()

# Origin
print("Test origin")
origin_position = [0.0, 0.0, 0.0]
inside_root = gvxr.isPointInNodeAndChildrenBoundingBox(*origin_position, "mm", "root")
inside_cylinder = gvxr.isPointInNodeAndChildrenBoundingBox(*origin_position, "mm", "cylinder")
inside_sphere = gvxr.isPointInNodeAndChildrenBoundingBox(*origin_position, "mm", "sphere")
print(f"{origin_position} inside bounding box ({root_bbox}): {inside_root}")
print(f"{origin_position} inside bounding box ({cylinder_bbox}): {inside_cylinder}")
print(f"{origin_position} inside bounding box ({sphere_bbox}): {inside_sphere}")
print()

# Cylinder centre
print("Test cylinder centre")
inside_root = gvxr.isPointInNodeAndChildrenBoundingBox(*cylinder_position, "mm", "root")
inside_cylinder = gvxr.isPointInNodeAndChildrenBoundingBox(*cylinder_position, "mm", "cylinder")
inside_sphere = gvxr.isPointInNodeAndChildrenBoundingBox(*cylinder_position, "mm", "sphere")
print(f"{cylinder_position} inside bounding box ({root_bbox}): {inside_root}")
print(f"{cylinder_position} inside bounding box ({cylinder_bbox}): {inside_cylinder}")
print(f"{cylinder_position} inside bounding box ({sphere_bbox}): {inside_sphere}")
print()

# Sphere centre
print("Test sphere centre")
inside_root = gvxr.isPointInNodeAndChildrenBoundingBox(*sphere_position, "mm", "root")
inside_cylinder = gvxr.isPointInNodeAndChildrenBoundingBox(*sphere_position, "mm", "cylinder")
inside_sphere = gvxr.isPointInNodeAndChildrenBoundingBox(*sphere_position, "mm", "sphere")
print(f"{sphere_position} inside bounding box ({root_bbox}): {inside_root}")
print(f"{sphere_position} inside bounding box ({cylinder_bbox}): {inside_cylinder}")
print(f"{sphere_position} inside bounding box ({sphere_bbox}): {inside_sphere}")
print()

gvxr.renderLoop()

gvxr.destroy()

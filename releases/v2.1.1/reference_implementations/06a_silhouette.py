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
#   @file       06a_silhouette.py
#
#   @brief      Computing and saving a silhouette.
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

import os
import numpy as np
from tifffile import imwrite
from gvxrPython3 import gvxr # Simulate X-ray images

output_path = "../output_data/Step06-silhouette"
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

gvxr.makeCylinder(
        "sample",
        150,
        cylinder_height_in_mm,
        cylinder_radius_in_mm,
        "mm")

# Change the colours
gvxr.setColour("sample", 1, 0, 0, 1)

# translate the sample.
cylinder_position = [0.0, 20.0, 0.0]

gvxr.translateNode("sample", *cylinder_position, "mm")

gvxr.setElement("sample", "Si");

gvxr.addPolygonMeshAsInnerSurface("sample");

# Compute the silhouette of the cylinder
cylinder_silhouette = gvxr.computeSilhouette("sample")

# Retrieve the last computed silhouette
cylinder_silhouette = gvxr.getLastSilhouette()

# Save them into TIFF files
imwrite(os.path.join(output_path, "cylinder_silhouette1.tif"), np.array(cylinder_silhouette, dtype="uint8"))
gvxr.saveLastSilhouette(os.path.join(output_path, "cylinder_silhouette2.tif"))

gvxr.renderLoop()

gvxr.destroy()

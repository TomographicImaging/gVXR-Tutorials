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
#   @file       09_visualisation_improvements.py
#
#   @brief      Visualisation improvements.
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
import matplotlib.pyplot as plt
from gvxrPython3 import gvxr

output_path = "../output_data/Step09-visualisation_improvements"
os.makedirs(output_path, exist_ok=True)

def explore_object(label, radius_in_mm):
    """Create a sphere, let the user zoom in and out with the mouse wheel, then take a screenshot."""

    gvxr.createOpenGLContext()
    gvxr.setWindowSize(600, 300)

    scaling_factor = radius_in_mm / 10
    gvxr.setSourcePosition(-40.0 * scaling_factor, 0.0, 0.0, "cm")
    gvxr.usePointSource()
    gvxr.setMonoChromaticPerPixelAtSDD(0.08, "MeV", 1000)

    gvxr.setDetectorPosition(10.0 * scaling_factor, 0.0, 0.0, "cm")
    gvxr.setDetectorUpVector(0, 0, -1)
    gvxr.setDetectorNumberOfPixels(640, 320)
    gvxr.setDetectorPixelSize(0.5 * scaling_factor, 0.5 * scaling_factor, "mm")

    # Steps 1 and 3: load an object (small or large)
    gvxr.makeSphere(label, 50, 50, radius_in_mm, "mm")
    gvxr.setElement(label, "Fe")
    gvxr.setColour(label, 1, 0, 0, 1)
    gvxr.addPolygonMeshAsInnerSurface(label)

    gvxr.displayScene()

    # Steps 2 and 3: zoom in and out with the mouse wheel
    print(f"Object: {label} (radius = {radius_in_mm / 10} cm)")
    print("  Scroll the mouse wheel to zoom in and out, as many times as you like.")
    print("  Close the window to continue.")
    gvxr.renderLoop()

    # Step 4: capture a screenshot of the view you ended up with
    gvxr.displayScene()
    screenshot = np.array(gvxr.takeScreenshot())

    # Step 5: retrieve SOD and SDD in cm
    sod_in_cm = gvxr.getSOD(label, "cm")
    sdd_in_cm = gvxr.getSDD("cm")

    gvxr.destroy()
    return screenshot, sod_in_cm, sdd_in_cm

small_screenshot, sod_small_object, sdd_small_object = explore_object("small", 10.0)    # 10 mm radius
large_screenshot, sod_large_object, sdd_large_object = explore_object("large", 500.0)  # 500 mm radius

print("Screenshot shape:", small_screenshot.shape)
print("Screenshot data type:", small_screenshot.dtype)

# Step 5: compare the screenshots
plt.figure(figsize=(10, 5))
plt.subplot(121)
plt.title("Small object (r = 1 cm)\nSOD = " + str(sod_small_object) + "cm")
plt.imshow(small_screenshot)
plt.axis("off")
plt.subplot(122)
plt.title("Large object (r = 50 cm)\nSOD = " + str(sod_large_object) + "cm")
plt.imshow(large_screenshot)
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(output_path, "screenshots.png"), bbox_inches="tight")
plt.show()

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
#   @file       07_reading_data_from_memory.py
#
#   @brief      Reading data from memory.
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

import os, time
import numpy as np
import matplotlib.pyplot as plt
from gvxrPython3 import gvxr
from gvxrPython3.cil.gVXRDataReader import gVXRDataReader

output_path = "../output_data/Step07-reading_data_from_memory"
os.makedirs(output_path, exist_ok=True)
projection_path = os.path.join(output_path, "projections")

gvxr.createOpenGLContext()
gvxr.hideWindow()

gvxr.setSourcePosition(-40.0, 0.0, 0.0, "cm")
gvxr.usePointSource()
gvxr.setMonoChromaticPerPixelAtSDD(200, "keV", 16000)

gvxr.setDetectorPosition(10.0, 0.0, 0.0, "cm")
gvxr.setDetectorUpVector(0, 0, -1)
gvxr.setDetectorNumberOfPixels(512, 256)
gvxr.setDetectorPixelSize(0.5, 0.5, "mm")

# Create the sample.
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
        20,
        20,
        sphere_radius_in_mm,
        percent_sphere_volume,
        "mm");

# Set the sample properties
for label, element, colour in [("cylinder", "Si", [1, 0, 0, 1]), ("spheres", "Fe", [0, 1, 0, 1])]:
    gvxr.setElement(label, element)
    gvxr.setColour(label, *colour)
    gvxr.addPolygonMeshAsInnerSurface(label)

gvxr.rotateNode("cylinder", 90, 1, 0, 0)
gvxr.applySOD("root", gvxr.getBestSOD("cylinder", "mm", 1.01), "mm")

number_of_projections = 300

def run_ct(path):
    gvxr.computeCTAcquisition(path,
                              "",
                              number_of_projections,
                              0, True, 360,
                              0,
                              *gvxr.getNodeAndChildrenBoundingBoxCenter("root", "mm"), "mm",
                              *gvxr.getDetectorUpVector())

def memory_workflow():
    run_ct("")                          # Projections stay in the main memory
    return gVXRDataReader().read()      # CIL reads them directly from gVXR

def disk_workflow():
    run_ct(projection_path)             # Projections are written as TIFF files
    return gVXRDataReader(projection_path).read()  # CIL reads the TIFF files back

def timeit(func, repeats=3):
    func()                              # Warm-up (shader compilation, caches, etc.)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        data = func()
        times.append(time.perf_counter() - start)
    return data, min(times)

data_memory, time_memory = timeit(memory_workflow)
data_disk, time_disk = timeit(disk_workflow)

gvxr.destroy()

plt.figure(figsize=(10, 4))
plt.subplot(121); plt.title("Loaded from memory"); plt.imshow(data_memory.as_array()[0], cmap="gray"); plt.colorbar()
plt.subplot(122); plt.title("Loaded from disk");   plt.imshow(data_disk.as_array()[0], cmap="gray"); plt.colorbar()
plt.show()

print(f"In memory: {time_memory:.3f} s")
print(f"From disk: {time_disk:.3f} s")
print("Same shape:", data_memory.shape == data_disk.shape)
print("Max absolute difference:", np.abs(data_memory.as_array() - data_disk.as_array()).max())

# Timing chart: memory vs disk
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["In memory", "From disk"], [time_memory, time_disk], color=["tab:green", "tab:red"])
ax.bar_label(bars, labels=[f"{time_memory:.3f} s", f"{time_disk:.3f} s"], padding=3)
ax.set_ylabel("Time (s)")
ax.set_title(f"Memory is {time_disk / time_memory:.1f}x faster than disk")
ax.set_ylim(0, 1.15 * max(time_memory, time_disk))
plt.tight_layout()
plt.savefig(os.path.join(output_path, "timing_memory_vs_disk.png"), dpi=200)
plt.show()

from cil.processors import TransmissionAbsorptionConverter
from cil.utilities.display import show2D
from cil.recon import FDK # For CBCT

data_memory_corr = TransmissionAbsorptionConverter(white_level=data_memory.max())(data_memory)
data_disk_corr = TransmissionAbsorptionConverter(white_level=data_disk.max())(data_disk)

show2D([data_memory_corr, data_disk_corr], title=["Data from RAM", "Data from Disk"])

ig = data_memory_corr.geometry.get_ImageGeometry()

data_memory_FDK_reconstruction = FDK(data_memory_corr, ig).run()
data_disk_corr_FDK_reconstruction = FDK(data_disk_corr, ig).run()

show2D([data_memory_FDK_reconstruction, data_disk_corr_FDK_reconstruction], title=["Data from RAM", "Data from Disk"])

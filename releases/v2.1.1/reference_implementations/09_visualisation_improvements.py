#!/usr/bin/env python3
"""Visualisation improvements: reference implementation for the "What's New in gVXR 2.1.1" tutorial (whats-new.md)."""

import numpy as np
import matplotlib.pyplot as plt
from gvxrPython3 import gvxr

def explore_object(label, radius_in_mm):
    """Create a sphere, let the user zoom in and out with the mouse wheel, then take a screenshot."""

    gvxr.createOpenGLContext()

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
    print(f"Object: {label} (radius = {radius_in_mm} mm)")
    print("  Scroll the mouse wheel to zoom in and out, as many times as you like.")
    print("  Close the window to continue.")
    gvxr.renderLoop()

    # Step 4: capture a screenshot of the view you ended up with
    gvxr.displayScene()
    screenshot = np.array(gvxr.takeScreenshot())

    gvxr.destroy()
    return screenshot

small_screenshot = explore_object("small", 10.0)    # 10 mm radius
large_screenshot = explore_object("large", 500.0)  # 500 mm radius

print("Screenshot shape:", small_screenshot.shape)
print("Screenshot data type:", small_screenshot.dtype)

# Step 5: compare the screenshots
plt.figure(figsize=(10, 5))
plt.subplot(121)
plt.title("Small object (r = 10 mm)")
plt.imshow(small_screenshot)
plt.axis("off")
plt.subplot(122)
plt.title("Large object (r = 500 mm)")
plt.imshow(large_screenshot)
plt.axis("off")
plt.tight_layout()
plt.show()

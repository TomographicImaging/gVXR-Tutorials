# What's New in gVXR 2.1.1

This tutorial introduces the major new features added in **gVXR 2.1.1**. It is intended for users who are already familiar with the basics of gVXR, including loading geometries, defining X-ray sources and detectors, and computing radiographs.

## Learning objectives

By the end of this tutorial, you will be able to:

1. Use the built-in help screen to discover the keyboard and mouse controls of the interactive viewer.
2. Navigate and inspect a scene using the new camera system.
3. Interactively adjust acquisition geometry using the mouse and keyboard.
4. Copy a screenshot of the 3D rendering and the X-ray image to the clipboard.
5. Load scanner parameters directly from an XTekCT configuration file.
6. Check whether points lie within an object's bounding box.
7. Compute and export object silhouettes.
8. Use `gVXRDataReader` with both file-based and in-memory data.
9. Specify explicit length units in the projection matrix functions (`orthographic` and `perspective`).
10. Understand recent API changes and deprecated functionality.
11. Take advantage of improved visualisation and interaction features.

---

## Table of Contents

1. [Built-in Help](#built-in-help)
2. [Navigating a Scene with the New Camera System](#navigating-a-scene-with-the-new-camera-system)
3. [Copying Screenshots to the Clipboard](#copying-screenshots-to-the-clipboard)
4. [Importing XTekCT Geometries](#importing-xtekct-geometries)
5. [Bounding-Box Queries](#bounding-box-queries)
6. [Computing Silhouettes](#computing-silhouettes)
7. [Reading Data from Memory](#reading-data-from-memory)
8. [Projection Matrices with Explicit Units](#projection-matrices-with-explicit-units)
9. [Visualisation Improvements](#visualisation-improvements)
10. [Migration Notes](#migration-notes)
11. [Capstone Exercise](#capstone-exercise)

---

# 1. Built-in Help
<a id="built-in-help"></a>

## Overview

A help screen is now available directly from the interactive viewer.

## Exercise

### Objective

Become familiar with all available keyboard and mouse controls.

### Steps

1. Open the interactive viewer.
2. Display the help screen.
3. Review all available controls.
4. Experiment with the navigation shortcuts.
5. Experiment with the geometry-manipulation shortcuts.
6. Change the background colour from dark to bright, and compare the colour of the text in the help message in both cases.

### Expected output

You should see:

- A list of keyboard shortcuts;
- A list of mouse controls;
- Descriptions of available interactions;
- A help message whose text colour adapts to the background colour (light text on a dark background, dark text on a bright one).

| Dark background | Bright background |
|:---:|:---:|
| ![Help message on a dark background](img/01_built_in_help-01.png) | ![Help message on a bright background](img/01_built_in_help-02.png) |

### Questions

- Which controls are most useful for your workflow?
- Which controls were not available in previous releases?
- How does the colour of the help message change with the background colour? Why is it useful?

## Reference Implementation

The complete script is [01_built_in_help.py](reference_implementations/01_built_in_help.py). The key lines are:

```python
gvxr.setWindowBackGroundColour(0.0, 0.0, 0.0)  # Dark background (use 1.0, 1.0, 1.0 for a bright one)
gvxr.displayScene()
gvxr.renderLoop()  # Press H to hide/show the help message
```

---

# 2. Navigating a Scene with the New Camera System
<a id="navigating-a-scene-with-the-new-camera-system"></a>

## Overview

gVXR now provides a dedicated camera system, similar to modern CAD and scientific visualisation software, that makes scene exploration considerably more intuitive. It supports:

- Rotating around the scene, or rotating the sample directly with the right mouse button;
- Panning the view laterally with the middle mouse button;
- Zooming in and out with the mouse wheel;
- Interactively adjusting the source-to-object distance (SOD) and object-to-detector distance (ODD) using the keyboard and mouse. Collision detection prevents invalid configurations;
- Resetting the view and the geometry to their initial state with a single key press (`R`);
- Direct manipulation of camera parameters.

| Action | Control |
|--------|---------|
| Rotate the sample | Right mouse button + drag |
| Pan the view | Middle mouse button + drag |
| Zoom | Mouse wheel |
| Move the source (SOD) | `S` + `↑` / `↓`, mouse wheel or mouse drag |
| Move the detector (ODD) | `D` + `↑` / `↓`, mouse wheel or mouse drag |
| Reset the view and geometry | `R` |

## Exercise

### Objective

Become familiar with scene navigation, and investigate the effect of sample orientation and imaging geometry on the generated projections.

### Steps

1. Load a sample, e.g. a mesh with `gvxr.loadMeshFile(...)`, or a scene containing several objects.
2. Start the interactive viewer:

   ```python
   gvxr.renderLoop()
   ```

   or use the `ViewerPanel` Jupyter Widget:

   ```python
   from gvxrPython3.notebook import ViewerPanel
   ...
   ViewerPanel()
   ```

3. **Rotate** the sample using the right mouse button. Observe how the projected shape changes and compare several viewing angles.
4. **Zoom** in on a small feature using the mouse wheel.
5. **Pan** the camera across the scene using the middle mouse button. Inspect every object without moving the sample itself.
6. **Adjust the geometry**. Increase and decrease the SOD using `S + ↑` and `S + ↓`, and the ODD using `D + ↑` and `D + ↓`. Repeat using the mouse wheel, then mouse dragging. Observe the projection size on the detector.
7. **Reset** the view and the geometry by pressing `R`. This is a quick way to recover if you get lost after rotating, panning, zooming or moving the source and detector.

### Expected output

You should be able to:

- Rotate the camera or the sample smoothly, with corresponding changes in the projected silhouette and radiograph;
- Zoom smoothly towards and away from the sample;
- Pan the view horizontally and vertically without moving the sample;
- Observe an increase in magnification as the source approaches the sample, and changes in projected object size as the detector position changes;
- See source or detector collisions with the sample automatically prevented;
- Return to the initial view and geometry at any time by pressing `R`.

The screenshots below show an example of the sequence of operations, each starting from the previous state:

| Initial view | After rotating the sample (right mouse button) |
|:---:|:---:|
| ![Initial view](img/02_camera_navigation-01.png) | ![The sample has been rotated; the projection changes accordingly](img/02_camera_navigation-02.png) |

| After panning the view (middle mouse button) | After moving the source closer to the sample (`S` + `↓`) |
|:---:|:---:|
| ![The whole scene has been translated in the window](img/02_camera_navigation-03.png) | ![The source is closer to the sample](img/02_camera_navigation-04.png) |

| After moving the detector away from the sample (`D` + `↑`) |
|:---:|
| ![The detector is further from the sample; the projection is more magnified](img/02_camera_navigation-05.png) |

### Questions

- What is the difference between moving the camera and rotating the sample?
- Which approach is preferable when inspecting a complex assembly?
- Which orientations produce the largest projected area? Which features become hidden in certain views?
- When is panning preferable to zooming?
- How does magnification change as the source approaches the sample?
- When does collision detection prevent further movement?
- What exactly is restored when you press `R`: only the camera, or also the positions of the source and detector?

### Challenge (optional)

- Try the same experiment with a CAD assembly containing multiple components and identify orientations that produce overlapping structures.
- Determine a geometry that maximises magnification without clipping the object from the detector.

## Reference Implementation

The complete script is [02_camera_navigation.py](reference_implementations/02_camera_navigation.py). The key lines are:

```python
gvxr.displayScene()
gvxr.renderLoop()  # Right mouse button: rotate; middle mouse button: pan; wheel: zoom; S/D + arrows: source/detector; R: reset the view and geometry

# In a Jupyter notebook, use the widget instead
from gvxrPython3.notebook import ViewerPanel
ViewerPanel()
```

---

# 3. Copying Screenshots to the Clipboard
<a id="copying-screenshots-to-the-clipboard"></a>

## Overview

Two kinds of image can now be copied directly to the system clipboard from the interactive viewer, without saving a file first:

| Shortcut | What is copied |
|----------|----------------|
| **Ctrl+C** | A screenshot of the 3D rendering (the scene as displayed in the viewer window) |
| **Ctrl+Shift+C** | The X-ray image (the simulated projection, i.e. the detector output) |

This simplifies creating presentations, documentation, tutorials, and bug reports.

## Exercise

### Objective

Capture and reuse both the 3D rendering and the X-ray image produced by gVXR.

### Steps

1. Run the reference implementation below to open the interactive viewer.
2. Rotate/zoom the scene until the sample is nicely framed.
3. Press **Ctrl+C** to copy a screenshot of the 3D rendering.
4. Paste it into a presentation, document, or e-mail (Ctrl+V).
5. Press **Ctrl+Shift+C** to copy the X-ray image.
6. Paste it in the same document, next to the first image.

### Expected output

You should obtain:

- Two images pasted side by side: the 3D view of the scene and the corresponding X-ray projection;
- The 3D screenshot shows the scene as displayed in the viewer (including the camera view you chose);
- The X-ray image is a faithful reproduction of the projection computed by gVXR.

| 3D rendering (`Ctrl+C`) | X-ray image (`Ctrl+Shift+C`) |
|:---:|:---:|
| ![Screenshot of the 3D rendering](img/03_clipboard_screenshots-01.png) | ![The simulated X-ray image](img/03_clipboard_screenshots-02.png) |

### Questions

- Does each image appear identical after pasting?
- What is the difference between the two images in terms of content and resolution? (Hint: compare with the detector size, 640 x 320 pixels.)
- How could these features simplify bug reporting or teaching activities?

### Challenge (optional)

Create a short slide deck illustrating different acquisition geometries: for each geometry, paste the 3D rendering (Ctrl+C) and the resulting X-ray image (Ctrl+Shift+C).

## Reference Implementation

The complete script is [03_clipboard_screenshots.py](reference_implementations/03_clipboard_screenshots.py). The key lines are:

```python
gvxr.computeXRayImage()
gvxr.displayScene()
gvxr.renderLoop()  # Ctrl+C: copy the 3D rendering; Ctrl+Shift+C: copy the X-ray image
```

---

# 4. Importing XTekCT Geometries
<a id="importing-xtekct-geometries"></a>

## Overview

Acquisition parameters can now be imported directly from an `.xtekct` file.

## Exercise

### Objective

Configure an acquisition geometry from an XTekCT configuration file.

### Steps

1. Obtain an `.xtekct` file.
2. Import the acquisition parameters into gVXR.
3. Inspect the generated geometry.
4. Compare it with a manually configured setup.

### Expected output

You should obtain:

- A fully configured acquisition geometry;
- Correct source and detector positions;
- Matching geometry between the imported and manually configured setups.

All the geometry parameters and the tube settings come from the loaded XTekCT file; none of them is set manually in the script:

- **Geometry:** source-to-object distance (SOD), source-to-detector distance (SDD), number of detector pixels, detector pixel pitch and white level;
- **Tube settings:** tube voltage (kV) and filtration (material and thickness).

The only thing left to worry about is setting up the sample (its geometry and material). Its position along the beam also comes from the XTekCT file, through the SOD and SDD.

![The scene configured from the XTekCT file: source, beam and detector](img/04_xtekct_import-01.png)

### Questions

- Which parameters are imported automatically?
- Are the imported and manual geometries identical?
- How much setup time can be saved?

### Challenge (optional)

Import several XTekCT files from different scanners and compare their geometries.

## Reference Implementation

The complete script is [04_xtekct_import.py](reference_implementations/04_xtekct_import.py). The key lines are:

```python
gvxr.loadXtekct("../data/test.xtekct")  # Source, detector and spectrum are configured from the file

print("SOD", gvxr.getSOD("root", "mm"), "mm")
print("SDD", gvxr.getSDD("mm"), "mm")
print("Number of detector pixels:", gvxr.getDetectorNumberOfPixels())
print("Detector pixel pitch:", gvxr.getDetectorPixelSpacing("mm"))
print("White level:", gvxr.getWhiteLevel())
print("Tube voltage:", gvxr.getVoltage("kV"), "kV")
print("Filter material:", gvxr.getFiltrationMaterial())
print("Filter thickness:", gvxr.getFiltrationThickness("mm"))
```

---

# 5. Bounding-Box Queries
<a id="bounding-box-queries"></a>

## Overview

The function `isPointInNodeAndChildrenBoundingBox()` determines whether a point is inside the bounding box of an object or any of its descendants.

## Exercise

### Objective

Use bounding-box queries to validate points in a scene.

### Steps

1. Load a sample.
2. Define several test coordinates.
3. Evaluate each coordinate using:

   ```cpp
   isPointInNodeAndChildrenBoundingBox(...)
   ```

4. Record the results.

### Expected output

You should obtain:

- A set of coordinates classified as inside or outside the bounding box;
- Consistent results for all tested points.

### Questions

- Which points are inside the bounding box?
- Which points are outside?
- How could this functionality support collision detection?

<!--### Challenge (optional)

Implement a simple picking tool that reports whether the mouse cursor intersects a bounding box.-->

## Reference Implementation

The complete script is [05_bounding_box_queries.py](reference_implementations/05_bounding_box_queries.py). The key lines are:

```python
bbox = gvxr.getNodeAndChildrenBoundingBox("cylinder", "mm")
centre = gvxr.getNodeAndChildrenBoundingBoxCenter("cylinder", "mm")

# Is the point (x, y, z) in the bounding box of "cylinder" (or of any of its children)?
inside = gvxr.isPointInNodeAndChildrenBoundingBox(0.0, 20.0, 0.0, "mm", "cylinder")
```

---

# 6. Computing Silhouettes
<a id="computing-silhouettes"></a>

## Overview

Silhouettes provide a binary representation of object occupancy and are significantly smaller than L-buffer images.

## Exercise

### Objective

Generate and save a silhouette image.

### Steps

1. Compute the silhouette:

   ```python
   gvxr.computeSilhouette("sample")
   ```

2. Retrieve it:

   ```python
   silhouette = gvxr.getLastSilhouette()
   ```

3. Save it:

   ```python
   gvxr.saveLastSilhouette("silhouette.tif")
   ```

4. Visualise the resulting image.

### Expected output

A binary image where:

- Background pixels have value 0;
- Object pixels have value 255;
- The object's projected shape is clearly visible;
- The silhouette file is saved successfully.

### Questions

- Which regions correspond to the object?
- Which regions correspond to the background?
- How does the silhouette differ from an X-ray projection?

### Challenge (optional)

Generate silhouettes from many viewing directions and build a dataset for machine-learning applications such as classification, detection, or pose estimation.

## Reference Implementation

The complete script is [06a_silhouette.py](reference_implementations/06a_silhouette.py). The key lines are:

```python
gvxr.computeSilhouette("sample")
silhouette = gvxr.getLastSilhouette()
gvxr.saveLastSilhouette("silhouette.tif")
```

## Additional Exercise

### Objective

Compare silhouettes and L-buffer images.

### Steps

1. Compute an L-buffer using either:

   ```python
   gvxr.computeLBuffer("sample")
   ```
   
   or

   ```python
   gvxr.computePathLength("sample")
   ```

2. Compute a silhouette:

   ```python
   gvxr.computeSilhouette("sample")
   ```

3. Compare memory usage.
4. Compare visual appearance.
5. Compare suitability for segmentation tasks.

### Expected output

You should observe:

- A floating-point image for the L-buffer;
- A binary image for the silhouette;
- Smaller memory usage for the silhouette;
- Easier segmentation of the silhouette image.

The scene contains a cylinder (red) and a sphere (green) that partly overlap in the projection:

![The 3D scene with the cylinder and the sphere](img/06b_silhouette_vs_lbuffer-01.png)

The path length (L-buffer) images contain physical information (the distance travelled by the X-rays through each object), whereas the silhouettes are binary:

![Path length vs silhouette for the cylinder and the sphere](img/06b_silhouette_vs_lbuffer-02.png)

Because silhouettes are binary, they can be combined using bit masking. Each object is assigned its own bit (the cylinder is 1, the sphere is 2), so the value of a pixel tells which objects it belongs to: 0 is the background, 1 the cylinder only, 2 the sphere only and 3 the overlap of both:

![Combined silhouettes using bit masking: the overlap has the value 3](img/06b_silhouette_vs_lbuffer-03.png)

### Questions

- Which representation is more compact?
- Which representation contains more physical information?
- Which representation is more suitable for machine-learning pipelines?

## Reference Implementation

The complete script is [06b_silhouette_vs_lbuffer.py](reference_implementations/06b_silhouette_vs_lbuffer.py). The key lines are:

```python
silhouette = np.array(gvxr.computeSilhouette("cylinder"), dtype=np.uint8)       # Binary (0 or 255)
l_buffer = np.array(gvxr.computePathLength("cylinder"), dtype=np.single)        # Floating point

print("Size of silhouette:", getsizeof(silhouette))
print("Size of path length:", getsizeof(l_buffer))
```

---

# 7. Reading Data from Memory
<a id="reading-data-from-memory"></a>

## Overview

`gVXRDataReader` can now work with data stored directly in memory.

## Exercise

### Objective

Compare disk-based and memory-based workflows.

### Steps

1. Create a volume in memory.
2. Load it using `gVXRDataReader`.
3. Load the same volume from disk.
4. Measure execution times.
5. Compare both workflows.

### Expected output

You should obtain:

- Successful loading from memory;
- Successful loading from disk;
- Timing measurements for both approaches.

Loading from memory is several times faster than going through the disk (the exact timings depend on your machine), and both workflows give exactly the same data:

![Timing of the in-memory and disk-based workflows](img/07_reading_data_from_memory-01.png)

```text
Same shape: True
Max absolute difference: 0.0
```

### Questions

- Which workflow is faster?
- Is disk I/O a bottleneck?
- Which applications benefit most from in-memory data?

### Challenge (optional)

Create a workflow in which a reconstruction is generated and processed entirely in memory without writing intermediate files.

## Reference Implementation

The complete script is [07_reading_data_from_memory.py](reference_implementations/07_reading_data_from_memory.py). The key lines are:

```python
# Projections stay in the main memory (empty path)
gvxr.computeCTAcquisition("", "", number_of_projections, 0, True, 360, 0,
                          *gvxr.getNodeAndChildrenBoundingBoxCenter("root", "mm"), "mm",
                          *gvxr.getDetectorUpVector())
data = gVXRDataReader().read()  # CIL reads them directly from gVXR

# Projections written as TIFF files, then read back
gvxr.computeCTAcquisition(projection_path, "", number_of_projections, 0, True, 360, 0,
                          *gvxr.getNodeAndChildrenBoundingBoxCenter("root", "mm"), "mm",
                          *gvxr.getDetectorUpVector())
data = gVXRDataReader(projection_path).read()
```

---

# 8. Projection Matrices with Explicit Units
<a id="projection-matrices-with-explicit-units"></a>

## Overview

For the 3D visualisation, projection matrix functions (i.e. `orthographic` and `perspective`) now allow explicit length units to be specified.

This reduces ambiguity when mixing datasets that use different units.

## Exercise

### Objective

Verify that equivalent lengths expressed with different units produce identical geometries.

### Steps

1. Change the visualisation window size so that it is $512 \times 256$ pixels using:
```python
gvxr.setWindowSize(512, 256)
```

2. Load a projection matrix using:

```python
gvxr.perspective(fovy, # field of view angle, in degrees, in the y-direction
    aspect_ratio, # The aspect ratio is the ratio of x (width) to y (height)
    zNear, # the distance from the viewer to the near clipping plane
    zFar, # the distance from the viewer to the far clipping plane
    aUnitOfLength # the unit of length corresponding to zNear and zFar
)
```

   ```text
   zNear = 10 mm
   zFar = 600 mm
   ```

3. Create another using:

   ```text
   zNear = 1 cm
   zFar = 60 cm
   ```

4. Create another using:

   ```text
   zNear = 0.01 m
   zFar = 0.6 m
   ```

5. Compare the resulting geometries.

### Expected output

You should observe:

- Identical viewing geometries;
- Matching field of view;
- Consistent projection behaviour regardless of chosen unit.

The same lengths expressed in millimetres, centimetres and metres give identical renderings:

![The same scene rendered with zNear/zFar in mm, cm and m](img/08_projection_matrices_units-01.png)

### Questions

- Are the geometries identical?
- Which workflow is least prone to unit-conversion errors?

## Reference Implementation

The complete script is [08_projection_matrices_units.py](reference_implementations/08_projection_matrices_units.py). The key lines are:

```python
gvxr.setWindowSize(512, 256)
aspect_ratio = gvxr.getWindowSize()[0] / gvxr.getWindowSize()[1]

gvxr.perspective(60.0, aspect_ratio, 10.0, 600.0, "mm")  # zNear = 10 mm, zFar = 600 mm
gvxr.perspective(60.0, aspect_ratio, 1.0, 60.0, "cm")    # zNear = 1 cm, zFar = 60 cm
gvxr.perspective(60.0, aspect_ratio, 0.01, 0.6, "m")     # zNear = 0.01 m, zFar = 0.6 m

gvxr.displayScene()
screenshot = gvxr.takeScreenshot()  # UINT8 image
```

---

# 9. Visualisation Improvements
<a id="visualisation-improvements"></a>

## Overview

Zoom behaviour is now distance-aware and screenshots are generated in UINT8 format.

## Exercise

### Objective

Evaluate the new visualisation behaviour.

### Steps

1. Load a small object.
2. Zoom in and out repeatedly.
3. Repeat with a much larger object.
4. Capture screenshots.
5. Compare image quality and navigation responsiveness.

### Expected output

You should observe:

- Smooth and predictable zoom behaviour;
- Consistent navigation across different scene scales;
- Screenshots suitable for reports, documentation, and presentations.

A small object (radius 1 cm, SOD 40 cm) and a much larger one (radius 50 cm, SOD 2000 cm) are navigated and framed in the same way, and the screenshots are comparable:

![Screenshots of a small and a large object](img/09_visualisation_improvements-01.png)

### Questions

- Does zooming feel more natural?
- Is navigation consistent across differently sized datasets?
- Are the screenshots publication-ready?

### Challenge (optional)

Prepare a one-page figure showing the same object at several zoom levels and acquisition geometries using only screenshots generated by gVXR.

## Reference Implementation

The complete script is [09_visualisation_improvements.py](reference_implementations/09_visualisation_improvements.py). The key lines are:

```python
gvxr.makeSphere(label, 50, 50, radius_in_mm, "mm")  # Small (10 mm) or large (500 mm) object
gvxr.displayScene()
gvxr.renderLoop()                                   # Zoom in/out with the mouse wheel
screenshot = np.array(gvxr.takeScreenshot())        # UINT8 image
```

---

# 10. Migration Notes
<a id="migration-notes"></a>

The following functions have been removed:

```cpp
void setSceneRotationMatrix(const std::vector<double>& aRotationMatrix);
std::vector<double> getSceneRotationMatrix();

void setZoom(float aZoomValue);
float getZoom();
```

The corresponding Python wrappers have been removed too:

```python
gvxr.setSceneRotationMatrix(rotation_matrix)
rotation_matrix = gvxr.getSceneRotationMatrix()

gvxr.setZoom(zoom_value)
zoom_value = gvxr.getZoom()
```

## Recommended Replacement

Use the new camera system instead of directly manipulating:

- Scene rotation matrices;
- Arbitrary zoom values.

The new approach is more intuitive, more robust, and better aligned with modern visualisation workflows.

---

# 11. Capstone Exercise
<a id="capstone-exercise"></a>

## Objective

Combine the new features introduced in gVXR 2.1.1 into a complete workflow.

### Steps

1. Import an XTekCT geometry.
2. Load a CAD model.
3. Explore the scene using the camera controls.
4. Adjust SOD and ODD interactively.
5. Validate positions using bounding-box queries.
6. Generate silhouettes from multiple viewpoints.
7. Capture screenshots.
8. Process data directly from memory.

### Expected output

You should obtain:

- A fully configured virtual acquisition setup;
- Interactive geometry exploration;
- A collection of silhouettes;
- Several screenshots documenting the workflow;
- A complete workflow without unnecessary intermediate files.

### Questions

- Which new feature provided the greatest productivity gain?
- Which feature is most useful for your research or teaching activities?
- How could these additions improve your existing gVXR workflows?

## Reference Implementation

The complete script is [11_capstone.py](reference_implementations/11_capstone.py). The key lines are:

```python
gvxr.loadXtekct("../data/test.xtekct")                              # Step 1
gvxr.loadMeshFile("sample", "../data/Al-part/11-Flanc arr.stl", "mm")  # Step 2

gvxr.renderLoop()                                                    # Steps 3 and 4

gvxr.isPointInNodeAndChildrenBoundingBox(*gvxr.getSourcePosition("mm"), "mm", "root")  # Step 5

silhouette = np.array(gvxr.computeSilhouette("sample"), dtype=np.uint8)  # Steps 6 and 7
screenshot = np.array(gvxr.takeScreenshot())

# Step 8: the projections stay in memory
data = gVXRDataReader(rotation_axis_position=rotation_centre).read()
```

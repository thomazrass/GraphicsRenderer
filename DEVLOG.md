# GraphicsRenderer development log

## 2026-12-28 · Milestone 1 · An interactive ray-traced viewport

Starting point — COMP 557 Assignment 4, Git baseline `5aa6075`. This entry covers the working tree through vertical movement. The goal is to explore a scene while the ray tracer runs, without writing a sequence of images to disk. The viewport now renders continuously and accepts camera input. Frame rate has yet to be measured.

### Try the viewport

From the repository root, in a Python environment with the assignment dependencies installed, run

```sh
cd starter_code
python3 main.py -i path/to/input.json -s -f 0.5
```

The default backend is CPU. On macOS, append `-ti metal` to try Metal. Replace `path/to/input.json` with your input file. Half resolution gives a quarter of the original pixel count.

| Input | Effect |
| --- | --- |
| W / S | Move forward or backward along the viewing direction, including pitch |
| A / D | Strafe left or right along the camera’s local horizontal axis |
| Space / Shift | Ascend or descend along world Y, regardless of pitch |
| Hold left mouse button and drag | Look around with yaw and pitch |
| Release and reposition the mouse | Keep the view fixed until the next drag |
| Close window | Exit without saving a PNG |

### 01 · Trace the original renderer

We followed a scene from JSON to the first ray before changing the render loop.

1. [main.py](starter_code/main.py) initializes Taichi and constructs a Scene.
2. [Scene.__init__](starter_code/scene.py) reserves Taichi fields. Capacity and object count are separate. A scene with one sphere can use a ten-slot field while `nb_spheres[None]` stays at one.
3. [parser.py](starter_code/parser.py) reads JSON, constructs the camera and scene objects, and calls Scene.load. The loader copies geometry, lights, materials, textures and mesh data into fields and sizes the image to the camera.
4. Scene.render generates a primary ray per pixel. The existing tracing code tests geometry and shades hits. During intersection, a closer hit reduces the upper distance bound for later tests.

The scene format, intersection routines and shading stayed intact. The changes below concern when we render, which camera pose the rays use and how we present the result.

### 02 · Keep rendering while the window is open

The first surprise was that the original window already refreshed continuously. The sample-count check inside the loop stopped *ray tracing* after the requested number of samples. With four samples, the fifth refresh showed the fourth result again. The PNG export happened after the loop.

We switched from ti.GUI to a GGUI window and canvas, removed the interactive sample limit and kept one image field. Each pass now follows this order.

```text
Measure elapsed time → update controller → trace rays → set canvas image → show frame
```

The window and canvas are created once. Closing the window ends the loop. A temporary frame counter helped distinguish a continuously rendered static scene from a repeatedly displayed image. The counter is no longer in the loop.

### 03 · Stop mixing old camera views into new frames

The original kernel computed a running average. At sample 100, replacing a red view with a blue view would produce 99% red and only 1% blue. The old view would linger after moving the camera.

We disabled the iteration increment and changed the pixel write in [scene.py](starter_code/scene.py) to

```python
self.image[x, y] = sample_colour
```

At this milestone, each frame got one fresh primary sample per pixel. Milestone 2 below supersedes this behavior. Jitter and depth of field can now produce visible noise or shimmer. A stationary view no longer converges. This change removes stale samples but does little to reduce the cost of tracing each ray.

**Headless behavior at Milestone 1.** The same kernel runs without `-s`. That branch still loops over the configured sample count, but only the last pass survives. Neither branch calls save_image, so even supplying an output directory currently produces no PNG. Restore averaging and explicit export if offline rendering becomes a requirement again.

### 04 · Make the camera movable after kernel compilation

[Camera](starter_code/camera.py) starts with an eye position, a target point and an up vector. The target determines the initial orientation. Four values now live in single-element Taichi vector fields so Python can change them between kernel calls.

| Field | Meaning | Changes during |
| --- | --- | --- |
| eye_position | Ray origin before lens sampling | Translation |
| u | Camera right | Rotation |
| v | Camera up | Rotation |
| w | Camera backward | Rotation |

A field declared with `ti.Vector.field(3, dtype=ti.f32, shape=())` holds a single 3D vector. Access it with `[None]`. This distinction mattered when Taichi reported an unsupported multiplication between a Taichi Expression and a MatrixField. We had multiplied a pixel coordinate by the container itself. We updated ray generation, focal-plane distance and lens offsets to read the stored vectors.

For a pinhole ray, the direction is the normalized sum of `pixel_u * u + pixel_v * v - distance_to_plane * w`. The minus sign explains why W moves along negative w. The camera's `right` attribute is a scalar image-plane boundary. Strafing uses u.

### 05 · Separate keyboard input from ray generation

Added [CameraController](starter_code/controller.py). The main loop owns time and presentation. The controller updates the pose once per frame. The camera uses that pose for every pixel.

The controller sums active directions, checks for a nonzero length and normalizes once before scaling by speed and elapsed seconds. This keeps W+D from moving √2 times as fast as W. Opposing inputs cancel. Space and Shift contribute +Y and −Y to the same sum. At the current speed of 6.5 world units per second, a 20 ms update moves 0.13 units.

**Bug found while moving.** Speed seemed to depend on direction. The previous timestamp was initialized once and never advanced, so every frame used the entire time since startup. We now advance it on every pass.

```python
current_time = time.perf_counter()
dt = current_time - previous_time
previous_time = current_time
```

Use `import time` for this call. Importing the function with `from time import time` caused an AttributeError. The controller also needs its own `import taichi.math as tm`.

### 06 · Turn mouse displacement into camera rotation

Yaw turns the view horizontally. Pitch tilts it vertically. Both are floating-point angles in radians. On the first drag, the controller reads the scene's forward vector `f = -w` to preserve its starting direction. When facing negative Z, yaw starts at −π/2 and pitch at zero.

```text
yaw   = atan2(f.z, f.x)
pitch = asin(clamp(f.y, -1, 1))

forward = (cos(pitch) cos(yaw), sin(pitch), cos(pitch) sin(yaw))
w = -forward
u = normalize(world_up × w)
v = w × u
```

The controller reads cursor coordinates as a tuple and takes the difference between consecutive positions. Each normalized axis delta is scaled by 3 radians per full window dimension. Mouse deltas already measure motion over the interval, so multiplying by dt again would make sensitivity depend on frame rate.

Pitch stays within ±89° to avoid looking exactly parallel to world up, where the cross product would vanish. Yaw is unrestricted. The reconstruction assumes world Y is up and does not preserve camera roll.

Two sign errors were especially instructive. Reversing the cross product for u also flips v. Negating the accumulated yaw and pitch every frame makes the angles alternate even while the cursor is still. We kept the cross-product order above and applied input signs only to the deltas.

### 07 · Choose click-and-drag for now

Free mouse look ran into the edge of the window. We considered macOS-specific cursor handling and a GLFW window with an OpenGL texture for presentation. The first option would need separate Windows support. The second would require another presentation path and potentially a GPU-to-CPU-to-GPU image copy. We kept GGUI to focus on the ray tracer.

Holding the left button enables rotation. Releasing clears the previous cursor position while preserving the angles. The first sample of the next drag establishes a new starting point. This lets the user reposition the mouse and keep turning without a jump. True cursor capture remains deferred.

### Verification record

- The renderer ran interactively after the field-access fixes. Subsequent observations exposed the rotation and timing bugs described above.
- Simulated input checked first click, drag, release, repositioning and a second drag. The view stayed fixed between drags.
- The vertical movement edit passed a syntax check. A live check of Space and Shift, a full regression run and Windows testing remain open. No FPS benchmark has been recorded.

### Next checks and deferred work

1. Hold W and then W+D for equal durations from the same pose. Compare **world-space distance**, since perspective changes apparent screen speed. Repeat after leaving the window open for a minute.
2. Pitch up, then press Space and Shift separately. Only world Y should change. Release the mouse, move it across the window and start another drag. The first click should leave the image steady.
3. Measure frame time after initial kernel compilation. Record backend, scene and resolution. Disable the progress-dot prints in Scene.render before benchmarking.
4. Reintroduce progressive sampling when stationary. Reset the count whenever the view changes so the first sample fully replaces the old image. Test with jitter or depth of field enabled.
5. Profile intersection costs before choosing an acceleration structure such as a BVH. Revisit cursor capture if uninterrupted rotation becomes a priority.

## 2026-12-30 · Milestone 2 · Progressive accumulation and multiple samples per frame

The first viewport responded immediately to camera movement, but noise remained visible even after the camera stopped. We restored the running average and added a second averaging step inside each frame. **Every frame now starts with five samples per pixel. A stationary view gains five more with each refresh.**

### 08 · Keep samples while the view stays still

[CameraController.update](starter_code/controller.py) runs both input handlers before returning `moved or rotated`. This lets the user walk and look around in the same frame. Pressing opposite movement keys, holding the mouse button still or dragging farther into the pitch limit without changing orientation preserves the accumulated image.

When the controller reports a change, [main.py](starter_code/main.py) resets `iter_counter[None]` to zero before calling `render()`. The kernel increments the counter once per call. At one, it overwrites every pixel with the new frame colour. This discards the old view without a separate image clear. Later frames update the running mean.

| Event | Frame counter after rendering | Samples contributing to each pixel |
| --- | ---: | ---: |
| Initial view | 1 | 5 |
| Same view after ten frames total | 10 | 50 |
| Camera turns | 1 | 5 |
| Camera keeps turning | 1 | 5 |
| First stationary frame after turning | 2 | 10 |

The last moving frame already sampled the final camera pose. Its five samples remain useful when movement stops.

### 09 · Average several rays within each frame

In [Scene.render](starter_code/scene.py), Taichi distributes work across pixels. Each pixel starts with a zero colour, generates five rays and averages their colours before updating the image.

```python
for s in range(samples_per_frame):
    ray = self.camera.create_ray(x, y)
    frame_colour += self.trace_ray(ray)

frame_colour /= samples_per_frame
```

The first attempt used `=` inside the loop, so only the last ray survived. Adding with `+=` keeps all five contributions. Dividing by five keeps brightness consistent. Across frames, the update is `image += (frame_colour - image) / frame_count`. This gives every ray equal weight because every frame has the same sample count. If that count becomes adaptive, weight frames by their sample counts instead.

### 10 · Separate the sampling settings

| Setting | Current meaning |
| --- | --- |
| `samples_per_frame` | Fixed at 5 inside the kernel for both interactive and headless rendering |
| `iter_counter[None]` | Number of frames accumulated since the most recent reset |
| `camera.samples` | Loaded from JSON `AA_samples`. Controls headless render calls. Interactive rendering continues until the window closes. |

At five samples per call, 128 headless calls now contribute **640 samples per pixel**. The console still counts calls as samples, and headless mode still skips PNG export. At full resolution, 960 × 540 × 5 gives 2,592,000 primary rays per frame before shadow and secondary rays. This is a workload estimate. Frame time remains unmeasured.

### Verification and open questions

Nine simulated frames checked the accumulation and reset logic before the five-sample loop was added. The combined implementation still needs a live visual check. From the repository root, run

```sh
cd starter_code
python3 main.py -i path/to/input.json -s -f 0.5
```

- Hold the view steady and watch the noise settle. Drag to rotate, then hold the button still. The old view should disappear immediately and the new image should resume converging.
- Compare one, two and five samples per frame at the same resolution. Disable kernel progress prints and measure after compilation. Additional samples help when jitter, lens sampling or exposure time changes the rays. Identical deterministic samples repeat work.
- The reset currently tracks camera input only. Random ray times sample motion within a fixed exposure. If objects or lights change between frames, invalidate history on those changes too. Otherwise old positions, shadows and reflections can leave trails.

## 2026-12-31 · Milestone 3 · Object picking and the HUD

When an image looks inverted, how can we tell which material produced it? The crosshair now identifies the first surface under it, including the front of a glass sphere when another object is visible through it.

### 11 · Trace one stable picking ray

[Camera.create_picking_ray](starter_code/camera.py) starts at the eye, points along the normalized forward direction `-w` and uses exposure time 0.5. Skipping pixel jitter and lens sampling keeps the selection steady. A blurred trail can extend beyond the object's midpoint position, so aiming at its edge can miss.

The picking kernel in [scene.py](starter_code/scene.py) reuses the closest-hit search. Each time a closer hit wins, the loop copies `best = hit` **before** assigning its type and index. Doing this in reverse erased both identifiers. The index is local to the geometry array, so Sphere #0 and Mesh #0 can coexist.

### 12 · Pass the result from Taichi to Python

- A single `Intersection.field(shape=())` holds the entire result, including misses. Checking `is_hit` prevents a previous selection from lingering when the crosshair reaches the sky.
- [parser.py](starter_code/parser.py) keeps material names in the same order as the Taichi material field. The material ID indexes both collections.
- [main.py](starter_code/main.py) packages the result as a Python [InspectionData](starter_code/helperclasses.py) instance or returns `None`. It picks once at startup, then refreshes when the visible inspector needs a new camera view or becomes visible again.

This cache assumes static geometry. Future animation or material editing will need to invalidate the selection even when the camera stays still.

### 13 · Draw the overlay and handle shortcuts

[HUD](starter_code/hud.py) draws after the canvas receives the rendered image and before the window presents it. This keeps the crosshair and text out of the accumulated image. The top-left Controls panel lists the three shortcuts. Key press events toggle each setting once per press.

| Key | Action |
| --- | --- |
| H | Hide or restore the whole HUD while retaining both panel preferences |
| I | Toggle the inspector on the right. Picking pauses while it is hidden. |
| P | Toggle the performance panel below Controls |

The inspector reports geometry type and ID, material name, world-space hit position, normal, distance, reflectivity, transparency and index of refraction. Reflectivity and transparency appear as percentages. An IOR of 1.52 stays 1.52.

### 14 · Measure frame time and sampling work

The performance panel averages completed frame durations over roughly 250 ms. FPS is the reciprocal of that average. Frame time includes the application loop and presentation, so it cannot isolate the cost of tracing rays.

The renderer and HUD share `Scene.samples_per_frame`, currently 5. Python tracks accumulated samples per pixel (SPP) to avoid reading a Taichi field every frame. Moving the camera resets both counters. Hiding a panel leaves them intact.

At 480 × 270, five samples mean **648,000 primary rays per frame**. After ten stationary frames the image contains 50 SPP, while the next frame still launches 648,000 primary rays. Secondary, shadow and picking rays are excluded.

### Verification and next checks

- CPU picking returned the red sphere at distance 7.00 and cleared the selection on a sky miss. Simulated GUI tests covered panel toggles, formatted values, timing and layout at three resolutions. A CPU render also passed after sharing the sample setting.
- Still to check in the live window — hide the inspector, move from glass to chrome and restore it. The material should update immediately. Confirm the panel text fits at half resolution.
- Before comparing scene performance, disable kernel progress prints, warm up compilation and record backend, resolution and samples per frame. Use the same camera path to measure any future BVH speedup.


## 2027-01-01 · Milestone 4 · Runtime graphics settings

Press **G** to open Graphics Settings. Shadows, reflections and refraction start enabled. Each checkbox changes the next render, so we can compare lighting at a fixed camera position without restarting the application.

### 15 · Share one settings object

[main.py](starter_code/main.py) creates one [RenderSettings](starter_code/render_settings.py) after Taichi initializes and passes it to both the renderer and the settings panel. Each switch uses a scalar integer field. Python writes 0 or 1 and the compiled kernels read the value through `[None]`.

Two integration bugs shaped this design. A second constructor had replaced the original field initialization, so we merged the constructors. Drawing the panel again inside HUD.draw also allocated a fresh settings object each frame. The main loop now draws the panel once, before rendering, with the same settings the kernels read.

### 16 · Control the work done at each hit

| Switch disabled | Effect in [scene.py](starter_code/scene.py) |
| --- | --- |
| Shadows | Skip shadow-ray construction and intersection tests. Eligible lights still contribute diffuse and specular shading. |
| Reflections | Set the current hit's reflection coefficient to zero before computing the lighting weights. |
| Refraction | Set the current hit's transparency to zero before computing the lighting weights. |

The local shading weight is `1 - reflectivity - transparency`. With both secondary effects disabled, local shading receives the full weight and the path stops at the first hit. The inspector still shows the original material properties, so re-enabling an effect restores its configured strength.

### 17 · Reset accumulation once per change

The [HUD checkbox helper](starter_code/hud.py) compares each widget's result with its current field value and writes only when they differ. Each call contributes to `changed` using `|=`. Python evaluates every checkbox even after the first change. Using short-circuit `or` here could skip drawing the remaining controls.

If the camera or any setting changes, the main loop resets both the kernel's frame count and the HUD's sample count once before rendering. Opening the panel alone preserves the accumulated image.

### 18 · Keep menu clicks separate from camera movement

While the panel is visible, [controller.py](starter_code/controller.py) keeps keyboard movement active and clears the last drag position. Closing the panel with G or hiding the HUD with H restores mouse-look. The next drag starts from the current cursor position.

### Verification and next checks

- A CPU render with fixed sampling confirmed that disabling shadows brightened occluded pixels and re-enabling them restored the original image.
- Simulated checkbox input with real Taichi fields confirmed that all three widgets ran when multiple settings changed together. Repeating the same values returned no change.
- Still to check live — toggle reflections and refraction separately, verify the sample counter restarts at five, and confirm that dragging inside the panel leaves the camera steady.

# FLS Pose Scope

A local-first web viewer for `eye` output logs and swarm flight plans. Log mode
synchronizes a 3D scene, image-plane overlays, telemetry plots, frame tables,
and complete JSON inspection. Flight mode animates an SFL mission over the
marker floor, accumulates each down-facing camera footprint, and finds the
smallest set of unique marker windows needed for the certified route and one
distinct launch/landing home per drone.

## Marker grid generator

The **Marker grid** tab authors the `fls-marker-grid` JSON format entirely in
the browser. It describes an infinite, always-on HyperGrid by marker spacing
instead of materializing a finite ID matrix. Its tile size is always twice the
HyperGrid spacing, and `grid_origin` is the world-FLU position of the centre of
tile `(0, 0)`.

Each tile owns four HyperGrid markers in a centred 2×2 layout. Click tiles in
the pan-and-zoom canvas to install a second, tighter 2×2 group of four MyGrid
markers at its centre. MyGrid IDs form an asymmetric clockwise cyclic signature
that is unique under rotation (and reflection) across the exported map. Click
any marker to inspect its logical grid and global XYZ coordinates. Optional
per-tile event lists control on, off, static, and blinking-ID mode transitions at
arbitrary times in a simulated scene. MyGrids start off in blinking mode, so an
`on` event creates the ID blink pattern unless a prior event selected static
mode; a tile without events stays off. Encoding and Blender settings are embedded in the download;
the payload width is `ceil(log2(max_ids))` and the all-ones delimiter is one bit
longer than the payload, followed by `0`.

## Run locally

```sh
npm install
npm run dev
```

Open the printed local URL, then drag in a log `.json` or SFL `.yaml`/`.yml`
file (or use **Open log** / **Open SFL**). A synthetic blob-grid run and the
built-in `la_base.yaml` mission are available before a file is selected. Files
stay in the browser.

## Flight coverage

Open the **Flight** tab to play the built-in mission, or load another SFL YAML.
Physical HyperGrid tiles are the default. The bundled
`high_rate_localizer/config/hypergrid-mygrid-4x4.json` supplies **tile geometry
and encoding only**. Candidate tiles form an infinite lattice anchored at
world `(0,0,0)`, regardless of the input's selected tiles, dimensions, origin,
or `infinite` flag. **Grid JSON** loads another `fls-marker-grid` tile definition.
The native format currently requires tile pitch to equal twice marker spacing.

**Camera JSON** accepts the current localizer config or a combined deployed
camera profile with `image_size`, `calibration` and `camera_mount`. The default
uses the inline fields of `high_rate_localizer/config/localizer.json`; browser
tools cannot follow its external `drone_calibration.file` path. The camera mount
translation, focal lengths, principal point and enabled processing crop affect
the plan. Current continuous physical-tile coverage supports a level downward
mount, zero distortion and zero skew, and reports an error for unsupported
models. It uses a centered rectangle contained in the calibrated ROI and
checks whole marker disks conservatively through each tile's marker bounds.
The detector's minimum/maximum dot areas determine the usable height range.

The optimizer minimizes **physical tiles**, each with four HyperGrid dots,
under a whole-tile visibility rule at the commanded SFL yaw. It reuses the
continuous route checks and constrained set-cover solver described below.
An infinite search reduces to a finite candidate envelope derived from route
endpoints, maximum optical reach and nearby distinct homes. Resource limits
report an error or an unproven best cover, rather than a false minimum.
The minimum is conditional on the automatically assigned homes, lattice
origin and visibility rule. It does not optimize launch assignments or grid
phase jointly, allow arbitrary four-dot combinations across tiles, or certify
occlusion, native association, point selection, or the vertical handoff.

**Download grid** exports the selected installation as a complete
`fls-marker-grid` JSON. It includes new asymmetric cyclic MyGrid signatures
for every installed tile, marker XYZ, HyperGrid geometry, encoding and home
assignments in `flight_coverage.homes`. Both the native localizer and grid
controller can load the same file directly. Point the localizer's `grid_file`
at it and pass it as the controller's grid argument. No hardware configuration
or active process changes automatically. Partial/infeasible plans cannot export.

The same engine can run without the UI:

```sh
npm run plan-tiles -- mission.yaml tile-definition.json camera-config.json output-grid.json
```

This writes the grid and an `output-grid.json.coverage.json` calculation summary.
For the supplied `la_svg_orbit.yaml`, the checked-in tile geometry and inline
camera produce **9 tiles (4 homes + 5 additional)**, proven optimal for these
assigned homes under the stated rule. The generated installation is
`high_rate_localizer/config/hypergrid-la-svg-orbit-minimum.json`.

**Legacy windows** retains the older finite grid-ID-matrix planning mode,
including its bundled `marker_grid_20x20_h.json`. The following window/ID
requirements describe that legacy mode. Physical mode uses an unlabeled,
anchored HyperGrid instead of requiring unique static ID windows.

SFL does not define launch XY positions, so the viewer initially assigns each
drone so its camera starts above a distinct short-range-tile centre, or a
non-overlapping main-window centre when no short-range tiles are present. The
computed body XY and home-window assignment are listed in the flight inspector.
Each route rises vertically to `target[2]`, travels to `target[0:2]` at that
height, then follows
`[x, y, z, yaw, dt]` waypoints using the controller's relative-waypoint and
timing semantics. SFL yaw values use radians, matching the controller and
Blender exporter. Because SFL has no initial-yaw field, takeoff assumes the
controller default of zero yaw; takeoff and target transit use its
seventh-degree easing, with yaw easing to the target during transit. After the
waypoints, each drone follows the controller's horizontal return to its launch
XY and then descends there, so its computed takeoff spot is also its landing
spot.

In legacy mode, the camera centre originally defaults to the Lightbender orchestrator's current
`[0.04, 0, 0]`-metre launch setting in drone FLU coordinates. The viewer
rotates that offset by flight yaw before projecting the footprint. All three
values are editable for another airframe or calibration.

Legacy coverage uses the grid's physical pinhole-camera fields and working range. A
continuous swept-footprint pass records every crossed grid cell, including
cells crossed between display frames. A main-grid requirement is supported
only when a complete, uniquely decodable window is visible. Adaptive display
samples are supplemented by continuous visibility decomposition with a
nanometre-scale numerical boundary tolerance, and the reported minimum is an
exact constrained set cover: every drone's distinct home window is preselected,
and only the minimum additional windows needed by the in-range outbound,
waypoint, and return legs are added. The route-support percentage is
duration-weighted across all drones. If the route contains a true gap or leaves
the working range, the UI labels the result infeasible and reports only a
partial-route minimum. Vertical launch and landing are excluded while the
controller uses the assigned short-range tile; below-range horizontal flight is
unsupported.

## Supported records

- Current blob-grid camera poses and complete localization diagnostics.
- Both high-rate localizer marker-selection schemas:
  - **Per technique** (`shared_attitude_max_points` / `pnp_max_points`): each
    matched marker's `used_by_shared_attitude` / `used_by_pnp` flags are drawn
    as rings in the image plane (cyan = PnP, dashed orange = SA, dotted =
    associated but unused), and the SA/PnP marker counts are plotted against
    the associated pool.
  - **Shared** (`maximum_pose_points`, older logs): per-technique use is
    derived from each pose's `used_marker_ids`; frames without them show use
    as unknown.
- Pose correction (`config.pose_correction`, `pose_correction_applied`): the
  run bar shows whether it was applied, pose cards label published drone poses
  as corrected and show `grid_drone_position_m` (the pre-correction drone
  position), and the technique comparison offers it as a property. Camera
  poses and markers stay in the grid frame either way.
- Main/short-range grid phases, landing tile coordinates, and both marker sets
  in the world and image-plane views.
- Current ArUco camera poses and marker world poses.
- Legacy marker-in-camera / camera-in-marker pose pairs.
- Historical `tvec`, `tvec_filtered`, and `yaw_pitch_roll` logs.
- Relative seconds, live epoch seconds, and historical epoch milliseconds.

Unknown and future fields remain available through **Raw JSON**, while all
known run metadata and selected-frame arrays are rendered as tables.

## Checks

```sh
npm test
npm run build
```

## Flight region in 3D

The **Flight region** tab defaults to a continuous analytic envelope for a level
camera guaranteed across every yaw. A sampled roll/pitch model is also available
for a finite marker installation. Load a localization grid JSON, or use **Visualize
flight region** in the marker generator. For `fls-marker-grid` files, selected
MyGrid tiles define the installed HyperGrid tile set; the infinite flag does
not add markers beyond those tiles in this view. A finite 4×4 example is built
in. MyGrid landing dots are excluded from flight support.

Set the maximum absolute roll and pitch (each independently), fixed yaw,
drone heights above the marker plane, configured processing ROI, dot area threshold, and
horizontal search border. The calibrated camera defaults come from
`high_rate_localizer/config/localizer.json`; another localizer config can be
loaded to change intrinsics, distortion, image size and camera mount.

The interactive 3D view shows level-flight support in blue and positions
supported at every sampled combined attitude in green. Height slices isolate
a cross section. Volume is a cell-center estimate over the displayed search
bounds, with 16 height layers and selectable XY/attitude resolutions. All
calculation runs locally in a worker. The support test projects a 16-point dot
contour, requires sufficient projected area, and checks the nearest four
visible markers for separation and non-collinearity. Supported cells indicate
geometric feasibility; intermediate attitudes, occlusion, exposure, image
thresholding, association and solver quality are not certified by this model.

### Level camera, every yaw

The default model assumes a downward level camera and pinhole projection.
It retains the camera intrinsics, processing ROI, principal point and mount
translation; lens distortion is excluded. Intersecting all yaw rotations of
the eroded footprint gives a disk centered on the drone origin, whose radius
is the minimum distance to the four footprint edges minus marker radius.
For each XY position, the smallest farthest-corner distance among complete
installed 2×2 blocks determines a continuous minimum-height boundary. The
upper height follows the projected dot-area limit.

This guarantees visibility of the same complete block through every yaw;
allowing different blocks at different yaw angles can yield a larger region.
The view shows a closed triangular surface, with continuous filled height
slices. Surface detail controls interpolation of the analytic boundary;
volume is computed from that mesh and remains approximate. The calculation
uses model-derived horizontal bounds and the selected height band. Exact
formulae and the derivation are in `doc/main.tex`.

### Fixed yaw and height slicing

Choose **Level camera · fixed yaw** to use an editable drone yaw (default 0°).
This analytic mode intersects each block's image-edge constraints to form its
continuous region. At a fixed height, the supported area is a union of rotated
rectangles; every-yaw slices instead intersect four disks per block. Slices
are computed directly from these boundaries, independently of the lower
surface mesh, to preserve narrow gaps and avoid interpolation bridges.

A height slider moves a cyan slicing plane and the filled 2D support area.
The full 3D region remains visible at reduced opacity. Toggle **Slice plane**
off to restore its normal opacity; moving the slider enables it again.
Orbit and zoom are retained while adjusting slice height.

The percentage margin control has been removed. All support modes use
`processing_crop` from the loaded camera configuration when enabled, and the
full image when disabled; the active ROI is shown beside the camera inputs.
For analytic modes, the horizontal mesh domain is derived from the model's
support bounds at the effective ceiling. The slicing plane is sized from the
selected maximum height (default 3 m), and the optional extra border adds
space around those model bounds. Marker-area limits can make the supported
ceiling lower than the selected height; the result summary reports this.

### Camera and tile overlays

Under **Scene overlays**, toggle the camera's frustum and ground footprint,
and the installed tile cuboids independently. Camera X/Y are world coordinates;
height is its optical-center distance above the marker plane. Roll/pitch/yaw
rotate the camera from the configured mount orientation, in degrees. Editing
this preview pose leaves the calculated support model intact. The orange
pinhole frustum uses the active processing ROI and is clipped at the floor;
if the ROI crosses the horizon, no bounded ground polygon is drawn.

Purple cuboids show each installed tile footprint extruded to the chosen
maximum drone height. Missing tiles stay empty. These are geometric tile
volumes, independent of the optical support and marker-area ceiling.

### Joint homes and tiles with Gurobi

Select **Joint homes + tiles (Gurobi)** in the Technique radio group, then click
**Compute layout**. This runs a local licensed Python solver through the
Vite dev/preview server. Set `FLS_GUROBI_PYTHON` to an interpreter with `gurobipy`
and an available license before starting `npm run dev`. Static hosting retains
fixed-home browser planning but cannot run Gurobi. The endpoint accepts only
same-origin loopback requests, and runs one solve at a time.

The joint model uses binary installed-tile and drone/home assignment variables.
Each drone gets one distinct installed home. Route constraints apply to all
drones. Uncovered outbound/return constraints are added conditionally on the
chosen home, then solved again. Gurobi uses dual simplex for LP relaxations
(`Method=1`, `NodeMethod=1`) and MIP for the integer decisions. Simplex alone
would allow fractional tiles and does not prove an integer minimum.

A separate mission-only integer model gives a lower bound independent of homes.
A joint export is labeled an **overall minimum** only when the full route is
validated and the installed count attains that bound. Candidate homes are
searched among tiles relevant to the animation; equality with the independent
bound proves that homes outside this search cannot improve the result. If the
bound is not attained, a license/search limit occurs, or validation fails, the
technique reports an error rather than claiming a global optimum. The proof is
for the fixed zero-origin lattice and the existing numerical visibility model,
not lattice phase, tilt, occlusion or hardware flight.

For rotating LA this gives **7 tiles (4 joint homes + 3 additional)**. The
mission-only lower bound is also 7 and all outbound/return coverage checks pass.
The prior fixed-home technique remains available and returns 9.

Command-line equivalent:

```sh
FLS_GUROBI_PYTHON=/path/to/licensed/python node scripts/plan-joint-tiles.mjs mission.yaml tile.json camera.json output.json
```

The exported grid includes `flight_coverage.joint_certificate` and updated home
assignments. Use the new homes with the new grid, rather than retaining the
fixed-home launch positions.

To start the local UI and Gurobi service together on a stable address:

```sh
npm run dev:gurobi
```

Open `http://localhost:5173`. This command finds an existing gurobipy environment
(explicit `FLS_GUROBI_PYTHON`, this repository's `.venv`, the sibling Lightbender
`.venv`, or `python3`) and uses a strict port so it cannot silently move to another
URL. Keep the server running while using the page. A cached page may remain
visible after the server stops, but its Gurobi button cannot connect.

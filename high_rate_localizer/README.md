# High-rate marker localizer

This is a standalone C++20 localizer for a downward-facing camera. It starts
on a four-marker MyGrid landing tile, decodes its file-defined blink packet,
publishes an initial FLU pose and yaw for the EKF reset, then tracks the
unlabelled static HyperGrid. During landing it switches back to the
controller-specified MyGrid tile without decoding its IDs again.

The production path uses libcamera. There is no preview, streaming, ArUco,
networking, or internal position filter.

The complete mathematical pipeline, frame conventions, projection and pose
equations are specified in [FORMULATION.md](FORMULATION.md).

## Build

On the Linux deployment machine, install libcamera, OpenCV 4, and
nlohmann-json development packages, then run the release build script:

```sh
./build.sh
```

The script configures an incremental release build in `build/` and builds the
production `fls_localizer` target. To build the video runner and tests too, run:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

If libcamera is unavailable, CMake still builds the video runner and unit
tests. To explicitly request that configuration:

```sh
cmake -S . -B build -DFLS_LOCALIZER_ENABLE_LIBCAMERA=OFF
```

## Run

Production has one option:

```sh
./build/fls_localizer --config config/localizer.json
```

`config/localizer.json` selects the optional combined per-drone profile through:

```json
"drone_calibration": {"file": "~/.config/fls-localizer/calibration.json"}
```

The checked-in config selects **`~/.config/fls-localizer/calibration.json`**.
For user `fls` this is
`/home/fls/.config/fls-localizer/calibration.json`, outside the Git checkout.
Store both sections in this one file:

```json
{
  "image_size": [640, 400],
  "calibration": {
    "camera_matrix": [[500, 0, 320], [0, 500, 200], [0, 0, 1]],
    "distortion_coefficients": [0, 0, 0, 0, 0]
  },
  "camera_mount": {
    "position_drone_flu_m": [0.04, 0, 0],
    "camera_to_drone_rotation": [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]
  }
}
```

These numbers illustrate the schema; use the accepted calibration output.
The file replaces intrinsics and mount together. A complete valid profile is
authoritative. `image_size`, when present, must match the configured sensor mode.
Both sections are validated
before either is applied; a malformed or partial profile stops startup.

The joint calibration workflow's `--deploy` option writes this profile with
backup, atomic replacement and independent readback. The configured path must
select that deployment destination. Rebuild/install this version of the native
executable on the drone
before deployment. Values are loaded at the next normal localizer start;
writing the file does not change an already-running process.

When the selected file is absent, or `drone_calibration` is omitted or null,
or its `file` is omitted or empty, the inline `calibration` and `camera_mount`
sections in the localizer config are used together. No other device files are
searched. Relative paths resolve beside the config; `~/` uses the process user's
home. Production and offline `fls_localizer_video` follow the same selection
rules; offline configs without a path use their inline settings.

Startup prints combined-profile status/path and effective mount. Logs snapshot
`config.drone_calibration` (`applied`, `file`, `snapshot`), and the exact effective
`config.calibration` and `config.camera_mount`. Profile edits during a run cannot
change its startup snapshot. `config.marker_grid.camera_offset_drone` remains for older readers.

The log also snapshots the effective `config.calibration.camera_matrix` and
`config.calibration.distortion_coefficients`. Offline mount calibration reads
this snapshot instead of assuming that another camera's calibration applies.
Matching the recorded model reproduces the run; it does not establish that
the intrinsics are physically accurate. Calibrate each camera/lens and sensor
mode independently before interpreting a fitted camera mount as a physical
measurement.

An optional position correction maps the raw drone position to the published
position as `p = s_k · R_k · p_raw + t_k` for each technique. Version 3
profiles supply a positive uniform `scale` for both SA and PnP. Versions 1
and 2 use unit scale. The correction can be embedded in the per-drone
calibration profile or loaded via `position_correction.file` (by default
`~/.config/fls-localizer/position_correction.json`). The raw solve remains
available as `grid_drone_position_m`. A missing file leaves positions
uncorrected. A profile fitted with a different lens, mount or image size
stops startup.

Native recordings also preserve camera source counters, original buffer and
sensor timestamps, actual exposure/gain metadata, host completion/read times,
and deliberately skipped stale requests in `frames[].camera_timing`. Runtime
pose timing is unchanged. The field list is defined by `cameraTimingJson` in
`src/debug_output.cpp`; unavailable metadata is logged as `null`.

The MP4 fixture runner accepts a grid override and output directory:

```sh
./build/fls_localizer_video \
  --config config/video_test.json \
  --video render_lb_normal.mp4 \
  --trajectory render_lb_normal_trajectory.json \
  --grid config/hypergrid-mygrid-normal.json \
  --output-dir logs/normal
```

It can also perturb the exact Blender attitude before passing it to the
localizer as simulated EKF data:

```sh
./build/fls_localizer_video \
  --config config/video_test.json \
  --video render_lb_normal.mp4 \
  --trajectory render_lb_normal_trajectory.json \
  --orientation-bias-deg 1.0,-0.5,2.0 \
  --orientation-noise-stddev-deg 0.3,0.3,1.0 \
  --orientation-noise-seed 42
```

Bias and per-frame independent Gaussian-noise standard deviations use
roll,pitch,yaw order. A single value applies to all three axes. Errors are
composed onto the drone-to-world attitude in the drone/body frame. The seed
defaults to `0`, so repeated runs are reproducible; changing it generates
another noise realization. Omit the arguments (or pass zero values) to retain
the exact trajectory attitude.

`localizer.json` contains the calibrated physical-camera distortion.
`video_test.json` intentionally has zero distortion because the Blender
fixtures use an ideal pinhole camera.

Production marker detection is limited to the configured processing crop:

```json
"processing_crop": {
  "enabled": true,
  "x": 120,
  "y": 0,
  "width": 400,
  "height": 400
}
```

The bundled `640x400` production configuration therefore processes the largest
centered square. Detected points are translated back to full-frame pixel
coordinates, so the original camera calibration, projection, pose solving,
logs, and annotated video remain unchanged. Disable the crop to process the
entire image.

Each session writes `log.json` and a 30 fps annotated `video.mp4`. Vision and
shared-memory publication continue at the camera rate. JSON serialization and
video encoding run on a background thread; video frames are dropped first if
debug output falls behind.

The production runner also accepts `--tag TAG`. When present, it writes
`log_TAG.json` and `video_TAG.mp4`, matching the filenames collected by the
LightBender orchestrator.

The JSON retains the `args`, `config`, and `frames` structure and can be opened
directly in the repository's web log viewer. The `config.git_ver` field records
the Git commit used for the build (or `unknown` when Git metadata is not
available). Each successful tracking frame
contains separate `poses` entries with `pose_technique` set to `pnp` and
`shared_attitude`. Each entry logs these explicitly framed quantities:

- `marker_position_camera_m` and `marker_orientation_camera_rpy_rad`;
- `camera_position_world_flu_m` and
  `camera_orientation_world_flu_rpy_rad`;
- `drone_position_world_flu_m` and
  `drone_orientation_world_flu_rpy_rad`.

The PnP entry estimates rotation and translation from image/world
correspondences alone. The shared-attitude entry uses the controller's
drone-to-world quaternion for rotation and solves translation from the same
correspondences. Both use the configured camera mount to derive the drone pose.

Select the PnP initializer independently of the two pose techniques under
`tracking`. The code default is `sqpnp`; the checked-in `config/localizer.json`
selects `ippe`:

```json
"pnp_solver": "sqpnp"
```

The supported values are:

| Value | Correspondence requirements |
| --- | --- |
| `ippe` | At least 4 coplanar points; all available selected markers are used. |
| `sqpnp` | At least 3; all available selected markers are used. |
| `iterative` | At least 4 coplanar points; all available selected markers are used. |
| `epnp` | At least 4; all available selected markers are used. |
| `ap3p` | Exactly 4; when more are available, the four closest to the full-frame center are used. |

Every initializer result goes through the same positive-depth and
above-marker-plane checks and Levenberg–Marquardt refinement.

Each technique selects its own center-nearest subset of the associated
markers, set under `tracking`:

```json
"shared_attitude_max_points": 4,
"pnp_max_points": "all"
```

Both limits accept `"all"` (every associated marker) or an integer up to
`detector.maximum_candidates`. The integer minimum is 2 for shared attitude
and 4 for PnP. Shared-attitude tracking uses between 2 points and its
configured maximum. The defaults are 4 for shared attitude and
`"all"` for PnP. AP3P caps PnP at 4. The former shared
`maximum_pose_points` key is rejected with a message naming the replacements.
Logs list every associated marker in `matched_markers` with
`used_by_shared_attitude` / `used_by_pnp` flags. Each pose entry's
`markers_used` / `used_marker_ids` describes its own subset, and
`shared_attitude_marker_count` / `pnp_marker_count` give the subset sizes.
The shared-memory `feature_count` and `pnp_image_span_px` describe the PnP
subset, because they gate the controller's PnP yaw correction.

When a limit leaves fewer points than are associated, selection uses spatial
hysteresis configured under `tracking`, kept separately for each technique:

```json
"pose_point_hysteresis_px": 10.0
```

A marker used by the last accepted pose keeps a 10-pixel selection advantage.
A replacement is therefore made immediately when it is materially closer to
the image center or when the previous marker disappears. This suppresses
boundary chatter without imposing a time delay or limiting vehicle speed. A
failed retained set is retried once using the raw center-nearest selection.

Set which accepted tracking pose is published to the controller in the JSON
configuration:

```json
"shared_memory_pose_technique": "automatic"
```

The allowed values are `automatic` (the default), `shared_attitude` and `pnp`.
The initial bootstrap pose is necessarily published from PnP because the
shared attitude becomes valid only after the controller resets and
acknowledges its EKF.

`automatic` publishes whichever technique is more precise in the current
frame, without input from the controller. Both poses are solved on every
tracking frame. PnP is published while its own subset is large and well
conditioned, and SA is published otherwise. The gates are under
`pose_technique_selection`:

```json
"pose_technique_selection": {
  "pnp_enter_markers": 16,
  "pnp_exit_markers": 12,
  "pnp_release_markers": 8,
  "pnp_min_image_span_px": 100.0,
  "pnp_max_reprojection_px": 0.8,
  "pnp_enter_frames": 12,
  "pnp_exit_frames": 6,
  "max_disagreement_spread_m": 0.015,
  "blend_rate_xy_mps": 0.02,
  "blend_rate_z_mps": 0.01,
  "disagreement_smoothing": 0.2
}
```

- **Entry:** PnP is published after `pnp_enter_frames` consecutive frames in
  which all of these hold: its subset has at least `pnp_enter_markers`
  markers, its image span is at least `pnp_min_image_span_px`, its
  reprojection RMS is within `pnp_max_reprojection_px`, and the RMS spread of
  the corrected `PnP - SA` difference is within `max_disagreement_spread_m`.
- **Bridging:** a PnP frame that fails the exit gate (`pnp_exit_markers`,
  span, RMS) is never published. That frame publishes SA plus the smoothed
  disagreement of the last well-conditioned frames.
- **Release:** the regime returns to SA after `pnp_exit_frames` consecutive
  degraded frames. It returns immediately when PnP is rejected or its subset
  falls below `pnp_release_markers`.
- **Bumpless switching:** every change keeps the published position
  continuous through an offset equal to the current disagreement. The offset
  is then removed at no more than `blend_rate_xy_mps` and `blend_rate_z_mps`.
  The offset therefore always tends to the newly selected technique, and it
  is never fed back into tracking, association or the per-technique log
  entries. `lost` resets the offset.

The defaults come from the 2026-12-14 lb8 F2 flights with position correction
applied. Against Vicon, PnP is worse than SA below 8 markers, equal at 8–11,
and better from 12 upward. An offline replay of those flights publishes PnP
on about 92% of tracking frames, at 4.3 mm 3D RMS against 10.1 mm for SA
alone. Selection compares corrected positions, so the localizer warns at
startup when `automatic` runs without a position-correction profile.

Tune the gates offline on any recorded log. It already contains both poses,
the PnP subset and the state:

```sh
./build/fls_publication_replay --config config/localizer.json \
  --log lb8_tracker_<tag>.json --output publication.csv
```

Each frame's `blob_grid_localization.publication` log object records the
published technique, phase, offset, switch reason, gate counters and the
smoothed `pnp_minus_sa_m` with its spread. `shared_memory_pose_technique`
and `shared_memory_pose_accepted` describe the technique that was actually
published on that frame.

In the annotated video, markers used by SA are filled azure dots, and markers
used by PnP have magenta rings. A marker used by both carries both symbols.
The bottom-left banner, filled with the technique's color, shows the
technique sent to the drone (`TX SA` / `TX PnP`), any remaining blend offset,
and PnP qualification progress. `TX none` means nothing was published.

Shared-attitude samples can optionally be aligned to each camera capture under
`tracking`:

```json
"attitude_prediction_enabled": true,
"maximum_attitude_prediction_s": 0.012
```

When enabled, bracketing samples are interpolated on the quaternion's shortest
arc. If the capture is outside the attitude history, the closest sample is used
unchanged. Samples across an EKF reset are never combined. Disabling the option
retains closest-timestamp selection, including the later-sample tie break.

## Ground-truth trajectory

In Blender, select exactly one LightBender and use **Marker Grid → Camera
Rendering → Export Selected Trajectory**. The add-on exports one JSON sample
for every integer frame from `frame_start` through `frame_end`, using the
evaluated global transform. Positions are world FLU metres and quaternions are
drone-to-world in `x,y,z,w` order.

The fixture runner requires the matching trajectory. It checks frame rate and
frame count before processing, then supplies each exact or configured-perturbed
trajectory quaternion as the simulated shared-memory EKF attitude. For every
valid localized pose it records the 3D position RMSE

```text
frame_rmse = sqrt(dx^2 + dy^2 + dz^2)
cumulative_rmse = sqrt(sum(dx^2 + dy^2 + dz^2) / valid_pose_count)
```

Both values are drawn on the annotated video and stored in each frame's
`ground_truth` JSON object. Frames without a localization result use `null` for
the per-frame value; cumulative RMSE continues over previously valid poses.
The log metadata records the bias, noise standard deviations, and seed, while
each ground-truth entry records both the exact Blender quaternion and the
`simulated_ekf_quaternion_xyzw` supplied to the localizer.

## State handshake

| State | Meaning | Requested MyGrid mode |
| --- | --- | --- |
| `mygrid_decoding` | Collect and match the cyclic four-ID signature | Blink |
| `initial_pose_ready` | Position/yaw published; waiting for matching EKF generation | Static |
| `takeoff_tracking` | Shared EKF quaternion is authoritative | Static |
| `hypergrid_acquire` | HyperGrid pose is being confirmed | Static |
| `hypergrid_tracking` | Static lattice provides position | Off |
| `landing_acquire` | Known landing tile requested, HyperGrid remains fallback | Static |
| `landing_tracking` | Known MyGrid tile provides position | Static |
| `lost` | No valid measurement within the configured loss window | Unchanged |
| `fault` | Unrecoverable configuration or runtime error | Unchanged |

During the takeoff phase, `lost` can reacquire the decoded start tile when at
least two MyGrid markers match the last accepted ground pose through the normal
projection gate. This recovery path is permanently disabled after confirmed
HyperGrid tracking or once landing begins.

An OFF or STATIC request is advisory. HyperGrid correspondences are selected
only from predicted lattice nodes, and all known MyGrid locations are excluded.
Consequently an always-on MyGrid cannot enter the HyperGrid PnP point set.

Along with the initial pose, shared memory contains a conservative HyperGrid
acquisition height computed from the calibrated focal lengths, sensor size,
marker spacing, and a 10% margin. It guarantees enough field of view for a 2x2
lattice under arbitrary lattice phase. The controller can climb to this height,
hold until `hypergrid_tracking`, and then continue takeoff.

## High-rate behavior

- Libcamera uses a four-buffer YUV420 stream and processes only its luma plane.
- Completed requests are latest-only; stale frames are returned immediately.
- The controller publishes a 16-sample attitude ring at 100 Hz. For each
  libcamera capture timestamp, the localizer either uses the closest committed
  sample or performs the configured bounded interpolation. The
  configured age gate is applied to the closest real source sample afterward.
- Connected-component storage is reused between frames.
- Detection is hard-capped at 64 blobs.
- PnP and shared-attitude inputs are spatially selected per technique
  (`pnp_max_points`, `shared_attitude_max_points`); association is capped at
  64 blobs. Solvers with a lower hard limit apply their selection afterward.
- Full-frame undistortion is avoided.
- Each configured PnP candidate is refined with Levenberg-Marquardt before
  selection and reprojection gating to produce the PnP-only pose. A second
  translation is solved against the shared EKF attitude using its own
  center-nearest subset (4 markers by default).
- Absolute HyperGrid indices use the most recent anchored pose plus a bounded
  constant-velocity prediction. A cold start on an unlabelled lattice is never
  treated as an absolute position.

The bundled 640x400 fixtures process well within the 8.33 ms budget on the
development machine. Always benchmark the release build again on the target
computer.

## Marker-grid files

The combined grid files are self-contained. Their `encoding` object defines
payload width, delimiter, bit ordering, and bit duration. Their `mygrid.tiles`
objects define cyclic signatures and marker positions. HyperGrid markers are
not enumerated; their position is computed from `grid_origin` and
`hypergrid.marker_spacing`:

```text
P(i,j) = origin + ((i + 0.5) spacing, (j + 0.5) spacing, 0)
```

The loader rejects invalid geometry, inconsistent marker IDs, symmetric rings,
and duplicate cyclic ring signatures before capture starts.

See [SHARED_MEMORY.md](SHARED_MEMORY.md) for the controller ABI.

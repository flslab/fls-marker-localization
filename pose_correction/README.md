# Pose correction: designed mount + per-technique corrections fitted to Vicon

Instead of calibrating the camera extrinsics, the localizer keeps its designed
(configured) mount and applies two fitted corrections, one per pose technique,
before it logs and publishes poses:

| | Fitted | Applied in the localizer |
| --- | --- | --- |
| Shared | `A` = world_from_grid (rotation + translation) | Both techniques publish `p_W = A p_G` |
| PnP | body rotation + translation `B` | `T_W_O = A · T_G_O^pnp · B` |
| SA | attitude rotation `C` + lever-arm `t_sa` | camera rotation `A_R^T R_W_fc C R_OC` inside the translation solve; drone origin uses `p_OC + t_sa`; published attitude stays the controller's |

Why SA is not a plain output transform: SA solves only translation with the
camera rotation fixed from the controller attitude. Any rotation error (mount
or controller alignment) shifts the solved position by roughly height × angle,
which changes with height and attitude. No constant transform of the output can
undo that, so `C` corrects the attitude *before* the solve. For PnP, `A · T · B`
is exactly equivalent to recalibrating the mount, so nothing is approximated.

The lens is not corrected: the localizer's own intrinsics are used as they are.
Lens or grid-pitch errors appear as a height-dependent z error, which the report
prints as "mm z per m height".

## Run

```bash
bash pose_correction/run.sh --drone lb8            # fly, fit, ask before installing
bash pose_correction/run.sh --drone lb8 --deploy   # install if accepted
bash pose_correction/run.sh --plan-only            # mission + launch plan, no hardware
```

You don't need to configure anything else. The workflow takes:

- drone, Vicon object, Vicon host: the orchestrator manifest;
- lens and designed mount: the drone's effective localizer config (probe and log snapshot);
- timing: the joint pipeline's source timing and same-Pi clock evidence (installs missing runtime support with `--install-timing-support`);
- route: the flight envelope you reviewed for joint calibration (`joint_camera_calibration/settings.local.json`), otherwise its defaults. One 125 s Vicon-flown flight, split into training and held-out validation;
- tile layout: Vicon object `pixytile`, sampled before takeoff and after landing (`--tile-vicon-object NAME`, `--no-tile-vicon`).

The drone flies on Vicon **position only**. The controller logs the full
rigid-body pose but forwards only XYZ (`vicon_position_only`, so no
`--vicon-full-pose`), which leaves the controller attitude to its own estimator,
as in deployment. The localizer runs and records but forwards nothing
(`--save-tracker`); it still receives the controller attitude for SA. Refit any
saved recording, including `joint_camera_calibration` runs:

```bash
python -m pose_correction fit --run /path/to/run [--no-tile-vicon | --tile-capture FILE]
python -m pose_correction deploy /path/to/pose_correction_run
```

## Is the pixytile object needed?

No, but it is better. With it, `A` is measured, `B` is a closed-form average and
`C` is a 3-parameter fit. Without it, `A` and `B` are solved together from gated
PnP and Vicon (hand-eye). Rotations alone cannot separate a world yaw from an
opposite body yaw, or a world z offset from a body z offset, when the drone
stays nearly level. The trajectory positions resolve the yaw. A weak prior
(`body_translation_prior_m`, 3 cm) settles the z split, which then has almost no
effect on level-flight output.

## Fit

1. `A` from `pixytile`, or hand-eye from PnP.
2. Both techniques are recomputed exactly as the localizer does, on the logged
   inputs only: PnP with the logged `pnp_solver`, LM refinement, the above-plane
   and depth checks and lowest-RMS choice (`selectPnpCandidate`); SA with the
   logged attitude and the linear SVD translation (`translationForRotation`,
   default `undistortPoints`). Only frames the drone accepted for that technique
   (`pose_accepted_by_technique`) are used, and bootstrap frames are skipped.
   Each technique runs on the drone's own subset (`matched_markers` flagged
   `used_by_pnp` / `used_by_shared_attitude`; logs from before the split use
   the shared set for both). By default PnP uses all associated markers and SA
   the 4 nearest the image center (`pnp_max_points`, `shared_attitude_max_points`). A frame counts only with more than `pnp_min_features` (30)
   features, reprojection RMS ≤ 2 px and predicted
   camera-centre std ≤ `pnp_max_position_std_m` (8 mm).
3. Time offset: grid search (2 ms, then 0.5 ms) on the PnP fit, or on the SA fit
   when fewer than `pnp_minimum_frames` PnP frames pass.
4. `B`: robust chordal/mean average over gated frames.
5. `C`, `t_sa`: robust least squares on SA position error over up to 800
   training frames, seeded from PnP camera rotations; `t_sa` in closed form.

Acceptance on the held-out split: corrected RMSE ≤ 10 mm for SA and gated PnP,
PnP rotation ≤ 1.5°, plausible corrections (< 10°, < 10 cm), offset not at its
bound, tile not moved. Outputs in `RUN/result/`: `pose_correction.json`,
`report.md`, `pnp_sa_vicon_error.png` (corrected), `pnp_sa_vicon_error_uncorrected.png`
(as published today), CSVs and `records.json`.

## Localizer

`config/localizer.json` selects `~/.config/fls-localizer/pose_correction.json`
through `pose_correction.file`. A missing file leaves poses uncorrected. The
profile stores the lens and mount it was fitted with. If they differ from the
localizer's effective ones, startup stops with "refit it", because the
corrections would otherwise be wrong. Install refuses the same mismatch before
writing. Logged poses carry the corrected `drone_*` fields, plus
`grid_drone_position_m`/`grid_drone_orientation_quaternion_xyzw` and
`pose_correction_applied`. `camera_*` fields stay in the grid frame used for
tracking. The drone's localizer must be rebuilt from this checkout.

Use OpenCV 4 in the calibration environment (`pip install "opencv-python<5"`):
the localizer is built against OpenCV 4, and OpenCV 5 picks a different PnP
solution on some near-ambiguous 4-marker frames. The report warns otherwise.

Limits: during calibration the controller's position comes from Vicon, not the
localizer, so `C` captures its attitude with Vicon position feedback.

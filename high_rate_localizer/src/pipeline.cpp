#include "fls_localizer/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <stdexcept>

namespace flsloc {

const char *toString(LocalizerState state) {
  switch (state) {
  case LocalizerState::Starting:
    return "starting";
  case LocalizerState::MyGridDecoding:
    return "mygrid_decoding";
  case LocalizerState::InitialPoseReady:
    return "initial_pose_ready";
  case LocalizerState::TakeoffTracking:
    return "takeoff_tracking";
  case LocalizerState::HyperGridAcquire:
    return "hypergrid_acquire";
  case LocalizerState::HyperGridTracking:
    return "hypergrid_tracking";
  case LocalizerState::LandingAcquire:
    return "landing_acquire";
  case LocalizerState::LandingTracking:
    return "landing_tracking";
  case LocalizerState::Lost:
    return "lost";
  case LocalizerState::Fault:
    return "fault";
  }
  return "fault";
}

const char *toString(PoseSource source) {
  switch (source) {
  case PoseSource::None:
    return "none";
  case PoseSource::MyGrid:
    return "mygrid";
  case PoseSource::HyperGrid:
    return "hypergrid";
  }
  return "none";
}

const char *toString(MyGridRequest request) {
  switch (request) {
  case MyGridRequest::Blink:
    return "blink";
  case MyGridRequest::Static:
    return "static";
  case MyGridRequest::Off:
    return "off";
  }
  return "blink";
}

const char *toString(PoseTechnique technique) {
  switch (technique) {
  case PoseTechnique::SharedAttitude:
    return "shared_attitude";
  case PoseTechnique::Pnp:
    return "pnp";
  }
  return "pnp";
}

LocalizationPipeline::LocalizationPipeline(ApplicationConfig config,
                                           GridMap map)
    : config_(std::move(config)), map_(std::move(map)),
      detector_(config_.detector),
      blink_decoder_(map_, config_.detector.intensity_threshold,
                     config_.tracking.projection_gate_px),
      pose_solver_(config_), hypergrid_matcher_(map_, config_),
      publication_selector_(config_.publication) {
  const double fx = config_.calibration.camera_matrix.at<double>(0, 0);
  const double fy = config_.calibration.camera_matrix.at<double>(1, 1);
  const double height =
      2.0 * map_.hypergridSpacing() *
      std::max(fx / config_.camera.width, fy / config_.camera.height) * 1.10;
  hypergrid_acquisition_height_m_ = static_cast<float>(height);
  const auto ticks = static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  session_generation_ = static_cast<std::uint32_t>(ticks) ^
                        static_cast<std::uint32_t>(ticks >> 32);
  if (session_generation_ == 0) {
    session_generation_ = 1;
  }
}

std::vector<MatchedPoint>
LocalizationPipeline::initialMatches(const DecodedRing &ring,
                                     const SignatureMatch &signature,
                                     const std::vector<Blob> &blobs) const {
  std::vector<MatchedPoint> matches;
  matches.reserve(4);
  for (int observed = 0; observed < 4; ++observed) {
    const int map_index = (observed + signature.rotation) % 4;
    const MyGridMarker &marker = signature.tile->markers[map_index];
    MatchedPoint match;
    match.image = ring.image_points[observed];
    match.world = marker.world;
    match.id = marker.id;
    match.tile_i = signature.tile->i;
    match.tile_j = signature.tile->j;
    match.local_i = marker.local_i;
    match.local_j = marker.local_j;
    double nearest = std::numeric_limits<double>::infinity();
    for (std::size_t blob = 0; blob < blobs.size(); ++blob) {
      const double distance = cv::norm(blobs[blob].center - match.image);
      if (distance < nearest) {
        nearest = distance;
        match.blob_index = blob;
      }
    }
    matches.push_back(match);
  }
  return matches;
}

std::vector<MatchedPoint> LocalizationPipeline::matchKnownTile(
    const MyGridTile &tile, const std::vector<Blob> &blobs,
    const cv::Vec3d &camera_position, const cv::Matx33d &world_to_camera,
    double projection_gate_px) const {
  if (blobs.empty()) {
    return {};
  }
  std::vector<cv::Point3f> world;
  world.reserve(4);
  for (const MyGridMarker &marker : tile.markers) {
    world.push_back(marker.world);
  }
  const cv::Vec3d translation = -(world_to_camera * camera_position);
  cv::Vec3d rvec;
  cv::Rodrigues(world_to_camera, rvec);
  std::vector<cv::Point2f> projected;
  cv::projectPoints(world, rvec, translation, config_.calibration.camera_matrix,
                    config_.calibration.distortion, projected);

  std::vector<MatchedPoint> matches;
  std::vector<bool> used(blobs.size(), false);
  for (int marker_index = 0; marker_index < 4; ++marker_index) {
    double best_distance = projection_gate_px;
    int best_blob = -1;
    for (std::size_t blob_index = 0; blob_index < blobs.size(); ++blob_index) {
      if (used[blob_index]) {
        continue;
      }
      const double distance =
          cv::norm(blobs[blob_index].center - projected[marker_index]);
      if (distance < best_distance) {
        best_distance = distance;
        best_blob = static_cast<int>(blob_index);
      }
    }
    if (best_blob < 0) {
      continue;
    }
    used[best_blob] = true;
    const MyGridMarker &marker = tile.markers[marker_index];
    MatchedPoint match;
    match.blob_index = static_cast<std::size_t>(best_blob);
    match.image = blobs[best_blob].center;
    match.world = marker.world;
    match.id = marker.id;
    match.tile_i = tile.i;
    match.tile_j = tile.j;
    match.local_i = marker.local_i;
    match.local_j = marker.local_j;
    match.match_error = static_cast<float>(best_distance);
    matches.push_back(match);
  }
  return matches;
}

bool LocalizationPipeline::acceptable(const PoseSolution &pose) const {
  return pose.valid && pose.reprojection_rms <=
                           config_.tracking.maximum_reprojection_error_px;
}

LocalizationPipeline::TrackingSolution LocalizationPipeline::solveTrackingPoses(
    const std::vector<MatchedPoint> &candidates,
    const cv::Vec4d &drone_quaternion_xyzw) {
  const auto solve = [&](PoseTechnique technique,
                         const std::vector<MatchedPoint> &selected) {
    PoseSolution pose =
        technique == PoseTechnique::SharedAttitude
            ? pose_solver_.solveWithAttitude(selected, drone_quaternion_xyzw)
            : pose_solver_.solveWithPnp(selected);
    pose.accepted = acceptable(pose);
    return pose;
  };
  TrackingSolution solution;
  for (const PoseTechnique technique :
       {PoseTechnique::SharedAttitude, PoseTechnique::Pnp}) {
    std::vector<MatchedPoint> selected =
        pose_solver_.selectMatches(candidates, technique);
    PoseSolution pose = solve(technique, selected);
    // A failed hysteresis-retained set is retried once with the raw
    // center-nearest selection, independently for each technique.
    if (!pose.accepted && config_.tracking.pose_point_hysteresis_px > 0.0) {
      std::vector<MatchedPoint> nearest =
          pose_solver_.selectMatches(candidates, technique, false);
      PoseSolution nearest_pose = solve(technique, nearest);
      if (nearest_pose.accepted) {
        selected = std::move(nearest);
        pose = std::move(nearest_pose);
      }
    }
    solution.poses.forTechnique(technique) = std::move(pose);
    (technique == PoseTechnique::SharedAttitude ? solution.shared_attitude
                                                : solution.pnp) =
        std::move(selected);
  }
  return solution;
}

cv::Vec3d
LocalizationPipeline::predictedCameraPosition(double timestamp) const {
  if (!last_pose_.valid || last_pose_timestamp_ < 0.0) {
    return last_pose_.camera_position_world;
  }
  const double elapsed =
      std::clamp(timestamp - last_pose_timestamp_, 0.0, 0.30);
  return last_pose_.camera_position_world + elapsed * camera_velocity_world_;
}

void LocalizationPipeline::usePoses(FrameResult &result, PoseSource source,
                                    std::vector<MatchedPoint> candidates,
                                    TrackingSolution solution,
                                    PoseTechnique tracking_technique) {
  result.source = source;
  result.poses = std::move(solution.poses);
  result.tracking_pose_technique = tracking_technique;
  result.matched = std::move(candidates);
  result.shared_attitude_matched = std::move(solution.shared_attitude);
  result.pnp_matched = std::move(solution.pnp);
  pose_solver_.rememberSelection(result.shared_attitude_matched,
                                 PoseTechnique::SharedAttitude);
  pose_solver_.rememberSelection(result.pnp_matched, PoseTechnique::Pnp);
  result.status = "success";
  result.message = source == PoseSource::HyperGrid
                       ? "pose solved from static HyperGrid lattice"
                       : "pose solved from MyGrid landing markers";
  for (const auto *used : {&result.shared_attitude_matched, &result.pnp_matched}) {
    for (const MatchedPoint &match : *used) {
      if (match.blob_index < result.blobs.size()) {
        Blob &blob = result.blobs[match.blob_index];
        blob.used_for_pose = true;
        blob.classification = source;
        blob.decoded_id = match.id;
      }
    }
  }
  const PoseSolution &tracking_pose = result.trackingPose();
  if (last_pose_.valid && last_pose_timestamp_ >= 0.0) {
    const double elapsed = result.timestamp - last_pose_timestamp_;
    if (elapsed > 1e-5 && elapsed < 0.5) {
      cv::Vec3d measured_velocity = (tracking_pose.camera_position_world -
                                     last_pose_.camera_position_world) /
                                    elapsed;
      const double speed = cv::norm(measured_velocity);
      if (speed > 1.5) {
        measured_velocity *= 1.5 / speed;
      }
      camera_velocity_world_ =
          0.65 * camera_velocity_world_ + 0.35 * measured_velocity;
    }
  }
  last_pose_ = tracking_pose;
  last_pose_timestamp_ = result.timestamp;
  invalid_frames_ = 0;
}

void LocalizationPipeline::setIdleStatus(FrameResult &result) const {
  result.status =
      result.blobs.empty() ? "no_detections" : "insufficient_geometry";
  result.message = result.blobs.empty()
                       ? "no marker blobs detected"
                       : "detected blobs did not form a valid pose";
}

FrameResult LocalizationPipeline::process(std::uint64_t frame_id,
                                          double timestamp, const cv::Mat &gray,
                                          const ControllerInput &controller) {
  const auto started = std::chrono::steady_clock::now();
  FrameResult result;
  result.frame_id = frame_id;
  result.timestamp = timestamp;
  result.state = state_;
  result.mygrid_request = mygrid_request_;
  result.initial_pose_generation = initial_pose_generation_;
  result.attitude_sequence = controller.attitude_sequence;
  result.attitude_valid = controller.attitude_valid;
  result.attitude_prediction_applied =
      controller.attitude_prediction_applied;
  result.attitude_timestamp = controller.timestamp;
  result.attitude_quaternion_xyzw = controller.quaternion_xyzw;
  result.attitude_ekf_reset_generation = controller.ekf_reset_generation;
  result.attitude_alignment = controller.alignment;
  result.attitude_time_offset_s =
      controller.timestamp > 0.0 ? controller.timestamp - timestamp : 0.0;
  result.hypergrid_acquisition_height_m = hypergrid_acquisition_height_m_;
  cv::Rect processing_crop(0, 0, gray.cols, gray.rows);
  if (config_.processing_crop.enabled) {
    processing_crop = {config_.processing_crop.x, config_.processing_crop.y,
                       config_.processing_crop.width,
                       config_.processing_crop.height};
    if (processing_crop.x < 0 || processing_crop.y < 0 ||
        processing_crop.width <= 0 || processing_crop.height <= 0 ||
        processing_crop.x > gray.cols - processing_crop.width ||
        processing_crop.y > gray.rows - processing_crop.height) {
      throw std::invalid_argument(
          "processing_crop does not fit within the input frame");
    }
  }
  result.blobs = detector_.detect(gray(processing_crop));
  if (processing_crop.x != 0 || processing_crop.y != 0) {
    for (Blob &blob : result.blobs) {
      blob.center.x += static_cast<float>(processing_crop.x);
      blob.center.y += static_cast<float>(processing_crop.y);
      blob.bounds.x += processing_crop.x;
      blob.bounds.y += processing_crop.y;
    }
  }

  if (state_ == LocalizerState::MyGridDecoding) {
    const auto decoded = blink_decoder_.update(timestamp, gray, result.blobs);
    if (decoded) {
      const auto signature = map_.matchSignature(decoded->ids);
      if (signature) {
        auto candidates = initialMatches(*decoded, *signature, result.blobs);
        TrackingSolution solution;
        solution.pnp = pose_solver_.selectMatchesForPnp(candidates);
        PoseEstimates &poses = solution.poses;
        poses.pnp = pose_solver_.solveInitial(
            solution.pnp, config_.tracking.initial_distance_m);
        poses.pnp.accepted = acceptable(poses.pnp);
        if (poses.pnp.accepted) {
          start_tile_ = signature->tile;
          start_tile_recovery_enabled_ = true;
          initial_pose_generation_ = session_generation_;
          state_ = LocalizerState::InitialPoseReady;
          mygrid_request_ = MyGridRequest::Static;
          result.tile_i = start_tile_->i;
          result.tile_j = start_tile_->j;
          usePoses(result, PoseSource::MyGrid, std::move(candidates),
                   std::move(solution), PoseTechnique::Pnp);
        } else {
          result.status = "pnp_failed";
          result.message =
              "decoded MyGrid ring but the configured PnP solver rejected "
              "the pose";
        }
      } else {
        result.status = "signature_not_unique";
        result.message = "decoded ring was not unique in the MyGrid map";
      }
    } else {
      result.status = "decoding";
      result.message = "collecting MyGrid blink signature";
    }
  } else if (state_ == LocalizerState::InitialPoseReady) {
    if (controller.attitude_valid &&
        controller.ekf_reset_generation == initial_pose_generation_) {
      state_ = LocalizerState::TakeoffTracking;
    } else {
      result.poses.pnp = last_pose_;
      result.tracking_pose_technique = PoseTechnique::Pnp;
      result.source = PoseSource::MyGrid;
      result.tile_i = start_tile_ ? start_tile_->i : 0;
      result.tile_j = start_tile_ ? start_tile_->j : 0;
      result.status = "waiting_for_ekf_reset";
      result.message = "initial yaw and position are ready for the controller";
    }
  }

  if (state_ != LocalizerState::MyGridDecoding &&
      state_ != LocalizerState::InitialPoseReady) {
    const bool attitude_fresh = controller.attitude_valid &&
                                (controller.timestamp <= 0.0 ||
                                 std::abs(timestamp - controller.timestamp) <=
                                     config_.tracking.maximum_attitude_age_s);
    if (!attitude_fresh || !last_pose_.valid) {
      ++invalid_frames_;
      result.status = "attitude_unavailable";
      result.message = "shared EKF quaternion is invalid or stale";
    } else {
      const cv::Matx33d world_to_camera =
          pose_solver_.worldToCameraFromDrone(controller.quaternion_xyzw);
      const cv::Vec3d predicted_camera = predictedCameraPosition(timestamp);
      const MyGridTile *landing_tile =
          map_.findTile(controller.landing_tile_i, controller.landing_tile_j);
      if (!landing_tile) {
        landing_tile = map_.findTile(config_.default_landing_tile_i,
                                     config_.default_landing_tile_j);
      }

      if (controller.landing_requested &&
          state_ != LocalizerState::LandingTracking) {
        start_tile_recovery_enabled_ = false;
        state_ = LocalizerState::LandingAcquire;
        mygrid_request_ = MyGridRequest::Static;
      }

      bool pose_used = false;
      if (state_ == LocalizerState::LandingAcquire ||
          state_ == LocalizerState::LandingTracking) {
        if (landing_tile) {
          auto matches = matchKnownTile(
              *landing_tile, result.blobs, predicted_camera, world_to_camera,
              config_.tracking.projection_gate_px * 4.0);
          if (matches.size() >= 4) {
            TrackingSolution solution =
                solveTrackingPoses(matches, controller.quaternion_xyzw);
            if (solution.poses.shared_attitude.accepted) {
              shared_attitude_pose_ready_ = true;
              state_ = LocalizerState::LandingTracking;
              result.tile_i = landing_tile->i;
              result.tile_j = landing_tile->j;
              usePoses(result, PoseSource::MyGrid, std::move(matches),
                       std::move(solution), PoseTechnique::SharedAttitude);
              pose_used = true;
            }
          }
        }
      }

      if (!pose_used) {
        auto hyper_matches = hypergrid_matcher_.match(
            result.blobs, predicted_camera, world_to_camera);
        if (hyper_matches.size() >= 4) {
          TrackingSolution solution =
              solveTrackingPoses(hyper_matches, controller.quaternion_xyzw);
          if (solution.poses.shared_attitude.accepted) {
            shared_attitude_pose_ready_ = true;
            if (state_ == LocalizerState::Lost &&
                !controller.landing_requested) {
              state_ = LocalizerState::HyperGridTracking;
            }
            if (state_ == LocalizerState::TakeoffTracking ||
                state_ == LocalizerState::HyperGridAcquire) {
              ++hypergrid_confirmations_;
              state_ = hypergrid_confirmations_ >=
                               config_.tracking.hypergrid_confirmation_frames
                           ? LocalizerState::HyperGridTracking
                           : LocalizerState::HyperGridAcquire;
            }
            if (state_ == LocalizerState::HyperGridTracking) {
              start_tile_recovery_enabled_ = false;
              mygrid_request_ = MyGridRequest::Off;
            }
            usePoses(result, PoseSource::HyperGrid, std::move(hyper_matches),
                     std::move(solution), PoseTechnique::SharedAttitude);
            pose_used = true;
          }
        }
      }

      const bool tracking_start_tile =
          state_ == LocalizerState::TakeoffTracking;
      const bool recovering_start_tile =
          state_ == LocalizerState::Lost && start_tile_recovery_enabled_ &&
          !controller.landing_requested;
      if (!pose_used && (tracking_start_tile || recovering_start_tile) &&
          start_tile_) {
        // The unconstrained initial PnP pose and the EKF attitude can imply
        // different camera positions even when both explain the same image.
        // Allow one conservative acquisition before enforcing the normal
        // per-frame association gate.
        // Do not extrapolate a stale velocity while reacquiring from Lost.
        // Holding the last accepted position keeps the normal association gate
        // centered on the known ground tile and avoids accepting a neighbour.
        const cv::Vec3d association_camera =
            recovering_start_tile ? last_pose_.camera_position_world
                                  : predicted_camera;
        const double gate = shared_attitude_pose_ready_
                                ? config_.tracking.projection_gate_px
                                : config_.tracking.projection_gate_px * 4.0;
        auto matches = matchKnownTile(*start_tile_, result.blobs,
                                      association_camera, world_to_camera, gate);
        const std::size_t minimum_matches = recovering_start_tile ? 4 : 2;
        if (matches.size() >= minimum_matches) {
          TrackingSolution solution =
              solveTrackingPoses(matches, controller.quaternion_xyzw);
          if (solution.poses.shared_attitude.accepted) {
            shared_attitude_pose_ready_ = true;
            if (recovering_start_tile) {
              state_ = LocalizerState::TakeoffTracking;
              hypergrid_confirmations_ = 0;
            }
            usePoses(result, PoseSource::MyGrid, std::move(matches),
                     std::move(solution), PoseTechnique::SharedAttitude);
            pose_used = true;
          }
        }
      }

      if (!pose_used) {
        ++invalid_frames_;
        setIdleStatus(result);
        if (state_ == LocalizerState::HyperGridAcquire) {
          state_ = LocalizerState::TakeoffTracking;
          hypergrid_confirmations_ = 0;
        }
      }
    }
  }

  if (invalid_frames_ > config_.tracking.lost_after_frames &&
      state_ != LocalizerState::MyGridDecoding &&
      state_ != LocalizerState::InitialPoseReady) {
    state_ = LocalizerState::Lost;
    pose_solver_.resetSelection();
    result.status = "lost";
    result.message = "no geometrically valid pose within the loss window";
  }
  result.state = state_;
  result.mygrid_request = mygrid_request_;
  result.initial_pose_generation = initial_pose_generation_;
  publication_selector_.update(result);
  result.processing_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
  return result;
}

} // namespace flsloc

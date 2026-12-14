#pragma once

#include "fls_localizer/frame_timing.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace flsloc {

enum class LocalizerState : std::uint8_t {
  Starting = 0,
  MyGridDecoding,
  InitialPoseReady,
  TakeoffTracking,
  HyperGridAcquire,
  HyperGridTracking,
  LandingAcquire,
  LandingTracking,
  Lost,
  Fault,
};

enum class PoseSource : std::uint8_t { None = 0, MyGrid, HyperGrid };
enum class MyGridRequest : std::uint8_t { Blink = 0, Static, Off };
enum class PoseTechnique : std::uint8_t { SharedAttitude = 0, Pnp };
// Steady: published = technique pose. Blending: a technique change left an
// offset that is being reduced to zero at a bounded rate.
enum class PublicationPhase : std::uint8_t { Steady = 0, Blending };

const char *toString(LocalizerState state);
const char *toString(PoseSource source);
const char *toString(MyGridRequest request);
const char *toString(PoseTechnique technique);
const char *toString(PublicationPhase phase);

struct Blob {
  cv::Point2f center{};
  cv::Rect bounds{};
  float area = 0.0F;
  float fill_ratio = 0.0F;
  int decoded_id = -1;
  bool used_for_pose = false;
  PoseSource classification = PoseSource::None;
};

struct MatchedPoint {
  std::size_t blob_index = 0;
  cv::Point2f image{};
  cv::Point3f world{};
  int id = -1;
  int grid_x = 0;
  int grid_y = 0;
  int tile_i = 0;
  int tile_j = 0;
  int local_i = -1;
  int local_j = -1;
  float match_error = 0.0F;
};

struct AttitudeAlignment {
  double effective_timestamp = 0.0;
  std::array<double, 2> bracket_timestamps{};
  std::array<std::uint32_t, 2> bracket_sequences{};
  double interpolation_alpha = 0.0;
};

struct ControllerInput {
  bool attitude_valid = false;
  bool attitude_prediction_applied = false;
  bool landing_requested = false;
  std::uint32_t attitude_sequence = 0;
  std::uint32_t ekf_reset_generation = 0;
  double timestamp = 0.0;
  cv::Vec4d quaternion_xyzw{0.0, 0.0, 0.0, 1.0};
  AttitudeAlignment alignment;
  int landing_tile_i = 0;
  int landing_tile_j = 0;
};

struct PoseSolution {
  bool valid = false;
  bool accepted = false;
  std::string solver;
  cv::Vec3d tvec_world_to_camera{};
  cv::Matx33d world_to_camera_rotation = cv::Matx33d::eye();
  cv::Vec3d marker_rpy_camera{};
  cv::Vec3d camera_position_world{};
  cv::Vec3d drone_position_world{};
  cv::Vec3d camera_rpy{};
  cv::Vec3d drone_rpy{};
  cv::Vec4d drone_quaternion_xyzw{0.0, 0.0, 0.0, 1.0};
  double camera_to_plane_distance = 0.0;
  double reprojection_rms = std::numeric_limits<double>::infinity();
  // camera_* stay in the marker-grid frame used for tracking. drone_* are the
  // published/logged values; grid_drone_* keep the raw grid-frame drone pose.
  // drone_position_world = R_k * grid_drone_position + t_k (PositionCorrection).
  bool position_correction_applied = false;
  cv::Vec3d grid_drone_position{};
  cv::Vec4d grid_drone_quaternion_xyzw{0.0, 0.0, 0.0, 1.0};
};

struct PoseEstimates {
  PoseSolution shared_attitude;
  PoseSolution pnp;

  PoseSolution &forTechnique(PoseTechnique technique) {
    return technique == PoseTechnique::SharedAttitude ? shared_attitude : pnp;
  }
  const PoseSolution &forTechnique(PoseTechnique technique) const {
    return technique == PoseTechnique::SharedAttitude ? shared_attitude : pnp;
  }
};

struct GroundTruthEvaluation {
  bool available = false;
  bool pose_evaluated = false;
  std::uint64_t video_frame = 0;
  std::int64_t blender_frame = 0;
  cv::Vec3d position_world_flu{};
  cv::Vec4d quaternion_xyzw{0.0, 0.0, 0.0, 1.0};
  cv::Vec4d simulated_ekf_quaternion_xyzw{0.0, 0.0, 0.0, 1.0};
  cv::Vec3d position_error_xyz{};
  double position_rmse_frame_m = std::numeric_limits<double>::quiet_NaN();
  double position_rmse_cumulative_m = std::numeric_limits<double>::quiet_NaN();
  std::uint64_t evaluated_pose_count = 0;
};

// What is sent to the controller for one frame (PublicationSelector).
struct Publication {
  bool valid = false;
  PoseTechnique technique = PoseTechnique::SharedAttitude;
  PublicationPhase phase = PublicationPhase::Steady;
  // position = poses.forTechnique(technique).drone_position_world + offset.
  cv::Vec3d position{};
  cv::Vec3d offset{};
  cv::Vec4d quaternion_xyzw{0.0, 0.0, 0.0, 1.0};
  double reprojection_rms = std::numeric_limits<double>::infinity();
  bool automatic = false;
  // PnP precision gate for this frame and its consecutive-frame counters.
  bool pnp_qualified = false;
  int pnp_qualified_frames = 0;
  int pnp_disqualified_frames = 0;
  // Smoothed corrected PnP - SA disagreement and its RMS spread.
  cv::Vec3d disagreement{};
  double disagreement_spread_m = 0.0;
  // Set on the frame where the published technique changed.
  bool switched = false;
  const char *reason = "";
};

struct FrameResult {
  std::uint64_t frame_id = 0;
  double timestamp = 0.0;
  std::optional<FrameTiming> camera_timing;
  double processing_ms = 0.0;
  LocalizerState state = LocalizerState::Starting;
  PoseSource source = PoseSource::None;
  MyGridRequest mygrid_request = MyGridRequest::Blink;
  std::uint32_t initial_pose_generation = 0;
  std::uint32_t attitude_sequence = 0;
  bool attitude_valid = false;
  bool attitude_prediction_applied = false;
  double attitude_timestamp = 0.0;
  double attitude_time_offset_s = 0.0;
  cv::Vec4d attitude_quaternion_xyzw{0.0, 0.0, 0.0, 1.0};
  std::uint32_t attitude_ekf_reset_generation = 0;
  AttitudeAlignment attitude_alignment;
  float hypergrid_acquisition_height_m = 0.0F;
  std::string status = "starting";
  std::string message;
  int tile_i = 0;
  int tile_j = 0;
  std::vector<Blob> blobs;
  // Every associated marker; each technique uses its own center-nearest subset.
  std::vector<MatchedPoint> matched;
  std::vector<MatchedPoint> shared_attitude_matched;
  std::vector<MatchedPoint> pnp_matched;
  PoseEstimates poses;
  PoseTechnique tracking_pose_technique = PoseTechnique::Pnp;
  Publication publication;
  GroundTruthEvaluation ground_truth;

  PoseSolution &trackingPose() {
    return poses.forTechnique(tracking_pose_technique);
  }
  const PoseSolution &trackingPose() const {
    return poses.forTechnique(tracking_pose_technique);
  }

  const std::vector<MatchedPoint> &matchedFor(PoseTechnique technique) const {
    return technique == PoseTechnique::SharedAttitude ? shared_attitude_matched
                                                      : pnp_matched;
  }
};

} // namespace flsloc

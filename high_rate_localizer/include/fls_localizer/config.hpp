#pragma once

#include "fls_localizer/types.hpp"

#include <filesystem>
#include <limits>
#include <opencv2/core.hpp>
#include <string>

namespace flsloc {

enum class PnpSolver { Ippe, Sqpnp, Iterative, Epnp, Ap3p };
// Which tracking pose is published to the controller.
enum class PublicationMode { Automatic, SharedAttitude, Pnp };

const char *toString(PnpSolver solver);
const char *toString(PublicationMode mode);

struct CameraConfig {
  int width = 640;
  int height = 400;
  double frame_rate = 120.0;
  int buffer_count = 4;
  std::string pixel_format = "YUV420";
  int exposure_time_us = 3000;
  double analogue_gain = 1.0;
  double brightness = 0.0;
  double contrast = 1.0;
};

struct CalibrationConfig {
  cv::Mat camera_matrix;
  cv::Mat distortion;
};

struct DetectorConfig {
  int intensity_threshold = 160;
  int minimum_area = 8;
  int maximum_area = 6500;
  float minimum_fill_ratio = 0.45F;
  std::size_t maximum_candidates = 64;
};

struct ProcessingCropConfig {
  bool enabled = false;
  int x = 0;
  int y = 0;
  int width = 0;
  int height = 0;
};

// Point limits use kAllPosePoints for "all" (every associated marker).
inline constexpr std::size_t kAllPosePoints =
    std::numeric_limits<std::size_t>::max();
inline constexpr std::size_t kMinSharedAttitudePoints = 2;

struct TrackingConfig {
  PnpSolver pnp_solver = PnpSolver::Sqpnp;
  // Center-nearest correspondences used by each technique.
  std::size_t shared_attitude_max_points = 4;
  std::size_t pnp_max_points = kAllPosePoints;
  double pose_point_hysteresis_px = 10.0;
  double initial_distance_m = 0.045;
  double maximum_reprojection_error_px = 5.0;
  double lattice_tolerance_cells = 0.45;
  double projection_gate_px = 35.0;
  int hypergrid_confirmation_frames = 3;
  int lost_after_frames = 30;
  double maximum_attitude_age_s = 0.012;
  bool attitude_prediction_enabled = false;
  double maximum_attitude_prediction_s = 0.012;
};

// Automatic SA/PnP publication (PublicationSelector). PnP is published after
// pnp_enter_frames consecutive frames in which its own subset has at least
// pnp_enter_markers markers, spans pnp_min_image_span_px, reprojects within
// pnp_max_reprojection_px and agrees with SA within
// max_disagreement_spread_m (RMS spread of the corrected difference). It is
// released after pnp_exit_frames consecutive frames below pnp_exit_markers or
// failing another gate, and immediately when PnP is rejected or its subset
// falls below pnp_release_markers.
struct PublicationConfig {
  PublicationMode mode = PublicationMode::Automatic;
  std::size_t pnp_enter_markers = 16;
  std::size_t pnp_exit_markers = 12;
  std::size_t pnp_release_markers = 8;
  double pnp_min_image_span_px = 100.0;
  double pnp_max_reprojection_px = 0.8;
  int pnp_enter_frames = 12;
  int pnp_exit_frames = 6;
  double max_disagreement_spread_m = 0.015;
  // Rate at which a technique-change offset is removed.
  double blend_rate_xy_mps = 0.02;
  double blend_rate_z_mps = 0.01;
  // Smoothing factor of the disagreement estimate, per frame.
  double disagreement_smoothing = 0.2;
};

struct OutputConfig {
  std::filesystem::path directory = "logs/high_rate_localizer";
  double annotated_video_fps = 30.0;
  std::string annotated_video_name = "video.mp4";
  std::string json_name = "log.json";
};

void applyOutputTag(OutputConfig &output, const std::string &tag);

// One per-drone profile supplies intrinsics and the mounting transform together.
struct DroneCalibration {
  std::filesystem::path file;
  bool applied = false;
  std::string snapshot_json = "{}";
};

// Optional per-technique correction of the published drone position:
//   p_published = s_k * R_k * p_raw + t_k,   k in {shared_attitude, pnp}
// The scale applies only to the published position. SA can independently
// use the EKF body rotation in its projection and raw pose solve.
struct PositionCorrection {
  std::filesystem::path file;
  bool applied = false;
  std::string snapshot_json = "{}";
  cv::Matx33d shared_attitude_ekf_body_rotation = cv::Matx33d::eye();
  double shared_attitude_scale = 1.0;
  cv::Matx33d shared_attitude_rotation = cv::Matx33d::eye();
  cv::Vec3d shared_attitude_translation{0.0, 0.0, 0.0};
  double pnp_scale = 1.0;
  cv::Matx33d pnp_rotation = cv::Matx33d::eye();
  cv::Vec3d pnp_translation{0.0, 0.0, 0.0};
};

struct ApplicationConfig {
  CameraConfig camera;
  CalibrationConfig calibration;
  DetectorConfig detector;
  ProcessingCropConfig processing_crop;
  TrackingConfig tracking;
  OutputConfig output;
  cv::Matx33d camera_to_drone_rotation{0.0, -1.0, 0.0, -1.0, 0.0,
                                       0.0, 0.0,  0.0, -1.0};
  cv::Vec3d camera_position_drone_flu{0.0, 0.0, 0.0};
  DroneCalibration drone_calibration;
  PositionCorrection position_correction;
  std::filesystem::path grid_file;
  std::string shared_memory_name = "/fls_localizer_v3";
  PublicationConfig publication;
  int default_landing_tile_i = 0;
  int default_landing_tile_j = 0;
  double video_test_landing_time_s = 16.0;
};

// An optional drone_calibration.file overrides inline calibration and mount.
// Missing files or omitted paths preserve the inline settings in all callers.
ApplicationConfig loadApplicationConfig(const std::filesystem::path &path);
// Only the publication entries of a configuration file (offline replay).
PublicationConfig loadPublicationConfig(const std::filesystem::path &path);

} // namespace flsloc

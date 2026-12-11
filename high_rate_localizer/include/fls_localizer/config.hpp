#pragma once

#include "fls_localizer/types.hpp"

#include <filesystem>
#include <limits>
#include <opencv2/core.hpp>
#include <string>

namespace flsloc {

enum class PnpSolver { Ippe, Sqpnp, Iterative, Epnp, Ap3p };

const char *toString(PnpSolver solver);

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

// Optional per-technique output corrections fitted against Vicon with the
// configured (designed) mount; see pose_correction/README.md.
//   published PnP:  T_WO = A * T_GO_pnp * B_pnp
//   SA solve:       R_GO = A_R^T * R_W_fc * C ; lever = mount + t_sa ;
//   published SA:   p_W = A * p_GO,  attitude = R_W_fc (unchanged)
// A maps the marker-grid frame G into the published world W.
struct PoseCorrection {
  std::filesystem::path file;
  bool applied = false;
  std::string snapshot_json = "{}";
  cv::Matx33d world_rotation = cv::Matx33d::eye();
  cv::Vec3d world_translation{0.0, 0.0, 0.0};
  cv::Matx33d pnp_body_rotation = cv::Matx33d::eye();
  cv::Vec3d pnp_body_translation{0.0, 0.0, 0.0};
  cv::Matx33d sa_attitude_rotation = cv::Matx33d::eye();
  cv::Vec3d sa_lever_correction{0.0, 0.0, 0.0};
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
  PoseCorrection pose_correction;
  std::filesystem::path grid_file;
  std::string shared_memory_name = "/fls_localizer_v3";
  PoseTechnique shared_memory_pose_technique = PoseTechnique::SharedAttitude;
  int default_landing_tile_i = 0;
  int default_landing_tile_j = 0;
  double video_test_landing_time_s = 16.0;
};

// An optional drone_calibration.file overrides inline calibration and mount.
// Missing files or omitted paths preserve the inline settings in all callers.
ApplicationConfig loadApplicationConfig(const std::filesystem::path &path);

} // namespace flsloc

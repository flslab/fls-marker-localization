#include "fls_localizer/config.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace flsloc {
namespace {

using json = nlohmann::json;

cv::Mat readMatrix(const json &value, int rows, int columns,
                   const char *field) {
  if (!value.is_array() || static_cast<int>(value.size()) != rows) {
    throw std::runtime_error(std::string(field) + " has the wrong shape");
  }
  cv::Mat output(rows, columns, CV_64F);
  for (int row = 0; row < rows; ++row) {
    if (!value[row].is_array() ||
        static_cast<int>(value[row].size()) != columns) {
      throw std::runtime_error(std::string(field) + " has the wrong shape");
    }
    for (int column = 0; column < columns; ++column) {
      output.at<double>(row, column) = value[row][column].get<double>();
    }
  }
  return output;
}

cv::Vec3d readVec3(const json &value, const char *field) {
  if (!value.is_array() || value.size() != 3) {
    throw std::runtime_error(std::string(field) + " must have three values");
  }
  return {value[0].get<double>(), value[1].get<double>(),
          value[2].get<double>()};
}

PoseTechnique readPoseTechnique(const json &root) {
  const std::string value =
      root.value("shared_memory_pose_technique", "shared_attitude");
  if (value == "shared_attitude") {
    return PoseTechnique::SharedAttitude;
  }
  if (value == "pnp") {
    return PoseTechnique::Pnp;
  }
  throw std::runtime_error(
      "shared_memory_pose_technique must be shared_attitude or pnp");
}

// "all" or an integer; any other value is a configuration error.
std::size_t readPointLimit(const json &tracking, const char *field,
                           std::size_t fallback) {
  if (!tracking.contains(field)) {
    return fallback;
  }
  const json &value = tracking.at(field);
  if (value.is_string() && value.get<std::string>() == "all") {
    return kAllPosePoints;
  }
  if (!value.is_number_integer() || value.get<long long>() < 4) {
    throw std::runtime_error(std::string("tracking.") + field +
                             " must be \"all\" or an integer of at least 4");
  }
  return static_cast<std::size_t>(value.get<long long>());
}

PnpSolver readPnpSolver(const json &tracking) {
  const std::string value = tracking.value("pnp_solver", "sqpnp");
  if (value == "ippe") {
    return PnpSolver::Ippe;
  }
  if (value == "sqpnp") {
    return PnpSolver::Sqpnp;
  }
  if (value == "iterative") {
    return PnpSolver::Iterative;
  }
  if (value == "epnp") {
    return PnpSolver::Epnp;
  }
  if (value == "ap3p") {
    return PnpSolver::Ap3p;
  }
  throw std::runtime_error(
      "tracking.pnp_solver must be ippe, sqpnp, iterative, epnp, or ap3p");
}

void readCameraMount(const json &mount, ApplicationConfig &config) {
  const cv::Mat rotation = readMatrix(mount.at("camera_to_drone_rotation"),
                                      3, 3, "camera_to_drone_rotation");
  const cv::Vec3d position =
      readVec3(mount.at("position_drone_flu_m"), "position_drone_flu_m");
  if (!cv::checkRange(rotation) || !std::isfinite(position[0]) ||
      !std::isfinite(position[1]) || !std::isfinite(position[2]) ||
      cv::norm(rotation.t() * rotation - cv::Mat::eye(3, 3, CV_64F)) > 1e-6 ||
      std::abs(cv::determinant(rotation) - 1.0) > 1e-6) {
    throw std::runtime_error("camera_mount requires a finite position and a proper rotation matrix");
  }
  config.camera_to_drone_rotation = rotation;
  config.camera_position_drone_flu = position;
}

void readCalibration(const json &value, ApplicationConfig &config) {
  const cv::Mat matrix = readMatrix(value.at("camera_matrix"), 3, 3, "camera_matrix");
  const std::vector<double> distortion =
      value.at("distortion_coefficients").get<std::vector<double>>();
  if (!cv::checkRange(matrix) || matrix.at<double>(0, 0) <= 0.0 ||
      matrix.at<double>(1, 1) <= 0.0 ||
      std::abs(matrix.at<double>(0, 1)) > 1e-12 ||
      std::abs(matrix.at<double>(1, 0)) > 1e-12 ||
      std::abs(matrix.at<double>(2, 0)) > 1e-12 ||
      std::abs(matrix.at<double>(2, 1)) > 1e-12 ||
      std::abs(matrix.at<double>(2, 2) - 1.0) > 1e-12 ||
      (distortion.size() != 4 && distortion.size() != 5 &&
       distortion.size() != 8 && distortion.size() != 12 && distortion.size() != 14)) {
    throw std::runtime_error("calibration requires a finite zero-skew pinhole matrix and 4, 5, 8, 12 or 14 distortion coefficients");
  }
  for (const double coefficient : distortion) {
    if (!std::isfinite(coefficient)) {
      throw std::runtime_error("distortion coefficients must be finite");
    }
  }
  config.calibration.camera_matrix = matrix;
  config.calibration.distortion = cv::Mat(distortion, true);
}

void applyDroneCalibration(const json &root, const std::filesystem::path &config_path,
                           ApplicationConfig &config) {
  if (!root.contains("drone_calibration") || root.at("drone_calibration").is_null()) {
    return;
  }
  const auto &setting = root.at("drone_calibration");
  auto &profile = config.drone_calibration;
  profile.file = setting.value("file", std::string{});
  if (profile.file.empty()) {
    return;
  }
  const std::string file = profile.file.string();
  if (file.starts_with("~/")) {
    const char *home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
      throw std::runtime_error("HOME is required to resolve drone_calibration.file");
    }
    profile.file = std::filesystem::path(home) / file.substr(2);
  } else if (profile.file.is_relative()) {
    profile.file = config_path.parent_path() / profile.file;
  }
  profile.file = std::filesystem::absolute(profile.file).lexically_normal();
  if (!std::filesystem::exists(profile.file)) return;
  try {
    std::ifstream input(profile.file);
    if (!input) throw std::runtime_error("unable to open file");
    const json content = json::parse(input);
    if (content.contains("image_size")) {
      const auto &size = content.at("image_size");
      if (!size.is_array() || size.size() != 2 || !size[0].is_number_integer() ||
          !size[1].is_number_integer() || size[0].get<int>() != config.camera.width ||
          size[1].get<int>() != config.camera.height) {
        throw std::runtime_error("profile image_size differs from configured camera mode");
      }
    }
    // Validate both sections before committing either one to the live settings.
    ApplicationConfig candidate = config;
    readCalibration(content.at("calibration"), candidate);
    readCameraMount(content.at("camera_mount"), candidate);
    config.calibration = candidate.calibration;
    config.camera_to_drone_rotation = candidate.camera_to_drone_rotation;
    config.camera_position_drone_flu = candidate.camera_position_drone_flu;
    profile.snapshot_json = content.dump();
    profile.applied = true;
  } catch (const std::exception &error) {
    throw std::runtime_error("drone calibration " + profile.file.string() + ": " + error.what());
  }
}

cv::Matx33d readRotation(const json &value, const char *field) {
  const cv::Mat rotation = readMatrix(value, 3, 3, field);
  if (!cv::checkRange(rotation) ||
      cv::norm(rotation.t() * rotation - cv::Mat::eye(3, 3, CV_64F)) > 1e-6 ||
      std::abs(cv::determinant(rotation) - 1.0) > 1e-6) {
    throw std::runtime_error(std::string(field) + " must be a proper rotation matrix");
  }
  cv::Matx33d output;
  rotation.copyTo(output);
  return output;
}

cv::Vec3d readFiniteVec3(const json &value, const char *field) {
  const cv::Vec3d output = readVec3(value, field);
  if (!std::isfinite(output[0]) || !std::isfinite(output[1]) || !std::isfinite(output[2])) {
    throw std::runtime_error(std::string(field) + " must be finite");
  }
  return output;
}

std::filesystem::path resolveProfilePath(std::filesystem::path file,
                                         const std::filesystem::path &config_path,
                                         const char *field) {
  const std::string text = file.string();
  if (text.starts_with("~/")) {
    const char *home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
      throw std::runtime_error(std::string("HOME is required to resolve ") + field);
    }
    file = std::filesystem::path(home) / text.substr(2);
  } else if (file.is_relative()) {
    file = config_path.parent_path() / file;
  }
  return std::filesystem::absolute(file).lexically_normal();
}

// The corrections are only valid for the exact lens and mount they were fitted
// with; a mismatch is a configuration error rather than a silent skip.
void requireSameReference(const json &reference, const ApplicationConfig &config) {
  ApplicationConfig expected = config;
  readCalibration(reference.at("calibration"), expected);
  readCameraMount(reference.at("camera_mount"), expected);
  const double tolerance = 1e-9;
  if (cv::norm(expected.calibration.camera_matrix, config.calibration.camera_matrix, cv::NORM_INF) > tolerance ||
      expected.calibration.distortion.total() != config.calibration.distortion.total() ||
      cv::norm(expected.calibration.distortion, config.calibration.distortion, cv::NORM_INF) > tolerance) {
    throw std::runtime_error("fitted with different intrinsics than the effective calibration; refit it");
  }
  if (cv::norm(cv::Mat(expected.camera_to_drone_rotation), cv::Mat(config.camera_to_drone_rotation), cv::NORM_INF) > tolerance ||
      cv::norm(expected.camera_position_drone_flu - config.camera_position_drone_flu) > tolerance) {
    throw std::runtime_error("fitted with a different camera_mount than the effective mount; refit it");
  }
}

void applyPoseCorrection(const json &root, const std::filesystem::path &config_path,
                         ApplicationConfig &config) {
  if (!root.contains("pose_correction") || root.at("pose_correction").is_null()) {
    return;
  }
  auto &correction = config.pose_correction;
  correction.file = root.at("pose_correction").value("file", std::string{});
  if (correction.file.empty()) {
    return;
  }
  correction.file = resolveProfilePath(correction.file, config_path, "pose_correction.file");
  if (!std::filesystem::exists(correction.file)) return;
  try {
    std::ifstream input(correction.file);
    if (!input) throw std::runtime_error("unable to open file");
    const json content = json::parse(input);
    if (content.value("schema_version", 0) != 1) {
      throw std::runtime_error("unsupported schema_version");
    }
    const auto &size = content.at("image_size");
    if (!size.is_array() || size.size() != 2 || size[0].get<int>() != config.camera.width ||
        size[1].get<int>() != config.camera.height) {
      throw std::runtime_error("image_size differs from configured camera mode");
    }
    requireSameReference(content.at("reference"), config);
    PoseCorrection candidate = correction;
    const auto &world = content.at("world_from_grid");
    candidate.world_rotation = readRotation(world.at("rotation"), "world_from_grid.rotation");
    candidate.world_translation = readFiniteVec3(world.at("translation_m"), "world_from_grid.translation_m");
    const auto &pnp = content.at("pnp");
    candidate.pnp_body_rotation = readRotation(pnp.at("body_rotation"), "pnp.body_rotation");
    candidate.pnp_body_translation = readFiniteVec3(pnp.at("body_translation_m"), "pnp.body_translation_m");
    const auto &shared = content.at("shared_attitude");
    candidate.sa_attitude_rotation = readRotation(shared.at("attitude_body_rotation"), "shared_attitude.attitude_body_rotation");
    candidate.sa_lever_correction = readFiniteVec3(shared.at("lever_arm_correction_m"), "shared_attitude.lever_arm_correction_m");
    candidate.snapshot_json = content.dump();
    candidate.applied = true;
    correction = candidate;
  } catch (const std::exception &error) {
    throw std::runtime_error("pose correction " + correction.file.string() + ": " + error.what());
  }
}

} // namespace

const char *toString(PnpSolver solver) {
  switch (solver) {
  case PnpSolver::Ippe:
    return "ippe";
  case PnpSolver::Sqpnp:
    return "sqpnp";
  case PnpSolver::Iterative:
    return "iterative";
  case PnpSolver::Epnp:
    return "epnp";
  case PnpSolver::Ap3p:
    return "ap3p";
  }
  return "sqpnp";
}

void applyOutputTag(OutputConfig &output, const std::string &tag) {
  if (tag.empty()) {
    return;
  }
  const auto tagged_name = [&tag](const std::string &name) {
    std::filesystem::path path(name);
    path.replace_filename(path.stem().string() + "_" + tag +
                          path.extension().string());
    return path.string();
  };
  output.annotated_video_name = tagged_name(output.annotated_video_name);
  output.json_name = tagged_name(output.json_name);
}

ApplicationConfig loadApplicationConfig(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("unable to open configuration: " + path.string());
  }
  const json root = json::parse(input);
  ApplicationConfig config;

  const auto &camera = root.at("camera");
  config.camera.width = camera.value("width", config.camera.width);
  config.camera.height = camera.value("height", config.camera.height);
  config.camera.frame_rate =
      camera.value("frame_rate", config.camera.frame_rate);
  config.camera.buffer_count =
      camera.value("buffer_count", config.camera.buffer_count);
  config.camera.pixel_format =
      camera.value("pixel_format", config.camera.pixel_format);
  config.camera.exposure_time_us =
      camera.value("exposure_time_us", config.camera.exposure_time_us);
  config.camera.analogue_gain =
      camera.value("analogue_gain", config.camera.analogue_gain);
  config.camera.brightness =
      camera.value("brightness", config.camera.brightness);
  config.camera.contrast = camera.value("contrast", config.camera.contrast);

  readCalibration(root.at("calibration"), config);

  if (root.contains("detector")) {
    const auto &detector = root["detector"];
    config.detector.intensity_threshold = detector.value(
        "intensity_threshold", config.detector.intensity_threshold);
    config.detector.minimum_area =
        detector.value("minimum_area", config.detector.minimum_area);
    config.detector.maximum_area =
        detector.value("maximum_area", config.detector.maximum_area);
    config.detector.minimum_fill_ratio = detector.value(
        "minimum_fill_ratio", config.detector.minimum_fill_ratio);
    config.detector.maximum_candidates = detector.value(
        "maximum_candidates", config.detector.maximum_candidates);
  }

  if (root.contains("processing_crop")) {
    const auto &crop = root["processing_crop"];
    config.processing_crop.enabled =
        crop.value("enabled", config.processing_crop.enabled);
    config.processing_crop.x = crop.value("x", config.processing_crop.x);
    config.processing_crop.y = crop.value("y", config.processing_crop.y);
    config.processing_crop.width =
        crop.value("width", config.processing_crop.width);
    config.processing_crop.height =
        crop.value("height", config.processing_crop.height);
  }

  if (root.contains("tracking")) {
    const auto &tracking = root["tracking"];
    config.tracking.pnp_solver = readPnpSolver(tracking);
    if (tracking.contains("maximum_pose_points")) {
      throw std::runtime_error(
          "tracking.maximum_pose_points was replaced by "
          "tracking.shared_attitude_max_points (default 4) and "
          "tracking.pnp_max_points (default \"all\")");
    }
    config.tracking.shared_attitude_max_points = readPointLimit(
        tracking, "shared_attitude_max_points",
        config.tracking.shared_attitude_max_points);
    config.tracking.pnp_max_points = readPointLimit(
        tracking, "pnp_max_points", config.tracking.pnp_max_points);
    config.tracking.pose_point_hysteresis_px = tracking.value(
        "pose_point_hysteresis_px", config.tracking.pose_point_hysteresis_px);
    config.tracking.initial_distance_m = tracking.value(
        "initial_distance_m", config.tracking.initial_distance_m);
    config.tracking.maximum_reprojection_error_px =
        tracking.value("maximum_reprojection_error_px",
                       config.tracking.maximum_reprojection_error_px);
    config.tracking.lattice_tolerance_cells = tracking.value(
        "lattice_tolerance_cells", config.tracking.lattice_tolerance_cells);
    config.tracking.projection_gate_px = tracking.value(
        "projection_gate_px", config.tracking.projection_gate_px);
    config.tracking.hypergrid_confirmation_frames =
        tracking.value("hypergrid_confirmation_frames",
                       config.tracking.hypergrid_confirmation_frames);
    config.tracking.lost_after_frames =
        tracking.value("lost_after_frames", config.tracking.lost_after_frames);
    config.tracking.maximum_attitude_age_s = tracking.value(
        "maximum_attitude_age_s", config.tracking.maximum_attitude_age_s);
    config.tracking.attitude_prediction_enabled = tracking.value(
        "attitude_prediction_enabled",
        config.tracking.attitude_prediction_enabled);
    config.tracking.maximum_attitude_prediction_s = tracking.value(
        "maximum_attitude_prediction_s",
        config.tracking.maximum_attitude_prediction_s);
  }

  if (root.contains("output")) {
    const auto &output = root["output"];
    config.output.directory =
        output.value("directory", config.output.directory.string());
    config.output.annotated_video_fps =
        output.value("annotated_video_fps", config.output.annotated_video_fps);
    config.output.annotated_video_name = output.value(
        "annotated_video_name", config.output.annotated_video_name);
    config.output.json_name =
        output.value("json_name", config.output.json_name);
  }

  readCameraMount(root.at("camera_mount"), config);
  applyDroneCalibration(root, path, config);
  applyPoseCorrection(root, path, config);

  config.grid_file = root.at("grid_file").get<std::string>();
  if (config.grid_file.is_relative()) {
    config.grid_file = path.parent_path() / config.grid_file;
  }
  config.shared_memory_name =
      root.value("shared_memory_name", config.shared_memory_name);
  config.shared_memory_pose_technique = readPoseTechnique(root);
  if (root.contains("landing_tile")) {
    config.default_landing_tile_i = root["landing_tile"].at(0).get<int>();
    config.default_landing_tile_j = root["landing_tile"].at(1).get<int>();
  }
  config.video_test_landing_time_s =
      root.value("video_test_landing_time_s", config.video_test_landing_time_s);

  if (config.camera.width <= 0 || config.camera.height <= 0 ||
      config.camera.frame_rate <= 0.0 || config.detector.minimum_area <= 0 ||
      config.detector.maximum_area < config.detector.minimum_area ||
      config.detector.maximum_candidates < 4 ||
      config.detector.maximum_candidates > 64 ||
      config.tracking.shared_attitude_max_points < 4 ||
      (config.tracking.shared_attitude_max_points != kAllPosePoints &&
       config.tracking.shared_attitude_max_points >
           config.detector.maximum_candidates) ||
      config.tracking.pnp_max_points < 4 ||
      (config.tracking.pnp_max_points != kAllPosePoints &&
       config.tracking.pnp_max_points > config.detector.maximum_candidates) ||
      !std::isfinite(config.tracking.pose_point_hysteresis_px) ||
      config.tracking.pose_point_hysteresis_px < 0.0 ||
      !std::isfinite(config.tracking.maximum_attitude_prediction_s) ||
      config.tracking.maximum_attitude_prediction_s < 0.0 ||
      (config.tracking.attitude_prediction_enabled &&
       (!std::isfinite(config.tracking.maximum_attitude_age_s) ||
        config.tracking.maximum_attitude_age_s <= 0.0 ||
        config.tracking.maximum_attitude_prediction_s >
            config.tracking.maximum_attitude_age_s))) {
    throw std::runtime_error("configuration contains an invalid bound");
  }
  if (config.processing_crop.enabled &&
      (config.processing_crop.x < 0 || config.processing_crop.y < 0 ||
       config.processing_crop.width <= 0 ||
       config.processing_crop.height <= 0 ||
       config.processing_crop.width > config.camera.width ||
       config.processing_crop.height > config.camera.height ||
       config.processing_crop.x >
           config.camera.width - config.processing_crop.width ||
       config.processing_crop.y >
           config.camera.height - config.processing_crop.height)) {
    throw std::runtime_error(
        "processing_crop must fit within the configured camera image");
  }
  return config;
}

} // namespace flsloc

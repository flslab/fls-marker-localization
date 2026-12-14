#include "fls_localizer/debug_output.hpp"
#include "fls_localizer/publication.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <sstream>
#include <stdexcept>

namespace flsloc {
namespace {

using json = nlohmann::json;

#ifndef FLS_GIT_VERSION
#define FLS_GIT_VERSION "unknown"
#endif

double rounded(double value, double scale = 1'000'000.0) {
  return std::round(value * scale) / scale;
}

json vec3(const cv::Vec3d &value) {
  return {rounded(value[0]), rounded(value[1]), rounded(value[2])};
}
json vec4(const cv::Vec4d &value) {
  return {rounded(value[0]), rounded(value[1]), rounded(value[2]),
          rounded(value[3])};
}

template <typename T> json optionalJson(const std::optional<T> &value) {
  return value ? json(*value) : json(nullptr);
}

json cameraTimingJson(const std::optional<FrameTiming> &value) {
  if (!value) return nullptr;
  const FrameTiming &timing = *value;
  return {{"schema_version", 1},
          {"runtime_timestamp_source", "framebuffer_metadata"},
          {"buffer_timestamp_ns", timing.buffer_timestamp_ns},
          {"sensor_timestamp_ns", optionalJson(timing.sensor_timestamp_ns)},
          {"exposure_time_us", optionalJson(timing.exposure_time_us)},
          {"frame_duration_us", optionalJson(timing.frame_duration_us)},
          {"analogue_gain", optionalJson(timing.analogue_gain)},
          {"buffer_sequence", timing.buffer_sequence},
          {"request_sequence", timing.request_sequence},
          {"buffer_status", timing.buffer_status},
          {"host_completed_monotonic_ns", optionalJson(timing.host_completed_monotonic_ns)},
          {"host_read_started_monotonic_ns", optionalJson(timing.host_read_started_monotonic_ns)},
          {"host_read_finished_monotonic_ns", optionalJson(timing.host_read_finished_monotonic_ns)},
          {"stale_requests_skipped", timing.stale_requests_skipped},
          {"stale_requests_skipped_total", timing.stale_requests_skipped_total},
          {"buffer_sequence_delta", optionalJson(timing.buffer_progress.delta)},
          {"buffer_sequence_wrapped", timing.buffer_progress.wrapped},
          {"buffer_sequence_reset_or_out_of_order", timing.buffer_progress.reset_or_out_of_order},
          {"buffer_sequence_duplicate", timing.buffer_progress.duplicate},
          {"request_sequence_delta", optionalJson(timing.request_progress.delta)},
          {"request_sequence_wrapped", timing.request_progress.wrapped},
          {"request_sequence_reset_or_out_of_order", timing.request_progress.reset_or_out_of_order},
          {"request_sequence_duplicate", timing.request_progress.duplicate},
          {"buffer_timestamp_nonmonotonic", timing.buffer_timestamp_nonmonotonic},
          {"sensor_timestamp_nonmonotonic", timing.sensor_timestamp_nonmonotonic}};
}

std::string webGridType(PoseSource source) {
  return source == PoseSource::MyGrid ? "short_range" : "main";
}

json pointLimitJson(std::size_t limit) {
  return limit == kAllPosePoints ? json("all") : json(limit);
}

bool sameMarker(const MatchedPoint &left, const MatchedPoint &right) {
  return left.blob_index == right.blob_index && left.id == right.id &&
         left.world == right.world;
}

bool usedBy(const MatchedPoint &point, const std::vector<MatchedPoint> &subset) {
  return std::any_of(subset.begin(), subset.end(),
                     [&point](const MatchedPoint &used) { return sameMarker(point, used); });
}

json markerIds(const std::vector<MatchedPoint> &subset) {
  json ids = json::array();
  for (const MatchedPoint &point : subset) {
    ids.push_back(point.id);
  }
  return ids;
}

const cv::Scalar kSharedAttitudeColor(255, 200, 0); // BGR: azure
const cv::Scalar kPnpColor(255, 0, 255);             // BGR: magenta

cv::Scalar techniqueColor(PoseTechnique technique) {
  return technique == PoseTechnique::Pnp ? kPnpColor : kSharedAttitudeColor;
}

// Bottom-left: the technique sent to the drone. Bottom-right: symbol legend.
void drawPublicationBanner(cv::Mat &image, const FrameResult &result,
                           const PublicationConfig &config) {
  const Publication &publication = result.publication;
  std::ostringstream text;
  text << "TX ";
  if (!publication.valid) {
    text << "none";
  } else {
    text << (publication.technique == PoseTechnique::Pnp ? "PnP" : "SA");
    if (std::string(publication.reason) == "bootstrap") {
      text << " bootstrap";
    } else if (!publication.automatic) {
      text << " fixed";
    }
    if (publication.phase == PublicationPhase::Blending) {
      text << std::fixed << std::setprecision(1) << "  blend "
           << 1000.0 * cv::norm(publication.offset) << " mm";
    }
    if (publication.automatic &&
        publication.technique == PoseTechnique::SharedAttitude &&
        publication.pnp_qualified_frames > 0) {
      text << "  pnp " << publication.pnp_qualified_frames << "/"
           << config.pnp_enter_frames;
    }
  }
  const cv::Scalar fill = publication.valid
                              ? techniqueColor(publication.technique)
                              : cv::Scalar(110, 110, 110);
  int baseline = 0;
  const cv::Size size = cv::getTextSize(text.str(), cv::FONT_HERSHEY_SIMPLEX,
                                        0.6, 2, &baseline);
  const cv::Point origin(12, image.rows - 14);
  cv::rectangle(image, origin + cv::Point(-6, -size.height - 7),
                origin + cv::Point(size.width + 6, baseline + 5), fill,
                cv::FILLED);
  cv::putText(image, text.str(), origin, cv::FONT_HERSHEY_SIMPLEX, 0.6,
              cv::Scalar(0, 0, 0), 2, cv::LINE_AA);

  const cv::Point legend(image.cols - 120, image.rows - 18);
  cv::circle(image, legend, 4, kSharedAttitudeColor, cv::FILLED, cv::LINE_AA);
  cv::putText(image, "SA", legend + cv::Point(10, 5), cv::FONT_HERSHEY_SIMPLEX,
              0.45, kSharedAttitudeColor, 1, cv::LINE_AA);
  cv::circle(image, legend + cv::Point(60, 0), 9, kPnpColor, 2, cv::LINE_AA);
  cv::putText(image, "PnP", legend + cv::Point(73, 5),
              cv::FONT_HERSHEY_SIMPLEX, 0.45, kPnpColor, 1, cv::LINE_AA);
}

json poseJson(const PoseSolution &pose, PoseTechnique technique,
              PoseSource source, std::size_t markers_used,
              const json &used_marker_ids) {
  return {{"camera_pose", true},
          {"source", "blob_grid"},
          {"grid_type", webGridType(source)},
          {"pose_technique", toString(technique)},
          {"valid", pose.valid},
          {"accepted", pose.accepted},
          {"marker_position_camera_m", vec3(pose.tvec_world_to_camera)},
          {"marker_orientation_camera_rpy_rad",
           vec3(pose.marker_rpy_camera)},
          {"camera_position_world_flu_m", vec3(pose.camera_position_world)},
          {"camera_orientation_world_flu_rpy_rad", vec3(pose.camera_rpy)},
          {"drone_position_world_flu_m", vec3(pose.drone_position_world)},
          {"drone_orientation_world_flu_rpy_rad", vec3(pose.drone_rpy)},
          {"drone_orientation_world_flu_quaternion_xyzw",
           vec4(pose.drone_quaternion_xyzw)},
          {"camera_to_marker_plane_distance_m",
           rounded(pose.camera_to_plane_distance)},
          {"solver", pose.solver},
          {"markers_used", markers_used},
          {"used_marker_ids", used_marker_ids},
          {"reprojection_rms_px", rounded(pose.reprojection_rms)},
          // drone_* above are published values; camera_* stay in the grid frame.
          {"position_correction_applied", pose.position_correction_applied},
          {"grid_drone_position_m", vec3(pose.grid_drone_position)},
          {"grid_drone_orientation_quaternion_xyzw",
           vec4(pose.grid_drone_quaternion_xyzw)}};
}

} // namespace

DebugOutput::DebugOutput(
    const ApplicationConfig &config, const GridMap &map,
    std::string input_description, std::string trajectory_description,
    std::optional<OrientationErrorConfig> orientation_error)
    : config_(config), map_(map),
      input_description_(std::move(input_description)),
      trajectory_description_(std::move(trajectory_description)),
      orientation_error_(orientation_error) {
  std::filesystem::create_directories(config_.output.directory);
  log_path_ = config_.output.directory / config_.output.json_name;
  temporary_log_path_ = log_path_;
  temporary_log_path_ += ".tmp";
  video_path_ = config_.output.directory / config_.output.annotated_video_name;
  worker_ = std::thread(&DebugOutput::worker, this);
}

DebugOutput::~DebugOutput() {
  try {
    finish();
  } catch (...) {
  }
}

bool DebugOutput::wantsVideoFrame(double timestamp) {
  if (config_.output.annotated_video_fps <= 0.0) {
    return false;
  }
  if (next_video_timestamp_ < 0.0 ||
      timestamp + 1e-9 >= next_video_timestamp_) {
    next_video_timestamp_ =
        timestamp + 1.0 / config_.output.annotated_video_fps;
    return true;
  }
  return false;
}

cv::Mat DebugOutput::annotate(const cv::Mat &image,
                              const FrameResult &result) const {
  cv::Mat annotated;
  if (image.channels() == 1) {
    cv::cvtColor(image, annotated, cv::COLOR_GRAY2BGR);
  } else {
    annotated = image.clone();
  }
  for (const Blob &blob : result.blobs) {
    cv::Scalar color(0, 0, 255);
    if (blob.classification == PoseSource::HyperGrid) {
      color = cv::Scalar(0, 255, 0);
    } else if (blob.classification == PoseSource::MyGrid) {
      color = cv::Scalar(0, 165, 255);
    }
    cv::circle(annotated, blob.center, 8, color, 1, cv::LINE_AA);
  }
  // Technique subsets: SA = filled dot, PnP = outer ring. A marker used by
  // both carries both symbols.
  for (const MatchedPoint &point : result.pnp_matched) {
    cv::circle(annotated, point.image, 12, kPnpColor, 2, cv::LINE_AA);
  }
  for (const MatchedPoint &point : result.shared_attitude_matched) {
    cv::circle(annotated, point.image, 5, kSharedAttitudeColor, cv::FILLED,
               cv::LINE_AA);
  }

  const Publication &publication = result.publication;
  const std::string line =
      std::string(toString(result.state)) + "  " + toString(result.source) +
      "  sa=" + std::to_string(result.shared_attitude_matched.size()) +
      " pnp=" + std::to_string(result.pnp_matched.size()) + "  " +
      std::to_string(result.processing_ms).substr(0, 4) + " ms";
  cv::putText(annotated, line, {12, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.5,
              cv::Scalar(80, 255, 80), 1, cv::LINE_AA);
  if (publication.valid) {
    std::ostringstream pose;
    pose << std::fixed << std::setprecision(3) << "FLU ["
         << publication.position[0] << ", " << publication.position[1] << ", "
         << publication.position[2]
         << "]  rms=" << publication.reprojection_rms;
    cv::putText(annotated, pose.str(), {12, 46}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(80, 255, 80), 1, cv::LINE_AA);
  }
  drawPublicationBanner(annotated, result, config_.publication);
  if (result.ground_truth.available) {
    std::ostringstream rmse;
    rmse << std::fixed << std::setprecision(4) << "position RMSE xyz  frame=";
    if (result.ground_truth.pose_evaluated) {
      rmse << result.ground_truth.position_rmse_frame_m << " m";
    } else {
      rmse << "n/a";
    }
    rmse << "  cumulative=";
    if (std::isfinite(result.ground_truth.position_rmse_cumulative_m)) {
      rmse << result.ground_truth.position_rmse_cumulative_m << " m";
    } else {
      rmse << "n/a";
    }
    cv::putText(annotated, rmse.str(), {12, 68}, cv::FONT_HERSHEY_SIMPLEX, 0.43,
                cv::Scalar(80, 255, 255), 1, cv::LINE_AA);

    std::ostringstream truth;
    truth << std::fixed << std::setprecision(4) << "GT FLU xyz ["
          << result.ground_truth.position_world_flu[0] << ", "
          << result.ground_truth.position_world_flu[1] << ", "
          << result.ground_truth.position_world_flu[2] << "] m";
    cv::putText(annotated, truth.str(), {12, 90}, cv::FONT_HERSHEY_SIMPLEX,
                0.43, cv::Scalar(80, 255, 255), 1, cv::LINE_AA);

    std::ostringstream absolute_error;
    absolute_error << std::fixed << std::setprecision(4) << "abs error xyz ";
    if (result.ground_truth.pose_evaluated) {
      absolute_error << "["
                     << std::abs(result.ground_truth.position_error_xyz[0])
                     << ", "
                     << std::abs(result.ground_truth.position_error_xyz[1])
                     << ", "
                     << std::abs(result.ground_truth.position_error_xyz[2])
                     << "] m";
    } else {
      absolute_error << "[n/a]";
    }
    cv::putText(annotated, absolute_error.str(), {12, 112},
                cv::FONT_HERSHEY_SIMPLEX, 0.43, cv::Scalar(80, 180, 255), 1,
                cv::LINE_AA);
  }
  return annotated;
}

void DebugOutput::submit(FrameResult result, cv::Mat annotated) {
  std::unique_lock lock(mutex_);
  if (queue_.size() >= 192) {
    annotated.release();
  }
  space_.wait(lock, [&] { return queue_.size() < 256 || stopping_; });
  if (stopping_) {
    return;
  }
  queue_.push_back({std::move(result), std::move(annotated)});
  ready_.notify_one();
}

void DebugOutput::finish() {
  {
    std::lock_guard lock(mutex_);
    if (finished_) {
      return;
    }
    finished_ = true;
    stopping_ = true;
  }
  ready_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  if (!worker_error_.empty()) {
    throw std::runtime_error(worker_error_);
  }
}

json DebugOutput::metadata() const {
  json camera_matrix = json::array();
  for (int row = 0; row < 3; ++row) {
    camera_matrix.push_back({config_.calibration.camera_matrix.at<double>(row, 0),
                             config_.calibration.camera_matrix.at<double>(row, 1),
                             config_.calibration.camera_matrix.at<double>(row, 2)});
  }
  json distortion = json::array();
  for (std::size_t index = 0; index < config_.calibration.distortion.total(); ++index) {
    distortion.push_back(config_.calibration.distortion.at<double>(static_cast<int>(index)));
  }
  json short_range_tiles = json::array();
  for (const MyGridTile &tile : map_.tiles()) {
    json markers = json::array();
    for (const MyGridMarker &marker : tile.markers) {
      markers.push_back({{"id", marker.id},
                         {"local_i", marker.local_i},
                         {"local_j", marker.local_j},
                         {"global_x", marker.world.x},
                         {"global_y", marker.world.y},
                         {"global_z", marker.world.z}});
    }
    short_range_tiles.push_back(
        {{"i", tile.i}, {"j", tile.j}, {"markers", markers}});
  }
  json args = {{"frame_rate", config_.camera.frame_rate},
               {"cam_width", config_.camera.width},
               {"cam_height", config_.camera.height},
               {"save_video", true},
               {"video_fps", config_.output.annotated_video_fps},
               {"grid_map_file", map_.path().string()},
               {"video_input_path", input_description_}};
  if (!trajectory_description_.empty()) {
    args["trajectory_input_path"] = trajectory_description_;
  }
  if (orientation_error_) {
    constexpr double radians_to_degrees = 180.0 / 3.14159265358979323846;
    args["orientation_bias_rpy_deg"] =
        vec3(orientation_error_->bias_rpy_rad * radians_to_degrees);
    args["orientation_noise_stddev_rpy_deg"] =
        vec3(orientation_error_->noise_stddev_rpy_rad * radians_to_degrees);
    args["orientation_noise_seed"] = orientation_error_->seed;
  }
  return {
      {"camera_timing_schema",
       {{"version", 1},
        {"runtime_timestamp", "frames.time remains framebuffer timestamp converted to seconds"},
        {"buffer_timestamp_clock", "system clock since unspecified epoch; not assumed CLOCK_MONOTONIC or CLOCK_BOOTTIME"},
        {"buffer_timestamp_phase", "unspecified_by_libcamera_FrameMetadata"},
        {"sensor_timestamp_clock", "CLOCK_BOOTTIME"},
        {"sensor_timestamp_phase", "first_row_exposure_start"},
        {"host_timestamp_clock", "CLOCK_MONOTONIC"},
        {"sequence_comparison", "previous successfully read camera frame; first delta is null"},
        {"missing_controls", "null; no substitution from configured settings"},
        {"midpoint_correction_applied", false}}},
      {"args", std::move(args)},
      {"config",
       {{"git_ver", FLS_GIT_VERSION},
        {"calibration", {{"camera_matrix", std::move(camera_matrix)},
                          {"distortion_coefficients", std::move(distortion)}}},
        {"initial_distance", config_.tracking.initial_distance_m},
        {"aruco_mode", false},
        {"blob_grid_localization_enabled", true},
        {"processing_crop",
         {{"enabled", config_.processing_crop.enabled},
          {"x", config_.processing_crop.x},
          {"y", config_.processing_crop.y},
          {"width", config_.processing_crop.width},
          {"height", config_.processing_crop.height}}},
        {"coordinate_frame", "world_FLU"},
        {"camera_mount",
         {{"position_drone_flu_m",
           {config_.camera_position_drone_flu[0],
            config_.camera_position_drone_flu[1],
            config_.camera_position_drone_flu[2]}},
          {"camera_to_drone_rotation",
           {{config_.camera_to_drone_rotation(0, 0), config_.camera_to_drone_rotation(0, 1), config_.camera_to_drone_rotation(0, 2)},
            {config_.camera_to_drone_rotation(1, 0), config_.camera_to_drone_rotation(1, 1), config_.camera_to_drone_rotation(1, 2)},
            {config_.camera_to_drone_rotation(2, 0), config_.camera_to_drone_rotation(2, 1), config_.camera_to_drone_rotation(2, 2)}}}}},
        {"drone_calibration",
         {{"applied", config_.drone_calibration.applied},
          {"file", config_.drone_calibration.file.string()},
          {"snapshot", config_.drone_calibration.applied
                           ? json::parse(config_.drone_calibration.snapshot_json)
                           : json(nullptr)}}},
        {"position_correction",
         {{"applied", config_.position_correction.applied},
          {"file", config_.position_correction.file.string()},
          {"snapshot", config_.position_correction.applied
                           ? json::parse(config_.position_correction.snapshot_json)
                           : json(nullptr)}}},
        {"marker_grid",
         {{"map_file", map_.path().string()},
          {"rows", 0},
          {"cols", 0},
          {"infinite", true},
          {"cell_spacing", map_.hypergridSpacing()},
          {"grid_origin", {map_.origin().x, map_.origin().y, map_.origin().z}},
          {"pose_techniques", {"shared_attitude", "pnp"}},
          {"camera_offset_drone",
           {config_.camera_position_drone_flu[0],
            config_.camera_position_drone_flu[1],
            config_.camera_position_drone_flu[2]}},
          {"shared_memory_position", "drone_position_world_FLU"},
          {"shared_memory_pose_technique", toString(config_.publication.mode)},
          {"pose_technique_selection",
           {{"pnp_enter_markers", config_.publication.pnp_enter_markers},
            {"pnp_exit_markers", config_.publication.pnp_exit_markers},
            {"pnp_release_markers", config_.publication.pnp_release_markers},
            {"pnp_min_image_span_px",
             config_.publication.pnp_min_image_span_px},
            {"pnp_max_reprojection_px",
             config_.publication.pnp_max_reprojection_px},
            {"pnp_enter_frames", config_.publication.pnp_enter_frames},
            {"pnp_exit_frames", config_.publication.pnp_exit_frames},
            {"max_disagreement_spread_m",
             config_.publication.max_disagreement_spread_m},
            {"blend_rate_xy_mps", config_.publication.blend_rate_xy_mps},
            {"blend_rate_z_mps", config_.publication.blend_rate_z_mps},
            {"disagreement_smoothing",
             config_.publication.disagreement_smoothing}}},
          {"pnp_solver", toString(config_.tracking.pnp_solver)},
          {"shared_attitude_max_points",
           pointLimitJson(config_.tracking.shared_attitude_max_points)},
          {"pnp_max_points", pointLimitJson(config_.tracking.pnp_max_points)},
          {"pose_point_hysteresis_px",
           config_.tracking.pose_point_hysteresis_px},
          {"attitude_prediction_enabled",
           config_.tracking.attitude_prediction_enabled},
          {"maximum_attitude_prediction_s",
           config_.tracking.maximum_attitude_prediction_s},
          {"maximum_attitude_age_s", config_.tracking.maximum_attitude_age_s},
          {"hypergrid_acquisition_height_m",
           2.0 * map_.hypergridSpacing() *
               std::max(config_.calibration.camera_matrix.at<double>(0, 0) /
                            config_.camera.width,
                        config_.calibration.camera_matrix.at<double>(1, 1) /
                            config_.camera.height) *
               1.10},
          {"short_range", {{"tiles", short_range_tiles}}}}}}}};
}

json DebugOutput::frameJson(const FrameResult &result) const {
  json blobs = json::array();
  for (const Blob &blob : result.blobs) {
    blobs.push_back({{"x", rounded(blob.center.x, 1000.0)},
                     {"y", rounded(blob.center.y, 1000.0)},
                     {"id", blob.decoded_id}});
  }
  json matched = json::array();
  for (const MatchedPoint &point : result.matched) {
    json marker = {{"id", point.id},
                   {"image_x", rounded(point.image.x, 1000.0)},
                   {"image_y", rounded(point.image.y, 1000.0)},
                   {"grid_type", webGridType(result.source)},
                   {"map_row", point.grid_x},
                   {"map_col", point.grid_y},
                   {"global_position",
                    {rounded(point.world.x), rounded(point.world.y),
                     rounded(point.world.z)}}};
    if (result.source == PoseSource::MyGrid) {
      marker["tile_i"] = point.tile_i;
      marker["tile_j"] = point.tile_j;
      marker["local_i"] = point.local_i;
      marker["local_j"] = point.local_j;
    }
    marker["used_by_shared_attitude"] = usedBy(point, result.shared_attitude_matched);
    marker["used_by_pnp"] = usedBy(point, result.pnp_matched);
    matched.push_back(std::move(marker));
  }

  const PoseSolution &tracking_pose = result.trackingPose();
  const Publication &publication = result.publication;
  json frame = {{"time", rounded(result.timestamp)},
                {"frame_id", result.frame_id},
                {"camera_timing", cameraTimingJson(result.camera_timing)},
                {"blobs", blobs},
                {"poses", json::array()},
                {"blob_grid_localization",
                 {{"status", result.status},
                  {"state", toString(result.state)},
                  {"grid_type", webGridType(result.source)},
                  {"pose_valid", tracking_pose.accepted},
                  {"tracking_pose_technique",
                   toString(result.tracking_pose_technique)},
                  {"shared_memory_pose_technique",
                   toString(publication.technique)},
                  {"shared_memory_pose_accepted", publication.valid},
                  {"publication",
                   {{"valid", publication.valid},
                    {"technique", toString(publication.technique)},
                    {"automatic", publication.automatic},
                    {"phase", toString(publication.phase)},
                    {"switched", publication.switched},
                    {"reason", publication.reason},
                    {"position_world_flu_m", vec3(publication.position)},
                    {"offset_m", vec3(publication.offset)},
                    {"pnp_qualified", publication.pnp_qualified},
                    {"pnp_qualified_frames", publication.pnp_qualified_frames},
                    {"pnp_disqualified_frames",
                     publication.pnp_disqualified_frames},
                    {"pnp_image_span_px",
                     rounded(imageSpan(result.pnp_matched), 1000.0)},
                    {"pnp_minus_sa_m", vec3(publication.disagreement)},
                    {"pnp_minus_sa_spread_m",
                     rounded(publication.disagreement_spread_m)}}},
                  {"pose_accepted_by_technique",
                   {{"shared_attitude", result.poses.shared_attitude.accepted},
                    {"pnp", result.poses.pnp.accepted}}},
                  {"accepted_marker_count", result.matched.size()},
                  {"shared_attitude_marker_count", result.shared_attitude_matched.size()},
                  {"pnp_marker_count", result.pnp_matched.size()},
                  {"required_marker_count", 4},
                  {"candidate_count", result.blobs.size()},
                  {"matched_markers", matched},
                  {"mygrid_request", toString(result.mygrid_request)},
                  {"shared_attitude",
                   {{"valid", result.attitude_valid},
                    {"prediction_applied",
                     result.attitude_prediction_applied},
                    {"sequence", result.attitude_sequence},
                    {"timestamp", rounded(result.attitude_timestamp)},
                    {"quaternion_xyzw", result.attitude_valid
                         ? json::array({result.attitude_quaternion_xyzw[0], result.attitude_quaternion_xyzw[1],
                                        result.attitude_quaternion_xyzw[2], result.attitude_quaternion_xyzw[3]})
                         : json(nullptr)},
                    {"ekf_reset_generation", result.attitude_ekf_reset_generation},
                    {"effective_timestamp", result.attitude_alignment.effective_timestamp},
                    {"bracket_timestamps", result.attitude_alignment.bracket_timestamps},
                    {"bracket_sequences", result.attitude_alignment.bracket_sequences},
                    {"interpolation_alpha", result.attitude_alignment.interpolation_alpha},
                    {"attitude_minus_camera_s",
                     rounded(result.attitude_time_offset_s)}}},
                  {"processing_ms", rounded(result.processing_ms, 1000.0)}}}};
  if (result.source == PoseSource::MyGrid) {
    frame["blob_grid_localization"]["tile"] = {{"i", result.tile_i},
                                               {"j", result.tile_j}};
  }
  if (tracking_pose.valid) {
    frame["blob_grid_localization"]["reprojection_rms_px"] =
        rounded(tracking_pose.reprojection_rms);
    frame["blob_grid_localization"]["camera_to_marker_plane_distance_m"] =
        rounded(tracking_pose.camera_to_plane_distance);
  }
  for (const PoseTechnique technique : {PoseTechnique::SharedAttitude,
                                        PoseTechnique::Pnp}) {
    const PoseSolution &pose = result.poses.forTechnique(technique);
    if (pose.valid) {
      const auto &used = result.matchedFor(technique);
      frame["poses"].push_back(poseJson(pose, technique, result.source,
                                        used.size(), markerIds(used)));
    }
  }
  if (result.ground_truth.available) {
    json truth = {
        {"video_frame", result.ground_truth.video_frame},
        {"blender_frame", result.ground_truth.blender_frame},
        {"position", vec3(result.ground_truth.position_world_flu)},
        {"quaternion_xyzw", vec4(result.ground_truth.quaternion_xyzw)},
        {"simulated_ekf_quaternion_xyzw",
         vec4(result.ground_truth.simulated_ekf_quaternion_xyzw)},
        {"pose_evaluated", result.ground_truth.pose_evaluated},
        {"evaluated_pose_count", result.ground_truth.evaluated_pose_count}};
    if (result.ground_truth.pose_evaluated) {
      truth["position_error_xyz"] =
          vec3(result.ground_truth.position_error_xyz);
      truth["position_rmse_frame_m"] =
          rounded(result.ground_truth.position_rmse_frame_m);
    } else {
      truth["position_error_xyz"] = nullptr;
      truth["position_rmse_frame_m"] = nullptr;
    }
    if (std::isfinite(result.ground_truth.position_rmse_cumulative_m)) {
      truth["position_rmse_cumulative_m"] =
          rounded(result.ground_truth.position_rmse_cumulative_m);
    } else {
      truth["position_rmse_cumulative_m"] = nullptr;
    }
    frame["ground_truth"] = std::move(truth);
  }
  return frame;
}

void DebugOutput::worker() {
  try {
    std::ofstream log(temporary_log_path_);
    if (!log) {
      throw std::runtime_error("unable to open " +
                               temporary_log_path_.string());
    }
    const json root = metadata();
    log << "{\n  \"args\": " << root["args"].dump()
        << ",\n  \"config\": " << root["config"].dump()
        << ",\n  \"camera_timing_schema\": " << root["camera_timing_schema"].dump()
        << ",\n  \"frames\": [\n";
    bool first = true;
    cv::VideoWriter video;
    while (true) {
      Item item;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty() && stopping_) {
          break;
        }
        item = std::move(queue_.front());
        queue_.pop_front();
        space_.notify_one();
      }
      if (!first) {
        log << ",\n";
      }
      first = false;
      log << frameJson(item.result).dump();
      if (!item.annotated.empty()) {
        if (!video.isOpened()) {
          const int avc1 = cv::VideoWriter::fourcc('a', 'v', 'c', '1');
          video.open(video_path_.string(), avc1,
                     config_.output.annotated_video_fps, item.annotated.size(),
                     true);
          if (!video.isOpened()) {
            const int mp4v = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
            video.open(video_path_.string(), mp4v,
                       config_.output.annotated_video_fps,
                       item.annotated.size(), true);
          }
          if (!video.isOpened()) {
            throw std::runtime_error("unable to open annotated video " +
                                     video_path_.string());
          }
        }
        if (video.isOpened()) {
          video.write(item.annotated);
        }
      }
    }
    log << "\n  ]\n}\n";
    log.close();
    video.release();
    std::filesystem::rename(temporary_log_path_, log_path_);
  } catch (const std::exception &error) {
    {
      std::lock_guard lock(mutex_);
      worker_error_ = error.what();
      stopping_ = true;
    }
    space_.notify_all();
    ready_.notify_all();
  }
}

} // namespace flsloc

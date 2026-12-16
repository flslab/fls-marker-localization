#include "fls_localizer/blink_decoder.hpp"
#include "fls_localizer/config.hpp"
#include "fls_localizer/debug_output.hpp"
#include "fls_localizer/grid_map.hpp"
#include "fls_localizer/hypergrid.hpp"
#include "fls_localizer/pipeline.hpp"
#include "fls_localizer/pose_solver.hpp"
#include "fls_localizer/publication.hpp"
#include "fls_localizer/shared_memory.hpp"
#include "fls_localizer/trajectory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

flsloc::ApplicationConfig testConfig() {
  flsloc::ApplicationConfig config;
  config.calibration.camera_matrix = (cv::Mat_<double>(3, 3) << 478.0, 0.0,
                                      320.0, 0.0, 478.0, 200.0, 0.0, 0.0, 1.0);
  config.calibration.distortion = cv::Mat::zeros(5, 1, CV_64F);
  config.tracking.shared_attitude_max_points = 16;
  config.tracking.pnp_max_points = 16;
  config.tracking.lattice_tolerance_cells = 0.45;
  return config;
}

void testGrid(const flsloc::GridMap &map) {
  require(std::abs(map.hypergridSpacing() - 0.155) < 1e-9,
          "HyperGrid spacing was not loaded");
  const auto match = map.matchSignature({5, 0, 0, 0});
  require(match.has_value(), "cyclic MyGrid ring did not match");
  require(match->tile->i == 0 && match->tile->j == 0,
          "MyGrid ring matched the wrong tile");
  const cv::Point3f point = map.hypergridPoint(0, 0);
  require(std::abs(point.x - 0.0775F) < 1e-6F &&
              std::abs(point.y - 0.0775F) < 1e-6F,
          "HyperGrid coordinate convention changed");
}

void testBlink(const flsloc::GridMap &map) {
  flsloc::BlinkDecoder decoder(map, 160, 35.0);
  const std::array<cv::Point2f, 4> centers{
      cv::Point2f(200, 100), cv::Point2f(440, 100), cv::Point2f(440, 340),
      cv::Point2f(200, 340)};
  const std::array<int, 4> ids{0, 0, 0, 5};
  const int packet_bits =
      map.payloadBits() + static_cast<int>(map.delimiterPattern().size());
  std::optional<flsloc::DecodedRing> decoded;
  for (int frame = 0; frame < 120; ++frame) {
    const double time = frame / 120.0;
    const int bit =
        static_cast<int>(time / map.bitDurationSeconds()) % packet_bits;
    cv::Mat gray = cv::Mat::zeros(400, 640, CV_8UC1);
    std::vector<flsloc::Blob> blobs;
    for (int slot = 0; slot < 4; ++slot) {
      bool on = false;
      if (bit < map.payloadBits()) {
        on = ((ids[slot] >> (map.payloadBits() - bit - 1)) & 1) != 0;
      } else {
        on = map.delimiterPattern()[bit - map.payloadBits()] == '1';
      }
      if (on) {
        cv::circle(gray, centers[slot], 8, cv::Scalar(255), -1);
        flsloc::Blob blob;
        blob.center = centers[slot];
        blob.area = 200;
        blob.bounds = {static_cast<int>(centers[slot].x - 8),
                       static_cast<int>(centers[slot].y - 8), 17, 17};
        blob.fill_ratio = 0.7F;
        blobs.push_back(blob);
      }
    }
    const auto current = decoder.update(time, gray, blobs);
    if (current) {
      decoded = current;
    }
  }
  require(decoded.has_value(), "blink decoder did not find a packet");
  require(decoded->ids == ids, "blink decoder returned the wrong IDs");
}

void testPose(const flsloc::GridMap &map) {
  flsloc::ApplicationConfig config = testConfig();
  flsloc::PoseSolver solver(config);
  const flsloc::MyGridTile *tile = map.findTile(0, 0);
  require(tile != nullptr, "test tile missing");
  const cv::Vec3d expected_camera(0.0, 0.0, 0.20);
  const cv::Matx33d rotation =
      solver.worldToCameraFromDrone({0.0, 0.0, 0.0, 1.0});
  const cv::Vec3d translation = -(rotation * expected_camera);
  cv::Vec3d rvec;
  cv::Rodrigues(rotation, rvec);
  std::vector<cv::Point3f> world;
  for (const flsloc::MyGridMarker &marker : tile->markers) {
    world.push_back(marker.world);
  }
  std::vector<cv::Point2f> image;
  cv::projectPoints(world, rvec, translation, config.calibration.camera_matrix,
                    config.calibration.distortion, image);
  std::vector<flsloc::MatchedPoint> matches;
  for (int index = 0; index < 4; ++index) {
    flsloc::MatchedPoint match;
    match.image = image[index];
    match.world = world[index];
    matches.push_back(match);
  }
  const flsloc::PoseSolution pose =
      solver.solveWithAttitude(matches, {0.0, 0.0, 0.0, 1.0});
  require(pose.valid, "PnP/shared-attitude pose failed");
  require(cv::norm(pose.camera_position_world - expected_camera) < 1e-6,
          "FLU position transform is incorrect");
  const flsloc::PoseSolution pnp_pose = solver.solveWithPnp(matches);
  require(pnp_pose.valid, "PnP-only pose failed");
  require(cv::norm(pnp_pose.camera_position_world - expected_camera) < 1e-6,
          "PnP-only camera position is incorrect");
  require(cv::norm(pnp_pose.drone_position_world - expected_camera) < 1e-6,
          "PnP-only drone position is incorrect");
  require(cv::norm(pnp_pose.marker_rpy_camera -
                   flsloc::rpyFromRotation(rotation)) < 1e-6,
          "marker orientation in the camera frame is incorrect");
}

void testPnpRefinement() {
  flsloc::ApplicationConfig config = testConfig();
  config.calibration.camera_matrix =
      (cv::Mat_<double>(3, 3) << 478.11017984, 0.0, 322.59805209, 0.0,
       478.29786406, 195.78709198, 0.0, 0.0, 1.0);
  config.calibration.distortion =
      (cv::Mat_<double>(5, 1) << 0.159361045, 0.00175631861, -0.000966795628,
       0.001165244, -1.18066737);
  flsloc::PoseSolver solver(config);

  // A decoded marker observation from the 16:09 experiment. Raw IPPE has a
  // 6.76 px RMS for these points, despite being a good PnP observation.
  const std::array<cv::Point3f, 4> world{
      cv::Point3f(0.012F, 0.012F, 0.0F), cv::Point3f(0.012F, -0.012F, 0.0F),
      cv::Point3f(-0.012F, -0.012F, 0.0F), cv::Point3f(-0.012F, 0.012F, 0.0F)};
  const std::array<cv::Point2f, 4> image{
      cv::Point2f(209.673F, 45.615F), cv::Point2f(477.814F, 42.020F),
      cv::Point2f(476.259F, 319.967F), cv::Point2f(206.002F, 315.155F)};
  std::vector<flsloc::MatchedPoint> matches;
  for (std::size_t index = 0; index < world.size(); ++index) {
    flsloc::MatchedPoint match;
    match.world = world[index];
    match.image = image[index];
    matches.push_back(match);
  }

  const flsloc::PoseSolution pose = solver.solveWithPnp(matches, 0.045);
  require(pose.valid, "refined PnP pose failed");
  require(pose.solver == "sqpnp_refined_lm",
          "PnP pose did not use configured SQPnP");
  require(pose.reprojection_rms < 2.1,
          "refined PnP pose still exceeds the expected reprojection error");
}

void testBootstrapPnpWithMapOffset() {
  flsloc::ApplicationConfig config = testConfig();
  config.tracking.pnp_solver = flsloc::PnpSolver::Ippe;
  config.calibration.camera_matrix = (cv::Mat_<double>(3, 3) <<
      479.86756806084406, 0, 327.1241219749431,
      0, 479.65961561474376, 200.96492607463068, 0, 0, 1);
  config.calibration.distortion = (cv::Mat_<double>(5, 1) <<
      0.2153449847084352, -0.546028649434045, 0.0019451425270748423,
      -0.0008423325303544982, 0.4550648302784932);
  // First decoded ring reconstructed from lb8's 2026-12-14 11:06:25 run.
  const std::array<cv::Point3f, 4> world{{
      {-0.453F, -0.453F, 0}, {-0.453F, -0.477F, 0},
      {-0.477F, -0.477F, 0}, {-0.477F, -0.453F, 0}}};
  const std::array<cv::Point2f, 4> image{{
      {159.127F, 36.2222F}, {474.177F, 36.6936F},
      {476.683F, 350.183F}, {160.828F, 350.828F}}};
  std::vector<flsloc::MatchedPoint> matches;
  for (std::size_t index = 0; index < world.size(); ++index) {
    flsloc::MatchedPoint match;
    match.world = world[index];
    match.image = image[index];
    matches.push_back(match);
  }

  flsloc::PoseSolver solver(config);
  const auto global = solver.solveInitial(matches, 0.045);
  require(global.valid && global.reprojection_rms <= 5.0,
          "off-origin IPPE bootstrap failed the original reprojection gate");

  const cv::Vec3d offset(0.465, 0.465, 0);
  for (auto &match : matches) {
    match.world.x += static_cast<float>(offset[0]);
    match.world.y += static_cast<float>(offset[1]);
  }
  const auto shifted = solver.solveInitial(matches, 0.045);
  require(shifted.valid && shifted.reprojection_rms <= 5.0 &&
              cv::norm(shifted.camera_position_world -
                       global.camera_position_world - offset) < 1e-4,
          "IPPE pose did not follow the map origin translation");
}

void testPnpSolverChoices() {
  flsloc::ApplicationConfig config = testConfig();
  const std::array<cv::Point3f, 4> world{
      cv::Point3f(-0.04F, -0.03F, 0.0F), cv::Point3f(0.04F, -0.03F, 0.0F),
      cv::Point3f(0.04F, 0.03F, 0.0F), cv::Point3f(-0.04F, 0.03F, 0.0F)};
  const double roll = 0.08;
  const flsloc::PoseSolver projector(config);
  const cv::Matx33d rotation = projector.worldToCameraFromDrone(
      {std::sin(roll * 0.5), 0.0, 0.0, std::cos(roll * 0.5)});
  const cv::Vec3d expected_camera(0.01, -0.015, 0.30);
  const cv::Vec3d translation = -(rotation * expected_camera);
  cv::Vec3d rvec;
  cv::Rodrigues(rotation, rvec);
  std::vector<cv::Point2f> image;
  cv::projectPoints(world, rvec, translation, config.calibration.camera_matrix,
                    config.calibration.distortion, image);
  std::vector<flsloc::MatchedPoint> matches;
  for (std::size_t index = 0; index < world.size(); ++index) {
    flsloc::MatchedPoint match;
    match.world = world[index];
    match.image = image[index];
    matches.push_back(match);
  }

  for (const flsloc::PnpSolver method :
       {flsloc::PnpSolver::Ippe, flsloc::PnpSolver::Sqpnp,
        flsloc::PnpSolver::Iterative, flsloc::PnpSolver::Epnp,
        flsloc::PnpSolver::Ap3p}) {
    config.tracking.pnp_solver = method;
    const flsloc::PoseSolver solver(config);
    const flsloc::PoseSolution pose = solver.solveWithPnp(matches, 0.30);
    require(pose.valid, "a configured PnP solver failed");
    require(pose.solver ==
                std::string(flsloc::toString(method)) + "_refined_lm",
            "PnP result did not identify the configured solver");
    require(cv::norm(pose.camera_position_world - expected_camera) < 1e-4,
            "a configured PnP solver returned the wrong camera position");
  }
}

void testPnpCorrespondenceLimit() {
  flsloc::ApplicationConfig config = testConfig();
  config.tracking.pnp_max_points = 4;
  std::vector<flsloc::MatchedPoint> matches(6);
  const std::array<cv::Point2f, 6> image{
      cv::Point2f(320.0F, 200.0F), cv::Point2f(300.0F, 200.0F),
      cv::Point2f(320.0F, 230.0F), cv::Point2f(280.0F, 200.0F),
      cv::Point2f(320.0F, 250.0F), cv::Point2f(500.0F, 200.0F)};
  for (std::size_t index = 0; index < matches.size(); ++index) {
    matches[index].id = static_cast<int>(index);
    matches[index].image = image[index];
  }
  matches[0].world = {0.0F, 0.0F, 0.0F};
  matches[1].world = {1.0F, 0.0F, 0.0F};
  matches[2].world = {2.0F, 0.0F, 0.0F};
  matches[3].world = {0.0F, 1.0F, 0.0F};

  config.tracking.pnp_solver = flsloc::PnpSolver::Ap3p;
  flsloc::PoseSolver ap3p(config);
  const auto selected = ap3p.selectMatchesForPnp(matches);
  require(selected.size() == 4,
          "AP3P correspondence selection did not enforce four points");
  std::array<bool, 4> closest{};
  for (const flsloc::MatchedPoint &match : selected) {
    if (match.id >= 0 && match.id < static_cast<int>(closest.size())) {
      closest[match.id] = true;
    }
  }
  for (bool present : closest) {
    require(present, "AP3P did not select the four center-nearest markers");
  }
  const cv::Vec3d first_edge(selected[1].world.x - selected[0].world.x,
                             selected[1].world.y - selected[0].world.y,
                             selected[1].world.z - selected[0].world.z);
  const cv::Vec3d second_edge(selected[2].world.x - selected[0].world.x,
                              selected[2].world.y - selected[0].world.y,
                              selected[2].world.z - selected[0].world.z);
  require(cv::norm(first_edge.cross(second_edge)) > 1e-12,
          "AP3P control-point triplet remained collinear");

  config.tracking.pnp_solver = flsloc::PnpSolver::Epnp;
  flsloc::PoseSolver epnp(config);
  const auto epnp_selected = epnp.selectMatchesForPnp(matches);
  require(epnp_selected.size() == config.tracking.pnp_max_points,
          "pnp_max_points was not enforced for an unlimited PnP solver");
  for (const flsloc::MatchedPoint &match : epnp_selected) {
    require(match.id >= 0 && match.id < 4,
            "pnp_max_points did not keep the center-nearest markers");
  }
}

void testPosePointSelectionHysteresis() {
  flsloc::ApplicationConfig config = testConfig();
  config.tracking.pnp_solver = flsloc::PnpSolver::Epnp;
  config.tracking.pnp_max_points = 4;
  config.tracking.pose_point_hysteresis_px = 10.0;
  flsloc::PoseSolver solver(config);

  const cv::Point2f center(319.5F, 199.5F);
  const auto makeMatches = [&](const std::array<float, 5> &distances) {
    std::vector<flsloc::MatchedPoint> matches(distances.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
      matches[index].id = static_cast<int>(index);
      matches[index].image = center + cv::Point2f(distances[index], 0.0F);
    }
    return matches;
  };
  const auto containsId = [](const std::vector<flsloc::MatchedPoint> &matches,
                             int id) {
    return std::any_of(matches.begin(), matches.end(),
                       [id](const flsloc::MatchedPoint &match) {
                         return match.id == id;
                       });
  };

  const auto initial = solver.selectMatchesForPnp(
      makeMatches({10.0F, 20.0F, 30.0F, 40.0F, 50.0F}));
  require(containsId(initial, 3) && !containsId(initial, 4),
          "initial pose-point selection did not use raw center distance");
  solver.rememberSelection(initial);

  const auto jitter = solver.selectMatchesForPnp(
      makeMatches({10.0F, 20.0F, 30.0F, 45.0F, 40.0F}));
  require(containsId(jitter, 3) && !containsId(jitter, 4),
          "selection hysteresis did not suppress a small boundary crossing");

  solver.resetSelection();
  const auto reset = solver.selectMatchesForPnp(
      makeMatches({10.0F, 20.0F, 30.0F, 45.0F, 40.0F}));
  require(!containsId(reset, 3) && containsId(reset, 4),
          "reset selection retained stale pose-point hysteresis");

  solver.rememberSelection(initial);
  const auto decisive = solver.selectMatchesForPnp(
      makeMatches({10.0F, 20.0F, 30.0F, 55.0F, 40.0F}));
  require(!containsId(decisive, 3) && containsId(decisive, 4),
          "selection hysteresis blocked a decisive marker change");
  solver.rememberSelection(decisive);

  auto missing = makeMatches({10.0F, 20.0F, 30.0F, 55.0F, 60.0F});
  missing[4].id = 5;
  const auto replaced = solver.selectMatchesForPnp(missing);
  require(containsId(replaced, 3) && !containsId(replaced, 4),
          "a missing selected marker was not replaced immediately");
}

void testTakeoffAttitudeAcquisition(const flsloc::GridMap &map) {
  flsloc::ApplicationConfig config = testConfig();
  config.calibration.camera_matrix =
      (cv::Mat_<double>(3, 3) << 478.11017984, 0.0, 322.59805209, 0.0,
       478.29786406, 195.78709198, 0.0, 0.0, 1.0);
  config.calibration.distortion =
      (cv::Mat_<double>(5, 1) << 0.159361045, 0.00175631861, -0.000966795628,
       0.001165244, -1.18066737);
  config.tracking.initial_distance_m = 0.045;
  config.tracking.maximum_reprojection_error_px = 5.0;
  config.tracking.projection_gate_px = 35.0;
  config.tracking.lost_after_frames = 2;
  config.tracking.shared_attitude_max_points = 3;

  const flsloc::MyGridTile *tile = map.findTile(0, 0);
  require(tile != nullptr, "takeoff test tile missing");
  const std::array<cv::Point2f, 4> centers{
      cv::Point2f(432.880F, 336.835F), cv::Point2f(157.069F, 323.528F),
      cv::Point2f(166.407F, 47.305F), cv::Point2f(447.958F, 60.872F)};
  const int packet_bits =
      map.payloadBits() + static_cast<int>(map.delimiterPattern().size());
  flsloc::LocalizationPipeline pipeline(config, map);
  flsloc::FrameResult initial;
  std::uint64_t frame = 0;
  double timestamp = 0.0;
  for (; frame < 300; ++frame) {
    timestamp = frame / 120.0;
    const int bit =
        static_cast<int>(timestamp / map.bitDurationSeconds()) % packet_bits;
    cv::Mat gray = cv::Mat::zeros(400, 640, CV_8UC1);
    for (int marker = 0; marker < 4; ++marker) {
      const int id = tile->markers[marker].id;
      const bool on =
          bit < map.payloadBits()
              ? ((id >> (map.payloadBits() - bit - 1)) & 1) != 0
              : map.delimiterPattern()[bit - map.payloadBits()] == '1';
      if (on) {
        cv::circle(gray, centers[marker], 8, cv::Scalar(255), -1);
      }
    }
    initial = pipeline.process(frame, timestamp, gray, {});
    if (initial.state == flsloc::LocalizerState::InitialPoseReady) {
      break;
    }
  }
  require(initial.state == flsloc::LocalizerState::InitialPoseReady,
          "takeoff test did not decode the initial pose");

  cv::Mat static_markers = cv::Mat::zeros(400, 640, CV_8UC1);
  for (const cv::Point2f &center : centers) {
    cv::circle(static_markers, center, 8, cv::Scalar(255), -1);
  }
  const double yaw = -1.522218;
  flsloc::ControllerInput controller;
  controller.attitude_valid = true;
  controller.ekf_reset_generation = initial.initial_pose_generation;
  controller.timestamp = timestamp + 1.0 / 120.0;
  controller.quaternion_xyzw = {0.0, 0.0, std::sin(yaw / 2.0),
                                std::cos(yaw / 2.0)};
  const flsloc::FrameResult acquired = pipeline.process(
      ++frame, controller.timestamp, static_markers, controller);
  require(acquired.state == flsloc::LocalizerState::TakeoffTracking,
          "takeoff did not enter shared-attitude tracking");
  require(acquired.trackingPose().accepted && acquired.matched.size() == 4,
          "wide takeoff acquisition did not recover the known tile");
  require(acquired.trackingPose().reprojection_rms < 2.0,
          "shared-attitude takeoff pose was not geometrically valid");
  require(acquired.poses.shared_attitude.valid && acquired.poses.pnp.valid,
          "takeoff tracking did not compute both pose techniques");
  require(acquired.shared_attitude_matched.size() == 3 &&
              acquired.pnp_matched.size() == 4,
          "takeoff tracking did not enforce the shared-attitude point cap");

  controller.timestamp += 1.0 / 120.0;
  const flsloc::FrameResult tracked = pipeline.process(
      ++frame, controller.timestamp, static_markers, controller);
  require(tracked.trackingPose().accepted && tracked.matched.size() == 4,
          "normal projection gate did not retain the acquired takeoff pose");

  const double stale_attitude_timestamp = controller.timestamp;
  double camera_timestamp = stale_attitude_timestamp;
  flsloc::FrameResult lost;
  for (int invalid = 0; invalid <= config.tracking.lost_after_frames;
       ++invalid) {
    camera_timestamp = stale_attitude_timestamp +
                       config.tracking.maximum_attitude_age_s +
                       (invalid + 1) / 120.0;
    lost = pipeline.process(++frame, camera_timestamp, static_markers,
                            controller);
  }
  require(lost.state == flsloc::LocalizerState::Lost,
          "stale attitude did not drive the takeoff tracker to lost");
  require(lost.blobs.size() == 4,
          "takeoff recovery fixture lost its visible MyGrid markers");

  cv::Mat partial_markers = cv::Mat::zeros(400, 640, CV_8UC1);
  cv::circle(partial_markers, centers[0], 8, cv::Scalar(255), -1);
  controller.timestamp = camera_timestamp + 1.0 / 120.0;
  const flsloc::FrameResult partial = pipeline.process(
      ++frame, controller.timestamp, partial_markers, controller);
  require(partial.state == flsloc::LocalizerState::Lost &&
              !partial.trackingPose().accepted,
          "a single start-tile marker incorrectly recovered tracking from lost");

  cv::circle(partial_markers, centers[1], 8, cv::Scalar(255), -1);
  controller.timestamp += 1.0 / 120.0;
  const flsloc::FrameResult recovered = pipeline.process(
      ++frame, controller.timestamp, partial_markers, controller);
  require(recovered.state == flsloc::LocalizerState::TakeoffTracking,
          "visible start tile did not recover takeoff tracking from lost");
  require(recovered.source == flsloc::PoseSource::MyGrid &&
              recovered.trackingPose().accepted &&
              recovered.shared_attitude_matched.size() == 2,
          "takeoff recovery did not solve with two start-tile markers");

  controller.landing_requested = true;
  controller.landing_tile_i = tile->i;
  controller.landing_tile_j = tile->j;
  controller.timestamp += 1.0 / 120.0;
  const flsloc::FrameResult landing = pipeline.process(
      ++frame, controller.timestamp, partial_markers, controller);
  require(landing.state == flsloc::LocalizerState::LandingTracking &&
              landing.poses.shared_attitude.accepted &&
              landing.shared_attitude_matched.size() == 2 &&
              !landing.poses.pnp.valid,
          "landing did not acquire the tile with two shared-attitude markers");
}

void testProcessingCrop(const flsloc::GridMap &map) {
  flsloc::ApplicationConfig config = testConfig();
  config.processing_crop = {true, 120, 0, 400, 400};
  flsloc::LocalizationPipeline pipeline(config, map);
  cv::Mat gray = cv::Mat::zeros(400, 640, CV_8UC1);
  cv::circle(gray, {60, 200}, 8, cv::Scalar(255), -1);
  cv::circle(gray, {200, 200}, 8, cv::Scalar(255), -1);
  cv::circle(gray, {580, 200}, 8, cv::Scalar(255), -1);

  const flsloc::FrameResult result = pipeline.process(0, 0.0, gray, {});
  require(result.blobs.size() == 1,
          "processing crop did not exclude detections in the side margins");
  require(cv::norm(result.blobs.front().center - cv::Point2f(200.0F, 200.0F)) <
              1e-3,
          "processing crop did not restore full-frame blob coordinates");
  require(result.blobs.front().bounds.x > 120,
          "processing crop did not restore full-frame blob bounds");
}

void testHyperGrid(const flsloc::GridMap &map) {
  flsloc::ApplicationConfig config = testConfig();
  flsloc::PoseSolver solver(config);
  flsloc::HyperGridMatcher matcher(map, config);
  const cv::Vec3d camera(0.02, -0.01, 0.55);
  const cv::Matx33d rotation =
      solver.worldToCameraFromDrone({0.0, 0.0, 0.0, 1.0});
  const cv::Vec3d translation = -(rotation * camera);
  cv::Vec3d rvec;
  cv::Rodrigues(rotation, rvec);
  std::vector<cv::Point3f> world;
  for (int x : {-1, 0, 1}) {
    for (int y : {-1, 0, 1}) {
      world.push_back(map.hypergridPoint(x, y));
    }
  }
  std::vector<cv::Point2f> image;
  cv::projectPoints(world, rvec, translation, config.calibration.camera_matrix,
                    config.calibration.distortion, image);
  std::vector<flsloc::Blob> blobs;
  for (const cv::Point2f &point : image) {
    flsloc::Blob blob;
    blob.center = point;
    blob.area = 50.0F;
    blobs.push_back(blob);
  }
  const auto matches = matcher.match(blobs, camera, rotation);
  require(matches.size() == world.size(),
          "HyperGrid coordinates were not assigned immediately");
}

void testTrajectory() {
  const flsloc::GroundTruthTrajectory trajectory =
      flsloc::GroundTruthTrajectory::load(FLS_TEST_TRAJECTORY_PATH);
  require(trajectory.size() == 2, "trajectory frame count was not loaded");
  require(std::abs(trajectory.frameRate() - 120.0) < 1e-9,
          "trajectory frame rate was not loaded");
  require(cv::norm(trajectory.sample(1).position_world_flu -
                   cv::Vec3d(1.1, 2.2, 3.3)) < 1e-12,
          "trajectory position was not loaded");

  flsloc::TrajectoryEvaluator evaluator;
  flsloc::FrameResult first;
  first.poses.shared_attitude.valid = true;
  first.poses.shared_attitude.accepted = true;
  first.poses.shared_attitude.drone_position_world = {1.1, 1.8, 3.3};
  first.tracking_pose_technique = flsloc::PoseTechnique::SharedAttitude;
  // The evaluator scores the published position.
  first.publication.valid = true;
  first.publication.position = {1.1, 1.8, 3.3};
  evaluator.evaluate(trajectory.sample(0), first);
  const double first_squared_error = 0.01 + 0.04 + 0.09;
  require(std::abs(first.ground_truth.position_rmse_frame_m -
                   std::sqrt(first_squared_error)) < 1e-12,
          "per-frame position RMSE is incorrect");

  flsloc::FrameResult second;
  second.poses.shared_attitude.valid = true;
  second.poses.shared_attitude.accepted = true;
  second.poses.shared_attitude.drone_position_world =
      trajectory.sample(1).position_world_flu;
  second.tracking_pose_technique = flsloc::PoseTechnique::SharedAttitude;
  second.publication.valid = true;
  second.publication.position = trajectory.sample(1).position_world_flu;
  evaluator.evaluate(trajectory.sample(1), second);
  require(std::abs(second.ground_truth.position_rmse_cumulative_m -
                   std::sqrt(first_squared_error / 2.0)) < 1e-12,
          "cumulative position RMSE is incorrect");
}

void testOrientationErrorModel() {
  constexpr double degrees_to_radians = 3.14159265358979323846 / 180.0;
  const cv::Vec4d trajectory_quaternion{0.1, -0.2, 0.3, 0.9};
  const cv::Vec4d normalized_trajectory_quaternion =
      *flsloc::normalizeQuaternion(trajectory_quaternion);
  flsloc::OrientationErrorModel exact({});
  require(cv::norm(exact.apply(trajectory_quaternion) -
                   normalized_trajectory_quaternion) < 1e-12,
          "zero orientation error changed the trajectory attitude");

  flsloc::OrientationErrorConfig bias_config;
  bias_config.bias_rpy_rad = cv::Vec3d(10.0, -5.0, 20.0) * degrees_to_radians;
  flsloc::OrientationErrorModel biased(bias_config);
  const cv::Vec4d biased_quaternion = biased.apply({0.0, 0.0, 0.0, 1.0});
  const auto biased_rotation =
      flsloc::rotationFromQuaternion(biased_quaternion);
  require(biased_rotation.has_value(),
          "orientation bias made an invalid quaternion");
  require(cv::norm(flsloc::rpyFromRotation(*biased_rotation) -
                   bias_config.bias_rpy_rad) < 1e-12,
          "orientation bias was not applied as roll/pitch/yaw");

  flsloc::OrientationErrorConfig noise_config;
  noise_config.noise_stddev_rpy_rad = {0.1, 0.2, 0.3};
  noise_config.seed = 1234;
  flsloc::OrientationErrorModel first(noise_config);
  flsloc::OrientationErrorModel second(noise_config);
  const cv::Vec4d identity{0.0, 0.0, 0.0, 1.0};
  const cv::Vec4d first_sample = first.apply(identity);
  const cv::Vec4d repeated_sample = second.apply(identity);
  require(cv::norm(first_sample - repeated_sample) < 1e-12,
          "orientation noise is not reproducible for a fixed seed");
  require(cv::norm(first_sample - first.apply(identity)) > 1e-6,
          "orientation noise did not vary between frames");
}

void testOutputTag() {
  flsloc::OutputConfig output;
  output.annotated_video_name = "captures/video.mp4";
  output.json_name = "log.json";
  flsloc::applyOutputTag(output, "mission_2026-09-10_12-34-56");
  require(output.annotated_video_name ==
              "captures/video_mission_2026-09-10_12-34-56.mp4",
          "tag was not added to the video filename");
  require(output.json_name == "log_mission_2026-09-10_12-34-56.json",
          "tag was not added to the log filename");

  flsloc::OutputConfig untagged;
  flsloc::applyOutputTag(untagged, "");
  require(untagged.annotated_video_name == "video.mp4" &&
              untagged.json_name == "log.json",
          "an empty tag changed the output filenames");
}

void testMaximumPosePointsBound() {
  std::ifstream input(FLS_TEST_CONFIG_PATH);
  require(input.good(), "test configuration could not be opened");
  nlohmann::json config = nlohmann::json::parse(input);
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("fls_localizer_config_" +
       std::to_string(static_cast<long long>(getpid())) + ".json");
  const auto load = [&]() {
    std::ofstream(path) << config;
    return flsloc::loadApplicationConfig(path);
  };
  const auto rejected = [&]() {
    try {
      static_cast<void>(load());
    } catch (const std::runtime_error &) {
      return true;
    }
    return false;
  };
  config["detector"]["maximum_candidates"] = 64;
  config["tracking"].erase("shared_attitude_max_points");
  config["tracking"].erase("pnp_max_points");
  auto loaded = load();
  require(loaded.tracking.shared_attitude_max_points == 4 &&
              loaded.tracking.pnp_max_points == flsloc::kAllPosePoints,
          "default point limits must be 4 for SA and all for PnP");
  config["tracking"]["shared_attitude_max_points"] = 64;
  config["tracking"]["pnp_max_points"] = 12;
  loaded = load();
  require(loaded.tracking.shared_attitude_max_points == 64 &&
              loaded.tracking.pnp_max_points == 12,
          "integer point limits were not loaded per technique");
  require(std::abs(loaded.tracking.pose_point_hysteresis_px - 10.0) < 1e-12,
          "pose-point selection hysteresis was not loaded");
  config["tracking"]["pnp_max_points"] = "all";
  require(load().tracking.pnp_max_points == flsloc::kAllPosePoints,
          "\"all\" was not accepted for pnp_max_points");
  config["tracking"]["shared_attitude_max_points"] = 65;
  require(rejected(), "shared_attitude_max_points exceeded maximum_candidates");
  for (const int maximum : {2, 3}) {
    config["tracking"]["shared_attitude_max_points"] = maximum;
    require(load().tracking.shared_attitude_max_points == maximum,
            "a shared-attitude maximum of two or three was rejected");
  }
  config["tracking"]["shared_attitude_max_points"] = 1;
  require(rejected(), "a shared-attitude maximum below two was accepted");
  config["tracking"]["shared_attitude_max_points"] = 4;
  config["tracking"]["pnp_max_points"] = 3;
  require(rejected(), "a PnP maximum below four was accepted");
  config["tracking"]["pnp_max_points"] = "many";
  require(rejected(), "unknown pnp_max_points keyword was accepted");
  config["tracking"]["pnp_max_points"] = 4.5;
  require(rejected(), "fractional pnp_max_points was accepted");
  config["tracking"]["pnp_max_points"] = "all";
  config["tracking"]["maximum_pose_points"] = 16;
  require(rejected(), "the replaced maximum_pose_points key must be reported");
  config["tracking"].erase("maximum_pose_points");
  config["tracking"]["pose_point_hysteresis_px"] = -1.0;
  require(rejected(), "negative pose-point hysteresis was accepted");
  std::filesystem::remove(path);
}

void testTechniqueSpecificSelection() {
  flsloc::ApplicationConfig config = testConfig();
  config.tracking.pnp_solver = flsloc::PnpSolver::Ippe;
  config.tracking.shared_attitude_max_points = 4;
  config.tracking.pnp_max_points = flsloc::kAllPosePoints;
  config.tracking.pose_point_hysteresis_px = 10.0;
  flsloc::PoseSolver solver(config);
  std::vector<flsloc::MatchedPoint> matches(10);
  for (std::size_t index = 0; index < matches.size(); ++index) {
    matches[index].id = static_cast<int>(index);
    matches[index].image = cv::Point2f(319.5F + 5.0F * static_cast<float>(index), 199.5F);
  }
  const auto sa = solver.selectMatchesForSharedAttitude(matches);
  const auto pnp = solver.selectMatchesForPnp(matches);
  require(sa.size() == 4 && pnp.size() == matches.size(),
          "SA must use four points and PnP every associated marker by default");
  for (const auto &match : sa) {
    require(match.id < 4, "SA did not keep the center-nearest markers");
  }
  // Hysteresis memories are independent per technique.
  solver.rememberSelection({matches[0], matches[1], matches[2], matches[4]},
                           flsloc::PoseTechnique::SharedAttitude);
  const auto sticky = solver.selectMatchesForSharedAttitude(matches);
  require(std::any_of(sticky.begin(), sticky.end(), [](const auto &m) { return m.id == 4; }),
          "SA hysteresis did not keep its previous marker");
  config.tracking.pnp_max_points = 6;
  flsloc::PoseSolver limited(config);
  require(limited.selectMatchesForPnp(matches).size() == 6,
          "integer pnp_max_points was not enforced");
}

void testAttitudePredictionConfig() {
  std::ifstream input(FLS_TEST_CONFIG_PATH);
  require(input.good(), "test configuration could not be opened");
  nlohmann::json config = nlohmann::json::parse(input);
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("fls_localizer_prediction_config_" +
       std::to_string(static_cast<long long>(getpid())) + ".json");
  const auto write = [&]() {
    std::ofstream output(path);
    output << config;
  };

  write();
  flsloc::ApplicationConfig loaded = flsloc::loadApplicationConfig(path);
  require(!loaded.tracking.attitude_prediction_enabled &&
              std::abs(loaded.tracking.maximum_attitude_prediction_s - 0.012) <
                  1e-12,
          "video-test prediction configuration was not loaded");

  config["tracking"].erase("attitude_prediction_enabled");
  config["tracking"].erase("maximum_attitude_prediction_s");
  write();
  loaded = flsloc::loadApplicationConfig(path);
  require(!loaded.tracking.attitude_prediction_enabled &&
              std::abs(loaded.tracking.maximum_attitude_prediction_s - 0.012) <
                  1e-12,
          "attitude prediction defaults changed");

  config["tracking"]["attitude_prediction_enabled"] = true;
  config["tracking"]["maximum_attitude_prediction_s"] = 0.01;
  write();
  loaded = flsloc::loadApplicationConfig(path);
  require(loaded.tracking.attitude_prediction_enabled &&
              std::abs(loaded.tracking.maximum_attitude_prediction_s - 0.01) <
                  1e-12,
          "enabled attitude prediction configuration was not loaded");

  for (const double invalid : {-0.001, 0.101}) {
    config["tracking"]["maximum_attitude_prediction_s"] = invalid;
    write();
    bool rejected = false;
    try {
      static_cast<void>(flsloc::loadApplicationConfig(path));
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    require(rejected, "invalid attitude prediction bound was accepted");
  }
  std::filesystem::remove(path);
}

void testDroneCalibration() {
  const auto directory = std::filesystem::temp_directory_path() /
      ("fls_drone_calibration_" + std::to_string(static_cast<long long>(getpid())));
  std::filesystem::create_directories(directory / ".config/fls-localizer");
  struct RestoreHome {
    bool present = std::getenv("HOME") != nullptr;
    std::string value = present ? std::getenv("HOME") : "";
    ~RestoreHome() {
      if (present) setenv("HOME", value.c_str(), 1);
      else unsetenv("HOME");
    }
  } restore_home;
  setenv("HOME", directory.c_str(), 1);
  std::ifstream input(FLS_TEST_CONFIG_PATH);
  nlohmann::json root = nlohmann::json::parse(input);
  root.erase("drone_calibration");
  const auto config_path = directory / "config.json";
  const auto profile_path = directory / ".config/fls-localizer/calibration.json";
  const auto write = [](const auto &path, const nlohmann::json &value) {
    std::ofstream output(path);
    output << value;
  };
  const auto rejected = [&]() {
    try { static_cast<void>(flsloc::loadApplicationConfig(config_path)); }
    catch (const std::exception &) { return true; }
    return false;
  };
  const auto base = flsloc::loadApplicationConfig(FLS_TEST_CONFIG_PATH);
  const auto require_fallback = [&]() {
    const auto loaded = flsloc::loadApplicationConfig(config_path);
    require(!loaded.drone_calibration.applied &&
                cv::norm(loaded.calibration.camera_matrix - base.calibration.camera_matrix) == 0.0 &&
                cv::norm(loaded.calibration.distortion - base.calibration.distortion) == 0.0 &&
                cv::norm(loaded.camera_to_drone_rotation - base.camera_to_drone_rotation) == 0.0 &&
                cv::norm(loaded.camera_position_drone_flu - base.camera_position_drone_flu) == 0.0,
            "fallback must preserve inline intrinsics and mount together");
  };
  root["drone_calibration"] = {{"file", "~/.config/fls-localizer/calibration.json"}};
  write(config_path, root);
  require_fallback();
  nlohmann::json profile = {{"calibration", root.at("calibration")},
                            {"camera_mount", root.at("camera_mount")},
                            {"image_size", {root["camera"]["width"], root["camera"]["height"]}},
                            {"provenance", {{"id", "joint-device-test"}}}};
  profile["calibration"]["camera_matrix"][0][0] = 512.345678901234;
  profile["calibration"]["distortion_coefficients"] = {0.12, -0.03, 0.001, -0.002, 0.01};
  profile["camera_mount"]["position_drone_flu_m"] = {0.046, 0.002, -0.017};
  profile["camera_mount"]["camera_to_drone_rotation"] = {{1,0,0},{0,1,0},{0,0,1}};
  write(profile_path, profile);
  auto loaded = flsloc::loadApplicationConfig(config_path);
  require(loaded.drone_calibration.applied &&
              loaded.drone_calibration.file == profile_path &&
              loaded.calibration.camera_matrix.at<double>(0, 0) == 512.345678901234 &&
              loaded.calibration.distortion.at<double>(0) == 0.12 &&
              loaded.camera_position_drone_flu[0] == 0.046 &&
              cv::norm(loaded.camera_to_drone_rotation - cv::Matx33d::eye()) == 0.0 &&
              nlohmann::json::parse(loaded.drone_calibration.snapshot_json) == profile,
          "combined profile must supply mount and intrinsics together");
  // Even when the home profile exists, an omitted path must use inline settings.
  root.erase("drone_calibration");
  write(config_path, root);
  require_fallback();
  for (const auto &setting : {nlohmann::json(nullptr), nlohmann::json::object(),
                             nlohmann::json{{"file", ""}}}) {
    root["drone_calibration"] = setting;
    write(config_path, root);
    require_fallback();
  }
  root["drone_calibration"] = {{"file", ".config/fls-localizer/calibration.json"}};
  write(config_path, root);
  require(flsloc::loadApplicationConfig(config_path).drone_calibration.applied,
          "explicit relative combined profile must resolve beside the config");
  root["drone_calibration"]["file"] = profile_path.string();
  write(config_path, root);
  require(flsloc::loadApplicationConfig(config_path).drone_calibration.applied,
          "absolute combined profile path must load");
  auto invalid = profile;
  invalid.erase("camera_mount");
  write(profile_path, invalid);
  require(rejected(), "intrinsics-only profile must fail instead of partially applying");
  invalid = profile;
  invalid.erase("calibration");
  write(profile_path, invalid);
  require(rejected(), "mount-only profile is not a complete drone calibration");
  invalid = profile;
  invalid["calibration"]["camera_matrix"][0][0] = -10;
  write(profile_path, invalid);
  require(rejected(), "negative focal length was accepted from drone profile");
  invalid = profile;
  invalid["calibration"]["distortion_coefficients"] = {0, 0, 0};
  write(profile_path, invalid);
  require(rejected(), "invalid distortion length was accepted from drone profile");
  invalid = profile;
  invalid["camera_mount"]["camera_to_drone_rotation"] = {{1,0,0},{0,1,0},{0,0,-1}};
  write(profile_path, invalid);
  require(rejected(), "reflection mount was accepted from combined profile");
  invalid = profile;
  invalid["image_size"] = {1280, 800};
  write(profile_path, invalid);
  require(rejected(), "profile for a different sensor mode was accepted");
  invalid = profile;
  invalid.erase("image_size");
  write(profile_path, invalid);
  require(flsloc::loadApplicationConfig(config_path).drone_calibration.applied,
          "optional image_size metadata became mandatory");
  { std::ofstream output(profile_path); output << "{broken"; }
  require(rejected(), "malformed combined profile must fail startup");
  std::filesystem::remove(profile_path);
  require_fallback();
  std::filesystem::remove_all(directory);
}

cv::Matx33d testRotation(double rx, double ry, double rz) {
  cv::Matx33d rotation;
  cv::Rodrigues(cv::Vec3d(rx, ry, rz), rotation);
  return rotation;
}

void testPositionCorrection() {
  flsloc::ApplicationConfig config = testConfig();
  const cv::Matx33d drone_to_world = testRotation(0.04, -0.03, 0.5);
  const cv::Vec3d drone_world(0.25, -0.15, 1.05);
  const cv::Matx33d camera_to_world = drone_to_world * config.camera_to_drone_rotation;
  const cv::Vec3d camera_world =
      drone_world + drone_to_world * config.camera_position_drone_flu;
  const cv::Matx33d world_to_camera = camera_to_world.t();
  const cv::Vec3d translation = -(world_to_camera * camera_world);
  cv::Vec3d rvec;
  cv::Rodrigues(world_to_camera, rvec);
  std::vector<cv::Point3f> world;
  for (int x = -2; x <= 2; ++x) {
    for (int y = -2; y <= 1; ++y) {
      world.emplace_back(0.25F + 0.15F * x, -0.15F + 0.15F * y, 0.0F);
    }
  }
  std::vector<cv::Point2f> image;
  cv::projectPoints(world, rvec, translation, config.calibration.camera_matrix,
                    config.calibration.distortion, image);
  std::vector<flsloc::MatchedPoint> matches;
  for (std::size_t index = 0; index < world.size(); ++index) {
    flsloc::MatchedPoint match;
    match.world = world[index];
    match.image = image[index];
    matches.push_back(match);
  }
  const cv::Vec4d quaternion = flsloc::quaternionFromRotation(drone_to_world);
  auto &c = config.position_correction;
  c.applied = true;
  c.shared_attitude_scale = 0.994;
  c.shared_attitude_rotation = testRotation(0.0, 0.0, 0.02);
  c.shared_attitude_translation = {0.01, -0.02, 0.03};
  c.pnp_scale = 0.989;
  c.pnp_rotation = testRotation(0.01, 0.0, -0.03);
  c.pnp_translation = {-0.004, 0.006, -0.008};
  flsloc::PoseSolver solver(config);
  const flsloc::PoseSolution pnp = solver.solveWithPnp(matches);
  require(pnp.valid && pnp.position_correction_applied,
          "position-corrected PnP failed");
  require(cv::norm(pnp.grid_drone_position - drone_world) < 1e-4,
          "PnP raw position must stay uncorrected");
  require(cv::norm(pnp.drone_position_world -
                   (c.pnp_scale * (c.pnp_rotation * pnp.grid_drone_position) +
                    c.pnp_translation)) < 1e-12,
          "PnP position correction is not s*R*p+t");
  const flsloc::PoseSolution shared = solver.solveWithAttitude(matches, quaternion);
  require(shared.valid && shared.position_correction_applied,
          "position-corrected SA failed");
  require(cv::norm(shared.grid_drone_position - drone_world) < 1e-6,
          "SA raw position must stay uncorrected");
  require(cv::norm(shared.drone_position_world -
                   (c.shared_attitude_scale * (c.shared_attitude_rotation * shared.grid_drone_position) +
                    c.shared_attitude_translation)) < 1e-12,
          "SA position correction is not s*R*p+t");
  require(cv::norm(shared.drone_quaternion_xyzw - quaternion) < 1e-12 ||
              cv::norm(shared.drone_quaternion_xyzw + quaternion) < 1e-12,
          "position correction must not change the published attitude");

  c.shared_attitude_ekf_body_rotation = testRotation(0.015, -0.025, 0.01);
  const auto biased_attitude = flsloc::quaternionFromRotation(
      drone_to_world * c.shared_attitude_ekf_body_rotation.t());
  const flsloc::PoseSolver bias_solver(config);
  const auto corrected_sa = bias_solver.solveWithAttitude(matches, biased_attitude);
  const auto untouched_pnp = bias_solver.solveWithPnp(matches);
  require(cv::norm(corrected_sa.grid_drone_position - shared.grid_drone_position) < 1e-6 &&
              cv::norm(corrected_sa.drone_position_world - shared.drone_position_world) < 1e-6 &&
              cv::norm(bias_solver.worldToCameraFromDrone(biased_attitude) - world_to_camera) < 1e-12,
          "SA bias must rotate camera geometry and the mount lever before position correction");
  require(cv::norm(corrected_sa.drone_quaternion_xyzw - biased_attitude) < 1e-12 ||
              cv::norm(corrected_sa.drone_quaternion_xyzw + biased_attitude) < 1e-12,
          "SA bias must preserve the raw EKF attitude for yaw feedback");
  require(cv::norm(untouched_pnp.drone_position_world - pnp.drone_position_world) < 1e-9,
          "SA EKF rotation must not change the PnP solve");

  // Profile loading: opt-in and reference-checked.
  const auto directory = std::filesystem::temp_directory_path() /
      ("fls_position_correction_" + std::to_string(static_cast<long long>(getpid())));
  std::filesystem::create_directories(directory);
  std::ifstream input(FLS_TEST_CONFIG_PATH);
  nlohmann::json root = nlohmann::json::parse(input);
  root.erase("drone_calibration");
  const auto config_path = directory / "config.json";
  const auto profile_path = directory / "position_correction.json";
  const auto write = [](const auto &path, const nlohmann::json &value) {
    std::ofstream output(path);
    output << value;
  };
  const auto rejected = [&]() {
    try { static_cast<void>(flsloc::loadApplicationConfig(config_path)); }
    catch (const std::exception &) { return true; }
    return false;
  };
  const nlohmann::json eye = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const nlohmann::json yaw = {{0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}};
  nlohmann::json profile = {
      {"schema", "fls-position-correction"},
      {"schema_version", 1},
      {"image_size", {root["camera"]["width"], root["camera"]["height"]}},
      {"reference", {{"calibration", root.at("calibration")}, {"camera_mount", root.at("camera_mount")}}},
      {"shared_attitude", {{"rotation", yaw}, {"translation_m", {0.01, 0.02, 0.03}}}},
      {"pnp", {{"rotation", eye}, {"translation_m", {0.004, 0.0, 0.0}}}}};
  write(profile_path, profile);
  write(config_path, root);
  require(!flsloc::loadApplicationConfig(config_path).position_correction.applied,
          "position correction must be opt-in through the config");
  root["position_correction"] = {{"file", "position_correction.json"}};
  write(config_path, root);
  const auto loaded = flsloc::loadApplicationConfig(config_path);
  require(loaded.position_correction.applied && loaded.position_correction.file == profile_path &&
              loaded.position_correction.shared_attitude_rotation(1, 0) == 1.0 &&
              loaded.position_correction.pnp_translation[0] == 0.004 &&
              loaded.position_correction.shared_attitude_scale == 1.0 &&
              loaded.position_correction.pnp_scale == 1.0,
          "position correction profile did not load");
  const auto bundle_path = directory / "calibration.json";
  auto bundled = profile.at("reference");
  bundled["image_size"] = profile.at("image_size");
  bundled["position_correction"] = profile;
  bundled["position_correction"]["schema_version"] = 2;
  bundled["position_correction"]["shared_attitude"]["ekf_body_rotation"] = yaw;
  root["drone_calibration"] = {{"file", "calibration.json"}};
  write(bundle_path, bundled);
  write(config_path, root);
  const auto with_bias = flsloc::loadApplicationConfig(config_path).position_correction;
  require(with_bias.applied && with_bias.file == bundle_path &&
              with_bias.shared_attitude_ekf_body_rotation(1, 0) == 1.0 &&
              with_bias.shared_attitude_scale == 1.0 && with_bias.pnp_scale == 1.0,
          "bundled position correction must load its EKF body rotation");
  auto scaled = bundled;
  auto &scaled_correction = scaled["position_correction"];
  scaled_correction["shared_attitude"]["scale"] = c.shared_attitude_scale;
  scaled_correction["pnp"]["scale"] = c.pnp_scale;
  write(bundle_path, scaled);
  require(rejected(), "a legacy profile with extra scale fields must fail startup");
  scaled_correction["schema_version"] = 3;
  write(bundle_path, scaled);
  const auto with_scale = flsloc::loadApplicationConfig(config_path).position_correction;
  require(with_scale.applied && with_scale.shared_attitude_scale == c.shared_attitude_scale &&
              with_scale.pnp_scale == c.pnp_scale && with_scale.shared_attitude_ekf_body_rotation(1, 0) == 1.0,
          "bundled position correction must load both scales and the SA EKF body rotation");
  for (const auto &value : {nlohmann::json(0.), nlohmann::json(-1.), nlohmann::json("1.0"),
                           nlohmann::json(true), nlohmann::json(nullptr)}) {
    scaled_correction["pnp"]["scale"] = value;
    write(bundle_path, scaled);
    require(rejected(), "invalid position scale must fail startup");
  }
  scaled_correction["pnp"].erase("scale");
  write(bundle_path, scaled);
  require(rejected(), "version 3 position correction requires both scales");
  bundled["position_correction"]["shared_attitude"].erase("ekf_body_rotation");
  write(bundle_path, bundled);
  require(rejected(), "staged profile with a missing EKF body rotation was accepted");
  root.erase("drone_calibration");
  write(config_path, root);
  auto invalid = profile;
  invalid["reference"]["camera_mount"]["position_drone_flu_m"] = {0.05, 0.0, 0.0};
  write(profile_path, invalid);
  require(rejected(), "position correction fitted with another mount must stop startup");
  invalid = profile;
  invalid["pnp"]["rotation"] = {{1, 0, 0}, {0, 1, 0}, {0, 0, -1}};
  write(profile_path, invalid);
  require(rejected(), "reflection in a position correction was accepted");
  std::filesystem::remove(profile_path);
  require(!flsloc::loadApplicationConfig(config_path).position_correction.applied,
          "missing position correction file must leave outputs uncorrected");
  std::filesystem::remove_all(directory);
}

void testLogIncludesGitVersion(const flsloc::GridMap &map) {
  flsloc::ApplicationConfig config = testConfig();
  config.calibration.distortion.at<double>(0) = 0.21584588210408298;
  config.drone_calibration.applied = true;
  config.drone_calibration.file = "/device/calibration.json";
  config.drone_calibration.snapshot_json = R"({"provenance":{"id":"joint-log-test"}})";
  config.camera_position_drone_flu = {0.046426939054, 0.003478310587, -0.017928512704};
  config.tracking.attitude_prediction_enabled = true;
  config.tracking.maximum_attitude_prediction_s = 0.01;
  config.output.annotated_video_fps = 0.0;
  config.output.directory =
      std::filesystem::temp_directory_path() /
      ("fls_localizer_git_version_" +
       std::to_string(static_cast<long long>(getpid())));
  std::filesystem::remove_all(config.output.directory);

  {
    flsloc::DebugOutput output(config, map, "unit-test");
    flsloc::FrameResult frame;
    frame.timestamp = 10.01;
    frame.attitude_valid = true;
    frame.attitude_quaternion_xyzw = {0.0, 0.0, 0.123456789, 0.992349};
    frame.attitude_ekf_reset_generation = 42;
    frame.attitude_prediction_applied = true;
    frame.attitude_alignment.effective_timestamp = 10.01;
    frame.attitude_alignment.bracket_timestamps = {10.0,10.02};
    frame.attitude_alignment.bracket_sequences = {11,12};
    frame.attitude_alignment.interpolation_alpha = 0.5;
    output.submit(frame);
    flsloc::FrameTiming timing;
    timing.buffer_timestamp_ns = 9'007'199'254'740'993ULL;
    timing.sensor_timestamp_ns = 9'007'199'253'240'993LL;
    timing.exposure_time_us = 2500;
    timing.frame_duration_us = 8333;
    timing.analogue_gain = 1.25;
    timing.buffer_sequence = 102;
    timing.request_sequence = 57;
    timing.host_completed_monotonic_ns = 10'010'000'000ULL;
    timing.host_read_started_monotonic_ns = 10'009'000'000ULL;
    timing.host_read_finished_monotonic_ns = 10'010'500'000ULL;
    timing.stale_requests_skipped = 2;
    timing.stale_requests_skipped_total = 8;
    timing.buffer_progress.delta = 3;
    timing.request_progress.delta = 3;
    timing.buffer_timestamp_nonmonotonic = true;
    frame.camera_timing = timing;
    output.submit(frame);
    // Missing metadata stays unknown even though camera configuration has
    // exposure/gain values. Video and legacy frames remain timing-null.
    frame.camera_timing = flsloc::FrameTiming{};
    output.submit(frame);
    output.finish();
  }

  std::ifstream input(config.output.directory / config.output.json_name);
  require(input.good(), "debug JSON log was not written");
  const nlohmann::json log = nlohmann::json::parse(input);
  const auto &camera_schema = log.at("camera_timing_schema");
  require(camera_schema.at("sensor_timestamp_clock") == "CLOCK_BOOTTIME" &&
              camera_schema.at("sensor_timestamp_phase") == "first_row_exposure_start" &&
              camera_schema.at("buffer_timestamp_phase") == "unspecified_by_libcamera_FrameMetadata" &&
              !camera_schema.at("midpoint_correction_applied").get<bool>(),
          "camera timing schema must distinguish known sensor exposure phase from unknown framebuffer phase");
  require(log.at("frames").at(0).at("camera_timing").is_null(),
          "a frame without native timing must not acquire fabricated metadata");
  const auto &camera_timing = log.at("frames").at(1).at("camera_timing");
  require(camera_timing.at("buffer_timestamp_ns").get<std::uint64_t>() == 9'007'199'254'740'993ULL &&
              camera_timing.at("sensor_timestamp_ns").get<std::int64_t>() == 9'007'199'253'240'993LL &&
              camera_timing.at("exposure_time_us") == 2500 &&
              camera_timing.at("frame_duration_us") == 8333 &&
              camera_timing.at("analogue_gain") == 1.25 &&
              camera_timing.at("buffer_sequence") == 102 &&
              camera_timing.at("request_sequence") == 57 &&
              camera_timing.at("buffer_sequence_delta") == 3 &&
              camera_timing.at("stale_requests_skipped") == 2 &&
              camera_timing.at("stale_requests_skipped_total") == 8 &&
              camera_timing.at("host_completed_monotonic_ns") == 10'010'000'000ULL &&
              camera_timing.at("host_read_started_monotonic_ns") == 10'009'000'000ULL &&
              camera_timing.at("host_read_finished_monotonic_ns") == 10'010'500'000ULL &&
              camera_timing.at("buffer_timestamp_nonmonotonic").get<bool>() &&
              log.at("frames").at(1).at("time") == 10.01,
          "camera timing log lost integer precision, actual controls, source counters or changed runtime timestamp");
  const auto &missing_timing = log.at("frames").at(2).at("camera_timing");
  require(missing_timing.at("sensor_timestamp_ns").is_null() &&
              missing_timing.at("exposure_time_us").is_null() &&
              missing_timing.at("frame_duration_us").is_null() &&
              missing_timing.at("analogue_gain").is_null() &&
              missing_timing.at("buffer_sequence_delta").is_null(),
          "unavailable camera metadata must stay null rather than using configuration defaults");
  require(log.at("config").at("git_ver").is_string() &&
              !log.at("config").at("git_ver").get<std::string>().empty(),
          "debug JSON log is missing git_ver");
  const auto &marker_grid = log.at("config").at("marker_grid");
  const auto &calibration = log.at("config").at("calibration");
  require(calibration.at("camera_matrix").at(0).at(0).get<double>() ==
              config.calibration.camera_matrix.at<double>(0, 0) &&
              calibration.at("camera_matrix").at(0).at(2).get<double>() ==
              config.calibration.camera_matrix.at<double>(0, 2) &&
              calibration.at("distortion_coefficients").size() == 5 &&
              calibration.at("distortion_coefficients").at(0).get<double>() ==
              config.calibration.distortion.at<double>(0),
          "final log lost the actual camera intrinsics used for localization");
  const auto &mount = log.at("config").at("camera_mount");
  require(mount.at("position_drone_flu_m").at(2).get<double>() == config.camera_position_drone_flu[2] &&
              mount.at("camera_to_drone_rotation").at(0).at(1).get<double>() == config.camera_to_drone_rotation(0, 1),
          "final log lost effective mount values");
  const auto &profile = log.at("config").at("drone_calibration");
  require(profile.at("applied").get<bool>() &&
              profile.at("file") == "/device/calibration.json" &&
              profile.at("snapshot").at("provenance").at("id") == "joint-log-test",
          "final log lost combined drone calibration provenance");
  const auto &alignment = log.at("frames").at(0).at("blob_grid_localization").at("shared_attitude");
  require(alignment.at("quaternion_xyzw").at(2).get<double>() == 0.123456789 &&
              alignment.at("ekf_reset_generation").get<int>() == 42 &&
              alignment.at("bracket_sequences").at(1).get<int>() == 12 &&
              alignment.at("effective_timestamp").get<double>() == 10.01 &&
              alignment.at("interpolation_alpha").get<double>() == 0.5,
          "debug log lost camera-aligned attitude or interpolation provenance when no image pose exists");
  require(marker_grid.at("attitude_prediction_enabled").get<bool>() &&
              std::abs(marker_grid.at("maximum_attitude_prediction_s")
                           .get<double>() -
                       0.01) < 1e-12,
          "debug JSON log is missing attitude prediction configuration");
  require(std::abs(marker_grid.at("pose_point_hysteresis_px").get<double>() -
                       config.tracking.pose_point_hysteresis_px) <
              1e-12,
          "debug JSON log is missing pose-point hysteresis configuration");
  std::filesystem::remove_all(config.output.directory);
}

void testCameraSequenceProgress() {
  flsloc::FrameSequenceTracker sequence;
  require(!sequence.observe(10).delta.has_value(), "first source counter has no prior delta");
  const auto gap = sequence.observe(14);
  require(gap.delta == 4 && !gap.wrapped && !gap.reset_or_out_of_order,
          "camera source counter must expose sequence gaps");
  const auto duplicate = sequence.observe(14);
  require(duplicate.delta == 0 && duplicate.duplicate, "duplicate sequence must be diagnosed");
  const auto reset = sequence.observe(2);
  require(!reset.delta && reset.reset_or_out_of_order && !reset.wrapped,
          "backward reset must not be reported as billions of missing frames");
  flsloc::FrameSequenceTracker wrapped;
  wrapped.observe(0xfffffffeU);
  const auto rollover = wrapped.observe(1);
  require(rollover.delta == 3 && rollover.wrapped && !rollover.reset_or_out_of_order,
          "valid uint32 counter rollover must retain its small forward delta");
}

flsloc::FrameResult trackingFrame(double timestamp, std::size_t pnp_markers,
                                  const cv::Vec3d &sa_position,
                                  const cv::Vec3d &pnp_position,
                                  bool pnp_accepted = true) {
  flsloc::FrameResult frame;
  frame.timestamp = timestamp;
  frame.state = flsloc::LocalizerState::HyperGridTracking;
  frame.tracking_pose_technique = flsloc::PoseTechnique::SharedAttitude;
  frame.poses.shared_attitude.valid = true;
  frame.poses.shared_attitude.accepted = true;
  frame.poses.shared_attitude.reprojection_rms = 0.4;
  frame.poses.shared_attitude.drone_position_world = sa_position;
  frame.poses.pnp.valid = pnp_accepted;
  frame.poses.pnp.accepted = pnp_accepted;
  frame.poses.pnp.reprojection_rms = 0.3;
  frame.poses.pnp.drone_position_world = pnp_position;
  // A square of markers spanning 300 px.
  for (std::size_t index = 0; index < pnp_markers; ++index) {
    flsloc::MatchedPoint point;
    point.image = {static_cast<float>(100 + 300 * (index % 2)),
                   static_cast<float>(50 + 300 * ((index / 2) % 2))};
    frame.pnp_matched.push_back(point);
  }
  return frame;
}

void testPublicationModes() {
  flsloc::FrameResult tracking =
      trackingFrame(1.0, 30, {1.0, 2.0, 3.0}, {4.0, 5.0, 6.0});
  flsloc::PublicationConfig fixed;
  fixed.mode = flsloc::PublicationMode::SharedAttitude;
  flsloc::PublicationSelector sa(fixed);
  sa.update(tracking);
  require(tracking.publication.valid &&
              tracking.publication.position[0] == 1.0,
          "fixed shared_attitude publication did not publish SA");
  fixed.mode = flsloc::PublicationMode::Pnp;
  flsloc::PublicationSelector pnp(fixed);
  pnp.update(tracking);
  require(tracking.publication.position[0] == 4.0,
          "fixed pnp publication did not publish PnP");

  tracking.state = flsloc::LocalizerState::InitialPoseReady;
  flsloc::PublicationSelector automatic(flsloc::PublicationConfig{});
  automatic.update(tracking);
  require(tracking.publication.valid &&
              tracking.publication.technique == flsloc::PoseTechnique::Pnp &&
              tracking.publication.position[0] == 4.0,
          "initial bootstrap pose was not published from PnP");
}

void testAutomaticPublicationSwitchIsBumpless() {
  flsloc::PublicationConfig config;
  flsloc::PublicationSelector selector(config);
  const double dt = 1.0 / 120.0;
  // Corrected techniques disagree by 6 mm in x and 2 mm in z.
  const cv::Vec3d sa{0.500, 0.200, 1.000};
  const cv::Vec3d pnp{0.506, 0.200, 1.002};
  double time = 0.0;
  flsloc::FrameResult frame;

  // Below the entry gate: SA stays published.
  for (int index = 0; index < 50; ++index, time += dt) {
    frame = trackingFrame(time, config.pnp_enter_markers - 1, sa, pnp);
    selector.update(frame);
    require(frame.publication.technique ==
                    flsloc::PoseTechnique::SharedAttitude &&
                cv::norm(frame.publication.position - sa) < 1e-12,
            "PnP was published below the marker entry gate");
  }
  // Entry needs pnp_enter_frames consecutive qualified frames.
  for (int index = 1; index < config.pnp_enter_frames; ++index, time += dt) {
    frame = trackingFrame(time, config.pnp_enter_markers, sa, pnp);
    selector.update(frame);
    require(frame.publication.technique ==
                flsloc::PoseTechnique::SharedAttitude,
            "PnP was published before the qualification window");
  }
  frame = trackingFrame(time, config.pnp_enter_markers, sa, pnp);
  selector.update(frame);
  time += dt;
  require(frame.publication.switched &&
              frame.publication.technique == flsloc::PoseTechnique::Pnp &&
              frame.publication.phase == flsloc::PublicationPhase::Blending,
          "qualified PnP was not published");
  require(cv::norm(frame.publication.position - sa) < 1e-9,
          "switch to PnP introduced a published position step");

  // The offset is removed at the configured rates, never faster.
  cv::Vec3d previous = frame.publication.position;
  double largest_xy_step = 0.0;
  int frames = 0;
  while (frame.publication.phase == flsloc::PublicationPhase::Blending &&
         frames < 1000) {
    frame = trackingFrame(time, 30, sa, pnp);
    selector.update(frame);
    const cv::Vec3d step = frame.publication.position - previous;
    largest_xy_step = std::max(largest_xy_step, std::hypot(step[0], step[1]));
    previous = frame.publication.position;
    time += dt;
    ++frames;
  }
  require(frame.publication.phase == flsloc::PublicationPhase::Steady &&
              cv::norm(frame.publication.position - pnp) < 1e-12,
          "blend did not converge to the PnP position");
  require(largest_xy_step <= config.blend_rate_xy_mps * dt + 1e-12,
          "blend exceeded its horizontal rate limit");
  require(frames >= static_cast<int>(0.006 / (config.blend_rate_xy_mps * dt)),
          "blend finished faster than its rate limit permits");

  // Short dips below the exit gate are tolerated.
  for (int index = 1; index < config.pnp_exit_frames; ++index, time += dt) {
    // Degraded PnP is bridged with SA + disagreement, not published.
    frame = trackingFrame(time, config.pnp_exit_markers - 1, sa,
                          pnp + cv::Vec3d(0.02, 0.0, 0.0));
    selector.update(frame);
    require(!frame.publication.switched &&
                std::string(frame.publication.reason) ==
                    "pnp_degraded_bridge" &&
                cv::norm(frame.publication.position - pnp) < 1e-9,
            "degraded PnP was published during the exit hysteresis");
  }
  frame = trackingFrame(time, config.pnp_exit_markers - 1, sa,
                        pnp + cv::Vec3d(0.02, 0.0, 0.0));
  selector.update(frame);
  time += dt;
  require(frame.publication.switched &&
              frame.publication.technique ==
                  flsloc::PoseTechnique::SharedAttitude &&
              cv::norm(frame.publication.position - pnp) < 1e-9,
          "release to SA was not bumpless");

  // Re-enter, then lose PnP entirely: SA is published on the same frame
  // with the smoothed disagreement, so the stream has no gap.
  for (int index = 0; index < 400; ++index, time += dt) {
    frame = trackingFrame(time, 30, sa, pnp);
    selector.update(frame);
  }
  require(frame.publication.technique == flsloc::PoseTechnique::Pnp &&
              frame.publication.phase == flsloc::PublicationPhase::Steady,
          "PnP was not re-acquired");
  frame = trackingFrame(time, 30, sa, pnp, false);
  selector.update(frame);
  require(frame.publication.valid &&
              frame.publication.technique ==
                  flsloc::PoseTechnique::SharedAttitude &&
              cv::norm(frame.publication.position - pnp) < 1e-6,
          "rejected PnP did not fall back to SA without a step");

  // Lost resets the stream to plain SA.
  frame.state = flsloc::LocalizerState::Lost;
  selector.update(frame);
  require(frame.publication.phase == flsloc::PublicationPhase::Steady &&
              cv::norm(frame.publication.position - sa) < 1e-12,
          "lost did not reset the publication offset");
}

void testCollapsedPnpReleasesImmediately() {
  flsloc::PublicationConfig config;
  flsloc::PublicationSelector selector(config);
  const double dt = 1.0 / 120.0;
  const cv::Vec3d sa{0.0, 0.0, 1.0};
  const cv::Vec3d pnp{0.004, 0.0, 1.0};
  double time = 0.0;
  flsloc::FrameResult frame;
  for (int index = 0; index < 400; ++index, time += dt) {
    frame = trackingFrame(time, 30, sa, pnp);
    selector.update(frame);
  }
  require(frame.publication.technique == flsloc::PoseTechnique::Pnp &&
              frame.publication.phase == flsloc::PublicationPhase::Steady,
          "PnP was not published in steady state");
  // The subset collapses and PnP jumps 3 cm: release on this frame, and
  // continue from the well-conditioned disagreement, not from the jump.
  frame = trackingFrame(time, config.pnp_release_markers - 1, sa,
                        pnp + cv::Vec3d(0.03, 0.0, 0.0));
  selector.update(frame);
  require(frame.publication.switched &&
              frame.publication.technique ==
                  flsloc::PoseTechnique::SharedAttitude &&
              cv::norm(frame.publication.position - pnp) < 1e-9,
          "collapsed PnP subset was not released without a step");
}

void testInconsistentPnpIsNotPublished() {
  flsloc::PublicationConfig config;
  flsloc::PublicationSelector selector(config);
  const double dt = 1.0 / 120.0;
  for (int index = 0; index < 200; ++index) {
    // PnP alternates by +-3 cm around SA: large count, but inconsistent.
    const double jitter = index % 2 == 0 ? 0.03 : -0.03;
    flsloc::FrameResult frame = trackingFrame(
        index * dt, 40, {0.0, 0.0, 1.0}, {jitter, 0.0, 1.0});
    selector.update(frame);
    require(frame.publication.technique ==
                flsloc::PoseTechnique::SharedAttitude,
            "PnP inconsistent with SA was published");
  }
}

void testPublicationConfig() {
  const auto load = [](const nlohmann::json &overrides) {
    nlohmann::json config =
        nlohmann::json::parse(std::ifstream(FLS_TEST_CONFIG_PATH));
    config["grid_file"] = FLS_TEST_GRID_PATH;
    config.erase("shared_memory_pose_technique");
    config.update(overrides);
    const auto path = std::filesystem::temp_directory_path() /
                      ("flsloc_publication_" +
                       std::to_string(static_cast<long long>(getpid())) +
                       ".json");
    std::ofstream(path) << config.dump();
    try {
      auto loaded = flsloc::loadApplicationConfig(path);
      std::filesystem::remove(path);
      return loaded;
    } catch (...) {
      std::filesystem::remove(path);
      throw;
    }
  };
  require(load(nlohmann::json::object()).publication.mode ==
              flsloc::PublicationMode::Automatic,
          "automatic publication is not the default");
  const auto tuned = load({{"shared_memory_pose_technique", "automatic"},
                           {"pose_technique_selection",
                            {{"pnp_enter_markers", 20},
                             {"pnp_exit_markers", 14}}}});
  require(tuned.publication.pnp_enter_markers == 20 &&
              tuned.publication.pnp_exit_markers == 14,
          "pose_technique_selection was not applied");
  bool rejected = false;
  try {
    load({{"pose_technique_selection",
           {{"pnp_enter_markers", 10}, {"pnp_exit_markers", 14}}}});
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  require(rejected, "exit marker gate above the entry gate was accepted");
}

void testSharedMemoryAbiForYawCorrection() {
  require(flsloc::shared::kMagic == 0x334C5346U,
          "shared-memory magic is not FSL3");
  require(flsloc::shared::kAbiVersion == 3,
          "shared-memory ABI was not bumped for yaw correction");
  require(sizeof(flsloc::shared::Layout) == 1280,
          "yaw correction changed the shared-memory layout size");
  require(offsetof(flsloc::shared::LocalizerBlock, yaw_error) == 88,
          "yaw correction has the wrong localizer-block offset");
  require(offsetof(flsloc::shared::LocalizerBlock, sequence_end) == 104,
          "yaw correction is outside the checksummed payload");
}

template <typename Block>
std::uint32_t sharedChecksum(const Block &block, std::size_t begin,
                             std::size_t end) {
  const auto *bytes = reinterpret_cast<const std::uint8_t *>(&block);
  std::uint32_t value = 2166136261U;
  for (std::size_t index = begin; index < end; ++index) {
    value = (value ^ bytes[index]) * 16777619U;
  }
  return value;
}

void testClosestSharedAttitude() {
  const std::string name =
      "/flsloc_att_" + std::to_string(static_cast<long long>(getpid()));
  shm_unlink(name.c_str());
  const int probe = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (probe < 0 || ftruncate(probe, sizeof(flsloc::shared::Layout)) != 0) {
    if (probe >= 0) {
      close(probe);
      shm_unlink(name.c_str());
    }
    std::cout << "[SKIP] POSIX shared memory unavailable" << std::endl;
    return;
  }
  close(probe);
  shm_unlink(name.c_str());
  flsloc::SharedMemory memory(name);
  const int descriptor = shm_open(name.c_str(), O_RDWR, 0600);
  require(descriptor >= 0, "could not open test shared memory");
  void *raw = mmap(nullptr, sizeof(flsloc::shared::Layout),
                   PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0);
  require(raw != MAP_FAILED, "could not map test shared memory");
  auto &layout = *static_cast<flsloc::shared::Layout *>(raw);

  flsloc::shared::ControllerBlock controller{};
  controller.sequence_begin = 2;
  controller.attitude_sequence = 2;
  controller.landing_tile_i = 3;
  controller.landing_tile_j = 4;
  controller.landing_requested = 1;
  controller.sequence_end = 2;
  controller.checksum = sharedChecksum(
      controller, offsetof(flsloc::shared::ControllerBlock, attitude_sequence),
      offsetof(flsloc::shared::ControllerBlock, sequence_end));
  layout.controller = controller;

  const double degrees_to_radians = std::acos(-1.0) / 180.0;
  auto writeAttitude = [&](std::size_t index, std::uint32_t sequence,
                           double timestamp, double yaw_degrees,
                           std::uint32_t generation, bool negate) {
    flsloc::shared::AttitudeSample sample{};
    sample.sequence_begin = 2;
    sample.sample_sequence = sequence;
    sample.ekf_reset_generation = generation;
    sample.attitude_valid = 1;
    sample.timestamp = timestamp;
    const double half_yaw = 0.5 * yaw_degrees * degrees_to_radians;
    const double sign = negate ? -1.0 : 1.0;
    sample.qz = static_cast<float>(sign * std::sin(half_yaw));
    sample.qw = static_cast<float>(sign * std::cos(half_yaw));
    sample.sequence_end = 2;
    sample.checksum = sharedChecksum(
        sample, offsetof(flsloc::shared::AttitudeSample, sample_sequence),
        offsetof(flsloc::shared::AttitudeSample, sequence_end));
    layout.attitudes[index] = sample;
  };
  const auto yawDegrees = [degrees_to_radians](
                              const flsloc::ControllerInput &input) {
    return std::remainder(
               2.0 * std::atan2(input.quaternion_xyzw[2],
                                input.quaternion_xyzw[3]),
               2.0 * std::acos(-1.0)) /
           degrees_to_radians;
  };
  writeAttitude(0, 1, 10.0, 0.0, 42, false);
  writeAttitude(1, 2, 10.02, 20.0, 42, false);

  const flsloc::ControllerInput closest = memory.readController(10.015);
  require(closest.attitude_valid && closest.attitude_sequence == 2 &&
              closest.ekf_reset_generation == 42 &&
              std::abs(closest.timestamp - 10.02) < 1e-12 &&
              std::abs(yawDegrees(closest) - 20.0) < 1e-5 &&
              !closest.attitude_prediction_applied,
          "shared memory did not select the closest attitude");
  const flsloc::ControllerInput tie = memory.readController(10.01);
  require(tie.attitude_sequence == 2 &&
              std::abs(yawDegrees(tie) - 20.0) < 1e-5 &&
              !tie.attitude_prediction_applied,
          "equidistant shared attitudes did not select the later sample");
  require(tie.landing_requested && tie.landing_tile_i == 3 &&
              tie.landing_tile_j == 4,
          "controller metadata was not read with the attitude history");

  flsloc::SharedMemory predicted(name, true, 0.03);
  const flsloc::ControllerInput interpolated =
      predicted.readController(10.01);
  require(interpolated.alignment.effective_timestamp == 10.01 &&
              interpolated.alignment.bracket_timestamps[0] == 10.0 &&
              interpolated.alignment.bracket_sequences[0] == 1 &&
              interpolated.alignment.bracket_sequences[1] == 2 &&
              std::abs(interpolated.alignment.interpolation_alpha-0.5) < 1e-10,
          "shared attitude interpolation provenance is incomplete");
  require(interpolated.attitude_prediction_applied &&
              interpolated.attitude_sequence == 2 &&
              std::abs(interpolated.timestamp - 10.02) < 1e-12 &&
              std::abs(yawDegrees(interpolated) - 10.0) < 1e-5,
          "shared attitude was not interpolated to the camera timestamp");

  const flsloc::ControllerInput after_newest =
      predicted.readController(10.03);
  require(after_newest.alignment.effective_timestamp == 10.02 &&
              after_newest.alignment.bracket_sequences[0] == 2 &&
              after_newest.alignment.bracket_sequences[1] == 2,
          "nearest attitude provenance incorrectly describes interpolation");
  require(!after_newest.attitude_prediction_applied &&
              after_newest.attitude_sequence == 2 &&
              std::abs(after_newest.timestamp - 10.02) < 1e-12 &&
              std::abs(yawDegrees(after_newest) - 20.0) < 1e-5,
          "camera timestamp after newest sample did not use closest attitude");

  writeAttitude(1, 2, 10.02, 20.0, 42, true);
  const flsloc::ControllerInput antipodal = predicted.readController(10.01);
  require(antipodal.attitude_prediction_applied &&
              std::abs(yawDegrees(antipodal) - 10.0) < 1e-5,
          "attitude interpolation did not use the shortest quaternion arc");

  const flsloc::ControllerInput beyond_bound =
      predicted.readController(10.051);
  require(!beyond_bound.attitude_prediction_applied &&
              std::abs(yawDegrees(beyond_bound) - 20.0) < 1e-5,
          "camera timestamp after newest sample did not keep closest attitude");

  writeAttitude(0, 1, 10.0, 0.0, 41, false);
  writeAttitude(1, 2, 10.02, 20.0, 42, false);
  const flsloc::ControllerInput reset_boundary =
      predicted.readController(10.01);
  require(!reset_boundary.attitude_prediction_applied &&
              reset_boundary.ekf_reset_generation == 42 &&
              std::abs(yawDegrees(reset_boundary) - 20.0) < 1e-5,
          "attitude prediction crossed an EKF reset generation");

  writeAttitude(0, 1, 9.98, 0.0, 42, false);
  const flsloc::ControllerInput excessive_gap =
      predicted.readController(10.001);
  require(!excessive_gap.attitude_prediction_applied &&
              std::abs(yawDegrees(excessive_gap) - 20.0) < 1e-5,
          "attitude interpolation crossed an excessive sample gap");

  flsloc::FrameResult frame;
  frame.frame_id = 12;
  frame.timestamp = 100.0;
  frame.state = flsloc::LocalizerState::HyperGridTracking;
  frame.source = flsloc::PoseSource::HyperGrid;
  frame.attitude_valid = true;
  frame.poses.shared_attitude.valid = true;
  frame.poses.shared_attitude.accepted = true;
  frame.poses.shared_attitude.drone_rpy[2] = 0.2;
  frame.poses.pnp.valid = true;
  frame.poses.pnp.accepted = true;
  frame.poses.pnp.drone_rpy[2] = 0.1;
  frame.poses.pnp.reprojection_rms = 0.3;
  frame.pnp_matched.resize(2);
  frame.pnp_matched[0].image = {10.0F, 20.0F};
  frame.pnp_matched[1].image = {110.0F, 100.0F};
  // SA's smaller subset must not change the PnP yaw-correction inputs.
  frame.shared_attitude_matched = {frame.pnp_matched[0]};
  memory.publish(frame);
  const flsloc::shared::LocalizerBlock published = layout.localizer;
  require(published.yaw_error_valid == 1,
          "valid synchronized PnP yaw was not published");
  require(std::abs(published.yaw_error - 0.1F) < 1e-6F,
          "published yaw error has the wrong sign");
  require(std::abs(published.pnp_reprojection_rms - 0.3F) < 1e-6F,
          "published PnP reprojection RMS is wrong");
  require(std::abs(published.pnp_image_span_px - 80.0F) < 1e-6F,
          "published PnP image span is wrong");
  require(published.feature_count == 2,
          "feature_count must describe the PnP correspondence set");
  require(published.checksum ==
              sharedChecksum(
                  published,
                  offsetof(flsloc::shared::LocalizerBlock, pose_sequence),
                  offsetof(flsloc::shared::LocalizerBlock, sequence_end)),
          "yaw correction is not covered by the localizer checksum");

  frame.state = flsloc::LocalizerState::LandingTracking;
  memory.publish(frame);
  require(layout.localizer.yaw_error_valid == 0,
          "yaw correction remained enabled outside HyperGrid tracking");

  munmap(raw, sizeof(flsloc::shared::Layout));
  close(descriptor);
  shm_unlink(name.c_str());
}

} // namespace

int main() try {
  const flsloc::GridMap map = flsloc::GridMap::load(FLS_TEST_GRID_PATH);
  testGrid(map);
  testBlink(map);
  testPose(map);
  testPnpRefinement();
  testBootstrapPnpWithMapOffset();
  testPnpSolverChoices();
  testPnpCorrespondenceLimit();
  testPosePointSelectionHysteresis();
  testTakeoffAttitudeAcquisition(map);
  testProcessingCrop(map);
  testHyperGrid(map);
  testTrajectory();
  testOrientationErrorModel();
  testOutputTag();
  testMaximumPosePointsBound();
  testTechniqueSpecificSelection();
  testAttitudePredictionConfig();
  testDroneCalibration();
  testPositionCorrection();
  testLogIncludesGitVersion(map);
  testCameraSequenceProgress();
  testPublicationModes();
  testAutomaticPublicationSwitchIsBumpless();
  testCollapsedPnpReleasesImmediately();
  testInconsistentPnpIsNotPublished();
  testPublicationConfig();
  testSharedMemoryAbiForYawCorrection();
  testClosestSharedAttitude();
  std::cout << "all high-rate localizer tests passed" << std::endl;
  return 0;
} catch (const std::exception &error) {
  std::cerr << "test failure: " << error.what() << std::endl;
  return 1;
}

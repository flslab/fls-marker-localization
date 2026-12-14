#include "fls_localizer/pose_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>

namespace flsloc {
namespace {

struct PnpSolverDefinition {
  int opencv_method;
  std::size_t minimum_correspondences;
  std::size_t maximum_correspondences;
};

PnpSolverDefinition definitionFor(PnpSolver solver) {
  switch (solver) {
  case PnpSolver::Ippe:
    return {cv::SOLVEPNP_IPPE, 4, 0};
  case PnpSolver::Sqpnp:
    return {cv::SOLVEPNP_SQPNP, 3, 0};
  case PnpSolver::Iterative:
    return {cv::SOLVEPNP_ITERATIVE, 4, 0};
  case PnpSolver::Epnp:
    return {cv::SOLVEPNP_EPNP, 4, 0};
  case PnpSolver::Ap3p:
    return {cv::SOLVEPNP_AP3P, 4, 4};
  }
  return {cv::SOLVEPNP_SQPNP, 3, 0};
}

cv::Matx33d matx(const cv::Mat &value) {
  cv::Mat converted;
  value.convertTo(converted, CV_64F);
  cv::Matx33d result;
  std::copy(converted.ptr<double>(), converted.ptr<double>() + 9, result.val);
  return result;
}

void correspondences(const std::vector<MatchedPoint> &matches,
                     std::vector<cv::Point3f> &object_points,
                     std::vector<cv::Point2f> &image_points) {
  object_points.clear();
  image_points.clear();
  object_points.reserve(matches.size());
  image_points.reserve(matches.size());
  for (const MatchedPoint &match : matches) {
    object_points.push_back(match.world);
    image_points.push_back(match.image);
  }
}

} // namespace

std::optional<cv::Vec4d> normalizeQuaternion(const cv::Vec4d &xyzw) {
  double norm_squared = 0.0;
  for (double value : xyzw.val) {
    if (!std::isfinite(value)) {
      return std::nullopt;
    }
    norm_squared += value * value;
  }
  if (norm_squared < 1e-18) {
    return std::nullopt;
  }
  return xyzw * (1.0 / std::sqrt(norm_squared));
}

std::optional<cv::Matx33d> rotationFromQuaternion(const cv::Vec4d &xyzw) {
  const auto q = normalizeQuaternion(xyzw);
  if (!q) {
    return std::nullopt;
  }
  const double x = (*q)[0];
  const double y = (*q)[1];
  const double z = (*q)[2];
  const double w = (*q)[3];
  return cv::Matx33d(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),
                     2.0 * (x * z + w * y), 2.0 * (x * y + w * z),
                     1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
                     2.0 * (x * z - w * y), 2.0 * (y * z + w * x),
                     1.0 - 2.0 * (x * x + y * y));
}

cv::Vec4d quaternionFromRotation(const cv::Matx33d &rotation) {
  cv::Vec4d quaternion{};
  const double trace = rotation(0, 0) + rotation(1, 1) + rotation(2, 2);
  if (trace > 0.0) {
    const double scale = std::sqrt(trace + 1.0) * 2.0;
    quaternion[3] = 0.25 * scale;
    quaternion[0] = (rotation(2, 1) - rotation(1, 2)) / scale;
    quaternion[1] = (rotation(0, 2) - rotation(2, 0)) / scale;
    quaternion[2] = (rotation(1, 0) - rotation(0, 1)) / scale;
  } else if (rotation(0, 0) > rotation(1, 1) &&
             rotation(0, 0) > rotation(2, 2)) {
    const double scale =
        std::sqrt(1.0 + rotation(0, 0) - rotation(1, 1) - rotation(2, 2)) * 2.0;
    quaternion[3] = (rotation(2, 1) - rotation(1, 2)) / scale;
    quaternion[0] = 0.25 * scale;
    quaternion[1] = (rotation(0, 1) + rotation(1, 0)) / scale;
    quaternion[2] = (rotation(0, 2) + rotation(2, 0)) / scale;
  } else if (rotation(1, 1) > rotation(2, 2)) {
    const double scale =
        std::sqrt(1.0 + rotation(1, 1) - rotation(0, 0) - rotation(2, 2)) * 2.0;
    quaternion[3] = (rotation(0, 2) - rotation(2, 0)) / scale;
    quaternion[0] = (rotation(0, 1) + rotation(1, 0)) / scale;
    quaternion[1] = 0.25 * scale;
    quaternion[2] = (rotation(1, 2) + rotation(2, 1)) / scale;
  } else {
    const double scale =
        std::sqrt(1.0 + rotation(2, 2) - rotation(0, 0) - rotation(1, 1)) * 2.0;
    quaternion[3] = (rotation(1, 0) - rotation(0, 1)) / scale;
    quaternion[0] = (rotation(0, 2) + rotation(2, 0)) / scale;
    quaternion[1] = (rotation(1, 2) + rotation(2, 1)) / scale;
    quaternion[2] = 0.25 * scale;
  }
  return *normalizeQuaternion(quaternion);
}

cv::Vec3d rpyFromRotation(const cv::Matx33d &rotation) {
  const double sy = std::hypot(rotation(0, 0), rotation(1, 0));
  if (sy < 1e-9) {
    return {std::atan2(-rotation(1, 2), rotation(1, 1)),
            std::atan2(-rotation(2, 0), sy), 0.0};
  }
  return {std::atan2(rotation(2, 1), rotation(2, 2)),
          std::atan2(-rotation(2, 0), sy),
          std::atan2(rotation(1, 0), rotation(0, 0))};
}

PoseSolver::PoseSolver(const ApplicationConfig &config)
    : camera_matrix_(config.calibration.camera_matrix.clone()),
      distortion_(config.calibration.distortion.clone()),
      pnp_solver_(config.tracking.pnp_solver),
      shared_attitude_max_points_(config.tracking.shared_attitude_max_points),
      pnp_max_points_(config.tracking.pnp_max_points),
      pose_point_hysteresis_px_(config.tracking.pose_point_hysteresis_px),
      frame_center_((static_cast<float>(config.camera.width) - 1.0F) * 0.5F,
                    (static_cast<float>(config.camera.height) - 1.0F) * 0.5F),
      camera_to_drone_(config.camera_to_drone_rotation),
      camera_position_drone_(config.camera_position_drone_flu),
      correction_(config.pose_correction) {}

std::optional<cv::Matx33d> PoseSolver::sharedAttitudeDroneToGrid(
    const cv::Vec4d &drone_quaternion_xyzw) const {
  const auto drone_to_world = rotationFromQuaternion(drone_quaternion_xyzw);
  if (!drone_to_world) {
    return std::nullopt;
  }
  if (!correction_.applied) {
    return *drone_to_world;
  }
  return correction_.world_rotation.t() * (*drone_to_world) *
         correction_.sa_attitude_rotation;
}

cv::Matx33d PoseSolver::worldToCameraFromDrone(
    const cv::Vec4d &drone_quaternion_xyzw) const {
  const auto drone_to_grid = sharedAttitudeDroneToGrid(drone_quaternion_xyzw);
  return camera_to_drone_.t() * drone_to_grid->t();
}

std::vector<MatchedPoint>
PoseSolver::selectMatches(const std::vector<MatchedPoint> &matches,
                          PoseTechnique technique,
                          bool apply_hysteresis) const {
  const bool pnp = technique == PoseTechnique::Pnp;
  const auto &previous = previous_pose_points_[static_cast<std::size_t>(technique)];
  const PnpSolverDefinition definition = definitionFor(pnp_solver_);
  std::size_t maximum_correspondences =
      pnp ? pnp_max_points_ : shared_attitude_max_points_;
  if (pnp && definition.maximum_correspondences != 0) {
    maximum_correspondences =
        std::min(maximum_correspondences, definition.maximum_correspondences);
  }

  std::vector<MatchedPoint> selected;
  if (matches.size() <= maximum_correspondences) {
    selected = matches;
  } else {
    std::vector<std::size_t> indices(matches.size());
    for (std::size_t index = 0; index < indices.size(); ++index) {
      indices[index] = index;
    }
    const auto markerKey = [](const MatchedPoint &match) {
      return MarkerKey{match.id,     match.grid_x, match.grid_y,
                       match.tile_i, match.tile_j, match.local_i,
                       match.local_j};
    };
    const auto distanceFromCenter = [this, &matches, &markerKey, &previous,
                                     apply_hysteresis](std::size_t index) {
      const cv::Point2f delta = matches[index].image - frame_center_;
      float distance = cv::norm(delta);
      // This is a spatial Schmitt trigger, not a time hold. A fast movement
      // still replaces a point immediately once the distance gap exceeds the
      // configured pixel margin.
      if (apply_hysteresis &&
          previous.contains(markerKey(matches[index]))) {
        distance -= static_cast<float>(pose_point_hysteresis_px_);
      }
      return distance;
    };
    const auto middle =
        indices.begin() +
        static_cast<std::ptrdiff_t>(maximum_correspondences);
    std::partial_sort(
        indices.begin(), middle, indices.end(),
        [&distanceFromCenter](std::size_t left, std::size_t right) {
          const float left_distance = distanceFromCenter(left);
          const float right_distance = distanceFromCenter(right);
          return left_distance == right_distance
                     ? left < right
                     : left_distance < right_distance;
        });
    selected.reserve(maximum_correspondences);
    for (auto index = indices.begin(); index != middle; ++index) {
      selected.push_back(matches[*index]);
    }
  }

  // AP3P uses the first three points as its minimal control set. Keep the four
  // closest markers, but order a non-collinear triplet first when possible.
  if (pnp && pnp_solver_ == PnpSolver::Ap3p) {
    for (std::size_t first = 0; first < selected.size(); ++first) {
      for (std::size_t second = first + 1; second < selected.size(); ++second) {
        for (std::size_t third = second + 1; third < selected.size(); ++third) {
          const cv::Point3f &origin = selected[first].world;
          const cv::Point3f &point_a = selected[second].world;
          const cv::Point3f &point_b = selected[third].world;
          const cv::Vec3d a(point_a.x - origin.x, point_a.y - origin.y,
                            point_a.z - origin.z);
          const cv::Vec3d b(point_b.x - origin.x, point_b.y - origin.y,
                            point_b.z - origin.z);
          if (cv::norm(a.cross(b)) <= 1e-12) {
            continue;
          }
          std::vector<MatchedPoint> ordered{selected[first], selected[second],
                                            selected[third]};
          for (std::size_t index = 0; index < selected.size(); ++index) {
            if (index != first && index != second && index != third) {
              ordered.push_back(selected[index]);
              return ordered;
            }
          }
        }
      }
    }
  }
  return selected;
}

void PoseSolver::rememberSelection(const std::vector<MatchedPoint> &matches,
                                   PoseTechnique technique) {
  auto &previous = previous_pose_points_[static_cast<std::size_t>(technique)];
  previous.clear();
  for (const MatchedPoint &match : matches) {
    previous.emplace(
        match.id, match.grid_x, match.grid_y, match.tile_i, match.tile_j,
        match.local_i, match.local_j);
  }
}

void PoseSolver::resetSelection() {
  for (auto &previous : previous_pose_points_) {
    previous.clear();
  }
}

std::optional<PoseSolver::PnpCandidate>
PoseSolver::selectPnpCandidate(const std::vector<cv::Point3f> &object_points,
                               const std::vector<cv::Point2f> &image_points,
                               double expected_distance) const {
  const PnpSolverDefinition definition = definitionFor(pnp_solver_);
  if (object_points.size() < definition.minimum_correspondences ||
      (definition.maximum_correspondences != 0 &&
       object_points.size() != definition.maximum_correspondences) ||
      object_points.size() != image_points.size()) {
    return std::nullopt;
  }
  // A small tile far from the map origin can leave IPPE/LM in a poor local
  // minimum. Solve around the centroid and convert back before pose checks.
  cv::Vec3d origin{};
  std::vector<cv::Point3f> centered_points;
  if (pnp_solver_ == PnpSolver::Ippe) {
    for (const auto &point : object_points) {
      origin += cv::Vec3d(point.x, point.y, point.z);
    }
    origin *= 1.0 / static_cast<double>(object_points.size());
    centered_points.reserve(object_points.size());
    for (const auto &point : object_points) {
      centered_points.emplace_back(point.x - origin[0], point.y - origin[1],
                                   point.z - origin[2]);
    }
  }
  const auto &solve_points =
      centered_points.empty() ? object_points : centered_points;
  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;
  int count = 0;
  try {
    count = cv::solvePnPGeneric(
        solve_points, image_points, camera_matrix_, distortion_, rvecs, tvecs,
        false, static_cast<cv::SolvePnPMethod>(definition.opencv_method));
  } catch (const cv::Exception &) {
    return std::nullopt;
  }
  if (count <= 0) {
    return std::nullopt;
  }

  std::optional<PnpCandidate> best;
  const std::size_t candidate_count = std::min(rvecs.size(), tvecs.size());
  for (std::size_t index = 0; index < candidate_count; ++index) {
    cv::Mat refined_rvec;
    cv::Mat refined_tvec;
    rvecs[index].convertTo(refined_rvec, CV_64F);
    tvecs[index].convertTo(refined_tvec, CV_64F);
    try {
      cv::solvePnPRefineLM(solve_points, image_points, camera_matrix_,
                           distortion_, refined_rvec, refined_tvec);
    } catch (const cv::Exception &) {
      continue;
    }

    cv::Mat rotation_mat;
    cv::Rodrigues(refined_rvec, rotation_mat);
    const cv::Matx33d rotation = matx(rotation_mat);
    const cv::Vec3d translation =
        cv::Vec3d(refined_tvec.at<double>(0), refined_tvec.at<double>(1),
                  refined_tvec.at<double>(2)) - rotation * origin;
    const cv::Vec3d camera_position = -(rotation.t() * translation);
    if (!std::isfinite(camera_position[2]) ||
        camera_position[2] <= object_points.front().z) {
      continue;
    }
    bool positive_depth = true;
    for (const cv::Point3f &point : object_points) {
      const cv::Vec3d camera =
          rotation * cv::Vec3d(point.x, point.y, point.z) + translation;
      positive_depth = positive_depth && camera[2] > 1e-6;
    }
    if (!positive_depth) {
      continue;
    }
    PnpCandidate candidate;
    candidate.rotation = rotation;
    candidate.tvec = translation;
    candidate.reprojection_rms =
        reprojectionRms(object_points, image_points, rotation, translation);
    candidate.cost = candidate.reprojection_rms;
    if (expected_distance > 0.0) {
      candidate.cost +=
          10.0 *
          std::abs((camera_position[2] - object_points.front().z) -
                   expected_distance) /
          expected_distance;
    }
    if (!best || candidate.cost < best->cost) {
      best = candidate;
    }
  }
  return best;
}

bool PoseSolver::translationForRotation(
    const std::vector<cv::Point3f> &object_points,
    const std::vector<cv::Point2f> &image_points, const cv::Matx33d &rotation,
    cv::Vec3d &translation) const {
  if (object_points.size() < 2 || object_points.size() != image_points.size()) {
    return false;
  }
  std::vector<cv::Point2f> normalized;
  cv::undistortPoints(image_points, normalized, camera_matrix_, distortion_);
  cv::Mat coefficients(static_cast<int>(object_points.size() * 2), 3, CV_64F);
  cv::Mat values(static_cast<int>(object_points.size() * 2), 1, CV_64F);
  for (std::size_t index = 0; index < object_points.size(); ++index) {
    const cv::Point3f &point = object_points[index];
    const cv::Vec3d rotated = rotation * cv::Vec3d(point.x, point.y, point.z);
    const double u = normalized[index].x;
    const double v = normalized[index].y;
    const int row = static_cast<int>(index * 2);
    coefficients.at<double>(row, 0) = 1.0;
    coefficients.at<double>(row, 1) = 0.0;
    coefficients.at<double>(row, 2) = -u;
    values.at<double>(row) = u * rotated[2] - rotated[0];
    coefficients.at<double>(row + 1, 0) = 0.0;
    coefficients.at<double>(row + 1, 1) = 1.0;
    coefficients.at<double>(row + 1, 2) = -v;
    values.at<double>(row + 1) = v * rotated[2] - rotated[1];
  }
  cv::Mat solved;
  if (!cv::solve(coefficients, values, solved, cv::DECOMP_SVD)) {
    return false;
  }
  translation = {solved.at<double>(0), solved.at<double>(1),
                 solved.at<double>(2)};
  return cv::checkRange(solved);
}

double
PoseSolver::reprojectionRms(const std::vector<cv::Point3f> &object_points,
                            const std::vector<cv::Point2f> &image_points,
                            const cv::Matx33d &rotation,
                            const cv::Vec3d &translation) const {
  cv::Vec3d rvec;
  cv::Rodrigues(rotation, rvec);
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, rvec, translation, camera_matrix_,
                    distortion_, projected);
  double sum = 0.0;
  for (std::size_t index = 0; index < projected.size(); ++index) {
    const cv::Point2f delta = projected[index] - image_points[index];
    sum += delta.dot(delta);
  }
  return projected.empty()
             ? std::numeric_limits<double>::infinity()
             : std::sqrt(sum / static_cast<double>(projected.size()));
}

PoseSolution PoseSolver::makeSolution(const cv::Matx33d &world_to_camera,
                                      const cv::Vec3d &translation,
                                      const cv::Matx33d &drone_to_world,
                                      const cv::Vec3d &camera_position_drone,
                                      std::string solver,
                                      double reprojection_rms) const {
  PoseSolution result;
  result.solver = std::move(solver);
  result.tvec_world_to_camera = translation;
  result.world_to_camera_rotation = world_to_camera;
  result.marker_rpy_camera = rpyFromRotation(world_to_camera);
  result.camera_position_world = -(world_to_camera.t() * translation);
  result.drone_position_world =
      result.camera_position_world - drone_to_world * camera_position_drone;
  const cv::Matx33d camera_to_world = world_to_camera.t();
  result.camera_rpy = rpyFromRotation(camera_to_world);
  result.drone_rpy = rpyFromRotation(drone_to_world);
  result.drone_quaternion_xyzw = quaternionFromRotation(drone_to_world);
  result.grid_drone_position = result.drone_position_world;
  result.grid_drone_quaternion_xyzw = result.drone_quaternion_xyzw;
  result.camera_to_plane_distance = result.camera_position_world[2];
  result.reprojection_rms = reprojection_rms;
  result.valid = std::isfinite(reprojection_rms) &&
                 cv::checkRange(cv::Mat(result.camera_position_world)) &&
                 result.camera_to_plane_distance > 0.0;
  return result;
}

PoseSolution PoseSolver::solveInitial(const std::vector<MatchedPoint> &matches,
                                      double expected_distance) const {
  return solveWithPnp(matches, expected_distance);
}

PoseSolution PoseSolver::solveWithPnp(const std::vector<MatchedPoint> &matches,
                                      double expected_distance) const {
  const std::vector<MatchedPoint> selected = selectMatchesForPnp(matches);
  std::vector<cv::Point3f> object_points;
  std::vector<cv::Point2f> image_points;
  correspondences(selected, object_points, image_points);
  const auto candidate =
      selectPnpCandidate(object_points, image_points, expected_distance);
  if (candidate) {
    const cv::Matx33d camera_to_world = candidate->rotation.t();
    const cv::Matx33d drone_to_world = camera_to_world * camera_to_drone_.t();
    PoseSolution result =
        makeSolution(candidate->rotation, candidate->tvec, drone_to_world,
                     camera_position_drone_,
                     std::string(toString(pnp_solver_)) + "_refined_lm",
                     candidate->reprojection_rms);
    if (correction_.applied) {
      // T_WO = A * T_GO * B: world registration and PnP body correction.
      const cv::Matx33d &a = correction_.world_rotation;
      const cv::Matx33d corrected = a * drone_to_world * correction_.pnp_body_rotation;
      result.drone_position_world =
          a * (result.grid_drone_position +
               drone_to_world * correction_.pnp_body_translation) +
          correction_.world_translation;
      result.drone_rpy = rpyFromRotation(corrected);
      result.drone_quaternion_xyzw = quaternionFromRotation(corrected);
      result.correction_applied = true;
    }
    return result;
  }
  return {};
}

PoseSolution
PoseSolver::solveWithAttitude(const std::vector<MatchedPoint> &matches,
                              const cv::Vec4d &drone_quaternion_xyzw) const {
  const auto drone_to_world = rotationFromQuaternion(drone_quaternion_xyzw);
  if (!drone_to_world) {
    return {};
  }
  const cv::Matx33d drone_to_grid = *sharedAttitudeDroneToGrid(drone_quaternion_xyzw);
  const cv::Matx33d expected_rotation =
      camera_to_drone_.t() * drone_to_grid.t();
  std::vector<cv::Point3f> object_points;
  std::vector<cv::Point2f> image_points;
  correspondences(matches, object_points, image_points);

  cv::Vec3d translation;
  if (!translationForRotation(object_points, image_points, expected_rotation,
                              translation)) {
    return {};
  }
  const double error = reprojectionRms(object_points, image_points,
                                       expected_rotation, translation);
  if (!correction_.applied) {
    return makeSolution(expected_rotation, translation, *drone_to_world,
                        camera_position_drone_, "known_rotation", error);
  }
  PoseSolution result = makeSolution(
      expected_rotation, translation, drone_to_grid,
      camera_position_drone_ + correction_.sa_lever_correction,
      "known_rotation", error);
  // Published SA keeps the controller attitude; only the position moves into W.
  result.drone_position_world =
      correction_.world_rotation * result.grid_drone_position +
      correction_.world_translation;
  result.drone_rpy = rpyFromRotation(*drone_to_world);
  result.drone_quaternion_xyzw = quaternionFromRotation(*drone_to_world);
  result.correction_applied = true;
  return result;
}

} // namespace flsloc

#pragma once

#include "fls_localizer/config.hpp"
#include "fls_localizer/types.hpp"

#include <opencv2/core.hpp>
#include <array>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

namespace flsloc {

std::optional<cv::Vec4d> normalizeQuaternion(const cv::Vec4d &xyzw);
std::optional<cv::Matx33d> rotationFromQuaternion(const cv::Vec4d &xyzw);
cv::Vec4d quaternionFromRotation(const cv::Matx33d &rotation);
cv::Vec3d rpyFromRotation(const cv::Matx33d &rotation);

class PoseSolver {
public:
  explicit PoseSolver(const ApplicationConfig &config);

  PoseSolution solveInitial(const std::vector<MatchedPoint> &matches,
                            double expected_distance) const;
  PoseSolution solveWithPnp(const std::vector<MatchedPoint> &matches,
                            double expected_distance = -1.0) const;
  PoseSolution solveWithAttitude(const std::vector<MatchedPoint> &matches,
                                 const cv::Vec4d &drone_quaternion_xyzw) const;

  // Center-nearest subset for one technique, with per-technique hysteresis.
  std::vector<MatchedPoint>
  selectMatches(const std::vector<MatchedPoint> &matches,
                PoseTechnique technique, bool apply_hysteresis = true) const;
  std::vector<MatchedPoint>
  selectMatchesForPnp(const std::vector<MatchedPoint> &matches,
                      bool apply_hysteresis = true) const {
    return selectMatches(matches, PoseTechnique::Pnp, apply_hysteresis);
  }
  std::vector<MatchedPoint>
  selectMatchesForSharedAttitude(const std::vector<MatchedPoint> &matches,
                                 bool apply_hysteresis = true) const {
    return selectMatches(matches, PoseTechnique::SharedAttitude,
                         apply_hysteresis);
  }
  void rememberSelection(const std::vector<MatchedPoint> &matches,
                         PoseTechnique technique = PoseTechnique::Pnp);
  void resetSelection();

  cv::Matx33d
  worldToCameraFromDrone(const cv::Vec4d &drone_quaternion_xyzw) const;
  const cv::Matx33d &cameraToDroneRotation() const { return camera_to_drone_; }

private:
  struct PnpCandidate {
    cv::Vec3d tvec{};
    cv::Matx33d rotation = cv::Matx33d::eye();
    double reprojection_rms = 0.0;
    double cost = 0.0;
  };

  std::optional<PnpCandidate>
  selectPnpCandidate(const std::vector<cv::Point3f> &object_points,
                     const std::vector<cv::Point2f> &image_points,
                     double expected_distance) const;
  bool translationForRotation(const std::vector<cv::Point3f> &object_points,
                              const std::vector<cv::Point2f> &image_points,
                              const cv::Matx33d &rotation,
                              cv::Vec3d &translation) const;
  double reprojectionRms(const std::vector<cv::Point3f> &object_points,
                         const std::vector<cv::Point2f> &image_points,
                         const cv::Matx33d &rotation,
                         const cv::Vec3d &translation) const;
  PoseSolution makeSolution(const cv::Matx33d &world_to_camera,
                            const cv::Vec3d &translation,
                            const cv::Matx33d &drone_to_world,
                            const cv::Vec3d &camera_position_drone,
                            std::string solver, double reprojection_rms) const;
  // Grid-frame drone attitude used by shared attitude: A_R^T * R_W_fc * C.
  std::optional<cv::Matx33d>
  sharedAttitudeDroneToGrid(const cv::Vec4d &drone_quaternion_xyzw) const;

  cv::Mat camera_matrix_;
  cv::Mat distortion_;
  PnpSolver pnp_solver_;
  std::size_t shared_attitude_max_points_;
  std::size_t pnp_max_points_;
  double pose_point_hysteresis_px_;
  cv::Point2f frame_center_;
  cv::Matx33d camera_to_drone_;
  cv::Vec3d camera_position_drone_;
  PositionCorrection position_correction_;
  using MarkerKey = std::tuple<int, int, int, int, int, int, int>;
  std::array<std::set<MarkerKey>, 2> previous_pose_points_;
};

} // namespace flsloc

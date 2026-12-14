#pragma once

#include "fls_localizer/config.hpp"
#include "fls_localizer/types.hpp"

#include <opencv2/core.hpp>
#include <vector>

namespace flsloc {

// Smaller side of the image-space bounding box of a correspondence set.
float imageSpan(const std::vector<MatchedPoint> &matched);

// Chooses, per frame, which accepted tracking pose is sent to the controller.
//
// Automatic mode publishes PnP while its own subset is large and well
// conditioned, and shared attitude otherwise. Both poses are solved every
// tracking frame, so their corrected disagreement d = p_pnp - p_sa is
// observed continuously. A technique change is bumpless: the published
// position keeps an offset equal to the disagreement at the change, and that
// offset is then reduced to zero at a bounded rate.
//
// update() is O(1) and allocation-free.
class PublicationSelector {
public:
  explicit PublicationSelector(const PublicationConfig &config);

  void update(FrameResult &result);
  void reset();

private:
  bool pnpQualifies(const FrameResult &result, std::size_t minimum_markers) const;
  void observeDisagreement(const FrameResult &result);
  void switchTo(PoseTechnique technique, const char *reason);
  void bleedOffset(double timestamp);

  PublicationConfig config_;
  PoseTechnique active_ = PoseTechnique::SharedAttitude;
  cv::Vec3d offset_{};
  double last_timestamp_ = -1.0;
  int qualified_frames_ = 0;
  int disqualified_frames_ = 0;
  // Exponential estimate of d = p_pnp - p_sa and of its spread.
  bool disagreement_ready_ = false;
  cv::Vec3d disagreement_mean_{};
  double disagreement_variance_ = 0.0;
  const char *last_switch_reason_ = "";
};

} // namespace flsloc

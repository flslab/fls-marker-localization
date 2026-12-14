#include "fls_localizer/publication.hpp"

#include <algorithm>
#include <cmath>

namespace flsloc {
namespace {

bool tracking(LocalizerState state) {
  switch (state) {
  case LocalizerState::TakeoffTracking:
  case LocalizerState::HyperGridAcquire:
  case LocalizerState::HyperGridTracking:
  case LocalizerState::LandingAcquire:
  case LocalizerState::LandingTracking:
    return true;
  default:
    return false;
  }
}

// Shortens `value` by at most `step` without changing its direction.
template <int N> void shrink(cv::Vec<double, N> &value, double step) {
  const double length = cv::norm(value);
  if (length <= step || length <= 0.0) {
    value = cv::Vec<double, N>::zeros();
  } else {
    value *= (length - step) / length;
  }
}

PoseTechnique defaultTechnique(PublicationMode mode) {
  return mode == PublicationMode::Pnp ? PoseTechnique::Pnp
                                      : PoseTechnique::SharedAttitude;
}

} // namespace

const char *toString(PublicationPhase phase) {
  return phase == PublicationPhase::Blending ? "blending" : "steady";
}

float imageSpan(const std::vector<MatchedPoint> &matched) {
  if (matched.size() < 2) {
    return 0.0F;
  }
  float minimum_x = matched.front().image.x;
  float maximum_x = minimum_x;
  float minimum_y = matched.front().image.y;
  float maximum_y = minimum_y;
  for (const MatchedPoint &point : matched) {
    minimum_x = std::min(minimum_x, point.image.x);
    maximum_x = std::max(maximum_x, point.image.x);
    minimum_y = std::min(minimum_y, point.image.y);
    maximum_y = std::max(maximum_y, point.image.y);
  }
  return std::min(maximum_x - minimum_x, maximum_y - minimum_y);
}

PublicationSelector::PublicationSelector(const PublicationConfig &config)
    : config_(config) {
  reset();
}

void PublicationSelector::reset() {
  active_ = defaultTechnique(config_.mode);
  offset_ = {};
  last_timestamp_ = -1.0;
  qualified_frames_ = 0;
  disqualified_frames_ = 0;
  disagreement_ready_ = false;
  disagreement_mean_ = {};
  disagreement_variance_ = 0.0;
  last_switch_reason_ = "";
}

bool PublicationSelector::pnpQualifies(const FrameResult &result,
                                       std::size_t minimum_markers) const {
  const PoseSolution &pnp = result.poses.pnp;
  return pnp.accepted && result.pnp_matched.size() >= minimum_markers &&
         pnp.reprojection_rms <= config_.pnp_max_reprojection_px &&
         imageSpan(result.pnp_matched) >= config_.pnp_min_image_span_px;
}

void PublicationSelector::observeDisagreement(const FrameResult &result) {
  // Only well-conditioned PnP frames describe the disagreement that a
  // technique change must carry; degraded frames would anchor it to noise.
  const PoseSolution &sa = result.poses.shared_attitude;
  const PoseSolution &pnp = result.poses.pnp;
  if (!sa.accepted || !pnpQualifies(result, config_.pnp_exit_markers)) {
    return;
  }
  const cv::Vec3d difference =
      pnp.drone_position_world - sa.drone_position_world;
  if (!disagreement_ready_) {
    disagreement_mean_ = difference;
    disagreement_variance_ = 0.0;
    disagreement_ready_ = true;
    return;
  }
  const double alpha = config_.disagreement_smoothing;
  const cv::Vec3d delta = difference - disagreement_mean_;
  disagreement_mean_ += alpha * delta;
  disagreement_variance_ =
      (1.0 - alpha) * (disagreement_variance_ + alpha * delta.dot(delta));
}

void PublicationSelector::bleedOffset(double timestamp) {
  const double elapsed =
      last_timestamp_ < 0.0 ? 0.0
                            : std::clamp(timestamp - last_timestamp_, 0.0, 0.1);
  last_timestamp_ = timestamp;
  if (elapsed <= 0.0 || offset_ == cv::Vec3d{}) {
    return;
  }
  cv::Vec2d horizontal{offset_[0], offset_[1]};
  shrink(horizontal, config_.blend_rate_xy_mps * elapsed);
  cv::Vec<double, 1> vertical{offset_[2]};
  shrink(vertical, config_.blend_rate_z_mps * elapsed);
  offset_ = {horizontal[0], horizontal[1], vertical[0]};
}

void PublicationSelector::update(FrameResult &result) {
  Publication &out = result.publication;
  out = Publication{};
  out.automatic = config_.mode == PublicationMode::Automatic;
  const LocalizerState state = result.state;

  if (state == LocalizerState::Starting ||
      state == LocalizerState::MyGridDecoding ||
      state == LocalizerState::InitialPoseReady) {
    // The bootstrap PnP pose initializes the controller EKF; no published
    // stream exists yet to keep continuous with.
    reset();
    const PoseSolution &pnp = result.poses.pnp;
    out.technique = PoseTechnique::Pnp;
    if (state == LocalizerState::InitialPoseReady && pnp.accepted) {
      out.valid = true;
      out.position = pnp.drone_position_world;
      out.quaternion_xyzw = pnp.drone_quaternion_xyzw;
      out.reprojection_rms = pnp.reprojection_rms;
    }
    out.reason = "bootstrap";
    return;
  }
  if (!tracking(state)) {
    // Lost/Fault break the published stream; start again from the default.
    reset();
  }

  bleedOffset(result.timestamp);
  observeDisagreement(result);
  const PoseSolution &sa = result.poses.shared_attitude;
  const PoseSolution &pnp = result.poses.pnp;
  const double spread = std::sqrt(disagreement_variance_);
  bool bridging = false;

  if (out.automatic && tracking(state)) {
    if (active_ == PoseTechnique::SharedAttitude) {
      const bool qualified =
          pnpQualifies(result, config_.pnp_enter_markers) && sa.accepted &&
          disagreement_ready_ && spread <= config_.max_disagreement_spread_m;
      qualified_frames_ = qualified ? qualified_frames_ + 1 : 0;
      out.pnp_qualified = qualified;
      if (qualified_frames_ >= config_.pnp_enter_frames) {
        // Exact continuity on the switch frame: both poses are accepted.
        offset_ += sa.drone_position_world - pnp.drone_position_world;
        switchTo(PoseTechnique::Pnp, "pnp_qualified");
        out.switched = true;
      }
    } else {
      const bool qualified = pnpQualifies(result, config_.pnp_exit_markers);
      disqualified_frames_ = qualified ? 0 : disqualified_frames_ + 1;
      out.pnp_qualified = qualified;
      if (!qualified && sa.accepted) {
        // A degraded PnP frame is never published. SA plus the disagreement
        // of the last well-conditioned frames stands in for it, so the stream
        // continues on the clean PnP trend.
        const bool rejected = !pnp.accepted;
        const bool collapsed =
            result.pnp_matched.size() < config_.pnp_release_markers;
        if (rejected || collapsed ||
            disqualified_frames_ >= config_.pnp_exit_frames) {
          offset_ += disagreement_mean_;
          switchTo(PoseTechnique::SharedAttitude,
                   rejected    ? "pnp_rejected"
                   : collapsed ? "pnp_below_release_markers"
                               : "pnp_below_exit_gate");
          out.switched = true;
        } else {
          bridging = true;
        }
      }
    }
  }

  // Bridging publishes SA for this frame only; PnP stays the active regime.
  const PoseTechnique published =
      bridging ? PoseTechnique::SharedAttitude : active_;
  const cv::Vec3d offset = bridging ? offset_ + disagreement_mean_ : offset_;
  const PoseSolution &pose = result.poses.forTechnique(published);
  out.technique = published;
  out.offset = offset;
  out.phase = offset == cv::Vec3d{} ? PublicationPhase::Steady
                                    : PublicationPhase::Blending;
  out.pnp_qualified_frames = qualified_frames_;
  out.pnp_disqualified_frames = disqualified_frames_;
  out.disagreement = disagreement_mean_;
  out.disagreement_spread_m = spread;
  out.reason = bridging ? "pnp_degraded_bridge" : last_switch_reason_;
  if (pose.accepted) {
    out.valid = true;
    out.position = pose.drone_position_world + offset;
    out.quaternion_xyzw = pose.drone_quaternion_xyzw;
    out.reprojection_rms = pose.reprojection_rms;
  }
}

void PublicationSelector::switchTo(PoseTechnique technique, const char *reason) {
  active_ = technique;
  qualified_frames_ = 0;
  disqualified_frames_ = 0;
  last_switch_reason_ = reason;
}

} // namespace flsloc

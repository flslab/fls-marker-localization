// Replays automatic SA/PnP publication over a recorded localizer log.
//
//   fls_publication_replay --config config/localizer.json \
//       --log lb8_tracker_<tag>.json --output publication.csv
//
// Every tracking frame of a log already contains both corrected poses, the PnP
// subset with image coordinates and the localizer state, so the selector can
// be tuned offline without flying. Only the `pose_technique_selection` and
// `shared_memory_pose_technique` entries of the configuration are used.

#include "fls_localizer/config.hpp"
#include "fls_localizer/publication.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {

using json = nlohmann::json;

flsloc::LocalizerState parseState(const std::string &name) {
  static const std::map<std::string, flsloc::LocalizerState> states = {
      {"starting", flsloc::LocalizerState::Starting},
      {"mygrid_decoding", flsloc::LocalizerState::MyGridDecoding},
      {"initial_pose_ready", flsloc::LocalizerState::InitialPoseReady},
      {"takeoff_tracking", flsloc::LocalizerState::TakeoffTracking},
      {"hypergrid_acquire", flsloc::LocalizerState::HyperGridAcquire},
      {"hypergrid_tracking", flsloc::LocalizerState::HyperGridTracking},
      {"landing_acquire", flsloc::LocalizerState::LandingAcquire},
      {"landing_tracking", flsloc::LocalizerState::LandingTracking},
      {"lost", flsloc::LocalizerState::Lost},
      {"fault", flsloc::LocalizerState::Fault}};
  const auto found = states.find(name);
  return found == states.end() ? flsloc::LocalizerState::Fault : found->second;
}

cv::Vec3d vec3(const json &value) {
  return {value.at(0).get<double>(), value.at(1).get<double>(),
          value.at(2).get<double>()};
}

flsloc::FrameResult frameFromLog(const json &frame) {
  flsloc::FrameResult result;
  result.timestamp = frame.at("time").get<double>();
  result.frame_id = frame.value("frame_id", 0ULL);
  const json &localization = frame.at("blob_grid_localization");
  result.state = parseState(localization.value("state", "fault"));
  for (const json &pose : frame.value("poses", json::array())) {
    const bool pnp = pose.value("pose_technique", "") == "pnp";
    flsloc::PoseSolution &solution =
        pnp ? result.poses.pnp : result.poses.shared_attitude;
    solution.valid = pose.value("valid", false);
    solution.accepted = pose.value("accepted", false);
    solution.reprojection_rms = pose.value("reprojection_rms_px", 1e9);
    solution.drone_position_world = vec3(pose.at("drone_position_world_flu_m"));
    if (pose.contains("drone_orientation_world_flu_quaternion_xyzw")) {
      const json &q = pose.at("drone_orientation_world_flu_quaternion_xyzw");
      solution.drone_quaternion_xyzw = {q.at(0).get<double>(), q.at(1).get<double>(),
                                        q.at(2).get<double>(), q.at(3).get<double>()};
    }
  }
  for (const json &marker : localization.value("matched_markers", json::array())) {
    flsloc::MatchedPoint point;
    point.id = marker.value("id", -1);
    point.image = {marker.value("image_x", 0.0F), marker.value("image_y", 0.0F)};
    if (marker.value("used_by_pnp", false)) {
      result.pnp_matched.push_back(point);
    }
    if (marker.value("used_by_shared_attitude", false)) {
      result.shared_attitude_matched.push_back(point);
    }
  }
  return result;
}

} // namespace

int main(int argc, char **argv) try {
  std::string config_path, log_path, output_path;
  for (int index = 1; index + 1 < argc; index += 2) {
    const std::string option = argv[index];
    if (option == "--config") {
      config_path = argv[index + 1];
    } else if (option == "--log") {
      log_path = argv[index + 1];
    } else if (option == "--output") {
      output_path = argv[index + 1];
    } else {
      throw std::runtime_error("unknown option: " + option);
    }
  }
  if (config_path.empty() || log_path.empty() || output_path.empty()) {
    throw std::runtime_error("usage: fls_publication_replay --config FILE "
                             "--log LOG.json --output OUT.csv");
  }
  const flsloc::PublicationConfig publication =
      flsloc::loadPublicationConfig(config_path);

  std::ifstream log(log_path);
  if (!log) {
    throw std::runtime_error("unable to open " + log_path);
  }
  std::ofstream output(output_path);
  output << "time,state,valid,technique,phase,switched,reason,x,y,z,"
            "sa_valid,sa_x,sa_y,sa_z,pnp_valid,pnp_x,pnp_y,pnp_z,pnp_markers\n"
         << std::setprecision(9);
  flsloc::PublicationSelector selector(publication);
  std::size_t frames = 0, switches = 0, pnp_frames = 0;
  // DebugOutput writes one frame object per line.
  for (std::string line; std::getline(log, line);) {
    if (line.find("\"blob_grid_localization\"") == std::string::npos) {
      continue;
    }
    if (!line.empty() && line.back() == ',') {
      line.pop_back();
    }
    flsloc::FrameResult result = frameFromLog(json::parse(line));
    selector.update(result);
    const flsloc::Publication &out = result.publication;
    const auto &sa = result.poses.shared_attitude;
    const auto &pnp = result.poses.pnp;
    output << result.timestamp << ',' << flsloc::toString(result.state) << ','
           << out.valid << ',' << flsloc::toString(out.technique) << ','
           << flsloc::toString(out.phase) << ',' << out.switched << ','
           << out.reason << ',' << out.position[0] << ',' << out.position[1]
           << ',' << out.position[2] << ',' << sa.accepted << ','
           << sa.drone_position_world[0] << ',' << sa.drone_position_world[1]
           << ',' << sa.drone_position_world[2] << ',' << pnp.accepted << ','
           << pnp.drone_position_world[0] << ',' << pnp.drone_position_world[1]
           << ',' << pnp.drone_position_world[2] << ','
           << result.pnp_matched.size() << '\n';
    ++frames;
    switches += out.switched ? 1 : 0;
    pnp_frames += out.valid && out.technique == flsloc::PoseTechnique::Pnp;
  }
  std::cout << "frames=" << frames << " switches=" << switches
            << " pnp_published_frames=" << pnp_frames << " mode="
            << flsloc::toString(publication.mode) << '\n';
  return 0;
} catch (const std::exception &error) {
  std::cerr << "fls_publication_replay: " << error.what() << std::endl;
  return 1;
}

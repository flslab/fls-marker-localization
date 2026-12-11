#!/usr/bin/env bash
# One command: fly the calibration route through the orchestrator, fit the PnP
# and SA corrections, and (on request) install them. Uses the joint
# calibration tools' Python environment, which has every dependency.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/.." && pwd)"
bootstrap_python="${PYTHON_BIN:-python3}"
export JOINT_ORCHESTRATOR_PYTHON="${ORCHESTRATOR_PYTHON:-$(command -v "$bootstrap_python")}"
if [[ -x "$root/joint_camera_calibration/.venv/bin/python" ]]; then
  python="$root/joint_camera_calibration/.venv/bin/python"
else
  python="$bootstrap_python"
fi
if ! "$python" -c 'import numpy, scipy, cv2, yaml, matplotlib' >/dev/null 2>&1; then
  echo "Missing Python packages. Run joint_camera_calibration/run_calibration.sh --help once, or:" >&2
  echo "  python3 -m venv $root/joint_camera_calibration/.venv && $root/joint_camera_calibration/.venv/bin/pip install -r $root/joint_camera_calibration/requirements.txt" >&2
  exit 1
fi
cd -- "$root"
exec "$python" -m pose_correction "$@"

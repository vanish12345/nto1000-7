#!/usr/bin/env bash
set -eo pipefail
# Apply only to this run, including the ROS / Gazebo Python subprocesses.
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1
root="$(cd "$(dirname "$0")" && pwd)"
case "${1:-}" in
  --classic|--standalone)
    mode="$1"
    shift
    out="$(mktemp -d "$root/run-XXXXXXXX")"
    if [[ "$mode" == "--classic" ]]; then
      python3 "$root/generate_world.py" --classic "$@" --out "$out"
      export GAZEBO_MODEL_PATH="$root/models${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
      exec gazebo "$out/world.sdf"
    fi
    python3 "$root/generate_world.py" "$@" --out "$out"
    export GZ_SIM_RESOURCE_PATH="$root/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
    exec gz sim -r "$out/world.sdf"
    ;;
  --ros1|--ros2) backend="${1#--}"; shift ;;
  *) backend=auto ;;
esac
# The preconfigured VM and the dev container may start non-interactive shells
# without the overlay sourced. Respect an already active matching workspace.
if [[ "$backend" != ros1 && "${ROS_VERSION:-}" != 1 && -r "$HOME/clover2-dev/install/setup.bash" ]]; then
  source "$HOME/clover2-dev/install/setup.bash"
elif [[ "$backend" != ros2 && "${ROS_VERSION:-}" != 2 && -r "$HOME/catkin_ws/devel/setup.bash" ]]; then
  source "$HOME/catkin_ws/devel/setup.bash"
fi
if [[ "${1:-}" != "--field-only" && "$backend" == auto ]] && ! command -v ros2 >/dev/null && ! command -v roslaunch >/dev/null && command -v gazebo >/dev/null; then
  echo 'Обнаружен только Gazebo Classic. Открываю автономную сцену ЛЭП.'
  exec bash "$root/run.sh" --classic "$@"
fi
exec python3 "$root/clover_sim.py" --backend "$backend" "$@"

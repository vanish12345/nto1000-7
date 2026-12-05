"""Read the parked quadcopter's world position before placing the power line."""
import math
import re
import shutil
import subprocess


def query(args, timeout=5):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL,
                                       encoding='utf-8', timeout=timeout).strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return ''


def drone_world_xy(backend):
    """Return None while the aircraft or its pose is absent during startup."""
    if backend == 'ros1':
        import yaml
        world = yaml.safe_load(query(['rosservice', 'call', '/gazebo/get_world_properties'])) or {}
        names = world.get('model_names', [])
    else:
        listing = query(['gz', 'model', '--list'])
        names = re.findall(r'^\s*-\s+([^\s]+)\s*$', listing, re.M)

    candidates = {name for name in names if re.fullmatch(
        r'(?:clover|clever|iris|px4|x500|quadrotor)(?:[_-]?\d+)*', name, re.I)}
    if not candidates and names:
        if backend == 'ros1':
            # Custom model names can be identified by their simulated rotors.
            if not shutil.which('rostopic'):
                return None
            response = query(['rostopic', 'echo', '-n', '1', '/gazebo/link_states/name'])
            links = yaml.safe_load(response.split('---', 1)[0]) or []
            candidates = {link.split('::', 1)[0] for link in links if
                          re.search(r'::(?:rotor|propeller|motor)[_-]?\d+', link, re.I)}
        else:
            topics = query(['gz', 'topic', '-l'])
            candidates = set(re.findall(r'/model/([^/\s]+)/command/motor_speed\s*$', topics, re.M))
        candidates.intersection_update(names)
    if not candidates:
        return None
    if len(candidates) > 1:
        raise ValueError('Найдено несколько коптеров. Укажите точку старта в Gazebo через --takeoff-xy X Y.')
    name = candidates.pop()

    if backend == 'ros1':
        state = yaml.safe_load(query(['rosservice', 'call', '/gazebo/get_model_state', name, 'world'])) or {}
        if not state.get('success'):
            return None
        position = state['pose']['position']
        xy = float(position['x']), float(position['y'])
    else:
        pose = query(['gz', 'model', '-m', name, '--pose'])
        # gz prints the XYZ vector first, followed by the RPY vector.
        match = re.search(r'^[ \t]*\[([^\[\]\n]+)\][ \t]*$', pose, re.M)
        if not match:
            return None
        coordinates = match.group(1).replace('|', ' ').replace(',', ' ').split()
        if len(coordinates) != 3:
            return None
        try:
            xy = float(coordinates[0]), float(coordinates[1])
        except ValueError:
            return None
    return xy if all(math.isfinite(value) for value in xy) else None

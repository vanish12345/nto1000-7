"""Select the packaged marker map for a new simulator session."""
from pathlib import Path
import re
import shlex
import xml.etree.ElementTree as ET
from generate_world import ROOT, write_xml


def classic_launch(folder, query):
    """Make per-run copies of the stock ROS 1 launch files with the field map."""
    sim = Path(query(['rospack', 'find', 'clover_simulation']))
    clover = Path(query(['rospack', 'find', 'clover']))
    source = [sim/'launch/simulator.launch', clover/'launch/clover.launch', clover/'launch/aruco.launch']
    if not all(file.is_file() for file in source):
        return None
    trees = [ET.parse(str(file)).getroot() for file in source]
    for tree, file in zip(trees, source):
        for elem in tree.iter():
            for key, val in list(elem.attrib.items()):
                elem.set(key, val.replace('$(dirname)', str(file.parent)))

    def redirect(tree, original, local):
        matches = [node for node in tree.iter('include') if
                   node.get('file','') in (str(original), '$(find clover)/launch/'+original.name)]
        for node in matches:
            node.set('file', str(local))
        return bool(matches)

    if not (redirect(trees[0],source[1],folder/'clover.launch') and
            redirect(trees[1],source[2],folder/'aruco.launch')):
        return None
    targets = [p for p in trees[2].iter('param') if p.get('name','').split('/')[-1] in
               ('map','map_path','map_file') and 'value' in p.attrib]
    if not targets:
        return None
    for p in targets:
        p.set('value',str(ROOT/'aruco_map.txt'))
    # Use the vendor's marker-free world when present, preserving PX4 physics.
    plain = sim/'resources/worlds/clover.world'
    if plain.is_file():
        for item in trees[0].iter('arg'):
            if item.get('name') == 'world_name' and item.get('value','').endswith('/clover_aruco.world'):
                item.set('value', str(plain))
    for tree, file in zip(trees,source):
        write_xml(tree,folder/file.name)
    return ['roslaunch',str(folder/source[0].name)]


def classic_camera_launch(folder, simulator, query):
    """Use a per-run spawn launch and the dual-camera wrapper URDF."""
    description = Path(query(['rospack', 'find', 'clover_description']))
    spawn_source = description/'launch/spawn_drone.launch'
    spawn = ET.parse(str(spawn_source)).getroot()
    model = '$(find clover_description)/urdf/clover/clover4.xacro'
    cmd = spawn.find("arg[@name='cmd']")
    if cmd is None or model not in cmd.get('default', ''):
        raise ValueError('Не найдено описание clover4.xacro в штатном spawn_drone.launch.')
    cmd.set('default', cmd.get('default').replace(model, shlex.quote(str(ROOT/'front_camera.xacro'))))
    def relocate(tree, original):
        for node in tree.iter():
            for key, value in list(node.attrib.items()):
                node.set(key, value.replace('$(dirname)', str(original.parent)))

    launch = ET.parse(str(simulator)).getroot()
    relocate(spawn, spawn_source)
    relocate(launch, simulator)
    # Clover's factory main_camera.launch uses the physical kit's offset.
    # Publish the translation of the actual simulated downward sensor instead.
    clover = Path(query(['rospack', 'find', 'clover']))
    services_include = next((node for node in launch.iter('include')
                             if node.get('file') in ('$(find clover)/launch/clover.launch',
                                                     str(folder/'clover.launch'))), None)
    if services_include is None:
        raise ValueError('Не найден clover.launch для настройки TF нижней камеры.')
    services_path = Path(services_include.get('file').replace('$(find clover)', str(clover)))
    services = ET.parse(str(services_path)).getroot()
    relocate(services, services_path)
    camera_include = services.find("include[@file='$(find clover)/launch/main_camera.launch']")
    if camera_include is None:
        raise ValueError('Не найден main_camera.launch для настройки TF нижней камеры.')
    lower_source = clover/'launch/main_camera.launch'
    lower = ET.parse(str(lower_source)).getroot()
    relocate(lower, lower_source)
    model_xml = ET.parse(str(description/'urdf/clover/clover4.xacro'))
    mount = model_xml.find(".//{http://ros.org/wiki/xacro}rpi_cam[@name='main_camera']")
    if mount is None:
        raise ValueError('В модели Clover не найдена штатная нижняя камера.')
    xyz = [mount.get(axis) for axis in ('x','y','z')]
    for node in lower.findall("node[@name='main_camera_frame']"):
        node.set('args', ' '.join(xyz + node.get('args').split()[3:]))
    write_xml(lower, folder/'lower_camera.launch')
    camera_include.set('file', str(folder/'lower_camera.launch'))
    write_xml(services, folder/'clover_cameras.launch')
    services_include.set('file', str(folder/'clover_cameras.launch'))
    include = launch.find("include[@file='$(find clover_description)/launch/spawn_drone.launch']")
    if include is None:
        raise ValueError('Не найден штатный запуск модели Clover в simulator.launch.')
    write_xml(spawn, folder/'spawn_cameras.launch')
    include.set('file', str(folder/'spawn_cameras.launch'))
    # The rpi_cam sensor reports the optical frame (+Z forward, +X right).
    ET.SubElement(launch, 'node', pkg='tf2_ros', type='static_transform_publisher',
                  name='front_camera_frame',
                  args='0.10 0 -0.025 -0.5 0.5 -0.5 0.5 base_link front_camera_optical')
    path = folder/'simulator_cameras.launch'
    write_xml(launch, path)
    return ['roslaunch', str(path), 'main_camera:=true']


def session_launch(ros, bundled, folder, query):
    if ros == 'ros1':
        configured = classic_launch(folder,query) if bundled else None
        simulator = Path(configured[1]) if configured else (
            Path(query(['rospack', 'find', 'clover_simulation']))/'launch/simulator.launch')
        return classic_camera_launch(folder, simulator, query), bool(configured)
    command = ['ros2','launch','clover2_sim','gz_simple.launch.py']
    info = query(command+['--show-args'],timeout=20)
    if info and 'enable_front_camera' not in info:
        raise ValueError('У этой версии clover2_sim нет параметра enable_front_camera. Нужна версия с поддержкой фронтальной камеры.')
    command += ['enable_main_camera:=true', 'enable_front_camera:=true']
    if bundled:
        for arg in ('localization.map_server.map_filename','map_path'):
            if re.search(r"^\s*['\"]"+re.escape(arg)+r"['\"]\s*:",info,re.M):
                return command+[arg+':='+str(ROOT/'aruco_map.yaml')], True
    return command, False

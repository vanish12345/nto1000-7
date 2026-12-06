import shlex
import xml.etree.ElementTree as ET
from pathlib import Path

from generate_world import ROOT, write_xml


def read_launch(path):
    tree = ET.parse(str(path)).getroot()
    for node in tree.iter():
        for key, value in node.attrib.items():
            if "$(dirname)" in value:
                node.set(key, value.replace("$(dirname)", str(path.parent)))
    return tree


def use_local_launch(parent, package, filename, folder, tree):
    source = f"$(find {package.name})/launch/{filename}"
    path = package / "launch" / filename
    include = next(
        (node for node in parent.iter("include") if node.get("file") in (source, str(path))), None
    )
    if include is None:
        raise ValueError(f"В штатной конфигурации Clover не найден {filename}")
    local = folder / filename
    write_xml(tree, local)
    include.set("file", str(local))


def classic_launch(folder, bundled, query):
    sim, clover, drone = (
        Path(query(["rospack", "find", package]))
        for package in ("clover_simulation", "clover", "clover_description")
    )
    launch = read_launch(sim / "launch/simulator.launch")
    services = read_launch(clover / "launch/clover.launch")
    if bundled:
        aruco = read_launch(clover / "launch/aruco.launch")
        services.find("arg[@name='aruco']").set("default", "true")
        aruco.find("arg[@name='aruco_map']").set("default", "true")
        for param in aruco.iter("param"):
            if param.get("name") == "dictionary":
                param.set("value", "3")
        map_param = next(
            (
                p
                for p in aruco.iter("param")
                if p.get("name", "").split("/")[-1] in ("map", "map_path", "map_file")
                and "value" in p.attrib
            ),
            None,
        )
        if map_param is None:
            raise ValueError("В aruco.launch не найден параметр карты")
        map_param.set("value", str(ROOT / "aruco_map.txt"))
        use_local_launch(services, clover, "aruco.launch", folder, aruco)
        plain_world = sim / "resources/worlds/clover.world"
        if plain_world.is_file():
            for arg in launch.iter("arg"):
                if arg.get("name") == "world_name" and arg.get("value", "").endswith(
                    "/clover_aruco.world"
                ):
                    arg.set("value", str(plain_world))

    spawn = read_launch(drone / "launch/spawn_drone.launch")
    command = spawn.find("arg[@name='cmd']")
    original = "$(find clover_description)/urdf/clover/clover4.xacro"
    if command is None or original not in command.get("default", ""):
        raise ValueError("В spawn_drone.launch не найден clover4.xacro")
    command.set(
        "default",
        command.get("default").replace(original, shlex.quote(str(ROOT / "front_camera.xacro"))),
    )
    use_local_launch(launch, drone, "spawn_drone.launch", folder, spawn)

    model = ET.parse(str(drone / "urdf/clover/clover4.xacro"))
    mount = model.find(".//{http://ros.org/wiki/xacro}rpi_cam[@name='main_camera']")
    if mount is None:
        raise ValueError("В модели Clover не найдена нижняя камера")
    lower = read_launch(clover / "launch/main_camera.launch")
    xyz = [mount.get(axis) for axis in ("x", "y", "z")]
    for node in lower.findall("node[@name='main_camera_frame']"):
        node.set("args", " ".join(xyz + node.get("args").split()[3:]))
    use_local_launch(services, clover, "main_camera.launch", folder, lower)
    use_local_launch(launch, clover, "clover.launch", folder, services)
    ET.SubElement(
        launch,
        "node",
        pkg="tf2_ros",
        type="static_transform_publisher",
        name="front_camera_frame",
        args="0.10 0 -0.025 -0.612372436 0.612372436 -0.353553391 0.353553391 base_link front_camera_optical",
    )
    path = folder / "simulator.launch"
    write_xml(launch, path)
    return ["roslaunch", str(path), "main_camera:=true"]


def session_launch(ros, bundled, folder, query):
    if ros == "ros1":
        return classic_launch(folder, bundled, query), bundled
    if bundled:
        return ["ros2", "launch", str(ROOT / "clover2.launch.xml")], True
    return [
        "ros2",
        "launch",
        "clover2_sim",
        "gz_simple.launch.py",
        "enable_main_camera:=true",
        "enable_front_camera:=true",
    ], False

#!/usr/bin/env python3
import argparse
import copy
import json
import math
import random
import re
import secrets
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from gazebo_pose import drone_world_xy

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
FIELD = [(-6.0, -6.0), (6.0, -6.0), (6.0, 6.0), (-6.0, 6.0)]
SOCKETS = [(0.6, 1.2), (-0.6, 1.2), (-0.6, 0.9), (0.6, 0.9)]
TOWER_HALF_WIDTH = 0.655
TOWER_HALF_DEPTH = 0.305
DEFAULT_TAKEOFF_RADIUS = 0.50
FIELD_LIFT = 0.028
DROP = 0.15
STATES = {"black": "исправен", "brown": "износ", "red": "дефект"}


CERAMIC = {
    "black": "0.027 0.029 0.033 1",
    "brown": "0.34 0.103 0.033 1",
    "red": "0.84 0.032 0.023 1",
}


def insulator(name, color, xyz, yaw):
    model = ET.parse(MODELS / "lep_insulator/model.sdf").find("model")
    model.set("name", name)
    pose(model, *xyz, yaw=yaw)
    material = model.find("link/visual[@name='ceramic_visual']/material")
    for channel in ("ambient", "diffuse"):
        material.find(channel).text = CERAMIC[color]
    return model


def hull(points):
    def chain(pts):
        result = []
        for x, y in pts:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) > 0:
                    break
                result.pop()
            result.append((x, y))
        return result

    pts = sorted(set(points))
    poly = chain(pts)[:-1] + chain(reversed(pts))[:-1]
    if len(poly) < 3:
        raise ValueError("Карта должна содержать хотя бы три неколлинеарных напольных маркера.")
    return poly


def load_bounds(path):
    if path.suffix.lower() in (".yml", ".yaml"):
        try:
            import yaml
        except ImportError:
            raise ValueError(
                "Для чтения своей YAML-карты нужен python3-yaml. Также поддерживается TXT."
            ) from None
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        points = [
            (float(m.get("pose", {}).get("x", 0)), float(m.get("pose", {}).get("y", 0)))
            for m in data["markers"]
        ]
    else:
        rows = [s.split("#", 1)[0].split() for s in path.read_text(encoding="utf-8").splitlines()]
        points = [(float(s[2]), float(s[3])) for s in rows if s]
    if not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("Карта содержит нечисловые координаты.")
    return hull(points)


def local_to_map(center, yaw, x, y=0):
    c, s = math.cos(yaw), math.sin(yaw)
    return center[0] + c * x - s * y, center[1] + s * x + c * y


def world_to_map_xy(point, map_pose):
    dx, dy = point[0] - map_pose[0], point[1] - map_pose[1]
    c, s = math.cos(map_pose[2]), math.sin(map_pose[2])
    return c * dx + s * dy, -s * dx + c * dy


def tower_distance_xy(point, center, yaw):
    across, along = world_to_map_xy(point, (center[0], center[1], yaw))
    return math.hypot(
        max(abs(across) - TOWER_HALF_WIDTH, 0.0), max(abs(along) - TOWER_HALF_DEPTH, 0.0)
    )


def segment_distance_xy(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    x, y = point[0] - start[0], point[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return math.hypot(x, y)
    fraction = min(1.0, max(0.0, (x * dx + y * dy) / length_squared))
    return math.hypot(x - fraction * dx, y - fraction * dy)


def takeoff_is_clear(centers, yaw, point, radius, wire_radius):
    if any(tower_distance_xy(point, center, yaw) <= radius for center in centers):
        return False
    for offset in {side for side, height in SOCKETS}:
        start = local_to_map(centers[0], yaw, offset)
        end = local_to_map(centers[-1], yaw, offset)
        if segment_distance_xy(point, start, end) <= radius + wire_radius:
            return False
    return True


def add_takeoff_arguments(parser):
    parser.add_argument(
        "--takeoff-xy",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="Точка взлёта в мировых координатах Gazebo (м). В Clover определяется автоматически, в автономном мире по умолчанию (0, 0).",
    )
    parser.add_argument(
        "--takeoff-radius",
        type=float,
        default=DEFAULT_TAKEOFF_RADIUS,
        metavar="R",
        help="Радиус свободной зоны взлёта и посадки, м (по умолчанию 0.5).",
    )


def layout(rng, polygon, takeoff_xy=(0.0, 0.0), takeoff_radius=DEFAULT_TAKEOFF_RADIUS):
    if len(takeoff_xy) != 2 or not all(math.isfinite(v) for v in takeoff_xy):
        raise ValueError("Точка взлёта должна содержать две конечные координаты.")
    if not math.isfinite(takeoff_radius) or takeoff_radius <= 0:
        raise ValueError("Радиус зоны взлёта должен быть конечным и больше нуля.")
    span_model = ET.parse(MODELS / "lep_span/model.sdf")
    wire_radius = max(
        float(node.text) for node in span_model.findall(".//visual/geometry/cylinder/radius")
    )
    xs, ys = zip(*polygon)
    edges = []
    for (x, y), (u, v) in zip(polygon, polygon[1:] + polygon[:1]):
        length = math.hypot(u - x, v - y)
        nx, ny = (y - v) / length, (u - x) / length
        edges.append((nx, ny, nx * x + ny * y))
    for _ in range(30000):
        angle = rng.uniform(-math.pi, math.pi)
        length = rng.uniform(5, 10)
        dx, dy = math.cos(angle) * length, math.sin(angle) * length
        yaw = math.atan2(-dx, dy)
        c, s = math.cos(yaw), math.sin(yaw)
        x = rng.uniform(min(xs), max(xs))
        y = rng.uniform(min(ys), max(ys))
        for nx, ny, b in edges:
            pad = TOWER_HALF_WIDTH * abs(nx * c + ny * s) + TOWER_HALF_DEPTH * abs(-nx * s + ny * c)
            if nx * x + ny * y + min(0, nx * dx + ny * dy) < b + pad:
                break
        else:
            f = rng.uniform(1 / length, 1 - 1 / length)
            centers = [(x, y), (x + f * dx, y + f * dy), (x + dx, y + dy)]
            if takeoff_is_clear(centers, yaw, takeoff_xy, takeoff_radius, wire_radius):
                return centers, yaw
    raise ValueError(
        "Не удалось разместить ЛЭП длиной от 5 м внутри карты со свободной зоной взлёта. Проверьте карту, точку старта и радиус."
    )


def values(*numbers):
    return " ".join(format(n, ".12g") for n in numbers)


def pose(obj, x, y, z=0, roll=0, pitch=0, yaw=0):
    ET.SubElement(obj, "pose").text = values(x, y, z, roll, pitch, yaw)


def include(parent, asset, name, xyz, yaw):
    item = ET.SubElement(parent, "include")
    ET.SubElement(item, "uri").text = "model://" + asset
    ET.SubElement(item, "name").text = name
    pose(item, *xyz, yaw=yaw)


def span(name, starts, ends):
    model = ET.parse(MODELS / "lep_span/model.sdf").getroot().find("model")
    model.set("name", name)
    for visual, a, b in zip(model.findall("link/visual"), starts, ends):
        dx, dy, dz = (v - u for u, v in zip(a, b))
        mid = [(v + u) / 2 for u, v in zip(a, b)]
        visual.find("pose").text = values(
            *mid, 0, math.atan2(math.hypot(dx, dy), dz), math.atan2(dy, dx)
        )
        visual.find("geometry/cylinder/length").text = values(
            math.sqrt(dx * dx + dy * dy + dz * dz)
        )
    return model


def generate(
    seed, bounds, fixed_colors=None, takeoff_xy=(0.0, 0.0), takeoff_radius=DEFAULT_TAKEOFF_RADIUS
):
    rng = random.Random(seed)
    centers, yaw = layout(rng, bounds, takeoff_xy, takeoff_radius)
    colors = fixed_colors
    if colors is None:
        while True:
            colors = rng.choices(list(STATES), k=12)
            if len(set(colors)) == 3:
                break
    overlay = ET.Element("model", name="lep_line")
    ET.SubElement(overlay, "static").text = "true"
    truth = {
        "frame_id": "aruco_map",
        "units": "m",
        "seed": seed,
        "map_boundary_xy": bounds,
        "towers": [],
        "spans": [],
    }
    truth["takeoff_zone"] = {"center_xy": list(takeoff_xy), "radius_m": takeoff_radius}
    endpoints = []
    for tower_id, (x, y) in enumerate(centers, 1):
        name = f"tower_{tower_id}"
        include(overlay, "lep_tower", name, (x, y, 0), yaw)
        normal = [math.sin(yaw), -math.cos(yaw), 0.0]
        entry = {
            "id": name,
            "base_center": [x, y, 0.0],
            "model_yaw_rad": yaw,
            "front_normal": normal,
            "front_yaw_rad": math.atan2(normal[1], normal[0]),
            "insulators": [],
        }
        row = []
        for k, (side, height) in enumerate(SOCKETS, 1):
            px, py = local_to_map((x, y), yaw, side)
            col = colors[4 * (tower_id - 1) + k - 1]
            point = [px, py, height - DROP]
            ins = f"{name}_ins_{k}"
            overlay.append(insulator(ins, col, (px, py, height), yaw))
            entry["insulators"].append(
                {
                    "id": ins,
                    "position": k,
                    "color": col,
                    "state": STATES[col],
                    "mount_xyz": [px, py, height],
                    "wire_end_xyz": point,
                }
            )
            row.append(point)
        endpoints.append(row)
        truth["towers"].append(entry)
    for i in range(2):
        name = f"span_{i + 1}_{i + 2}"
        overlay.append(span(name, endpoints[i], endpoints[i + 1]))
        truth["spans"].append(
            {
                "id": name,
                "wires": [
                    {
                        "position": k,
                        "from": f"tower_{i + 1}_ins_{k}",
                        "to": f"tower_{i + 2}_ins_{k}",
                    }
                    for k in range(1, 5)
                ],
            }
        )
    return overlay, truth


def write_xml(root, path):
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def world_file(overlay, classic=False):
    root = ET.Element("sdf", version="1.6" if classic else "1.9")
    w = ET.SubElement(root, "world", name="lep")
    if classic:
        physics = ET.SubElement(w, "physics", name="clover_physics", type="ode")
        ET.SubElement(physics, "max_step_size").text = "0.004"
        ET.SubElement(physics, "real_time_update_rate").text = "250"
    else:
        for file, cls in [
            ("physics", "Physics"),
            ("user-commands", "UserCommands"),
            ("scene-broadcaster", "SceneBroadcaster"),
        ]:
            ET.SubElement(
                w, "plugin", filename=f"gz-sim-{file}-system", name="gz::sim::systems::" + cls
            )
    scene = ET.SubElement(w, "scene")
    ET.SubElement(scene, "ambient").text = "0.56 0.56 0.56 1"
    ET.SubElement(scene, "background").text = "0.76 0.83 0.91 1"
    light = ET.SubElement(w, "light", type="directional", name="sun")
    pose(light, 0, 0, 10)
    for k, v in [
        ("direction", "-0.45 0.35 -1"),
        ("diffuse", "0.84 0.84 0.84 1"),
        ("specular", "0.22 0.22 0.22 1"),
        ("cast_shadows", "true"),
    ]:
        ET.SubElement(light, k).text = v
    if not classic:
        ET.SubElement(w, "frame", name="aruco_map")
    w.append(
        ET.fromstring("""<model name="earth">
  <static>true</static>
  <pose>0 0 -0.003 0 0 0</pose>
  <link name="soil">
    <visual name="soil_surface">
      <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
      <material><ambient>0.42 0.35 0.27 1</ambient><diffuse>0.42 0.35 0.27 1</diffuse></material>
    </visual>
    <collision name="soil_collision">
      <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
    </collision>
  </link>
</model>""")
    )
    include(w, "lep_field", "aruco_field", (0, 0, 0), 0)
    for child in overlay:
        if child.tag in ("include", "model"):
            w.append(copy.deepcopy(child))
    return root


def entity_sdf(overlay, transform, field=False):
    entity = ET.Element("model", name="lep_line")
    ET.SubElement(entity, "static").text = "true"
    pose(entity, transform[0], transform[1], 0, yaw=transform[2])
    children = list(overlay)
    if field:
        field_model = ET.Element("model")
        include(field_model, "lep_field", "aruco_field", (0, 0, 0), 0)
        children.extend(field_model)
    for child in children:
        if child.tag == "include":
            asset = child.findtext("uri").split("://", 1)[1]
            link = ET.parse(MODELS / asset / "model.sdf").getroot().find("model/link")
            link.set("name", child.findtext("name"))
            link.append(copy.deepcopy(child.find("pose")))
        elif child.tag == "model":
            link = copy.deepcopy(child.find("link"))
            link.set("name", child.get("name"))
            if child.find("pose") is not None:
                link.append(copy.deepcopy(child.find("pose")))
        else:
            continue
        for uri in link.findall(".//mesh/uri"):
            uri.text = (MODELS / uri.text.split("://", 1)[1]).as_uri()
        if field:
            p = link.find("pose")
            if p is None:
                pose(link, 0, 0, FIELD_LIFT)
            else:
                coordinates = list(map(float, p.text.split()))
                coordinates[2] += FIELD_LIFT
                p.text = values(*coordinates)
        entity.append(link)
    sdf = ET.Element("sdf", version="1.6")
    sdf.append(entity)
    return sdf


def spawn(overlay, transform, service=None, field=False):
    if not service:
        services = subprocess.check_output(["gz", "service", "-l"], encoding="utf-8").splitlines()
        candidates = [
            s.strip() for s in services if re.fullmatch(r"/world/[^/]+/create", s.strip())
        ]
        if len(candidates) != 1:
            raise ValueError("Нужен один запущенный мир с сервисом /world/<имя>/create.")
        service = candidates[0]
    send_sdf(service, entity_sdf(overlay, transform, field=field))


def send_sdf(service, sdf):
    req = "sdf: " + json.dumps(ET.tostring(sdf, encoding="unicode"), ensure_ascii=False)
    result = subprocess.run(
        [
            "gz",
            "service",
            "-s",
            service,
            "--reqtype",
            "gz.msgs.EntityFactory",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "10000",
            "--req",
            req,
        ],
        encoding="utf-8",
        stdout=subprocess.PIPE,
        check=True,
    )
    if not re.search(r"\bdata:\s*true\b", result.stdout):
        raise ValueError(
            "Gazebo не подтвердил создание модели {}.".format(sdf.find("model").get("name"))
        )


def main():
    p = argparse.ArgumentParser(description="Генерация случайной ЛЭП для Gazebo")
    p.add_argument("--seed", type=int, help="Повторить расстановку по номеру")
    p.add_argument("--out", type=Path, help="Каталог результата")
    p.add_argument(
        "--colors",
        nargs=12,
        choices=tuple(STATES),
        metavar="COLOR",
        help="12 цветов по опорам и позициям",
    )
    p.add_argument(
        "--classic", action="store_true", help="Создать автономный мир Gazebo Classic (SDF 1.6)"
    )
    p.add_argument("--spawn", action="store_true", help="Добавить ЛЭП в уже запущенный Clover 2")
    p.add_argument(
        "--map", type=Path, help="Фактическая напольная карта YAML/TXT запущенного Clover 2"
    )
    p.add_argument(
        "--map-pose",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "YAW"),
        help="Положение карты в мире Gazebo для --spawn (м, м, рад)",
    )
    add_takeoff_arguments(p)
    args = p.parse_args()
    if args.classic and args.spawn:
        p.error("Для запущенного Gazebo Classic используйте run.sh --ros1.")
    if args.spawn != bool(args.map):
        p.error("Для режима Clover задайте одновременно --spawn и --map с картой его мира.")
    if args.colors and set(args.colors) != set(STATES):
        p.error("Среди 12 изоляторов должен присутствовать каждый из трёх цветов.")
    if not all(math.isfinite(v) for v in args.map_pose):
        p.error("Положение карты должно быть конечным.")
    seed = secrets.randbits(63) if args.seed is None else args.seed
    if args.map and args.map.resolve() != (ROOT / "aruco_map.yaml").resolve():
        bounds = load_bounds(args.map)
    else:
        bounds = FIELD
    takeoff_xy = args.takeoff_xy
    if args.spawn:
        if takeoff_xy is None:
            takeoff_xy = drone_world_xy("ros2")
            if takeoff_xy is None:
                p.error(
                    "Коптер ещё не найден. Дождитесь его появления или задайте --takeoff-xy X Y в координатах Gazebo."
                )
        takeoff_xy = world_to_map_xy(takeoff_xy, args.map_pose)
    elif takeoff_xy is None:
        takeoff_xy = (0.0, 0.0)
    overlay, truth = generate(seed, bounds, args.colors, takeoff_xy, args.takeoff_radius)
    folder = (args.out or ROOT / "runs" / str(seed)).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if args.spawn:
        bundled = args.map.resolve() in [
            (ROOT / "aruco_map.yaml").resolve(),
            (ROOT / "aruco_map.txt").resolve(),
        ]
        spawn(overlay, args.map_pose, field=bundled)
        truth["field_surface_world_z_m"] = FIELD_LIFT if bundled else 0
        truth["map_pose_in_gazebo_xy_yaw"] = args.map_pose
    else:
        write_xml(world_file(overlay, classic=args.classic), folder / "world.sdf")
    (folder / "ground_truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Seed {seed} | {folder}", flush=True)
    if not args.spawn:
        print(folder / "world.sdf")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as err:
        sys.exit(str(err))

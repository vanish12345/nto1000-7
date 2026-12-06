#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from field_launch import session_launch
from gazebo_pose import create_service, drone_world_xy, query
from generate_world import (
    FIELD,
    FIELD_LIFT,
    ROOT,
    STATES,
    add_takeoff_arguments,
    entity_sdf,
    generate,
    hull,
    load_bounds,
    send_sdf,
    spawn,
    world_to_map_xy,
    write_xml,
)


def active_map(ros, service_names):
    if ros == "ros1":
        for key in query(["rosparam", "list"]).splitlines():
            if "aruco" in key and key.rsplit("/", 1)[-1] in ("map", "map_file", "map_path"):
                value = query(["rosparam", "get", key])
                path = Path(value).expanduser()
                if path.is_file():
                    return load_bounds(path), str(path)
                if value and path.name == value:
                    pkg = query(["rospack", "find", "aruco_pose"])
                    candidate = Path(pkg) / "map" / value
                    if pkg and candidate.is_file():
                        return load_bounds(candidate), str(candidate)
        return None

    for service in service_names:
        if not service.endswith("/get_map"):
            continue
        node = service.rsplit("/", 1)[0] or "/"
        for parameter in ("map", "map_path"):
            value = query(["ros2", "param", "get", node, parameter])
            if value.startswith("String value is:"):
                path = Path(value.partition(":")[2].strip()).expanduser()
                if path.is_absolute() and path.is_file():
                    return load_bounds(path), str(path)

        import rclpy
        from rosidl_runtime_py.utilities import get_service

        types = query(["ros2", "service", "type", service]).splitlines()
        if len(types) != 1 or not types[0].endswith("/GetMap"):
            continue
        srv = get_service(types[0])
        rclpy.init(args=[])
        client_node = rclpy.create_node("lep_read_marker_map")
        try:
            client = client_node.create_client(srv, service)
            if not client.wait_for_service(timeout_sec=1):
                continue
            future = client.call_async(srv.Request())
            rclpy.spin_until_future_complete(client_node, future, timeout_sec=4)
            if not future.done() or future.exception():
                continue
            reply = future.result()
            data = getattr(reply, "map", reply)
            markers = getattr(data, "markers", None)
            if not isinstance(markers, (list, tuple)):
                continue
            points = []
            for marker in markers:
                pos = getattr(marker, "pose", marker)
                while hasattr(pos, "pose"):
                    pos = pos.pose
                if hasattr(pos, "position"):
                    pos = pos.position
                if hasattr(pos, "x") and hasattr(pos, "y"):
                    points.append((pos.x, pos.y))
            if len(points) >= 3:
                return hull(points), service
        finally:
            client_node.destroy_node()
            rclpy.shutdown()
    return None


def add_field_only(ros, service, transform):
    if not service:
        raise ValueError(
            "Откройте мир Gazebo с ЛЭП. Для совместного запуска поля и ЛЭП выполните bash run.sh."
        )
    name = "aruco_field"
    if ros == "ros1":
        world = query(["rosservice", "call", "/gazebo/get_world_properties"])
        line = query(["rosservice", "call", "/gazebo/get_model_properties", "lep_line"])
        existing = world + "\n" + line
    else:
        existing = query(
            [
                "gz",
                "service",
                "-s",
                service.rsplit("/", 1)[0] + "/scene/info",
                "--reqtype",
                "gz.msgs.Empty",
                "--reptype",
                "gz.msgs.Scene",
                "--timeout",
                "3000",
                "--req",
                "",
            ]
        )
    if re.search(r"(?<![\w-])aruco_field(?![\w-])", existing):
        print("Поле ArUco уже присутствует в открытом мире.")
        return

    root = entity_sdf(ET.Element("model"), transform if ros == "ros2" else (0, 0, 0), field=True)
    root.find("model").set("name", name)
    if ros == "ros2":
        send_sdf(service, root)
    else:
        with tempfile.TemporaryDirectory() as work:
            sdf = Path(work) / "field.sdf"
            write_xml(root, sdf)
            x, y, yaw = map(str, transform)
            subprocess.run(
                [
                    "rosrun",
                    "gazebo_ros",
                    "spawn_model",
                    "-sdf",
                    "-file",
                    str(sdf),
                    "-model",
                    name,
                    "-x",
                    x,
                    "-y",
                    y,
                    "-Y",
                    yaw,
                ],
                check=True,
                timeout=45,
            )
    print("В открытый мир добавлено поле ArUco: 9 × 9 маркеров.")


def run(args):
    ros = args.backend
    if ros == "auto":
        if os.environ.get("ROS_VERSION") == "1" or (
            not shutil.which("ros2") and shutil.which("roslaunch")
        ):
            ros = "ros1"
        else:
            ros = "ros2"
    programs = (
        ["ros2", "gz"]
        if ros == "ros2"
        else ["roslaunch", "rosrun", "rospack", "rosservice", "rosparam"]
    )
    missing = [name for name in programs if not shutil.which(name)]
    if missing:
        raise ValueError(
            "В терминале отсутствуют {}. Используйте среду Clover или bash run.sh --classic для просмотра в Gazebo Classic.".format(
                ", ".join(missing)
            )
        )
    if args.field_only:
        if args.active_map or args.map or args.colors or args.seed is not None:
            raise ValueError(
                "--field-only добавляет комплектное поле. Параметры расстановки задаются при запуске ЛЭП."
            )
        if not all(math.isfinite(v) for v in args.map_pose):
            raise ValueError("Положение карты должно быть конечным.")
        add_field_only(ros, create_service(ros), args.map_pose)
        return 0
    if args.colors and set(args.colors) != set(STATES):
        raise ValueError("Нужен хотя бы один изолятор каждого цвета.")
    if not all(math.isfinite(v) for v in args.map_pose):
        raise ValueError("Положение карты должно быть конечным.")
    selected = (load_bounds(args.map), str(args.map.resolve())) if args.map else None
    bundled = not args.active_map and (
        not args.map
        or args.map.resolve()
        in [(ROOT / "aruco_map.yaml").resolve(), (ROOT / "aruco_map.txt").resolve()]
    )
    if bundled:
        selected = FIELD, str(ROOT / ("aruco_map.yaml" if ros == "ros2" else "aruco_map.txt"))
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=str(seed) + "-", dir=str(runs)))
    service = create_service(ros)
    if service is not None:
        print(
            "Используется уже открытый мир. Если дрон запущен без фронтальной камеры, завершите симулятор и запустите bash run.sh заново.",
            flush=True,
        )
    takeoff_world_xy = args.takeoff_xy
    configured = False
    process = None
    try:
        if service is None:
            launch, configured = session_launch(ros, bundled, folder, query)
            print("Запускаю " + " ".join(launch), flush=True)
            process = subprocess.Popen(launch, start_new_session=True)
        end = time.monotonic() + args.timeout
        while time.monotonic() < end:
            if process and process.poll() is not None:
                raise ValueError(
                    "Штатный запуск Clover завершился до загрузки мира. Сообщения запуска приведены выше."
                )
            service = service or create_service(ros)
            if service and selected is None:
                names = query(["ros2", "service", "list"]).splitlines() if ros == "ros2" else []
                selected = active_map(ros, names)
            if service and selected and takeoff_world_xy is None:
                takeoff_world_xy = drone_world_xy(ros)
            if service and selected and takeoff_world_xy is not None:
                break
            time.sleep(1)
        if not service:
            raise ValueError(
                "Не появился сервис создания моделей Gazebo. Проверьте запуск штатного симулятора."
            )
        if not selected:
            raise ValueError(
                "Симулятор запущен, но карта не найдена. Укажите файл поля: bash run.sh --map /путь/к/карте.yaml (или .txt)."
            )
        if takeoff_world_xy is None:
            raise ValueError(
                "Не удалось определить положение коптера в Gazebo. Укажите координаты точки старта через --takeoff-xy X Y."
            )
        bounds, source = selected
        takeoff_map_xy = world_to_map_xy(takeoff_world_xy, args.map_pose)
        overlay, truth = generate(seed, bounds, args.colors, takeoff_map_xy, args.takeoff_radius)
        print(
            "Зона взлёта в aruco_map: ({:.3f}, {:.3f}) м, радиус {:.2f} м.".format(
                takeoff_map_xy[0], takeoff_map_xy[1], args.takeoff_radius
            ),
            flush=True,
        )
        truth.update(map_source=source, map_pose_in_gazebo_xy_yaw=args.map_pose)
        truth["field_surface_world_z_m"] = FIELD_LIFT if bundled else 0
        if bundled:
            truth["rendered_field"] = {
                "columns": 9,
                "rows": 9,
                "marker_count": 81,
                "marker_map": source,
            }
            print("Поле задания: 9 × 9 маркеров, 12 × 12 м между крайними центрами.", flush=True)
            if not configured:
                print("Для локализации по этому полю выберите в Clover карту " + source, flush=True)
        file = folder / "line.sdf"
        write_xml(entity_sdf(overlay, (0, 0, 0), field=bundled), file)
        if ros == "ros2":
            spawn(overlay, args.map_pose, service, field=bundled)
        else:
            x, y, yaw = map(str, args.map_pose)
            subprocess.run(
                [
                    "rosrun",
                    "gazebo_ros",
                    "spawn_model",
                    "-sdf",
                    "-file",
                    str(file),
                    "-model",
                    "lep_line",
                    "-x",
                    x,
                    "-y",
                    y,
                    "-Y",
                    yaw,
                ],
                check=True,
                timeout=45,
            )
        (folder / "ground_truth.json").write_text(
            json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            "ЛЭП добавлена. Seed {}. Эталон: {}".format(seed, folder / "ground_truth.json"),
            flush=True,
        )
        if process:
            print("Ctrl+C завершает запущенный симулятор.", flush=True)
            return process.wait()
        return 0
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)


def main():
    p = argparse.ArgumentParser(description="Запуск симулятора Clover с макетом ЛЭП")
    p.add_argument("--backend", choices=["auto", "ros1", "ros2"], default="auto")
    p.add_argument(
        "--field-only", action="store_true", help="Добавить только поле ArUco в открытый мир"
    )
    p.add_argument("--seed", type=int)
    map_args = p.add_mutually_exclusive_group()
    map_args.add_argument(
        "--active-map",
        action="store_true",
        help="Использовать штатное видимое поле и его активную карту",
    )
    map_args.add_argument("--map", type=Path, help="Файл фактической карты маркеров в симуляторе")
    p.add_argument("--map-pose", nargs=3, type=float, default=(0, 0, 0), metavar=("X", "Y", "YAW"))
    add_takeoff_arguments(p)
    p.add_argument("--colors", nargs=12, choices=tuple(STATES))
    p.add_argument("--timeout", type=int, default=120, help="Время ожидания сервисов в секундах")
    return run(p.parse_args())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))

#!/usr/bin/env python3
import json
import math
import sys
import threading
import time

if __name__ == "__main__" and "--fly" not in sys.argv:
    from web import main

    main()
    sys.exit()

import cv2
import numpy as np
import tf2_ros
from cv_bridge import CvBridge
from drone import FRAME, Drone, seconds
from gazebo_pose import require_simulator
from marker_map import read_markers
from vision import Survey, project

HEIGHT = 2.05


class Mission:
    def __init__(self, drone):
        self.drone = drone
        self.lock = threading.RLock()
        self.busy = False
        self.action = ""
        self.air = False
        self.status = "Готов к запуску"
        self.bridge = CvBridge()
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
        if hasattr(cv2.aruco, "ArucoDetector"):
            self.detect_markers = cv2.aruco.ArucoDetector(dictionary).detectMarkers
        else:
            self.detect_markers = lambda gray: cv2.aruco.detectMarkers(gray, dictionary)
        self.markers = read_markers()

    def check(self):
        if self.action:
            raise InterruptedError(self.action)
        if time.monotonic() - self.drone.clock_seen > 3:
            raise RuntimeError("Нет хода часов Gazebo")

    def lower(self):
        img, K, tf = self.drone.camera("main", FRAME)
        stamp = seconds(img.header.stamp)
        if stamp == self.lower_stamp:
            return
        self.lower_stamp = stamp
        gray = self.bridge.imgmsg_to_cv2(img, "mono8")
        corners, ids, _ = self.detect_markers(gray)
        if ids is None:
            return
        for uv, i in zip(corners, ids.ravel()):
            if int(i) not in self.markers:
                continue
            size, x, y = self.markers[int(i)]
            r = size / 2
            pts = [[x - r, y + r, 0], [x + r, y + r, 0], [x + r, y - r, 0], [x - r, y - r, 0]]
            expected, depth = project(pts, tf, K)
            if min(depth) > 0.02 and np.max(
                np.linalg.norm(expected - uv.reshape(4, 2), axis=1)
            ) < max(7.0, K[0, 0] * 0.10 / min(depth)):
                self.marker_time = time.monotonic()
                return

    def sample(self):
        self.check()
        try:
            self.lower()
            if time.monotonic() - self.marker_time > 1.5:
                return
            img, K, tf = self.drone.camera("front", FRAME)
            stamp = seconds(img.header.stamp)
            if stamp == self.front_stamp:
                return
            self.front_stamp = stamp
            self.survey.observe(self.bridge.imgmsg_to_cv2(img, "bgr8"), tf, K)
            rows = self.survey.records()
            if rows != self.last:
                self.drone.publish(rows)
                self.last = rows
        except (tf2_ros.TransformException, KeyError, ValueError):
            return

    def navigate_wait(self, x, y, z, yaw):
        with self.lock:
            self.check()
            self.drone.go(float(x), float(y), z, yaw)
        deadline = time.monotonic() + 80
        settled = 0
        while time.monotonic() < deadline:
            self.sample()
            if time.monotonic() - self.marker_time > 6:
                raise RuntimeError("Нижняя камера потеряла карту ArUco")
            p = self.drone.position()
            angle = math.atan2(math.sin(p[3] - yaw), math.cos(p[3] - yaw))
            settled = (
                settled + 1 if np.linalg.norm(p[:3] - [x, y, z]) < 0.16 and abs(angle) < 0.12 else 0
            )
            if settled >= 4:
                return
            time.sleep(0.10)
        raise RuntimeError("Коптер не достиг точки")

    def scan(self):
        grid = [(0, 0)] + [
            (x, y)
            for row, y in enumerate((-5.7, 0.0, 5.7))
            for x in ((-5.7, 0.0, 5.7) if row % 2 == 0 else (5.7, 0.0, -5.7))
            if (x, y) != (0, 0)
        ]
        grid.extend((x, y) for y in (-3.0, 3.0) for x in (-3.0, 3.0))
        # Дополнительные точки нужны только если обычный поиск не нашёл три опоры.
        grid.extend((x, y) for y in (-5.7, -3.0, 0.0, 3.0, 5.7)
                    for x in (-5.7, -3.0, 0.0, 3.0, 5.7) if (x, y) not in grid)
        for x, y in grid:
            for k in range(8):
                self.navigate_wait(x, y, HEIGHT, k * math.pi / 4)
                good = [t for t in self.survey.towers if len(t["samples"]) >= 2]
                if len(good) == 3:
                    return good
        return [t for t in self.survey.towers if len(t["samples"]) >= 2]

    def inspect(self, towers):
        if not towers:
            return
        n = np.mean([t["n"] for t in towers], axis=0)
        for tower in sorted(towers, key=lambda t: -np.dot(t["xy"], n)):
            if sum(r["tower"] == tower["id"] for r in self.survey.records()) == 4:
                continue
            self.status = "Осмотр опоры " + str(tower["id"])
            xy = tower["xy"].copy()
            front = tower["n"]
            right = np.array([-front[1], front[0]])
            cm, K, _ = self.drone.camera("front", FRAME)
            back = max(2.9, (HEIGHT - 0.50) * K[1, 1] / max(1.0, cm.height - K[1, 2] - 15))
            views = []
            for face in (1, -1):
                for side in (0.45, -0.45, 0.8, -0.8, 0):
                    eye = xy + back * (face * front + side * right)
                    if np.all(abs(eye) <= 6.05):
                        views.append(eye)
            if not views:
                views = [np.clip(xy + 3 * front, -5.95, 5.95), np.clip(xy - 3 * front, -5.95, 5.95)]
            for eye in views:
                heading = math.atan2(xy[1] - eye[1], xy[0] - eye[0])
                self.navigate_wait(*eye, HEIGHT, heading)
                if sum(r["tower"] == tower["id"] for r in self.survey.records()) == 4:
                    break

    def finish_landing(self):
        end = time.monotonic() + 45
        while time.monotonic() < end:
            if not self.drone.armed():
                return
            time.sleep(0.25)
        raise RuntimeError("Дизарм после посадки не подтверждён")

    def wait_for_cameras(self):
        until = time.monotonic() + 8
        while self.drone.clock_seen == 0 and time.monotonic() < until and not self.action:
            time.sleep(0.1)
        self.check()
        end = time.monotonic() + 6
        while True:
            self.check()
            try:
                _, _, down = self.drone.camera("main", "base_link")
                _, _, front = self.drone.camera("front", "base_link")
                if down[1][2, 2] > -0.65 or front[1][0, 2] < 0.65:
                    raise ValueError("Проверьте направления оптических осей камер")
                break
            except (KeyError, ValueError, tf2_ros.TransformException):
                if time.monotonic() > end:
                    raise RuntimeError("Проверьте оба image_raw, camera_info и TF камер")
                time.sleep(0.1)

    def takeoff(self):
        if self.drone.armed():
            raise RuntimeError("Начинайте с посаженного и разоружённого коптера")
        try:
            home = self.drone.position()[:2]
        except Exception:
            home = None
        with self.lock:
            self.check()
            self.air = True
            self.status = "Взлёт и поиск меток"
            self.drone.go(0.0, 0.0, HEIGHT, float("nan"), up=True)
        end = time.monotonic() + 28
        while time.monotonic() < end:
            self.sample()
            if time.monotonic() - self.marker_time < 1:
                p = self.drone.position()
                if p[2] > HEIGHT - 0.18:
                    if home is None:
                        home = p[:2].copy()
                    break
            time.sleep(0.12)
        else:
            raise RuntimeError("После вертикального взлёта карта не подтверждена")
        return home

    def fly(self):
        try:
            self.survey = Survey()
            self.last = []
            self.drone.publish([])
            self.front_stamp = self.lower_stamp = -1
            self.marker_time = -1e9
            self.wait_for_cameras()
            home = self.takeoff()
            self.status = "Поиск трёх опор"
            self.inspect(self.scan())
            self.status = "Возврат на старт"
            self.navigate_wait(*home, HEIGHT, 0.0)
            with self.lock:
                self.check()
                self.action = "land"
                self.status = "Посадка"
                self.drone.land()
            self.finish_landing()
            if self.action == "land":
                self.status = "На старте. Найдено {}/12".format(len(self.survey.records()))
        except Exception as exc:
            with self.lock:
                if not self.action and self.air:
                    self.action = "land"
                    self.status = "Ошибка: " + str(exc) + ". Посадка"
                    try:
                        self.drone.land()
                    except Exception as land_error:
                        self.status += ": " + str(land_error)
                elif not self.action or self.action == "land":
                    self.status = str(exc)
            if self.air:
                try:
                    self.finish_landing()
                except Exception as err:
                    self.status += " / " + str(err)
        finally:
            with self.lock:
                self.busy = False
                try:
                    self.air = self.air and self.drone.armed()
                except Exception:
                    pass

    def command(self, cmd):
        with self.lock:
            if cmd == "start":
                if self.busy or self.air:
                    return False
                self.busy = True
                self.action = ""
                self.status = "Проверка камер"
                threading.Thread(target=self.fly, daemon=True).start()
                return True
            if cmd not in ("stop", "kill") or not (self.busy or self.air):
                return False
            if self.action == "kill" or (cmd == "stop" and self.action in ("stop", "land")):
                return False
            self.action = cmd
            self.status = "Прервано: посадка" if cmd == "stop" else "Прервано: дизарм"
            if self.air:
                try:
                    if cmd == "stop":
                        self.drone.land()
                    else:
                        self.drone.kill()
                    if not self.busy:
                        self.air = self.drone.armed()
                except Exception as err:
                    self.action = "error"
                    self.status = "Команда не подтверждена: " + str(err)
                    return False
            return True


def worker():
    flight = Mission(Drone())
    flight.command("start")
    closed = threading.Event()

    def buttons():
        for line in sys.stdin:
            flight.command(line.strip())
        closed.set()
        if flight.busy:
            flight.command("stop")

    threading.Thread(target=buttons, daemon=True).start()
    last = None
    while True:
        done = not flight.busy and not flight.air
        state = dict(status=flight.status, air=flight.air, rows=flight.drone.received, done=done)
        if state != last and not closed.is_set():
            try:
                print("LEP " + json.dumps(state), flush=True)
            except BrokenPipeError:
                closed.set()
                if flight.busy:
                    flight.command("stop")
            last = state
        if done and closed.wait(0.25):
            break
        if not done:
            time.sleep(0.15)


if __name__ == "__main__":
    require_simulator()
    worker()

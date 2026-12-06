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
from vision import SLOTS, Survey, project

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

    def camera_view(self, eye, target):
        heading = math.atan2(target[1] - eye[1], target[0] - eye[0])
        c, s = math.cos(heading), math.sin(heading)
        yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        offset, axes = self.front_mount
        camera = (np.array([*eye, HEIGHT]) + yaw @ offset, yaw @ axes)
        return heading, camera

    def viewpoints(self, xy, n, sign=False):
        right = np.array([-n[1], n[0]])
        if sign:
            center = xy + .2505 * n
            points = [[*(center + side * right), z]
                      for side in (-.10, .10) for z in (.50, .70)]
        else:
            points = [[*(xy + dx * right), z + dz]
                      for dx, z in SLOTS for dz in (-.075, .075)]
        candidates = []
        for face in ((1,) if sign else (1, -1)):
            for angle in (30, -30, 50, -50, 65, -65, 0, 75, -75):
                a = math.radians(angle)
                direction = face * math.cos(a) * n + math.sin(a) * right
                for distance in (2.0, 2.6, 3.2, 3.8, 4.5, 5.0):
                    eye = np.clip(xy + distance * direction, -6.0, 6.0)
                    delta = eye - xy
                    d = np.linalg.norm(delta)
                    if not 1.0 < d < 5.6:
                        continue
                    if sign and delta @ n < .45:
                        continue
                    if not sign and abs(delta @ n) < .42 * d:
                        continue
                    heading, camera = self.camera_view(eye, xy)
                    pixels, depths = project(points, camera, self.front_K)
                    if min(depths) <= .5:
                        continue
                    if (np.any(pixels < 10) or
                            np.any(pixels > np.array(self.front_size) - 10)):
                        continue
                    if sign:
                        width = min(np.linalg.norm(pixels[2] - pixels[0]),
                                    np.linalg.norm(pixels[3] - pixels[1]))
                        if width < 6:
                            continue
                        quality = min(width, 20) / 5
                    else:
                        quality = 4.0 / d
                    # A diagonal view separates the projections of the towers.
                    quality += abs(delta @ right) / d
                    candidates.append((eye, heading, quality))
        return candidates

    @staticmethod
    def new_view(eye, heading, visited):
        return all(np.linalg.norm(eye - old) > .55 or
                   abs(math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))) > .45
                   for old, yaw in visited)

    def line_ready(self):
        if len(self.survey.best_towers()) == 3:
            return True
        # A third plate near the map boundary may have only one viable
        # viewpoint. Accept it only with stable measurements and two other
        # independently confirmed towers on the same line.
        group = self.survey.best_towers(independent=False)
        return (len(group) == 3 and sum(len(t['views']) >= 2 for t in group) >= 2
                and all(len(t['samples']) >= 3 and
                        np.median([np.linalg.norm(p - t['xy']) for p, _ in t['samples']]) < .16
                        for t in group))

    def search_line(self, visited):
        # Once a plate is visible, search along its measured normal rather
        # than continuing full circles around every grid point.
        targets_seen = []
        for _ in range(20):
            if self.line_ready():
                return
            known = self.survey.best_towers(independent=False)
            if not known:
                return
            n = np.mean([t['n'] for t in known], axis=0)
            n /= np.linalg.norm(n)
            if len(known) > 1:
                ends = sorted(known, key=lambda t: t['xy'] @ n)
                n = ends[-1]['xy'] - ends[0]['xy']
                n /= np.linalg.norm(n)
            center = np.mean([t['xy'] for t in known], axis=0)
            targets = [(t['xy'], t) for t in known if len(t['views']) < 2]
            # Include the ends of the usable line segment, where an outward
            # facing plate may be visible only from a small region of the map.
            right = np.array([-n[1], n[0]])
            bound = 6.0 - .305 * abs(n) - .655 * abs(right)
            lo, hi = -10.4, 10.4
            for i in range(2):
                if abs(n[i]) > 1e-6:
                    a, b = sorted(((-bound[i] - center[i]) / n[i], (bound[i] - center[i]) / n[i]))
                    lo, hi = max(lo, a), min(hi, b)
            if lo <= hi:
                for step in np.linspace(lo, hi, max(2, int(math.ceil((hi - lo) / .75)) + 1)):
                    xy = center + step * n
                    if len(known) == 2:
                        along = sorted([step] + [(t['xy'] - center) @ n for t in known])
                        if along[-1] - along[0] < 4.65 or along[-1] - along[0] > 10.4 or min(np.diff(along)) < .80:
                            continue
                    targets.append((xy, None))
            current = self.drone.position()[:2]
            best = None
            for xy, track in targets:
                if np.any(abs(xy) > 5.95):
                    continue
                if track is None and any(np.linalg.norm(t['xy'] - xy) < .85 for t in known):
                    continue
                if sum(np.linalg.norm(xy - p) < .65 for p in targets_seen) >= (2 if track is not None else 1):
                    continue
                for eye, heading, quality in self.viewpoints(xy, n, sign=True):
                    if not self.new_view(eye, heading, visited):
                        continue
                    if track is not None and any(np.linalg.norm(eye - g['eye']) < .65 for g in track['views']):
                        continue
                    delta = eye - xy
                    direction = delta / np.linalg.norm(delta)
                    obstruction = 0.
                    for other in known:
                        v = other['xy'] - xy
                        along = v @ direction
                        if .25 < along < np.linalg.norm(delta):
                            obstruction += max(0., .65 - np.linalg.norm(v - along * direction)) * 3
                    score = quality - obstruction - .25 * np.linalg.norm(eye - current)
                    if track is not None:
                        score += 1.5
                    if best is None or score > best[0]:
                        best = (score, xy, eye, heading)
            if best is None:
                return
            _, xy, eye, heading = best
            targets_seen.append(xy)
            visited.append((eye, heading))
            self.status = 'Поиск недостающих опор ({}/3)'.format(len(known))
            self.navigate_wait(*eye, HEIGHT, heading)

    def scan(self):
        cm, self.front_K, self.front_mount = self.drone.camera('front', 'base_link')
        self.front_size = (cm.width, cm.height)
        # Coarse search, followed by extra points only if the line was not found.
        grid = [(0., 0.)] + [(x, y) for y in (-5.7, 0., 5.7)
                              for x in (-5.7, 0., 5.7) if (x, y) != (0., 0.)]
        grid += [(x, y) for y in (-3., 0., 3.) for x in (-3., 0., 3.) if (x, y) != (0., 0.)]
        grid += [(x, y) for x in (-5.7, 5.7) for y in (-3., 3.)]
        grid += [(x, y) for y in (-5.7, 5.7) for x in (-3., 3.)]
        visited = []
        directed_count = 0
        last_count = 0
        while grid:
            current = self.drone.position()
            eye = np.array(grid.pop(min(range(len(grid)), key=lambda i: np.linalg.norm(current[:2] - grid[i]))))
            for k in range(8):
                heading = current[3] + k * math.pi / 4
                if not self.new_view(eye, heading, visited):
                    continue
                visited.append((eye, heading))
                self.navigate_wait(*eye, HEIGHT, heading)
                if self.line_ready():
                    return self.survey.finalize()
                count = len(self.survey.best_towers(independent=False))
                if count > last_count and directed_count < 3:
                    directed_count += 1
                    last_count = count
                    self.search_line(visited)
                    if self.line_ready():
                        return self.survey.finalize()
                    last_count = len(self.survey.best_towers(independent=False))
                    # The directed search moved away; resume at the nearest
                    # grid point rather than flying back for every heading.
                    grid.append(tuple(eye))
                    break
        return self.survey.finalize()

    def complete(self, tower):
        return sum(r['tower'] == tower['id'] for r in self.survey.records()) == 4

    def inspect(self, towers):
        for tower in towers:
            if self.complete(tower):
                continue
            self.status = 'Осмотр опоры ' + str(tower['id'])
            views = self.viewpoints(tower['xy'], tower['n'])
            visited = []
            # Stay at a useful view long enough for several fresh frames.
            # Change viewpoint only when some of the four slots are missing.
            for _ in range(5):
                if self.complete(tower):
                    break
                current = self.drone.position()[:2]
                choices = [(eye, heading, quality) for eye, heading, quality in views
                           if all(np.linalg.norm(eye - old) > 1.0 for old, _ in visited)]
                if not choices:
                    break
                def rank(view):
                    eye, _, quality = view
                    # Avoid repeating the same viewing direction and looking
                    # through the other towers on the line.
                    delta = eye - tower['xy']
                    direction = delta / np.linalg.norm(delta)
                    overlap = 0.0
                    for other in towers:
                        if other is tower:
                            continue
                        v = other['xy'] - tower['xy']
                        along = v @ direction
                        if 0 < along < np.linalg.norm(delta):
                            lateral = np.linalg.norm(v - along * direction)
                            overlap += max(0., .8 - lateral) * 2
                    if visited:
                        diversity = min(1. - direction @ ((old - tower['xy']) / np.linalg.norm(old - tower['xy']))
                                        for old, _ in visited)
                    else:
                        diversity = 0.
                    return quality - overlap + diversity - .18 * np.linalg.norm(eye - current)
                eye, heading, _ = max(choices, key=rank)
                visited.append((eye, heading))
                self.navigate_wait(*eye, HEIGHT, heading)
                end = time.monotonic() + 1.8
                while not self.complete(tower) and time.monotonic() < end:
                    self.sample()
                    time.sleep(.10)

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
            towers = self.scan()
            self.last = self.survey.records()
            self.drone.publish(self.last)
            self.inspect(towers)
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

#!/usr/bin/env python3
import json
import math
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

from gazebo_pose import require_simulator
from marker_map import ROOT, read_markers


def marker_patterns(markers):
    from cv2 import aruco

    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_1000)
    draw = getattr(aruco, "generateImageMarker", None) or aruco.drawMarker
    return [
        dict(
            id=marker_id,
            x=x,
            y=y,
            size=size,
            bits="".join("1" if pixel else "0" for pixel in draw(dictionary, marker_id, 6).flat),
        )
        for marker_id, (size, x, y) in markers.items()
    ]


def read_wires():
    files = [
        p for p in (ROOT / "runs").glob("*/line.sdf") if (p.parent / "ground_truth.json").is_file()
    ]
    if not files:
        return []
    model = ET.parse(str(max(files, key=lambda f: f.stat().st_mtime))).getroot()
    wires = []
    for link in model.findall("model/link"):
        if not link.get("name", "").startswith("span_"):
            continue
        for v in link.findall("visual"):
            x, y, z, roll, pitch, yaw = map(float, v.findtext("pose").split())
            half = float(v.findtext("geometry/cylinder/length")) * 0.5 * math.sin(pitch)
            dx, dy = half * math.cos(yaw), half * math.sin(yaw)
            wires.append([x - dx, y - dy, x + dx, y + dy])
    return wires


class Control:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.busy = False
        self.air = False
        self.status = "Готов к запуску"
        self.rows = []
        self.markers = read_markers()
        self.patterns = marker_patterns(self.markers)
        self.wires = read_wires()

    def listen(self, proc):
        last_message = False
        for line in proc.stdout:
            if not line.startswith("LEP "):
                print(line, end="", flush=True)
                continue
            data = json.loads(line[4:])
            with self.lock:
                if self.process is not proc:
                    continue
                self.status = data["status"]
                self.air = data["air"]
                self.rows = data["rows"]
                last_message = data["done"]
                self.busy = not last_message
        rc = proc.wait()
        with self.lock:
            if self.process is not proc:
                return
            self.busy = False
            self.process = None
            if rc or not last_message:
                self.status = "Нода завершилась с ошибкой. См. терминал."

    def command(self, cmd):
        with self.lock:
            if cmd == "start":
                if self.busy or self.air:
                    return False
                if self.process:
                    self.process.stdin.close()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.status = "Ожидание завершения предыдущей миссии"
                        return False
                self.wires = read_wires()
                self.process = subprocess.Popen(
                    [sys.executable, "-u", str(ROOT / "mission.py"), "--fly"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    encoding="utf-8",
                    start_new_session=True,
                )
                self.busy = True
                self.rows = []
                self.status = "Запуск mission.py"
                print(" ".join(self.process.args), flush=True)
                threading.Thread(target=self.listen, args=(self.process,), daemon=True).start()
                return True
            if not self.process or not (self.busy or self.air) or cmd not in ("stop", "kill"):
                return False
            try:
                self.process.stdin.write(cmd + "\n")
                self.process.stdin.flush()
                return True
            except (OSError, ValueError):
                return False


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def serve(mission):
    class Page(BaseHTTPRequestHandler):
        def answer(self, status, data, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.answer(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/markers":
                self.answer(200, json.dumps(mission.patterns).encode(), "application/json")
            elif self.path == "/state":
                with mission.lock:
                    data = dict(
                        status=mission.status,
                        busy=mission.busy,
                        air=mission.air,
                        rows=mission.rows,
                        wires=mission.wires,
                        markers=list(mission.markers.values()),
                    )
                self.answer(
                    200,
                    json.dumps(data, ensure_ascii=False).encode(),
                    "application/json; charset=utf-8",
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if self.headers.get("Origin") not in (
                "http://127.0.0.1:8088",
                "http://localhost:8088",
            ) or self.path not in ("/start", "/stop", "/kill"):
                self.send_error(403)
                return
            ok = mission.command(self.path[1:])
            self.answer(200 if ok else 409, b"{}", "application/json")

        def log_message(self, *args):
            pass

    with Server(("127.0.0.1", 8088), Page) as server:
        print("mission.py | http://127.0.0.1:8088 | /insulators", flush=True)
        server.serve_forever()


def main():
    require_simulator()
    serve(Control())


if __name__ == "__main__":
    main()

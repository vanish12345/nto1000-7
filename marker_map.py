from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_markers():
    result = {}
    for line in (ROOT / "aruco_map.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            i, size, x, y, *_ = map(float, line.split())
            result[int(i)] = (size, x, y)
    return result

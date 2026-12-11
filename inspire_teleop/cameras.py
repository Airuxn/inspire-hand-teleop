"""Video cameras by a name that stays the same after a reboot.

Linux numbers `/dev/video*` in the order it finds the cameras at boot, so the same camera can
be video0 one day and video2 the next. Each USB camera also has a second node that carries
metadata, not images. `list_cameras` lists only the image nodes, each with the stable name
udev gives it in `/dev/v4l/by-id`, which the app remembers instead of the number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SYSFS = Path("/sys/class/video4linux")
BY_ID = Path("/dev/v4l/by-id")
_IMAGE_NODE = "-video-index0"


@dataclass(frozen=True)
class CameraInfo:
    index: int  # the N of /dev/videoN, for OpenCV
    name: str  # what the camera calls itself, e.g. "Integrated Camera"
    key: str  # stable across reboots: the by-id name, else "videoN"

    @property
    def label(self) -> str:
        return f"{self.name} (video{self.index})"


def list_cameras(sysfs: Path = SYSFS, by_id: Path = BY_ID) -> list[CameraInfo]:
    """The cameras that deliver images, by device number; video0 when none can be listed."""
    keys = {
        link.resolve().name: link.name.removesuffix(_IMAGE_NODE)
        for link in by_id.glob(f"*{_IMAGE_NODE}")
    }
    cameras = []
    for node in sysfs.glob("video*"):
        match = re.fullmatch(r"video(\d+)", node.name)
        if match is None or _read(node / "index", "0") != "0":
            continue
        name = _read(node / "name", node.name).split(":")[0].strip() or node.name
        cameras.append(CameraInfo(int(match[1]), name, keys.get(node.name, node.name)))
    return sorted(cameras, key=lambda c: c.index) or [CameraInfo(0, "Camera", "video0")]


def pick(cameras: list[CameraInfo], key: str | None, avoid: int | None = None) -> CameraInfo | None:
    """The camera remembered as `key`, else the first one; never the one numbered `avoid`."""
    free = [c for c in cameras if c.index != avoid]
    return next((c for c in free if c.key == key), free[0] if free else None)


def _read(path: Path, default: str) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return default

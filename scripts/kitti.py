"""KITTI'nin olcu tarafi: kalibrasyon, elle isaretlenmis 3B kutular, gercek mesafe.

Arac kutulari lazer noktalarinin uzerinde elle cizilmis ve butun surus boyunca
takip edilmis. Buradan her karede her aracin uc gercegi cikiyor: kameraya en
yakin yuzeyinin mesafesi, o mesafenin nasil degistigi, ve kutunun goruntude
nereye dustugu (tespitle eslestirmek icin).

Yalnizca numpy ister.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "kitti"

#: KITTI aracinda kamera yerden bu kadar yuksekte (veri setinin kendi olcusu).
CAMERA_HEIGHT = 1.65
#: Kareler 10 Hz, kesin zamanlar timestamps.txt icinde.
VEHICLES = ("Car", "Van", "Truck")


def _numbers(path: Path) -> dict[str, np.ndarray]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, values = line.partition(":")
        try:
            out[key] = np.array([float(v) for v in values.split()])
        except ValueError:
            pass                                  # tarih satiri
    return out


@dataclass
class Camera:
    """Sol renkli kamera: `projection` metreyi piksele, `mount` lazeri kameraya cevirir."""

    projection: np.ndarray
    mount: np.ndarray

    @property
    def focal(self) -> float:
        return float(self.projection[0, 0])

    @property
    def horizon(self) -> float:
        """Kamera yola paralel monte edilmis: ufuk, optik merkezin satiri."""
        return float(self.projection[1, 2])

    @property
    def center(self) -> float:
        return float(self.projection[0, 2])

    def pixels(self, points: np.ndarray) -> np.ndarray:
        p = np.c_[points, np.ones(len(points))] @ self.projection.T
        return p[:, :2] / p[:, 2:]


def read_camera(folder: Path = DATA / "calib") -> Camera:
    camera = _numbers(folder / "calib_cam_to_cam.txt")
    laser = _numbers(folder / "calib_velo_to_cam.txt")
    turn, move = np.eye(4), np.eye(4)
    turn[:3, :3] = camera["R_rect_00"].reshape(3, 3)
    move[:3, :3], move[:3, 3] = laser["R"].reshape(3, 3), laser["T"]
    return Camera(camera["P_rect_02"].reshape(3, 4), turn @ move)


def read_seconds(drive: str) -> np.ndarray:
    """Karelerin surusun basindan itibaren saniyesi."""
    lines = (DATA / drive / "timestamps.txt").read_text(encoding="utf-8").split("\n")
    stamps = [np.datetime64(line.strip().replace(" ", "T")) for line in lines if line.strip()]
    return (np.array(stamps) - stamps[0]) / np.timedelta64(1, "s")


def corners(height: float, width: float, length: float, pose: tuple[float, ...],
            camera: Camera) -> np.ndarray:
    """Kutunun sekiz kosesi, kamera ekseninde (x sag, y asagi, z ileri)."""
    x, y, z, yaw = pose[:4]
    flat = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * (length / 2, width / 2)
    c, s = np.cos(yaw), np.sin(yaw)
    ground = flat @ np.array([[c, s], [-s, c]]) + (x, y)
    points = np.r_[np.c_[ground, np.full(4, z)], np.c_[ground, np.full(4, z + height)]]
    return (np.c_[points, np.ones(8)] @ camera.mount.T)[:, :3]


def read_truth(drive: str, camera: Camera, size: tuple[int, int]) -> list[dict]:
    """Her karede her aracin gercek mesafesi ve goruntudeki kutusu."""
    width, height = size
    rows = []
    root = ET.parse(DATA / drive / "tracklet_labels.xml").getroot()
    for number, item in enumerate(root.find("tracklets").findall("item")):
        kind = item.findtext("objectType")
        if kind not in VEHICLES:
            continue
        shape = [float(item.findtext(k)) for k in ("h", "w", "l")]
        first = int(item.findtext("first_frame"))
        for n, pose in enumerate(item.find("poses").findall("item")):
            at = [float(pose.findtext(k)) for k in ("tx", "ty", "tz", "rz")]
            box = corners(*shape, at, camera)
            if box[:, 2].min() < 1.0:
                continue                          # yanimizda ya da arkamizda
            seen = camera.pixels(box)
            low, high = seen.min(0), seen.max(0)
            if high[0] < 0 or low[0] > width or high[1] < 0 or low[1] > height:
                continue
            rows.append({
                "frame": first + n, "object": number, "kind": kind,
                "z": float(box[:, 2].min()), "x": float(box[:, 0].mean()),
                "height": shape[0],
                "box": (max(0.0, low[0]), max(0.0, low[1]),
                        min(width - 1.0, high[0]), min(height - 1.0, high[1])),
                "occlusion": int(pose.findtext("occlusion")),
                "truncation": int(pose.findtext("truncation")),
            })
    return rows

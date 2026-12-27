"""Uzun bir dashcam kaydindan kameranin geometrisini cikarir. Elle nokta secilmiyor.

v1 yolun uzerinde dort nokta secip dortgenin boyunu 12 metre VARSAYIYORDU, cunku
araclarin eni odak uzakligini ele vermiyor. Dogru, ama binalar veriyor. Dort sayi
dort ayri ipucundan geliyor:

    ufuk, yukseklik   Araclarin kutulari. Kutunun boyu sifira giderken alt kenari
                      ufka variyor, aradaki dogrunun egimi de kameranin
                      yuksekligini aracin boyuna bagliyor.
    odak uzakligi     Duvar ve direk gibi dusey kenarlar. Kamera ufkun ustune ya
                      da altina bakiyorsa hepsi tek bir noktaya dogru yatiyor, o
                      noktanin uzakligi odagin karesiyle buyuyor.
    gidis yonu        Serit ve yol kenari cizgilerinin kesistigi sutun. Ayni
                      noktanin satiri ufku ikinci kez, bagimsiz olarak veriyor.

Kutudan ufuk ve yukseklik bulma isi KITTI'de sinandi (`--kitti`): dogrusu 172.9
piksel ve 1.65 metre.

Kullanim:
    python scripts/calibrate_camera.py kayit.mkv --hood 0.85
    python scripts/calibrate_camera.py kare_klasoru --hood 0.85
    python scripts/calibrate_camera.py --kitti
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # bos deger Windows'ta yok sayiliyor

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from perception.ranging import TYPICAL_HEIGHT  # noqa: E402

CAR = 2
#: Olcum bu genislikte yapiliyor.
WIDTH = 1920
#: Bundan kisa kutu ve cizgi parcasi (piksel) kullanilmiyor.
MIN_BOX, MIN_EDGE, MIN_LINE = 24, 60, 70
#: Dusey kenarin beklenen acidan sapmasi, radyan.
LEAN_NOISE = 0.012


def line(x: np.ndarray, y: np.ndarray, noise: np.ndarray) -> tuple[float, float]:
    """Aykiri noktalardan az etkilenen agirlikli dogru: (egim, kesisme)."""
    design, weight = np.c_[x, np.ones(len(x))], 1 / noise
    current = weight
    for _ in range(30):
        found, *_ = np.linalg.lstsq(design * current[:, None], y * current, rcond=None)
        left = np.abs(y - design @ found) * weight
        limit = 1.3 * 1.48 * np.median(left) + 1e-9
        current = weight * np.sqrt(np.minimum(1, limit / np.maximum(left, 1e-9)))
    return float(found[0]), float(found[1])


def horizon_and_height(boxes: np.ndarray) -> tuple[float, float]:
    """(x1, y1, x2, y2) otomobil kutularindan ufkun satiri ve kamera yuksekligi."""
    tall = boxes[:, 3] - boxes[:, 1]
    slope, horizon = line(tall, boxes[:, 3], np.maximum(0.08 * tall, 4.0))
    return horizon, slope * TYPICAL_HEIGHT[CAR][0]


def upright_edges(gray: np.ndarray, floor: int, detector) -> np.ndarray:
    """Dikeye yakin uzun kenarlar: (x1, y1, x2, y2), ust uc once."""
    found = detector.detect(gray[:floor])[0]
    if found is None:
        return np.zeros((0, 4))
    found = found.reshape(-1, 4)
    flipped = found[:, 1] > found[:, 3]
    found[flipped] = found[flipped][:, [2, 3, 0, 1]]
    step = found[:, 2:] - found[:, :2]
    long = np.hypot(*step.T) > MIN_EDGE
    side = np.abs(found[:, [0, 2]].mean(1) - gray.shape[1] / 2) > gray.shape[1] / 10
    return found[long & side & (np.abs(np.arctan2(step[:, 0], step[:, 1])) < 0.62)]


def focal_and_roll(edges: np.ndarray, horizon: float, size: tuple[int, int],
                   focals: np.ndarray, rolls: np.ndarray) -> tuple[float, float]:
    """Kenarlarin yatikligini en iyi aciklayan odak (piksel) ve kamera yatikligi (radyan)."""
    height, width = size
    offset = horizon - height / 2
    if abs(offset) < 0.03 * height:
        raise SystemExit("Kamera ufka bakiyor: dusey kenarlar paralel, odak buradan okunamaz.")
    x, y = edges[:, [0, 2]] - width / 2, edges[:, [1, 3]] - height / 2
    weight = np.minimum(np.hypot(x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]), 250.0)
    right = x.mean(1) > 0                          # iki yan esit sayilsin
    weight = np.where(right, weight / weight[right].sum(), weight / weight[~right].sum())
    best = (-1.0, 0.0, 0.0)
    for roll in rolls:
        c, s = np.cos(roll), np.sin(roll)
        u, v = c * x + s * y, c * y - s * x
        lean = np.arctan2(u[:, 1] - u[:, 0], v[:, 1] - v[:, 0])
        for focal in focals:
            wanted = np.arctan2(u.mean(1), v.mean(1) + focal**2 / offset)
            score = float((weight * np.exp(-0.5 * ((lean - wanted) / LEAN_NOISE) ** 2)).sum())
            best = max(best, (score, float(focal), float(roll)))
    return best[1], best[2]


def meeting_point(gray: np.ndarray, top: int, floor: int, detector, rng) -> tuple | None:
    """Sola ve saga yatan yol cizgilerinin kesistigi nokta, RANSAC ile. Yoksa None."""
    found = detector.detect(gray[top:floor])[0]
    if found is None:
        return None
    found = found.reshape(-1, 4) + (0, top, 0, top)
    step = found[:, 2:] - found[:, :2]
    angle = np.degrees(np.arctan2(np.abs(step[:, 1]), np.abs(step[:, 0])))
    keep = (np.hypot(*step.T) > MIN_LINE) & (angle > 12) & (angle < 80)
    found, step = found[keep], step[keep]
    left = step[:, 0] * step[:, 1] < 0
    if left.sum() < 2 or (~left).sum() < 2:
        return None
    length, middle = np.hypot(*step.T), (found[:, :2] + found[:, 2:]) / 2
    lines = np.cross(np.c_[found[:, :2], np.ones(len(found))], np.c_[found[:, 2:], np.ones(len(found))])
    best = (0.0, 0.0, 0.0)
    for _ in range(400):
        point = np.cross(lines[rng.choice(np.flatnonzero(left))], lines[rng.choice(np.flatnonzero(~left))])
        if abs(point[2]) < 1e-9:
            continue
        u, v = point[:2] / point[2]
        to = (u, v) - middle
        off = np.abs(to[:, 0] * step[:, 1] - to[:, 1] * step[:, 0]) / (np.hypot(*to.T) * length + 1e-9)
        good = off < 0.012
        best = max(best, (min(length[good & left].sum(), length[good & ~left].sum()), u, v))
    return best if best[0] > 250 else None


def sample(source: Path, count: int):
    """Kayda esit araliklarla yayilmis kareler, WIDTH genislikte."""
    def fit(image: np.ndarray) -> np.ndarray:
        size = (WIDTH, round(image.shape[0] * WIDTH / image.shape[1]))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    if source.is_dir():
        images = sorted(source.glob("*.jpg"))
        for n in sorted({round(i) for i in np.linspace(0, len(images) - 1, count)}):
            yield fit(cv2.imdecode(np.fromfile(str(images[n]), np.uint8), cv2.IMREAD_COLOR))
        return
    capture = cv2.VideoCapture(str(source))
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    for n in np.linspace(0.01, 0.99, count) * total:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(n))
        ok, image = capture.read()
        if ok:
            yield fit(image)
    capture.release()


def resampled(rows: list, fit, count: int = 100) -> tuple[float, float]:
    """Kareler yeniden cekilince sonucun %90'inin dustugu aralik."""
    rng = np.random.default_rng(0)
    values = [fit(np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))]))
              for _ in range(count)]
    return tuple(np.percentile(values, [5, 95]))


def check_kitti() -> int:
    """Cevabi bilinen kamerada: kutular ufku ve yuksekligi ne kadar dogru veriyor?"""
    import csv
    import gzip

    with gzip.open(ROOT / "results" / "kitti_dev_objects.csv.gz", "rt", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if int(r["class"]) == CAR and float(r["conf"]) >= 0.4]
    boxes = np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rows])
    whole = (boxes[:, 0] > 5) & (boxes[:, 2] < 1237) & (boxes[:, 3] < 370)
    horizon, height = horizon_and_height(boxes[whole])
    print(f"KITTI gelistirme surusleri, {whole.sum()} kutu")
    print(f"  ufuk {horizon:.1f} piksel (gercegi 172.9), kamera {height:.2f} m (gercegi 1.65)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path, nargs="?", help="Kayit ya da icinde jpg olan klasor")
    parser.add_argument("--hood", type=float, default=1.0, help="Kaputun basladigi satir (oran)")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--kitti", action="store_true", help="Yontemi KITTI'de sina ve cik")
    args = parser.parse_args(argv)
    if args.kitti:
        return check_kitti()
    if args.video is None:
        parser.error("video gerekli")

    import torch

    from perception.config import DetectionConfig
    from perception.detection import YOLODetector

    torch.set_num_threads(args.threads)
    detector = YOLODetector(DetectionConfig(model=args.model, device="cpu", conf=0.4, imgsz=960,
                                            classes=[CAR]))
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    boxes, grays = [], []
    for image in sample(args.video, args.frames):
        height, width = image.shape[:2]
        found = np.array([d.xyxy for d in detector.detect(image)]).reshape(-1, 4)
        whole = ((found[:, 0] > 8) & (found[:, 2] < width - 8) & (found[:, 1] > 8)
                 & (found[:, 3] < args.hood * height - 10) & (found[:, 3] - found[:, 1] > MIN_BOX))
        boxes.append(found[whole])
        grays.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    size = grays[0].shape
    horizon, camera = horizon_and_height(np.concatenate(boxes))
    low, high = resampled(boxes, lambda b: horizon_and_height(b)[0])
    print(f"{len(grays)} kare, {sum(map(len, boxes))} otomobil kutusu")
    print(f"ufuk        {horizon:.0f} [{low:.0f}, {high:.0f}] piksel -> horizon: {horizon / size[0]:.3f}")
    print(f"yukseklik   {camera:.2f} m (otomobil boyu {TYPICAL_HEIGHT[CAR][0]} m sayilirsa) "
          f"-> height_m: {camera:.2f}")

    rng = np.random.default_rng(0)
    points = [meeting_point(g, int(horizon) + 20, int(args.hood * size[0]), segments, rng) for g in grays]
    points = np.array([p for p in points if p])
    center = float(np.median(points[:, 1])) if len(points) else size[1] / 2
    if len(points):
        print(f"yol cizgileri {len(points)} karede kesisiyor: satir {np.median(points[:, 2]):.0f}, "
              f"sutun {center:.0f} -> center: {center / size[1]:.3f}")

    edges = [upright_edges(g, int(horizon) + 20, segments) for g in grays]
    focals, rolls = np.arange(0.25, 1.2, 0.0125) * size[1], np.radians(np.arange(-5, 5.1, 0.5))
    focal, roll = focal_and_roll(np.concatenate(edges), horizon, size, focals, rolls)
    near = focals[np.abs(focals - focal) < 0.2 * size[1]]
    low, high = resampled(edges, lambda e: focal_and_roll(e, horizon, size, near, [roll])[0], 40)
    print(f"odak        {focal:.0f} [{low:.0f}, {high:.0f}] piksel, yatay aci "
          f"{2 * np.degrees(np.arctan(size[1] / 2 / focal)):.0f} derece, yatiklik "
          f"{np.degrees(roll):+.1f} derece -> focal: {focal / size[1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

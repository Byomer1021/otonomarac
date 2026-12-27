"""Suruslerde butun modelleri calistirir ve gorduklerini tabloya yazar.

Bu betik hicbir mesafe hesaplamaz. Her karede her aracin tespit kutusunu, iz
kimligini ve iki derinlik modelinin o kutuda ne okudugunu yazar, yanina da
ayni aracin lazerdeki gercek mesafesini koyar. Mesafe ve carpisma suresi
hesaplari `src/perception/ranging.py` icinde ve bu tablodan yeniden
uretiliyor, yani olcumu tekrarlamak icin 5 GB goruntu gerekmiyor.

    results/kitti_objects.csv.gz   kare, iz, kutu, derinlik okumalari, gercek mesafe
    results/kitti_frames.csv.gz    kare, saniye, yolun derinlik okumalari

Kullanim (once scripts/fetch_kitti.py):
    python scripts/kitti_run.py --part dev
    python scripts/kitti_run.py --part test

Tespit ve takip her karede calisiyor. Derinlik modelleri CPU'da kare basina iki
saniyeyi buldugu icin bes karede bir. Aradaki karelerde o sutunlar bos.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # bos deger Windows'ta yok sayiliyor

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import kitti  # noqa: E402
from fetch_kitti import DEV, TEST  # noqa: E402
from perception.config import DepthConfig, DetectionConfig, TrackingConfig  # noqa: E402
from perception.depth import DepthEstimator  # noqa: E402
from perception.detection import VEHICLE_CLASSES, YOLODetector  # noqa: E402
from perception.tracking import ObjectTracker  # noqa: E402

RELATIVE = "depth-anything/Depth-Anything-V2-Small-hf"
METRIC = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"

#: Tespit ile gercek kutunun ayni arac sayilmasi icin gereken ortusme.
SAME = 0.5
#: Yol okumasi: kameranin onundeki serit, bu mesafeler arasinda.
ROAD_NEAR, ROAD_FAR, ROAD_HALF = 6.0, 30.0, 1.2

OBJECTS = ("drive", "frame", "track", "class", "conf", "x1", "y1", "x2", "y2",
           "rel_low", "rel_mid", "met_low", "met_mid",
           "truth", "kind", "z", "x", "occlusion", "truncation", "ty1", "ty2")
FRAMES = ("drive", "frame", "seconds", "row", "rel", "met")


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area = [(v[:, 2] - v[:, 0]) * (v[:, 3] - v[:, 1]) for v in (a, b)]
    return inter / (area[0][:, None] + area[1][None] - inter + 1e-9)


def reading(depth: np.ndarray, box: tuple, low: bool) -> float:
    """Kutunun icindeki okumalarin ortancasi: alt ceyrek (v1) ya da orta bolge."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    top, bottom = (y2 - 0.25 * h, y2) if low else (y1 + 0.35 * h, y1 + 0.75 * h)
    patch = depth[max(0, int(top)):max(1, int(np.ceil(bottom))),
                  max(0, int(x1 + 0.25 * w)):max(1, int(np.ceil(x2 - 0.25 * w)))]
    return float(np.median(patch)) if patch.size else float("nan")


def road(camera: kitti.Camera, maps: list[np.ndarray], boxes: np.ndarray) -> list[tuple]:
    """Arac bulunmayan yol pikselleri: satir ve modellerin o satirdaki okumasi."""
    height, width = maps[0].shape
    out = []
    for z in np.geomspace(ROAD_NEAR, ROAD_FAR, 14):
        v = camera.horizon + camera.focal * kitti.CAMERA_HEIGHT / z
        reach = camera.focal * ROAD_HALF / z
        left, right = int(camera.center - reach), int(camera.center + reach) + 1
        row = int(round(v))
        if row >= height:
            continue
        covered = ((boxes[:, 1] - 2 < v) & (boxes[:, 3] + 6 > v)
                   & (boxes[:, 0] < right) & (boxes[:, 2] > left)).any() if len(boxes) else False
        if not covered:
            out.append((row, *(float(np.median(m[row, left:right])) for m in maps)))
    return out


def scan(drive: str, camera: kitti.Camera, detector, depths, every: int) -> tuple[list, list]:
    folder = kitti.DATA / drive
    images = sorted((folder / "image_02").glob("*.png"))
    seconds = kitti.read_seconds(drive)
    first = cv2.imread(str(images[0]))
    truth: dict[int, list[dict]] = {}
    for row in kitti.read_truth(drive, camera, (first.shape[1], first.shape[0])):
        truth.setdefault(row["frame"], []).append(row)
    tracker = ObjectTracker(TrackingConfig())
    tracker.configure_for_fps(10.0)
    objects, frames = [], []
    for n, path in enumerate(images):
        image = cv2.imread(str(path))
        found = tracker.update(detector.detect(image), n)
        maps = [d.infer(image) for d in depths] if n % every == 0 else []
        boxes = np.array([d.xyxy for d in found]).reshape(-1, 4)
        for row, rel, met in road(camera, maps, boxes) if maps else ():
            frames.append((drive, n, f"{seconds[n]:.3f}", row, f"{rel:.4f}", f"{met:.3f}"))
        if not frames or frames[-1][1] != n:
            frames.append((drive, n, f"{seconds[n]:.3f}", "", "", ""))
        real = truth.get(n, [])
        ious = overlap(boxes, np.array([r["box"] for r in real]).reshape(-1, 4))
        taken: set[int] = set()
        for i in np.argsort([-d.conf for d in found]):
            det = found[i]
            if det.cls_id not in VEHICLE_CLASSES:
                continue
            match = None
            if len(real):
                j = int(np.argmax([v if k not in taken else -1 for k, v in enumerate(ious[i])]))
                if ious[i][j] >= SAME and j not in taken:
                    match = real[j]
                    taken.add(j)
            objects.append((
                drive, n, det.track_id, det.cls_id, f"{det.conf:.3f}",
                *(f"{v:.2f}" for v in det.xyxy),
                *((f"{reading(m, det.xyxy, low):.4f}" for m in maps for low in (True, False))
                  if maps else ("",) * 4),
                *((match["object"], match["kind"], f"{match['z']:.3f}", f"{match['x']:.3f}",
                   match["occlusion"], match["truncation"],
                   f"{match['box'][1]:.1f}", f"{match['box'][3]:.1f}")
                  if match else ("",) * 8)))
    return objects, frames


def write(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime sabit: ayni satirlar her zaman bayt bayt ayni dosyayi uretsin.
    with gzip.GzipFile(path, "wb", mtime=0) as raw:
        lines = [",".join(header)]
        lines += [",".join(str(v) for v in row) for row in rows]
        raw.write(("\n".join(lines) + "\n").encode("utf-8"))


def read(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--part", choices=("dev", "test"), default="dev")
    parser.add_argument("--drives", nargs="+", default=None)
    parser.add_argument("--width", type=int, default=924, help="Derinlik modelinin girdi genisligi")
    parser.add_argument("--every", type=int, default=5, help="Derinlik kac karede bir")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    camera = kitti.read_camera()
    detector = YOLODetector(DetectionConfig(model="yolov8s.pt", device="cpu"))
    depths = [DepthEstimator(DepthConfig(model=m, device="cpu", input_width=args.width))
              for m in (RELATIVE, METRIC)]
    objects, frames = [], []
    for drive in args.drives or (DEV if args.part == "dev" else TEST):
        started = time.perf_counter()
        a, b = scan(drive, camera, detector, depths, args.every)
        objects += a
        frames += b
        print(f"{drive}: {len(a)} arac gozlemi, {sum(1 for r in a if r[13] != '')} gercegiyle "
              f"eslesti, {time.perf_counter() - started:.0f} sn", flush=True)
        write(args.out / f"kitti_{args.part}_objects.csv.gz", OBJECTS, objects)
        write(args.out / f"kitti_{args.part}_frames.csv.gz", FRAMES, frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

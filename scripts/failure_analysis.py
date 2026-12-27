"""Kendi alti klibimizde sistemin nerede zorlandigini olcer.

KITTI gunduz ve kuru havada cekilmis. Yagmur, sis ve gece yalnizca kendi
kayitlarimizda var, orada da lazer yok. Sure icin yine de bir sinav kurulabiliyor:

    Sistem t aninda sureyi yalnizca gecmise bakarak soyluyor. Kayit elde oldugu
    icin sonradan donup t'nin iki yanina, ne oldugunu bilerek de bakilabilir.
    Aracin o sirada gercekten ne hizla buyudugu ile soylenen sure karsilastirilir.

Bu, lazerin yerini tutmaz. Ne kadar yaklastigi KITTI'de olculuyor: ayni gozlemler
once lazerle, sonra bu sinavla puanlaniyor (ilk iki satir). v1'in hesabi da ayni
tablodan, ayni sinavla olculuyor.

Kullanim:
    python scripts/failure_analysis.py --run     # klipleri isler, tabloyu yazar (CPU, dakikalar)
    python scripts/failure_analysis.py           # tablodan olcer, results/own_scenes.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kitti_score import (HEIGHT, KITTI, TRUTH_WINDOW, V1_RANGE, WARNING, WIDTH, number, read,  # noqa: E402
                         true_motion, true_rate, v1_ttc)
from perception.config import CameraConfig, Config, RiskConfig  # noqa: E402
from perception.detection import VEHICLE_CLASSES, Detection  # noqa: E402
from perception.ranging import Ranger, approach  # noqa: E402
from perception.risk import RiskEstimator  # noqa: E402

#: Sahne -> (klip, kamera). Klipler 1920x1080, 30 fps.
SCENES = {
    "kuru sehir": ("maltepe_city", "maltepe"),
    "kuru kirsal": ("maltepe_rural", "maltepe"),
    "yagmur, acik yol": ("rain_highway", "istanbul"),
    "yagmur, sis": ("rain_fog", "istanbul"),
    "gece, otoyol": ("night_highway", "istanbul"),
    "gece, sehir": ("night_city", "istanbul"),
}
SIZE = (720, 1280)                                # isleme boyutu: yukseklik, genislik

#: v1'in elle secilmis yol dortgenleri (oran) ve varsaydigi genislik ile boy (a43638c).
V1_ROAD = {
    "maltepe": ([[0.4138, 0.8389], [0.6539, 0.8389], [0.5786, 0.7278], [0.4934, 0.7278]], 3.84, 12.0),
    "istanbul": ([[0.2294, 0.9514], [0.6655, 0.9514], [0.6049, 0.8333], [0.3496, 0.8333]], 2.98, 12.0),
}
#: Sinavin t'nin iki yanina baktigi pencere, lazerdekiyle ayni (saniye).
AROUND = TRUTH_WINDOW

OBJECTS = ("scene", "frame", "track", "class", "conf", "x1", "y1", "x2", "y2")
FRAMES = ("scene", "frame", "seconds", "light")


def run(threads: int) -> None:
    """Klipleri tespit ve takipten gecirip tabloya yazar. Goruntu saklanmaz."""
    import torch
    from kitti_run import write

    from perception.detection import YOLODetector
    from perception.tracking import ObjectTracker
    from perception.video_io import VideoReader

    torch.set_num_threads(threads)
    objects, frames = [], []
    for scene, (clip, camera) in SCENES.items():
        config = Config.load(ROOT / "configs" / f"{camera}.yaml")
        config.detection.device = "cpu"
        detector, tracker = YOLODetector(config.detection), ObjectTracker(config.tracking)
        started = time.perf_counter()
        with VideoReader(ROOT / "data" / f"{clip}.mp4", resize_width=SIZE[1]) as reader:
            tracker.configure_for_fps(reader.output_meta.fps)
            for frame in reader:
                light = float(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY).mean())
                frames.append((clip, frame.index, f"{frame.timestamp:.3f}", f"{light:.0f}"))
                for det in tracker.update(detector.detect(frame.image), frame.index):
                    objects.append((clip, frame.index, det.track_id, det.cls_id, f"{det.conf:.3f}",
                                    *(f"{v:.2f}" for v in det.xyxy)))
        print(f"{scene}: {frame.index + 1} kare, {time.perf_counter() - started:.0f} sn", flush=True)
        write(ROOT / "results" / "own_objects.csv.gz", OBJECTS, objects)
        write(ROOT / "results" / "own_frames.csv.gz", FRAMES, frames)


def watch(rows: list[dict], seconds: dict[int, float], camera: CameraConfig,
          size: tuple[int, int], road=None) -> list[dict]:
    """Bir klibin tablosunu pipeline'in siniflarindan gecirir, yanina v1'in dedigini koyar."""
    height, width = size
    ranger, everyone, ahead = Ranger(camera), RiskEstimator(RiskConfig(path_half_width_m=1e9)), RiskEstimator()
    old_map = None
    if road:
        corners, wide, deep = road
        old_map = cv2.getPerspectiveTransform(
            np.float32([(x * width, y * height) for x, y in corners]),
            np.float32([[-wide / 2, 0], [wide / 2, 0], [wide / 2, deep], [-wide / 2, deep]]))
    contact: dict[int, list] = defaultdict(list)
    frames: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        frames[int(r["frame"])].append(r)
    seen = []
    for n in sorted(frames):
        now = seconds[n]
        found = [Detection(tuple(number(r, c) for c in ("x1", "y1", "x2", "y2")), number(r, "conf"),
                           int(r["class"]), int(r["track"])) for r in frames[n]]
        # Pipeline gibi: yarisindan cogu kaputun altinda kalan kutu arac degil yansima.
        hood = height * (camera.hood_top or 1.0)
        found = [d for d in found if d.xyxy[3] - max(d.xyxy[1], hood) <= d.height / 2]
        ranger.update(found, size)
        free = {k: m.ttc_s for k, m in everyone.update(found, now, width).items()}
        ahead.update(found, now, width)
        for det in found:
            if det.cls_id not in VEHICLE_CLASSES:
                continue
            old = float("nan")
            if old_map is not None and det.bottom_center[1] <= hood:
                aside, far = cv2.perspectiveTransform(np.float32([[det.bottom_center]]), old_map)[0][0]
                if V1_RANGE[0] <= far <= V1_RANGE[1]:
                    contact[det.track_id].append((now, float(far)))
                    if abs(aside) <= 1.7 and det.conf >= 0.35:
                        old = v1_ttc(contact[det.track_id], now)
            x1, y1, x2, y2 = det.xyxy
            whole = x1 > 4 and x2 < width - 4 and y1 > 4 and y2 < min(hood, height) - 4
            seen.append({"frame": n, "track": det.track_id, "now": now, "conf": det.conf,
                         "tall": y2 - y1 if whole else None,
                         "ttc": free[det.track_id] or float("nan"),
                         "path": ahead.motions[det.track_id].observations > 0,
                         "warn": det.ttc or float("nan"), "v1": old})
    return seen


def in_hindsight(seen: list[dict], key: str) -> list[tuple[dict, float]]:
    """Soylenen her sure icin: t'nin iki yanindan okunan hiz carpi o sure. Dogrusu 1."""
    tracks: dict[int, list[dict]] = defaultdict(list)
    for s in seen:
        if s["tall"] is not None:                 # kadrajdan tasan kutunun boyu bilinmiyor
            tracks[s["track"]].append(s)
    out = []
    for track in tracks.values():
        t = np.array([s["now"] for s in track])
        h = np.array([s["tall"] for s in track])
        for s in track:
            near = np.abs(t - s["now"]) <= AROUND + 1e-6
            if s[key] != s[key] or near.sum() < 5 or np.ptp(t[near]) < 1.6 * AROUND:
                continue
            rate, error = approach(t[near], h[near], s["now"])
            if error < 0.2 * abs(rate) or abs(rate) < 0.05:
                out.append((s, rate * s[key]))
    return out


def agreement(ratios: list[float]) -> dict:
    if len(ratios) < 20:
        return {"gozlem": len(ratios)}
    off = np.abs(np.array(ratios) - 1)
    return {"gozlem": len(ratios), "oran_medyan": round(float(np.median(ratios)), 2),
            "yuzde20_icinde": round(float(np.mean(off < 0.2)), 4),
            "yuzde30_icinde": round(float(np.mean(off < 0.3)), 4)}


def on_kitti(part: str) -> dict:
    """Sinavin sinavi: ayni gozlemleri lazer ve sonradan bakis nasil puanliyor?"""
    objects, frames = read(f"{part}_objects"), read(f"{part}_frames")
    seconds = {(r["drive"], int(r["frame"])): float(r["seconds"]) for r in frames}
    motion = true_motion(objects, seconds)
    truth = {(r["drive"], int(r["frame"]), int(r["track"])): r for r in objects if r["truth"]}
    own, laser = [], []
    for drive in sorted({r["drive"] for r in objects}):
        clock = {n: s for (d, n), s in seconds.items() if d == drive}
        seen = watch([r for r in objects if r["drive"] == drive], clock, KITTI, (HEIGHT, WIDTH))
        for s, ratio in in_hindsight(seen, "ttc"):
            r = truth.get((drive, s["frame"], s["track"]))
            if r is None:
                continue
            rate = true_rate(motion[drive, r["truth"]], s["now"], number(r, "z"))
            if rate == rate:
                own.append(ratio)
                laser.append(rate * s["ttc"])
    return {"lazer": agreement(laser), "sonradan": agreement(own)}


def scene_report(clip: str, camera: str, objects: list[dict], frames: list[dict]) -> dict:
    rows = [r for r in objects if r["scene"] == clip]
    seconds = {int(r["frame"]): float(r["seconds"]) for r in frames if r["scene"] == clip}
    seen = watch(rows, seconds, Config.load(ROOT / "configs" / f"{camera}.yaml").camera, SIZE,
                 V1_ROAD[camera])
    life: dict[int, list[int]] = defaultdict(list)
    for s in seen:
        life[s["track"]].append(s["frame"])
    ahead = [s for s in seen if s["path"]]
    minutes = len(seconds) / 30 / 60
    return {
        "kare": len(seconds),
        "isik": round(statistics.mean(float(r["light"]) for r in frames if r["scene"] == clip)),
        "arac_kare_basina": round(len(seen) / len(seconds), 1),
        "medyan_guven": round(statistics.median(s["conf"] for s in seen), 2),
        "iz": len(life),
        "delikli_iz": round(float(np.mean([max(v) - min(v) + 1 > len(v) for v in life.values()])), 2),
        "guzergahta_iz": len({s["track"] for s in ahead}),
        "guzergahta_gozlem": len(ahead),
        "v1": {"sure_uretilen": sum(bool(s["v1"] == s["v1"]) for s in seen),
               **agreement([r for _, r in in_hindsight(seen, "v1")])},
        "v2": {"sure_uretilen": sum(s["warn"] == s["warn"] for s in ahead),
               **agreement([r for _, r in in_hindsight(seen, "ttc")]),
               "uyarilan_arac": len({s["track"] for s in ahead if s["warn"] < WARNING}),
               "dakikada_uyari": round(len({s["track"] for s in ahead if s["warn"] < WARNING}) / minutes, 1)},
    }


def findings(parts=("dev", "test")) -> dict:
    objects, frames = read_own("objects"), read_own("frames")
    return {"kitti": {part: on_kitti(part) for part in parts},
            "sahne": {scene: scene_report(clip, camera, objects, frames)
                      for scene, (clip, camera) in SCENES.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", action="store_true", help="Klipleri isle ve tabloyu yaz")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--kitti", nargs="+", choices=("dev", "test"), default=("dev", "test"))
    args = parser.parse_args(argv)
    if args.run:
        run(args.threads)
        return 0

    result = findings(args.kitti)
    print("SURENIN SINAVI  (soylenen sure ile gercegin orani, %20 icinde kalanlar)")
    for part, found in result["kitti"].items():
        print(f"  KITTI {part:<5} lazere gore {found['lazer']}\n"
              f"  {'':<11} sonradan bakinca {found['sonradan']}")
    for scene, found in result["sahne"].items():
        print(f"\n{scene}")
        for key, value in found.items():
            print(f"  {key:<18} {value}")
    if set(args.kitti) == {"dev", "test"}:
        target = ROOT / "results" / "own_scenes.json"
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"\n-> {target}")
    return 0


def read_own(name: str) -> list[dict[str, str]]:
    import csv
    import gzip

    with gzip.open(ROOT / "results" / f"own_{name}.csv.gz", "rt", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    raise SystemExit(main())

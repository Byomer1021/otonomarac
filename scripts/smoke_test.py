"""Kurulumun saglam oldugunu dogrulayan hizli kontrol.

Video gerektirmez; sentetik bir kare uzerinde tum katmanlari bir kez calistirir.
Yeni bir makinede (ya da Colab'da) ilk yapilacak sey budur:

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
import traceback

import numpy as np


def check(name: str, fn) -> bool:
    try:
        detail = fn()
    except Exception:
        print(f"  [HATA] {name}")
        traceback.print_exc()
        return False
    print(f"  [OK]   {name}" + (f" - {detail}" if detail else ""))
    return True


def main() -> int:
    print("Kurulum kontrolu\n")
    results: list[bool] = []

    def _torch() -> str:
        import torch

        if not torch.cuda.is_available():
            return f"torch {torch.__version__} (CPU - CUDA gorunmuyor)"
        name = torch.cuda.get_device_name(0)
        capability = ".".join(str(v) for v in torch.cuda.get_device_capability(0))
        return f"torch {torch.__version__} | {name} | sm_{capability.replace('.', '')}"

    def _cuda_matmul() -> str:
        import torch

        if not torch.cuda.is_available():
            return "atlandi (CUDA yok)"
        # Pascal kartlarda yanlis CUDA yapisi kurulmussa hata tam burada patlar.
        a = torch.randn(256, 256, device="cuda")
        return f"GPU matmul calisti ({(a @ a).sum().item():.1f})"

    def _opencv() -> str:
        import cv2

        return f"opencv {cv2.__version__}"

    def _package() -> str:
        from perception import __version__
        from perception.config import Config

        Config()
        return f"perception {__version__}"

    def _detector() -> str:
        from perception.config import DetectionConfig
        from perception.detection import YOLODetector

        detector = YOLODetector(DetectionConfig(imgsz=320))
        # Sentetik gri kare: tespit cikmasi beklenmiyor, amac hattin patlamamasi.
        frame = np.full((360, 640, 3), 128, dtype=np.uint8)
        detections = detector.detect(frame)
        return f"cihaz={detector.device}, {len(detections)} tespit (sentetik karede 0 normal)"

    def _tracker() -> str:
        from perception.detection import Detection
        from perception.tracking import ObjectTracker

        tracker = ObjectTracker()
        # Sabit hizla saga kayan tek bir kutu: iki karede de ayni kimligi
        # almazsa takip katmani bozuk demektir.
        ids = []
        for step in range(4):
            det = Detection(xyxy=(100 + step * 8, 200, 180 + step * 8, 300), conf=0.9, cls_id=2)
            tracked = tracker.update([det], frame_index=step)
            ids.extend(d.track_id for d in tracked)

        unique = set(ids)
        if len(unique) != 1:
            raise AssertionError(f"tek nesne icin {len(unique)} kimlik uretildi: {sorted(unique)}")

        # Iz gecmisi de birikmis olmali, yoksa cizim katmani bos kalir.
        trail = tracker.trail_for(unique.copy().pop())
        if len(trail) < 2:
            raise AssertionError(f"iz gecmisi birikmedi: {trail}")
        return f"4 karede kimlik korundu (#{unique.pop()}), iz {len(trail)} nokta"

    def _depth() -> str:
        from perception.config import CameraConfig, DepthConfig
        from perception.depth import DepthEstimator, fuse
        from perception.detection import Detection

        from perception.depth import normalize_for_display

        estimator = DepthEstimator(DepthConfig(input_width=252))
        # Sentetik gurultu yerine dikey gradyan: gercek bir sahne gibi
        # ust-alt derinlik farki iceriyor, model anlamli bir harita uretebiliyor.
        frame = np.tile(
            np.linspace(20, 235, 180, dtype=np.uint8).reshape(-1, 1, 1), (1, 320, 3)
        ).astype(np.uint8)
        disparity = estimator.infer(frame)

        if disparity.shape != frame.shape[:2]:
            raise AssertionError(f"harita boyutu kareyle uyusmuyor: {disparity.shape} vs {frame.shape[:2]}")

        shown = normalize_for_display(disparity)
        if not (0.0 <= shown.min() and shown.max() <= 1.0):
            raise AssertionError(f"cizim normalizasyonu [0,1] disinda: {shown.min()}..{shown.max()}")

        det = Detection(xyxy=(80, 40, 200, 150), conf=0.9, cls_id=2)
        fuse([det], disparity, DepthConfig(), CameraConfig())

        # Kaput sinirinin tamamen altinda kalan kutu derinlik almamali.
        below = Detection(xyxy=(80, 170, 200, 180), conf=0.9, cls_id=2)
        fuse([below], disparity, DepthConfig(), CameraConfig(hood_top=0.5))
        if below.depth is not None:
            raise AssertionError("kaput altindaki kutu icin derinlik uretildi")

        shown_depth = f"~{det.depth:.1f}" if det.depth is not None else "gecersiz (beklenebilir)"
        return f"cihaz={estimator.device}, ham aralik {disparity.min():.2f}..{disparity.max():.2f}, ornek {shown_depth}"

    def _camera():
        from perception.config import CameraConfig

        return CameraConfig(hood_top=0.85, focal=0.6, horizon=0.5, height_m=1.3)

    def _bev() -> str:
        from perception.bev import BEVProjector
        from perception.detection import Detection
        from perception.ranging import Ranger

        camera, shape = _camera(), (720, 1280)
        # Kaput cizgisi 612. satirda. Ucuncu kutu ona dayaniyor: tekerlekleri
        # gorunmuyor, boyu bilinmiyor, daha once de gorulmedi. Mesafe cikmamali.
        near = Detection(xyxy=(560, 440, 700, 560), conf=0.9, cls_id=2, track_id=1)
        far = Detection(xyxy=(630, 365, 670, 400), conf=0.9, cls_id=2, track_id=2)
        under = Detection(xyxy=(500, 500, 800, 640), conf=0.9, cls_id=2, track_id=3)
        Ranger(camera).update([near, far, under], shape)
        if near.bev_xy is None or far.bev_xy is None:
            raise AssertionError(f"mesafe uretilemedi: {near.bev_xy}, {far.bev_xy}")
        if not far.distance_m > near.distance_m:
            raise AssertionError(f"uzaktaki daha yakin cikti: {far.distance_m} <= {near.distance_m}")
        if under.distance_m is not None:
            raise AssertionError("tekerlekleri gorunmeyen kutu icin mesafe uretildi")

        projector = BEVProjector(camera=camera)
        canvas = projector.render([near, far])
        w, h = projector.canvas_size
        if canvas.shape[:2] != (h, w):
            raise AssertionError(f"harita boyutu yanlis: {canvas.shape[:2]} != {(h, w)}")
        return f"yakin {near.distance_m:.1f} m < uzak {far.distance_m:.1f} m, harita {w}x{h}"

    def _risk() -> str:
        from perception.detection import Detection
        from perception.ranging import Ranger
        from perception.risk import RiskEstimator

        # 20 metreden saniyede 5 metre yaklasan otomobil. Goruntudeki boyu
        # mesafenin tersi kadar buyuyor, bir saniye sonra carpismaya 3 saniye var.
        ranger, estimator = Ranger(_camera()), RiskEstimator()
        for step in range(11):
            distance = 20.0 - 5.0 * step / 10
            tall, bottom = 768 * 1.5 / distance, 360 + 768 * 1.3 / distance
            det = Detection((640 - tall, bottom - tall, 640 + tall, bottom), 0.9, 2, 1)
            ranger.update([det], (720, 1280))
            estimator.update([det], step / 10, 1280)
        if det.ttc is None or abs(det.ttc - 3.0) > 0.1:
            raise AssertionError(f"beklenen sure 3.0 s, cikan {det.ttc}")
        if abs(det.distance_m - 15.0) > 0.5:
            raise AssertionError(f"beklenen mesafe 15 m, cikan {det.distance_m}")
        return f"yaklasan arac {det.distance_m:.1f} m, {det.ttc:.1f} s, seviye {det.risk}"

    def _segment() -> str:
        from perception.config import CameraConfig, SegmentationConfig
        from perception.segmentation import ROAD_ID, RoadSegmenter

        segmenter = RoadSegmenter(SegmentationConfig(input_width=384), CameraConfig(hood_top=0.85))
        # Altta gri asfalt, ustte mavi gokyuzu: modelin ayirt etmesi beklenir.
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[:180] = (200, 140, 60)
        frame[180:] = (90, 92, 95)
        mask = segmenter.segment(frame)

        if mask.shape != frame.shape[:2]:
            raise AssertionError(f"maske boyutu kareyle uyusmuyor: {mask.shape}")
        hood_row = int(360 * 0.85)
        if mask[hood_row:].any():
            raise AssertionError("kaput bolgesinde yol isaretlendi")

        lane = segmenter.lane_paint(frame, mask)
        if lane.shape != mask.shape:
            raise AssertionError("serit maskesi yol maskesiyle ayni boyutta degil")
        if (lane & (1 - mask)).any():
            raise AssertionError("serit boyasi yol maskesinin disina tasti")

        return f"yol %{mask.mean()*100:.0f}, kaput temiz, boya maskeyle sinirli (sinif id {ROAD_ID})"

    def _draw() -> str:
        from perception.detection import Detection
        from perception.visualize import draw_detections, draw_hud, draw_trails

        canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        # Iz noktalari (kare_no, x, y) - kare numarasi bosluk tespiti icin.
        draw_trails(canvas, {7: [(0, 70.0, 200.0), (1, 68.0, 195.0), (2, 65.0, 188.0)]}, {7: 2})
        draw_detections(canvas, [Detection(xyxy=(20, 30, 120, 200), conf=0.9, cls_id=2, track_id=7)])
        draw_hud(canvas, ["30.0 FPS", "Aktif iz: 1"])
        return "kutu + iz + HUD cizildi"

    for name, fn in [
        ("PyTorch", _torch),
        ("CUDA calisma testi", _cuda_matmul),
        ("OpenCV", _opencv),
        ("perception paketi", _package),
        ("YOLO tespit", _detector),
        ("ByteTrack takip", _tracker),
        ("Depth Anything + fuzyon", _depth),
        ("Kusbakisi projeksiyon", _bev),
        ("Yol segmentasyonu", _segment),
        ("Hiz ve TTC", _risk),
        ("Cizim", _draw),
    ]:
        results.append(check(name, fn))

    failed = results.count(False)
    print(f"\n{len(results) - failed}/{len(results)} kontrol gecti")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

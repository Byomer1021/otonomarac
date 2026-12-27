"""Kusbakisi harita: nesnelerin yeri, gorulen yol ve serit boyasi.

Nesnelerin yeri `ranging.py`'den hazir geliyor. Burada hesaplanan tek sey yol
yuzeyinin haritaya serilmesi. Yol duz bir duzlem kabul ediliyor ve kameranin
odak uzakligi, ufku ve yuksekligi bilindigi icin goruntu satirindan yere giden
homografi dogrudan yaziliyor.

v1'de bu homografi elle secilmis dort noktadan kuruluyor, dortgenin boyu ise
12 metre varsayiliyordu. Kesik serit cizgileriyle ve odak uzakligiyla
sinaninca varsayim ikinci kamerada uc kat hatali cikti.

Koordinatlar metre, orijin kameranin altindaki yol noktasi:

    x: aracin sagi arti, solu eksi
    y: aracin ilerisi arti
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import BEVConfig, CameraConfig
from .detection import Detection
from .ranging import RoadCamera

#: On camdaki kameradan tampona kadar olan uzaklik, cizim icin (tipik deger, olcum degil).
NOSE_M = 1.8


class BEVProjector:
    """Yol maskesini zemine serer ve haritayi cizer."""

    def __init__(self, config: BEVConfig | None = None, camera: CameraConfig | None = None) -> None:
        self.config = config or BEVConfig()
        self.camera = camera or CameraConfig()
        if not self.camera.calibrated:
            raise ValueError(
                "Harita icin kameranin odagi, ufku ve yuksekligi gerekiyor - "
                "scripts/calibrate_camera.py ile olcun."
            )

    @property
    def canvas_size(self) -> tuple[int, int]:
        """(genislik, yukseklik) piksel."""
        w = int(round(2 * self.config.range_side_m * self.config.px_per_m))
        span = self.config.range_ahead_m + self.config.range_behind_m
        return w, int(round(span * self.config.px_per_m))

    def to_canvas(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Zemin koordinatini harita pikseline cevirir.

        Harita yukari dogru ilerlemeyi gosterir. Alt kenar y = -range_behind_m,
        yani ego aracin kameradan geride kalan kismi da gorunur.
        """
        w, h = self.canvas_size
        px = w / 2 + x_m * self.config.px_per_m
        py = h - (y_m + self.config.range_behind_m) * self.config.px_per_m
        return int(round(px)), int(round(py))

    def _canvas_matrix(self) -> np.ndarray:
        """Zemin koordinatlarindan harita piksellerine afin donusum."""
        w, h = self.canvas_size
        ppm = self.config.px_per_m
        return np.array(
            [
                [ppm, 0.0, w / 2.0],
                [0.0, -ppm, h - self.config.range_behind_m * ppm],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def warp_mask(self, mask: np.ndarray) -> np.ndarray:
        """Goruntu duzlemindeki bir maskeyi harita duzlemine tasir.

        Homografi (goruntu -> zemin, metre) ile afin olcekleme (zemin -> harita
        pikseli) tek matriste birlestirilip bir kez uygulaniyor. Maskeyi once
        metreye, sonra piksele tasimak iki kez ornekleme demek olurdu.
        """
        camera = RoadCamera.of(self.camera, mask.shape[:2])
        # Ufka yakin satirlar once kirpiliyor. Orada bes piksellik bir serit
        # yirmi metreyi kapliyor, serilirse harita ufuktan yayilan isinlarla dolar.
        limited = mask.copy()
        limited[: max(0, int(np.ceil(camera.row(self.config.max_range_m))))] = 0
        w, h = self.canvas_size
        return cv2.warpPerspective(
            limited, self._canvas_matrix() @ camera.to_ground(), (w, h),
            flags=cv2.INTER_NEAREST, borderValue=0,
        )

    def render(
        self,
        detections: list[Detection],
        road_mask: np.ndarray | None = None,
        lane_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Kusbakisi haritayi cizer.

        Cizim burada, `visualize.py`'de degil: harita icerigi projeksiyon
        geometrisine sikica bagli (metre-piksel donusumu, menzil halkalari,
        ego konumu) ve ikisini ayirmak her cagride yarim duzine parametre
        tasimayi gerektirirdi.
        """
        from .visualize import RISK_COLORS, class_color  # dairesel import olmasin diye burada

        w, h = self.canvas_size
        canvas = np.full((h, w, 3), 22, dtype=np.uint8)

        # Surulebilir alan en altta: uzerine izgara, sonra nesneler gelir.
        if road_mask is not None:
            canvas[road_mask > 0] = (38, 52, 40)
        if lane_mask is not None:
            canvas[lane_mask > 0] = (120, 190, 210)
        if road_mask is not None or lane_mask is not None:
            self._draw_legend(canvas, road_mask is not None, lane_mask is not None)

        self._draw_grid(canvas)
        self._draw_ego(canvas)

        for det in detections:
            if det.bev_xy is None:
                continue
            x_m, y_m = det.bev_xy
            px, py = self.to_canvas(x_m, y_m)
            if not (0 <= px < w and 0 <= py < h):
                continue

            color = RISK_COLORS.get(det.risk or "") or class_color(det.cls_id)
            # Uzaktaki nesne kucuk cizilir: hem okunurluk hem de projeksiyonun
            # orada daha belirsiz oldugunu ima etmek icin.
            radius = max(3, int(round(9 - y_m / self.config.range_ahead_m * 5)))
            cv2.circle(canvas, (px, py), radius, color, -1)
            cv2.circle(canvas, (px, py), radius, (12, 12, 12), 1)
            if det.risk == "kritik":
                cv2.circle(canvas, (px, py), radius + 4, color, 1, cv2.LINE_AA)

            if det.track_id is not None:
                cv2.putText(
                    canvas,
                    str(det.track_id),
                    (px + radius + 3, py + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        return canvas

    def _draw_legend(self, canvas: np.ndarray, road: bool, lane: bool) -> None:
        """Haritadaki boslugun ne anlama geldigini yazar.

        Surulebilir alan maskesi yalnizca GORULEN yolu gosterir: onunde bir
        arac duran her yon haritada bos kalir. Bu bir eksiklik degil, kameranin
        gercekten gordugu sey - ama etiketlenmezse hata gibi okunuyor.
        """
        rows = []
        if road:
            rows.append(((38, 52, 40), "gorulen yol"))
        if lane:
            rows.append(((120, 190, 210), "serit boyasi"))
        rows.append(((16, 16, 18), "gorus engeli"))

        y = 8
        for color, text in rows:
            cv2.rectangle(canvas, (6, y), (16, y + 8), color, -1)
            cv2.rectangle(canvas, (6, y), (16, y + 8), (90, 90, 100), 1)
            cv2.putText(canvas, text, (21, y + 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.32, (150, 150, 160), 1, cv2.LINE_AA)
            y += 14

    def _draw_grid(self, canvas: np.ndarray) -> None:
        """Mesafe halkalari ve serit genisliginde dikey cizgiler."""
        h, w = canvas.shape[:2]
        line = (46, 46, 52)
        text = (120, 120, 130)

        step = self.config.grid_step_m
        distance = step
        while distance <= self.config.range_ahead_m:
            _, py = self.to_canvas(0.0, distance)
            cv2.line(canvas, (0, py), (w, py), line, 1)
            cv2.putText(
                canvas, f"{distance:.0f}m", (4, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, text, 1, cv2.LINE_AA,
            )
            distance += step

        # Serit genisliginde dikey referanslar: haritadaki yanal olcegi
        # gozle dogrulamayi mumkun kilar.
        lane = self.config.lane_width_m
        offset = lane / 2
        while offset <= self.config.range_side_m:
            for sign in (-1, 1):
                px, _ = self.to_canvas(sign * offset, 0.0)
                cv2.line(canvas, (px, 0), (px, h), line, 1)
            offset += lane

    def _draw_ego(self, canvas: np.ndarray) -> None:
        """Ego araci haritanin altina yerlestirir. Orijin kamera, burun onun onunde."""
        cx, nose = self.to_canvas(0.0, NOSE_M)
        half = max(2, int(round(0.9 * self.config.px_per_m)))
        h = canvas.shape[0]
        cv2.rectangle(canvas, (cx - half, nose), (cx + half, h - 1), (200, 200, 205), -1)
        cv2.rectangle(canvas, (cx - half, nose), (cx + half, h - 1), (60, 60, 66), 1)
        # Aracin ilerleme ekseni: yanal konumu gozle dogrulamak icin referans.
        cv2.line(canvas, (cx, 0), (cx, nose), (70, 70, 78), 1, cv2.LINE_AA)

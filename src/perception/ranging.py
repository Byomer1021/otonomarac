"""Kutunun boyundan mesafe, yaklasma hizi ve carpismaya kalan sure.

v1 mesafeyi kutunun alt kenarinin dustugu satirdan okuyordu. KITTI'nin lazer
olculeriyle yan yana konunca iki sorun gorundu. Arac on kaldirip indirdikce ufuk
birkac piksel oynuyor ve uzaktaki aracin mesafesi kareden kareye zipliyor.
Ustelik mesafe kameradan degil, goruntunun altindaki bir referans cizgisinden
olculuyordu, sure de bu yuzden oldugunun yarisi cikiyordu.

Kutunun boyu ikisinden de etkilenmiyor. Iki kural yetiyor:

    MESAFE   Boyu H metre olan arac goruntude h piksel ise mesafesi f * H / h.
             H bilinmiyor ama iz boyunca degismiyor. Aracin tekerleginin yere
             degdigi satirdan ogreniliyor. Yakindaki okuma cok agir basiyor,
             cunku orada bir piksellik kayma neredeyse hic metre etmiyor.

    SURE     1/h mesafeyle orantili. Zamana gore dogrusu cizilince egiminin
             bugunku degerine orani 1 / TTC'yi veriyor. H de f de sadelesiyor,
             yani sure icin kameranin kalibrasyonu bile gerekmiyor.

Onumuzdeki arac cok yaklasinca tekerlekleri kaputun arkasinda kaliyor ve kutunun
boyu kisaliyor. O zaman boy, izin daha once ogrendigi en-boy oraniyla kutunun
eninden hesaplaniyor.

Ikisi de `scripts/kitti_score.py` ile lazere karsi olculuyor. Yalnizca numpy ister.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import CameraConfig
    from .detection import Detection

#: COCO sinifi -> (tipik boy metre, belirsizligi oran olarak).
#: Iz yeniyken elde baska bilgi yok, okuma biriktikce etkisi azaliyor.
TYPICAL_HEIGHT = {
    0: (1.70, 0.10),   # yaya
    1: (1.70, 0.10),   # bisikletli
    2: (1.50, 0.10),   # otomobil
    3: (1.50, 0.15),   # motosiklet
    5: (3.10, 0.15),   # otobus
    7: (2.60, 0.25),   # kamyon, kamyonet
}
UNKNOWN_HEIGHT = (1.50, 0.30)

#: Aracin yunuslamasi, radyan. Ufku kareden kareye bu kadar oynatiyor.
PITCH = 0.0055
#: Zemin okumasinin ortalamayla gecmeyen hatasi (egim, kalibrasyon), oran olarak.
GROUND_FLOOR = 0.08
#: Zemine degen satir ufka bundan yakinsa (piksel) mesafe okunmuyor.
MIN_GAP = 4.0

#: Kutu boyunun kareden kareye titremesi en az bu kadar (piksel).
BOX_NOISE = 0.5
#: Kutu kenara (ya da kaputa) goruntunun bu orani kadar yakinsa kesilmis sayilir.
EDGE = 0.004
#: En-boy orani son bu kadar gozleme bakar, cunku arac donerken eni degisiyor.
SHAPE_MEMORY = 10


@dataclass(frozen=True)
class RoadCamera:
    """Duz yolda ileri bakan kamera. `height` metre, digerleri piksel."""

    focal: float
    horizon: float
    center: float
    height: float

    @classmethod
    def of(cls, camera: CameraConfig, shape: tuple[int, int]) -> RoadCamera | None:
        """Oran olarak yazilmis ayarlari bu goruntu boyutunun pikseline cevirir."""
        if None in (camera.focal, camera.horizon, camera.height_m):
            return None
        height, width = shape
        return cls(camera.focal * width, camera.horizon * height, camera.center * width,
                   camera.height_m)

    def distance(self, row: float) -> float:
        """Bu satirda gorunen yol noktasinin mesafesi (metre). Ufkun ustunde nan."""
        gap = row - self.horizon
        return self.focal * self.height / gap if gap >= MIN_GAP else float("nan")

    def row(self, distance: float) -> float:
        """Verilen mesafedeki yolun goruntu satiri."""
        return self.horizon + self.focal * self.height / distance

    def aside(self, column: float, distance: float) -> float:
        """Aracin ekseninden kac metre sagda (solda eksi)."""
        return (column - self.center) * distance / self.focal

    def to_ground(self) -> np.ndarray:
        """Goruntu pikselini yol duzlemine (x sag, y ileri, metre) tasiyan homografi."""
        return np.array([
            [self.height, 0.0, -self.center * self.height],
            [0.0, 0.0, self.focal * self.height],
            [0.0, 1.0, -self.horizon],
        ])


class Ruler:
    """Bir aracin gercek boyu, iz boyunca biriken okumalardan (metre).

    Okumalar logaritmada ortalaniyor cunku hatalari oransal. Agirliklari
    belirsizliklerinin karesinin tersi, yani 10 metredeki bir okuma 40
    metredekinin on alti kati sayiliyor.
    """

    def __init__(self, kind: int | None = None) -> None:
        self.prior, self.doubt = TYPICAL_HEIGHT.get(kind, UNKNOWN_HEIGHT)
        self._sum = self._weight = 0.0

    def see(self, camera: RoadCamera, bottom: float, tall: float) -> None:
        """Kutunun alt satiri yere degiyorsa boyunu bir kez daha okur."""
        gap = bottom - camera.horizon
        if gap < MIN_GAP or tall <= 0:
            return
        weight = (gap / (PITCH * camera.focal)) ** 2
        self._sum += weight * float(np.log(tall * camera.height / gap))
        self._weight += weight

    @property
    def height(self) -> float:
        total = 1 / self.doubt**2
        value = np.log(self.prior) * total
        if self._weight:
            weight = 1 / (GROUND_FLOOR**2 + 1 / self._weight)
            value += weight * self._sum / self._weight
            total += weight
        return float(np.exp(value / total))

    def distance(self, camera: RoadCamera, tall: float) -> float:
        """Goruntudeki boyu `tall` piksel olan aracin mesafesi (metre)."""
        return camera.focal * self.height / tall


def approach(times, heights, now: float) -> tuple[float, float]:
    """Kutunun buyumesinden 1 / TTC ve standart hatasi (1/saniye).

    Arti deger yaklasiyor demek. Sabit hizla yaklasan aracin 1/h'si zamana gore
    dogru bir cizgidir. Agirlik h kare, cunku bir piksellik titreme 1/h'yi
    1/h kare kadar oynatiyor. Agirlikli artik da dogrudan piksel olarak cikiyor.
    """
    t = np.asarray(times, float) - now
    h = np.asarray(heights, float)
    design = np.c_[t, np.ones(len(t))] * (h * h)[:, None]
    square = design.T @ design
    if len(t) < 3 or np.linalg.cond(square) > 1e14:
        return float("nan"), float("nan")
    spread = np.linalg.inv(square)
    slope, level = spread @ (design.T @ h)
    if level <= 0:
        return float("nan"), float("nan")
    left = h - design @ (slope, level)
    noise = max(float(left @ left) / (len(t) - 2), BOX_NOISE**2)
    return float(-slope / level), float(np.sqrt(noise * spread[0, 0]) / level)


class Ranger:
    """Izlenen nesnelerin goruntudeki boyu, kalibrasyon varsa mesafesi ve yeri."""

    def __init__(self, camera: CameraConfig) -> None:
        self.config = camera
        self._rulers: dict[int, Ruler] = {}
        self._shapes: dict[int, float] = {}

    def update(self, detections: list[Detection], shape: tuple[int, int]) -> list[Detection]:
        """`tall`, `distance_m` ve `bev_xy` alanlarini doldurur (yerinde degistirir)."""
        height, width = shape
        floor = height * (self.config.hood_top or 1.0) - EDGE * height
        camera = RoadCamera.of(self.config, shape)
        for det in detections:
            x1, y1, x2, y2 = det.xyxy
            key = det.track_id
            upright = y1 > EDGE * height and y2 < floor
            across = x1 > EDGE * width and x2 < width * (1 - EDGE)
            det.tall = self._tall(key, x2 - x1, y2 - y1, upright, across)
            det.distance_m = det.bev_xy = None
            if camera is None or key is None or det.tall is None:
                continue
            ruler = self._rulers.setdefault(key, Ruler(det.cls_id))
            if upright:
                ruler.see(camera, y2, y2 - y1)
            det.distance_m = ruler.distance(camera, det.tall)
            det.bev_xy = (camera.aside((x1 + x2) / 2, det.distance_m), det.distance_m)
        return detections

    def _tall(self, key: int | None, wide: float, tall: float, upright: bool,
              across: bool) -> float | None:
        """Kutunun boyu (piksel). Boyu kesilmisse eninden, ikisi de kesikse None."""
        if upright:
            if across and key is not None and tall > 0:
                old = self._shapes.get(key, wide / tall)
                self._shapes[key] = old + (wide / tall - old) * 2 / (SHAPE_MEMORY + 1)
            return tall
        ratio = self._shapes.get(key) if key is not None else None
        return wide / ratio if across and ratio else None

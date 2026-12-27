"""Harita: yola cizilen boya haritada dogru yere mi dusuyor?"""

import cv2
import numpy as np
import pytest
from test_ranging import CAMERA, CONFIG, SHAPE, car

from perception.bev import BEVProjector
from perception.config import CameraConfig
from perception.ranging import Ranger


def paint(aside: float, near: float, far: float, wide: float = 0.6) -> np.ndarray:
    """Yola, verilen yanal konum ve mesafelere bir serit cizgisi cizer."""
    mask = np.zeros(SHAPE, np.uint8)
    corners = [(CAMERA.center + CAMERA.focal * (aside + s) / z, CAMERA.row(z))
               for s, z in ((-wide / 2, near), (wide / 2, near), (wide / 2, far), (-wide / 2, far))]
    cv2.fillPoly(mask, [np.round(corners).astype(np.int32)], 1)
    return mask


def test_yola_cizilen_cizgi_haritada_yerinde():
    bev = BEVProjector(camera=CONFIG)
    top = bev.warp_mask(paint(aside=2.0, near=8.0, far=16.0))
    rows, columns = np.nonzero(top)
    left, lower = bev.to_canvas(1.7, 8.0)
    right, upper = bev.to_canvas(2.3, 16.0)
    assert columns.min() == pytest.approx(left, abs=2) and columns.max() == pytest.approx(right, abs=2)
    assert rows.max() == pytest.approx(lower, abs=3) and rows.min() == pytest.approx(upper, abs=6)


def test_menzilden_uzak_yol_serilmez():
    bev = BEVProjector(camera=CONFIG)
    assert bev.warp_mask(paint(aside=0.0, near=60.0, far=90.0, wide=3.0)).sum() == 0


def test_arac_haritada_yerinde_ve_uyarisi_renkli():
    bev, det = BEVProjector(camera=CONFIG), car(20.0, aside=-3.0)
    for _ in range(3):
        Ranger(CONFIG).update([det], SHAPE)
    det.risk = "kritik"
    column, row = bev.to_canvas(*det.bev_xy)
    assert det.bev_xy == (pytest.approx(-3.0, rel=0.05), pytest.approx(20.0, rel=0.05))
    assert tuple(bev.render([det])[row, column]) == (40, 40, 240)


def test_kalibrasyonsuz_harita_kurulmaz():
    with pytest.raises(ValueError, match="calibrate_camera"):
        BEVProjector(camera=CameraConfig())

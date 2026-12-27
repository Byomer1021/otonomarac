"""Mesafe ve sure formulleri, cevabi bilinen sahnelerde."""

import numpy as np
import pytest

from perception.config import CameraConfig
from perception.detection import Detection
from perception.ranging import Ranger, RoadCamera, Ruler, approach

SHAPE = (720, 1280)
CONFIG = CameraConfig(hood_top=0.9, focal=0.6, horizon=0.5, center=0.5, height_m=1.3)
CAMERA = RoadCamera.of(CONFIG, SHAPE)


def car(distance: float, height: float = 1.5, aside: float = 0.0, track: int | None = 1) -> Detection:
    """Verilen mesafede duran aracin goruntudeki kutusu."""
    tall = CAMERA.focal * height / distance
    bottom = CAMERA.row(distance)
    middle = CAMERA.center + CAMERA.focal * aside / distance
    wide = CAMERA.focal * 1.8 / distance
    return Detection((middle - wide / 2, bottom - tall, middle + wide / 2, bottom), 0.9, 2, track)


def test_satir_ve_mesafe_birbirinin_tersi():
    for distance in (4.0, 12.0, 45.0):
        assert CAMERA.distance(CAMERA.row(distance)) == pytest.approx(distance)
    assert np.isnan(CAMERA.distance(CAMERA.horizon + 1))


def test_homografi_ayni_noktayi_veriyor():
    x, y, w = CAMERA.to_ground() @ (800, CAMERA.row(20.0), 1)
    assert y / w == pytest.approx(20.0)
    assert x / w == pytest.approx(CAMERA.aside(800, 20.0))


def test_kalibrasyon_yoksa_kamera_da_yok():
    assert RoadCamera.of(CameraConfig(focal=0.6, horizon=0.5), SHAPE) is None


def test_cetvel_yakindaki_okumaya_inanir():
    ruler = Ruler(kind=2)
    assert ruler.height == pytest.approx(1.5)         # okuma yok, yalniz tipik otomobil
    tall_near = CAMERA.focal * 1.9 / 6.0
    ruler.see(CAMERA, CAMERA.row(6.0), tall_near)     # 6 metrede 1.9 metrelik arac
    near = ruler.height
    # 50 metrede ufuk kaymasi yuzunden 1.2 metre gorunen ayni arac cetveli az oynatmali
    ruler.see(CAMERA, CAMERA.row(50.0), CAMERA.focal * 1.2 / 50.0)
    assert near > 1.65
    assert abs(ruler.height - near) < 0.02


def test_mesafe_ufuk_oynasa_da_kararli():
    ranger, wobble = Ranger(CONFIG), np.random.default_rng(0)
    found = []
    for _ in range(40):
        det = car(40.0)
        shift = wobble.normal(0, 4.0)                 # yunuslama butun kutuyu kaydiriyor
        det.xyxy = (det.xyxy[0], det.xyxy[1] + shift, det.xyxy[2], det.xyxy[3] + shift)
        ranger.update([det], SHAPE)
        found.append(det.distance_m)
    contact = [CAMERA.distance(CAMERA.row(40.0) + s) for s in np.random.default_rng(0).normal(0, 4.0, 40)]
    assert np.std(found[10:]) < 1.5 < np.nanstd(contact)
    assert np.mean(found[10:]) == pytest.approx(40.0, rel=0.1)


def test_tekerlegi_kaputun_arkasindaki_arac_eninden_olculur():
    ranger = Ranger(CONFIG)
    for distance in (12.0, 10.0, 8.0):
        ranger.update([car(distance)], SHAPE)
    hidden = car(3.2)
    x1, y1, x2, _ = hidden.xyxy
    hidden.xyxy = (x1, y1, x2, SHAPE[0] * CONFIG.hood_top)   # alt yarisi gorunmuyor
    ranger.update([hidden], SHAPE)
    assert hidden.distance_m == pytest.approx(3.2, rel=0.08)


def test_hic_taninmamis_kesik_kutuya_mesafe_yazilmaz():
    hidden = car(3.2)
    x1, y1, x2, _ = hidden.xyxy
    hidden.xyxy = (x1, y1, x2, SHAPE[0] * CONFIG.hood_top)
    Ranger(CONFIG).update([hidden], SHAPE)
    assert (hidden.tall, hidden.distance_m, hidden.bev_xy) == (None, None, None)


def test_yaklasma_hizi_sabit_hizda_kesin():
    times = np.arange(0, 1.21, 0.1)
    heights = 900.0 / (30.0 - 6.0 * times)            # 30 metreden saniyede 6 metre
    rate, error = approach(times, heights, times[-1])
    assert 1 / rate == pytest.approx((30.0 - 6.0 * 1.2) / 6.0, rel=1e-6)
    assert 0 < error < rate


def test_yaklasma_hizi_olcekten_bagimsiz():
    """Aracin boyu ya da odak bilinmese de sure ayni: sure kalibrasyon istemiyor."""
    times = np.arange(0, 1.21, 0.1)
    heights = 900.0 / (30.0 - 6.0 * times)
    assert approach(times, heights, 1.2)[0] == pytest.approx(approach(times, 1.7 * heights, 1.2)[0])


def test_belirsizlik_titremeyle_buyur():
    times, rng = np.arange(0, 1.21, 0.1), np.random.default_rng(1)
    heights = 900.0 / (30.0 - 6.0 * times)
    quiet = approach(times, heights, 1.2)[1]
    noisy = approach(times, heights + rng.normal(0, 3, len(times)), 1.2)[1]
    assert noisy > 3 * quiet


def test_soylenen_hata_gercek_hatayi_tutuyor():
    """Standart hata bir sus degil: tekrarlanan olcumlerin gercek yayilimiyla ayni boyda."""
    times, rng = np.arange(0, 1.21, 0.1), np.random.default_rng(2)
    heights = 900.0 / (30.0 - 6.0 * times)
    runs = [approach(times, heights + rng.normal(0, 1.5, len(times)), 1.2) for _ in range(400)]
    spread = np.std([r for r, _ in runs])
    assert np.mean([e for _, e in runs]) == pytest.approx(spread, rel=0.15)


def test_uc_gozlemden_azi_yetmez():
    assert np.isnan(approach([0.0, 0.1], [40, 41], 0.1)[0])

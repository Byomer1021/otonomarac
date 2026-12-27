"""Carpismaya kalan sure ne zaman uretilir, ne zaman uretilmez."""

import numpy as np
import pytest
from test_ranging import CAMERA, CONFIG, SHAPE, car

from perception.config import CameraConfig, RiskConfig
from perception.ranging import Ranger
from perception.risk import RiskEstimator


def drive(start: float, speed: float, seconds: float = 1.2, camera=CONFIG, step: float = 0.1,
          conf: float = 0.9, aside: float = 0.0, shake: float = 0.0, seed: int = 0,
          config: RiskConfig | None = None):
    """`start` metreden `speed` ile yaklasan araci oynatir, son karedeki tespiti dondurur."""
    ranger, risk, rng = Ranger(camera), RiskEstimator(config), np.random.default_rng(seed)
    for now in np.arange(0, seconds + 1e-9, step):
        det = car(start - speed * now, aside=aside)
        det.conf = conf
        x1, y1, x2, y2 = det.xyxy
        det.xyxy = (x1, y1 + rng.normal(0, shake) if shake else y1, x2, y2)
        ranger.update([det], SHAPE)
        risk.update([det], float(now), SHAPE[1])
    return det, risk


def test_sabit_hizla_yaklasan():
    det, _ = drive(30.0, 6.0)
    assert det.ttc == pytest.approx(22.8 / 6.0, rel=0.01)
    assert det.risk == "uyari"


def test_iki_saniyenin_alti_kritik():
    det, risk = drive(12.0, 5.0)
    assert det.ttc == pytest.approx(6.0 / 5.0, rel=0.01)
    assert det.risk == "kritik"
    assert "Kritik iz (<2s)      : 1" in risk.summary()


def test_kalibrasyonsuz_videoda_da_sure_var():
    det, risk = drive(30.0, 6.0, camera=CameraConfig())
    assert det.distance_m is None
    assert det.ttc == pytest.approx(3.8, rel=0.01)
    assert risk.motions[1].closing_speed is None


def test_yaklasma_hizi_metreyle():
    _, risk = drive(30.0, 6.0)
    assert risk.motions[1].closing_speed == pytest.approx(6.0, rel=0.05)


@pytest.mark.parametrize("start, speed", [(20.0, -4.0), (20.0, 0.0), (60.0, 1.0)])
def test_uzaklasana_duragana_ve_cok_yavasa_sure_yok(start, speed):
    det, _ = drive(start, speed)
    assert det.ttc is None and det.risk == "yok"


def test_yandaki_seritte_sure_yok():
    assert drive(30.0, 6.0, aside=3.5)[0].ttc is None
    assert drive(30.0, 6.0, aside=3.5, camera=CameraConfig())[0].ttc is None


def test_zayif_tespite_sure_yok():
    assert drive(30.0, 6.0, conf=0.2)[0].ttc is None


def test_kisa_gecmise_sure_yok():
    assert drive(30.0, 6.0, seconds=0.3, step=0.05)[0].ttc is None


def test_titreyen_kutuda_sure_susar():
    """Boyunun onda biri kadar titreyen kutu. Kapi olmasa yarisindan cogunda sure yazilirdi."""
    def produced(config):
        return np.mean([drive(45.0, 6.0, shake=2.5, seed=s, config=config)[0].ttc is not None
                        for s in range(60)])

    assert produced(None) < 0.15
    assert produced(RiskConfig(max_uncertainty=99)) > 0.5


def test_kaybolup_gelen_izde_zaman_saniyeyle():
    """Aradaki kareler eksik olsa da hiz ayni: gozlem sayisi degil saat sayiyor."""
    ranger, risk = Ranger(CONFIG), RiskEstimator()
    for now in (0.0, 0.1, 0.2, 0.7, 0.8, 0.9, 1.0):
        det = car(30.0 - 6.0 * now)
        ranger.update([det], SHAPE)
        risk.update([det], now, SHAPE[1])
    assert det.ttc == pytest.approx(4.0, rel=0.01)


def test_eski_sure_yeni_kareye_tasinmaz():
    ranger, risk = Ranger(CONFIG), RiskEstimator()
    for now in np.arange(0, 1.3, 0.1):
        det = car(30.0 - 6.0 * now)
        ranger.update([det], SHAPE)
        risk.update([det], float(now), SHAPE[1])
    again = car(22.8, track=7)
    again.ttc, again.risk = 1.0, "kritik"
    ranger.update([again], SHAPE)
    risk.update([again], 1.3, SHAPE[1])
    assert again.ttc is None and again.risk == "yok"


def test_hic_arac_yoksa_ozet_bos_kalmaz():
    assert "hicbir iz" in RiskEstimator().summary()
    assert CAMERA.height == 1.3

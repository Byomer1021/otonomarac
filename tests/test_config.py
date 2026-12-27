"""Ayar dosyalari kodla ayni seyi soyluyor mu?"""

import warnings
from pathlib import Path

import pytest

from perception.cli import build_parser
from perception.config import Config

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def load(name: str) -> Config:
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # bilinmeyen anahtar testi dusursun
        return Config.load(CONFIGS / f"{name}.yaml")


def test_default_yaml_kodun_varsayilanlariyla_ayni():
    assert load("default").to_dict() == Config().to_dict()


@pytest.mark.parametrize("name", ["maltepe", "istanbul"])
def test_kendi_kameralarimiz_kalibre(name):
    config = load(name)
    assert config.camera.calibrated
    assert not [w for w in config.validate() if "kalibre" in w]
    # Olculen degerler makul bir on cam kamerasini tarif etmeli.
    assert 0.35 < config.camera.focal < 1.2
    assert 0.5 < config.camera.horizon < config.camera.hood_top
    assert 0.8 < config.camera.height_m < 1.7


def test_space_ayari_mesafe_iddia_etmez():
    config = load("spaces")
    assert not config.camera.calibrated and not config.bev.enabled
    assert {config.detection.device, config.segmentation.device, config.depth.device} == {"cpu"}


def test_dusuk_esik_uyarisi():
    config = Config().override(**{"detection.conf": 0.3})
    assert any("track_low_thresh" in w for w in config.validate())


def test_bilinmeyen_alan_sessizce_gecmez():
    with pytest.raises(KeyError):
        Config().override(**{"camera.road_quad": 1})


@pytest.mark.parametrize("argv, wanted", [([], None), (["--depth"], True), (["--no-depth"], False)])
def test_derinlik_bayragi(argv, wanted):
    assert build_parser().parse_args(argv).depth is wanted

"""Web demosu ornek klibi taniyor mu? Gradio ister, yoksa atlanir."""

import re
import shutil

import pytest

pytest.importorskip("gradio")
pytest.importorskip("ultralytics")

import app  # noqa: E402


def test_ornek_baska_yoldan_gelse_de_taniniyor(tmp_path):
    """Gradio ornegi gecici klasore kopyalar. Yola bakan ilk surum onu yabanci sayiyordu."""
    copy = tmp_path / "baska_ad.mp4"
    shutil.copyfile(app.EXAMPLE, copy)
    assert app._is_example(copy)
    other = tmp_path / "yabanci.mp4"
    other.write_bytes(copy.read_bytes()[:-1] + b"x")
    assert not app._is_example(other)


def test_metre_yalnizca_kamerasi_olculen_klipte():
    known, unknown = app._build_config(True, False, True), app._build_config(False, False, True)
    assert known.bev.enabled and known.camera.height_m
    assert not unknown.bev.enabled and unknown.camera.height_m is None


def test_demonun_paketleri_tam_surumle_yaziliyor(monkeypatch):
    """Acik birakilan surum, Space yeniden kuruldugunda ne cikmissa onu getirir."""
    monkeypatch.syspath_prepend(app.ROOT / "scripts")
    from deploy_space import space_requirements

    lines = [line for line in space_requirements().splitlines() if line[0] not in "#-"]
    assert len(lines) == 10
    assert all(re.fullmatch(r"[\w.-]+==[\w.]+", line) for line in lines), lines

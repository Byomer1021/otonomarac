"""README ve belgelerdeki sayilar, depodaki tablolardan yeniden hesaplanarak.

Tablolar modelin gordugu kutular, goruntu degil. Yani burada ne KITTI ne torch
gerekiyor, ama mesafe ve sure her seferinde yayimlanan koddan geciyor.
"""

import json

import failure_analysis
import kitti_score
import pytest
from kitti_score import ROOT


def stored(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("part", ["dev", "test"])
def test_kitti_sonuclari_tablodan_cikiyor(part):
    assert kitti_score.score(part) == stored("kitti")[part]


def test_kendi_sahnelerimizin_sonuclari_tablodan_cikiyor():
    assert failure_analysis.findings() == stored("own_scenes")


def test_gelistirme_ve_test_surusleri_ayri():
    import fetch_kitti

    assert not set(fetch_kitti.DEV) & set(fetch_kitti.TEST)
    for part, drives in (("dev", fetch_kitti.DEV), ("test", fetch_kitti.TEST)):
        assert {r["drive"] for r in kitti_score.read(f"{part}_frames")} == set(drives)

"""README'lerdeki tablolar results/ altindaki sayilarla ayni mi?

`test_results.py` o dosyalari kutulardan yeniden hesapliyor, burasi da metnin onlardan
ayrilmadigina bakiyor. Bir sayi degisirse README de degismek zorunda.
"""

import json

import pytest
from kitti_score import ROOT

RESULT = json.loads((ROOT / "results" / "kitti.json").read_text(encoding="utf-8"))
OWN = json.loads((ROOT / "results" / "own_scenes.json").read_text(encoding="utf-8"))
SCENES = {"kuru sehir": ("Dry, city", "Kuru, şehir"), "kuru kirsal": ("Dry, rural", "Kuru, kırsal"),
          "yagmur, acik yol": ("Rain, open road", "Yağmur, açık yol"), "yagmur, sis": ("Rain, mist", "Yağmur, sis"),
          "gece, otoyol": ("Night, motorway", "Gece, otoyol"), "gece, sehir": ("Night, city", "Gece, şehir")}


def pages():
    english = (ROOT / "README.md").read_text(encoding="utf-8")
    turkish = (ROOT / "README.tr.md").read_text(encoding="utf-8")
    return english, turkish


def percent(value: float, digits: int = 0) -> tuple[str, str]:
    text = f"{100 * value:.{digits}f}"
    return f"{text}%", "%" + text.replace(".", ",")


def test_mesafe_satiri():
    english, turkish = pages()
    d = RESULT["test"]["mesafe"]
    cells = []
    for method in ("zemin", "v2", "derinlik+yol"):
        low, high = d[method]["aralik"]
        value = percent(d[method]["medyan_hata"], 1)
        cells.append((f"{value[0]}** [{100 * low:.1f}, {100 * high:.1f}]" if method == "v2"
                      else f"{value[0]} [{100 * low:.1f}, {100 * high:.1f}]",
                      f"{value[1]}** [{100 * low:.1f} - {100 * high:.1f}]".replace(".", ",") if method == "v2"
                      else f"[{100 * low:.1f} - {100 * high:.1f}]".replace(".", ",")))
    for en, tr in cells:
        assert en in english
        assert tr in turkish
    assert f"{d['arac']} cars" in english and f"{d['arac']} araç" in turkish
    assert percent(d["derinlik"]["medyan_hata"])[0] in english
    assert percent(RESULT["dev"]["mesafe"]["v2"]["medyan_hata"], 1)[0] in english


def test_sure_ve_uyari_satirlari():
    english, turkish = pages()
    t, w = RESULT["test"]["sure"], RESULT["test"]["uyari"]
    old, new = t["v1"], t["v2"]
    for key in ("yuzde20_icinde", "uretilen"):
        a, b = percent(old[key]), percent(new[key])
        assert f"| {a[0]}" in english and f"**{b[0]}**" in english
        assert f"| {a[1]}" in turkish and f"**{b[1]}**" in turkish
    for page in (english, turkish):
        assert f"| {old['yaklasmayana_sure']} | **{new['yaklasmayana_sure']}** |" in page
        assert f"| {w['v1']['uyarilan_arac']} | **{w['v2']['uyarilan_arac']}** |" in page
        assert f"| **{w['v1']['bosuna_uyarilan_arac']}** | {w['v2']['bosuna_uyarilan_arac']} |" in page
        assert str(w["gereken_arac"]) in page
    row = "{:.2f} {} {:.2f} | **{:.2f} {} {:.2f}**"
    values = [w["v1"]["kesinlik"], w["v1"]["duyarlik"], w["v2"]["kesinlik"], w["v2"]["duyarlik"]]
    assert row.format(values[0], "and", values[1], values[2], "and", values[3]) in english
    assert row.format(values[0], "ve", values[1], values[2], "ve", values[3]).replace(".", ",") in turkish
    short = round(100 * (1 - old["oran_medyan"]))
    assert f"{short}% too short" in english and f"%{short} kısaydı" in turkish


@pytest.mark.parametrize("scene", SCENES)
def test_kendi_sahnelerimizin_satirlari(scene):
    found = OWN["sahne"][scene]
    names, new = SCENES[scene], found["v2"]
    for page, name, side in zip(pages(), names, (0, 1)):
        row = next(line for line in page.splitlines() if line.startswith(f"| {name} |"))
        count = f"{new['gozlem']:,}".replace(",", "," if side == 0 else ".")
        assert f"| {found['isik']} |" in row and row.endswith(f"| {count} |")
        assert f"**{percent(new['yuzde20_icinde'])[side]}** | {percent(new['yuzde30_icinde'])[side]} |" in row
        if "yuzde20_icinde" in found["v1"]:
            assert f"| {percent(found['v1']['yuzde20_icinde'])[side]} |" in row


def test_kalibrasyon_dortgeninin_gercek_boyu():
    """v1'in "12 metre" dedigi parca, olculen kamerayla kac metre?"""
    import yaml
    from failure_analysis import V1_ROAD

    from perception.config import CameraConfig
    from perception.ranging import RoadCamera

    english, turkish = pages()
    for name, (corners, _, assumed) in V1_ROAD.items():
        settings = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))["camera"]
        camera = RoadCamera.of(CameraConfig(**settings), (1080, 1920))
        near, far = corners[0][1] * 1080, corners[2][1] * 1080
        length = camera.distance(far) - camera.distance(near)
        assert assumed == 12.0
        assert f"**{length:.1f} m**" in english
        assert f"**{length:.1f} m**".replace(".", ",") in turkish

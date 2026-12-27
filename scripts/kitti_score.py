"""Mesafeyi ve carpisma suresini KITTI'nin lazer olculerine karsi sinar.

`kitti_run.py`'nin yazdigi tablodan calisir, yani goruntu ve model gerekmez.
Kutular kare kare `Ranger` ve `RiskEstimator` siniflarindan geciyor. Bunlar
pipeline'in kullandigi siniflarin ta kendisi, sinanan kod yayimlanan kod.

Karsilastirilan yontemler:

    v1             Zemine degen satirdan mesafe, referans cizgisinden olculen.
                   Sure o mesafenin turevinden. v1'in kendi esikleriyle.
    zemin          Ayni satir, bu kez kameradan olculen mesafe.
    derinlik       Depth Anything'in metrik modeli, ciktisi oldugu gibi.
    derinlik+yol   Ayni harita, onumuzdeki yolun bilinen mesafesine olceklenmis.
                   README'nin soz verip yapmadigi "Yontem B" bu.
    v2             Aracin boyunu ogrenen cetvel ve kutunun buyumesi.

Gelistirme ve test surusleri ayri (`fetch_kitti.py`). Yontem ve butun esikler
gelistirme suruslerinde secildi, test surusleri bir kez olculdu.

Kullanim:
    python scripts/kitti_score.py                  # ikisi de, results/kitti.json
    python scripts/kitti_score.py --part dev
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from perception.config import CameraConfig, RiskConfig  # noqa: E402
from perception.detection import Detection  # noqa: E402
from perception.ranging import Ranger, RoadCamera  # noqa: E402
from perception.risk import RiskEstimator  # noqa: E402

WIDTH, HEIGHT = 1242, 375
#: Veri setinin kendi kalibrasyonu (calib_cam_to_cam.txt, sol renkli kamera).
KITTI = CameraConfig(focal=721.5377 / WIDTH, horizon=172.854 / HEIGHT,
                     center=609.5593 / WIDTH, height_m=1.65)
#: v1'in mesafeyi olctugu cizgi: kalibrasyon dortgeninin yakin kenari, yani yolun
#: goruntuye girdigi yer. KITTI'de 370. satir, kameradan 6 metre ileride.
V1_LINE = 370
#: Haritasinin sinirlari, o cizgiden olculen metre. Disindaki arac v1 icin yoktu.
V1_RANGE = (-7.0, 40.0)
#: Gercek hizin okundugu pencere (saniye, iki yana).
TRUTH_WINDOW = 0.6
BANDS = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60))
FARTHEST = 60.0
#: Yakinlik uyarisi bu surenin altinda.
WARNING = 4.0
#: Aracin gercekten guzergahta sayildigi yanal uzaklik (metre).
IN_PATH = 1.7


def read(name: str) -> list[dict[str, str]]:
    with gzip.open(ROOT / "results" / f"kitti_{name}.csv.gz", "rt", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict, key: str) -> float:
    return float(row[key]) if row[key] not in ("", "nan") else float("nan")


def road_scale(rows: list[dict], camera: RoadCamera) -> dict[tuple[str, int], float]:
    """Metrik haritayi yola oturtan katsayi: son bes okumanin ortancasi."""
    by_frame: dict[tuple[str, int], list] = defaultdict(list)
    for r in rows:
        if r["row"]:
            distance = camera.distance(float(r["row"]))
            if distance < 20:
                by_frame[r["drive"], int(r["frame"])].append(distance / float(r["met"]))
    single = {k: float(np.median(v)) for k, v in by_frame.items() if len(v) >= 3}
    recent: dict[str, list[float]] = defaultdict(list)
    out = {}
    for (drive, frame), value in sorted(single.items()):
        recent[drive] = (recent[drive] + [value])[-5:]
        out[drive, frame] = float(np.median(recent[drive]))
    return out


def true_motion(rows: list[dict], seconds: dict) -> dict:
    """Her aracin lazerdeki mesafesi, zamana gore."""
    out = defaultdict(list)
    for r in rows:
        if r["truth"]:
            out[r["drive"], r["truth"]].append((seconds[r["drive"], int(r["frame"])], number(r, "z")))
    return {k: np.array(v) for k, v in out.items()}


def true_rate(track: np.ndarray, now: float, distance: float) -> float:
    """Gercek 1 / TTC: lazer mesafesinin o andaki egimi bolu mesafe."""
    near = np.abs(track[:, 0] - now) <= TRUTH_WINDOW
    if near.sum() < 5 or np.ptp(track[near, 0]) < 0.4:
        return float("nan")
    return float(-np.polyfit(track[near, 0] - now, track[near, 1], 1)[0] / distance)


def v1_ttc(history: list[tuple[float, float]], now: float) -> float:
    """v1'in suresi ve esikleri (risk.py, a43638c). Uretmediyse nan."""
    window = np.array([(t, d) for t, d in history if now - t <= 1.2])
    distance = history[-1][1]
    if len(window) < 5 or distance < 2.0:
        return float("nan")
    fit = np.polyfit(window[:, 0], window[:, 1], 1)
    left = np.sqrt(np.mean((window[:, 1] - np.polyval(fit, window[:, 0])) ** 2))
    if left > 0.04 * max(distance, 1.0) or -fit[0] < 0.5:
        return float("nan")
    ttc = distance / -fit[0]
    return ttc if ttc <= 10 else float("nan")


def replay(part: str) -> list[dict]:
    """Tabloyu bastan oynatir: her satirda her yontemin dedigi ve gercek."""
    objects, frames = read(f"{part}_objects"), read(f"{part}_frames")
    seconds = {(r["drive"], int(r["frame"])): float(r["seconds"]) for r in frames}
    camera = RoadCamera.of(KITTI, (HEIGHT, WIDTH))
    scales, motion = road_scale(frames, camera), true_motion(objects, seconds)
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in objects:
        grouped[r["drive"], int(r["frame"])].append(r)
    line = camera.distance(V1_LINE)
    out = []
    for drive in sorted({r["drive"] for r in objects}):
        ranger = Ranger(KITTI)
        everyone = RiskEstimator(RiskConfig(path_half_width_m=1e9))
        ahead = RiskEstimator(RiskConfig())
        contact: dict[str, list] = defaultdict(list)
        for frame in sorted(n for d, n in grouped if d == drive):
            rows, now = grouped[drive, frame], seconds[drive, frame]
            found = [Detection(tuple(number(r, c) for c in ("x1", "y1", "x2", "y2")),
                               number(r, "conf"), int(r["class"]), int(r["track"])) for r in rows]
            ranger.update(found, (HEIGHT, WIDTH))
            rates = {}
            for name, risk in (("all", everyone), ("path", ahead)):
                risk.update(found, now, WIDTH)
                rates[name] = {k: (m.ttc_s, m.closing_speed) for k, m in risk.motions.items()}
            for r, det in zip(rows, found):
                x1, _, x2, y2 = det.xyxy
                whole = x1 > 3 and x2 < WIDTH - 4 and y2 < HEIGHT - 4
                ground = camera.distance(y2)
                if whole and V1_RANGE[0] <= ground - line <= V1_RANGE[1]:
                    contact[r["track"]].append((now, ground - line))
                if not (r["truth"] and whole and det.conf >= 0.35 and r["truncation"] == "0"):
                    continue
                z = number(r, "z")
                if z > FARTHEST:
                    continue
                scale = scales.get((drive, frame), float("nan"))
                mine = contact[r["track"]]
                old = v1_ttc(mine, now) if mine and mine[-1][0] == now else float("nan")
                x = number(r, "x")
                out.append({
                    "drive": drive, "frame": frame, "object": f"{drive}/{r['truth']}", "z": z, "x": x,
                    "clear": r["occlusion"] == "0",
                    "zemin": ground, "derinlik": number(r, "met_mid"),
                    "derinlik+yol": number(r, "met_mid") * scale, "v2": det.distance_m,
                    "rate": true_rate(motion[drive, r["truth"]], now, z),
                    "ttc_v1": old, "ttc_v2": rates["all"][det.track_id][0] or float("nan"),
                    "speed_v2": rates["all"][det.track_id][1],
                    "warn_v1": bool(old < WARNING and abs(camera.aside((x1 + x2) / 2, ground)) <= IN_PATH),
                    "warn_v2": bool((rates["path"][det.track_id][0] or 99) < WARNING),
                })
    return out


def share(values) -> float:
    return round(float(np.mean(values)), 3) if len(values) else None


def distance_table(rows: list[dict]) -> dict:
    """Mesafe hatasi. Butun yontemler ayni gozlemlerde: derinligin okundugu kareler."""
    rows = [r for r in rows if r["derinlik+yol"] == r["derinlik+yol"] and r["zemin"] == r["zemin"]]
    out: dict = {"gozlem": len(rows), "arac": len({r["object"] for r in rows})}
    for method in ("zemin", "derinlik", "derinlik+yol", "v2"):
        error = np.array([r[method] / r["z"] - 1 for r in rows])
        z = np.array([r["z"] for r in rows])
        clear = np.array([r["clear"] for r in rows])
        out[method] = {
            "medyan_hata": round(float(np.median(np.abs(error))), 3),
            "aralik": interval(rows, lambda s, m=method: np.median(np.abs([r[m] / r["z"] - 1 for r in s]))),
            "yanlilik": round(float(np.median(error)), 3),
            "p90": round(float(np.percentile(np.abs(error), 90)), 3),
            "acik": round(float(np.median(np.abs(error[clear]))), 3),
            "ortulu": round(float(np.median(np.abs(error[~clear]))), 3),
            "bant": {f"{a}-{b}": round(float(np.median(np.abs(error[(z >= a) & (z < b)]))), 3)
                     for a, b in BANDS if ((z >= a) & (z < b)).sum() >= 20},
        }
    out["bant_gozlem"] = {f"{a}-{b}": int(((z >= a) & (z < b)).sum()) for a, b in BANDS}
    return out


def interval(rows: list[dict], measure, count: int = 400) -> list[float]:
    """Araclar yeniden cekilince olcunun %90'inin dustugu aralik."""
    by_object: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_object[r["object"]].append(r)
    names, rng = sorted(by_object), np.random.default_rng(0)
    values = [measure([r for i in rng.integers(0, len(names), len(names)) for r in by_object[names[i]]])
              for _ in range(count)]
    return [round(float(v), 3) for v in np.nanpercentile(values, [5, 95])]


def time_table(rows: list[dict]) -> dict:
    """Sure hatasi: gercekten yaklasan (TTC < 10 s) araclarda."""
    rows = [r for r in rows if r["rate"] == r["rate"]]
    real = [r for r in rows if r["rate"] > 0.1]
    out: dict = {"gozlem": len(real), "arac": len({r["object"] for r in real})}
    for method in ("v1", "v2"):
        def ratio(sample, key=f"ttc_{method}"):
            return np.array([r[key] * r["rate"] for r in sample if r[key] == r[key]])

        given = ratio(real)
        false = [r for r in rows if r[f"ttc_{method}"] == r[f"ttc_{method}"] and r["rate"] < 0.05]
        out[method] = {
            "uretilen": share([r[f"ttc_{method}"] == r[f"ttc_{method}"] for r in real]),
            "oran_medyan": round(float(np.median(given)), 2),
            "yuzde20_icinde": share(np.abs(given - 1) < 0.2),
            "aralik": interval(real, lambda s: np.mean(np.abs(ratio(s) - 1) < 0.2)),
            "yuzde30_icinde": share(np.abs(given - 1) < 0.3),
            "yaklasmayana_sure": len(false),
        }
    speed = [abs(r["speed_v2"] - r["rate"] * r["z"]) for r in rows if r["speed_v2"] is not None]
    out["v2"]["hiz_hatasi_medyan"] = round(float(np.median(speed)), 2)
    return out


def warning_table(rows: list[dict]) -> dict:
    """Guzergahta 4 saniyeden yakin olana uyari: kare ve arac sayisiyla."""
    rows = [r for r in rows if r["rate"] == r["rate"]]
    due = [r["rate"] > 1 / WARNING and abs(r["x"]) <= IN_PATH for r in rows]
    out: dict = {"gereken_kare": sum(due), "gereken_arac": len({r["object"] for r, d in zip(rows, due) if d})}
    for method in ("v1", "v2"):
        said = [r[f"warn_{method}"] for r in rows]
        both = sum(s and d for s, d in zip(said, due))
        # Sinirin hemen ustundeki bir surede uyarmak yanlis alarm sayilmasin diye ayri.
        near = sum(s and r["rate"] > 1 / (1.5 * WARNING) and abs(r["x"]) <= 2.5 for s, r in zip(said, rows))
        out[method] = {
            "uyari_karesi": sum(said), "kesinlik": round(both / max(sum(said), 1), 2),
            "yakin_sayilirsa": round(near / max(sum(said), 1), 2),
            "duyarlik": round(both / max(sum(due), 1), 2),
            "uyarilan_arac": len({r["object"] for r, s, d in zip(rows, said, due) if s and d}),
            "bosuna_uyarilan_arac": len({r["object"] for r, s in zip(rows, said) if s}
                                        - {r["object"] for r, d in zip(rows, due) if d}),
        }
    return out


def score(part: str) -> dict:
    rows = replay(part)
    return {"mesafe": distance_table(rows), "sure": time_table(rows), "uyari": warning_table(rows)}


def show(part: str, found: dict) -> None:
    d, t, w = found["mesafe"], found["sure"], found["uyari"]
    print(f"\n=== {part}: {d['arac']} arac")
    print(f"mesafe, {d['gozlem']} gozlem" + "".join(f"{k + ' m':>10}" for k in d["bant_gozlem"]))
    for name in ("zemin", "derinlik", "derinlik+yol", "v2"):
        m = d[name]
        print(f"  {name:<13} medyan hata %{100 * m['medyan_hata']:4.1f} {m['aralik']}  yanlilik {100 * m['yanlilik']:+3.0f}  "
              f"acik {100 * m['acik']:4.1f} ortulu {100 * m['ortulu']:4.1f} |"
              + "".join(f"{100 * m['bant'][k]:8.1f}" if k in m["bant"] else "       -" for k in d["bant_gozlem"]))
    print(f"sure, gercek TTC < 10 s olan {t['gozlem']} gozlem ({t['arac']} arac)")
    for name in ("v1", "v2"):
        print(f"  {name}  {t[name]}")
    print(f"uyari, TTC < 4 s ve guzergahta {w['gereken_kare']} kare ({w['gereken_arac']} arac)")
    for name in ("v1", "v2"):
        print(f"  {name}  {w[name]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--part", choices=("dev", "test", "both"), default="both")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "kitti.json")
    args = parser.parse_args(argv)
    result = {}
    for part in ("dev", "test") if args.part == "both" else (args.part,):
        result[part] = score(part)
        show(part, result[part])
    if args.part == "both":
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

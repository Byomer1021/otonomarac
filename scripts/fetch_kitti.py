"""KITTI suruslerini indirir: yalniz sol renkli kamera ve elle isaretlenmis 3B kutular.

Bir surusun arsivi 0.3-1.9 GB ve icinde dort kamera ile lazer noktalari var.
Olcum icin iki sey yetiyor: `image_02` (sol renkli kamera) ve `tracklets`
(her aracin lazer uzerinde elle cizilmis kutusu). Sunucu aralik istegini
desteklediginden zip'in once dizini okunuyor, sonra yalnizca o klasorun
kapladigi parca indiriliyor. Boylece on alti surus 21 GB yerine 6 GB.

Hangi surusun ne icin kullanildigi bu dosyada sabit. `DEV` uzerinde yontem ve
esikler secildi, `TEST` yalnizca sonuc icin calistirildi. Ayrim, onunde arac
olan suruslere 3B kutulardan bakilarak ve hicbir tahmin uretilmeden yapildi.

0009, 0011 ve 0018 bilerek yok: Depth Anything'in egitiminde kullanilan Virtual
KITTI bu suruslerin bilgisayarda yeniden cizilmis hali.

KITTI, CC BY-NC-SA 3.0 ile dagitiliyor. Goruntuler depoya girmez.

Kullanim:
    python scripts/fetch_kitti.py              # hepsi
    python scripts/fetch_kitti.py 0005 0022    # secilenler
"""

from __future__ import annotations

import argparse
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "kitti"
BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
DATE = "2011_09_26"

DEV = ("0005", "0014", "0019", "0032", "0035", "0061")
TEST = ("0015", "0022", "0036", "0039", "0051", "0056", "0059", "0084", "0086", "0087")


def fetch(url: str, start: int, end: int, out, tries: int = 6) -> None:
    """[start, end) araligini `out` dosyasina yazar. Yarida kesilirse kaldigi yerden surer."""
    done = 0
    for attempt in range(tries):
        try:
            request = urllib.request.Request(
                url, headers={"Range": f"bytes={start + done}-{end - 1}"})
            with urllib.request.urlopen(request, timeout=60) as reply:
                while chunk := reply.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
            if done == end - start:
                return
        except OSError as error:
            print(f"    baglanti koptu ({error}), {done >> 20} MB'tan devam")
        time.sleep(2 * (attempt + 1))
    raise SystemExit(f"Indirilemedi: {url}")


class Tail(io.RawIOBase):
    """Uzaktaki zip'in yalnizca son parcasini (dizinini) dosya gibi gosterir."""

    def __init__(self, url: str, size: int, keep: int = 4 << 20):
        self.size, self.first, self.at = size, max(0, size - keep), 0
        buffer = io.BytesIO()
        fetch(url, self.first, size, buffer)
        self.data = buffer.getvalue()

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = {0: 0, 1: self.at, 2: self.size}[whence] + offset
        return self.at

    def read(self, count: int = -1) -> bytes:
        if self.at < self.first:
            raise OSError("zip dizini beklenenden buyuk")
        begin = self.at - self.first
        chunk = self.data[begin:] if count < 0 else self.data[begin:begin + count]
        self.at += len(chunk)
        return chunk


def unpack(part, offset: int, entry: zipfile.ZipInfo) -> bytes:
    """Inen parcanin icinden tek dosyayi cikarir ve saglamasini dogrular."""
    part.seek(offset + 26)
    name, extra = struct.unpack("<HH", part.read(4))
    part.seek(offset + 30 + name + extra)
    raw = part.read(entry.compress_size)
    data = raw if entry.compress_type == zipfile.ZIP_STORED else zlib.decompress(raw, -15)
    if zlib.crc32(data) != entry.CRC:
        raise SystemExit(f"Bozuk indi: {entry.filename}")
    return data


def download(drive: str) -> None:
    name = f"{DATE}_drive_{drive}"
    target = OUT / drive
    images = target / "image_02"
    if (target / "tamam").is_file():
        print(f"{drive}: zaten var")
        return
    images.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{name}/{name}_sync.zip"
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as reply:
        size = int(reply.headers["Content-Length"])
    entries = sorted(zipfile.ZipFile(Tail(url, size)).infolist(), key=lambda e: e.header_offset)
    wanted = [i for i, e in enumerate(entries)
              if "/image_02/" in e.filename and not e.is_dir()]
    begin = entries[wanted[0]].header_offset
    after = wanted[-1] + 1
    end = entries[after].header_offset if after < len(entries) else size
    started = time.perf_counter()
    count, whole = 0, target / "parca.tmp"        # diske, cunku parca 700 MB'i bulabiliyor
    with whole.open("w+b") as part:
        fetch(url, begin, end, part)
        for i in wanted:
            data = unpack(part, entries[i].header_offset - begin, entries[i])
            path = Path(entries[i].filename)
            place = images / path.name if path.suffix == ".png" else target / path.name
            place.write_bytes(data)
            count += path.suffix == ".png"
    whole.unlink()

    with urllib.request.urlopen(f"{BASE}/{name}/{name}_tracklets.zip", timeout=60) as reply:
        archive = zipfile.ZipFile(io.BytesIO(reply.read()))
    xml = next(n for n in archive.namelist() if n.endswith("tracklet_labels.xml"))
    (target / "tracklet_labels.xml").write_bytes(archive.read(xml))
    (target / "tamam").write_text(f"{count}\n", encoding="utf-8")
    print(f"{drive}: {count} kare, {(end - begin) >> 20} MB ({size >> 20} MB'lik arsivden), "
          f"{time.perf_counter() - started:.0f} sn", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("drives", nargs="*", default=[*DEV, *TEST])
    args = parser.parse_args(argv)

    calib = OUT / "calib"
    if not (calib / "calib_cam_to_cam.txt").is_file():
        calib.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/{DATE}_calib.zip", timeout=60) as reply:
            archive = zipfile.ZipFile(io.BytesIO(reply.read()))
        for entry in archive.namelist():
            if entry.endswith(".txt"):
                (calib / Path(entry).name).write_bytes(archive.read(entry))
    for drive in args.drives:
        download(drive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
